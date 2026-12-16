"""Unit tests for SpanCall v5 decoder, schema default casting, SDK, and date anchor fixes."""

from __future__ import annotations

from datetime import date
import functools

from spancall.lean.decode import LeanJointDecoder, LeanValueChoice
from spancall.lean.resolver.finalize import _coerce_default_value
from spancall.lean.resolver.types import _to_date
from spancall.sdk.openai_wrapper import _AsyncCompletionsProxy, wrap_openai


def test_decode_single_assignment_has_nonzero_margin() -> None:
    dec = LeanJointDecoder()
    assignment, delta, chosen, n_ranked = dec.decode_detailed(
        {"city": [(LeanValueChoice(value="Paris", prob=0.92, region="utterance"), 0.92)]},
    )
    assert assignment["city"].value == "Paris"
    assert n_ranked == 1
    assert delta > 0.0


def test_coerce_default_value() -> None:
    assert _coerce_default_value("10", "integer") == 10
    assert _coerce_default_value("3.5", "number") == 3.5
    assert _coerce_default_value("true", "boolean") is True
    assert _coerce_default_value("false", "boolean") is False
    assert _coerce_default_value(42, "string") == "42"


def test_to_date_defaults_to_today() -> None:
    assert _to_date(None) == date.today()
    assert _to_date("2025-05-01") == date(2025, 5, 1)


def test_wrap_openai_detects_decorated_async_client() -> None:
    class _FakeAsyncCompletions:
        async def _impl(self, **kwargs):  # pragma: no cover
            return kwargs

        @functools.wraps(_impl)
        def create(self, **kwargs):  # decorated sync-looking wrapper around coroutine
            return self._impl(**kwargs)

    # Even if create itself is wrapped or class name is AsyncOpenAI:
    class _FakeAsyncCompletions2:
        async def create(self, **kwargs):  # pragma: no cover
            return kwargs

    def _dec(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            return fn(*a, **kw)
        return wrapper

    class _FakeChat:
        def __init__(self, comp):
            self.completions = comp

    class AsyncOpenAI:
        def __init__(self, comp):
            self.chat = _FakeChat(comp)

    comp = _FakeAsyncCompletions2()
    comp.create = _dec(comp.create)  # type: ignore[method-assign]
    client = AsyncOpenAI(comp)
    wrapped = wrap_openai(client, engine=None)  # type: ignore[arg-type]
    assert isinstance(wrapped.chat.completions, _AsyncCompletionsProxy)


def test_lean_loss_abstain_mask_produces_nonzero_gradient() -> None:
    import torch

    from spancall.lean.loss import LeanLossContainer

    loss_fn = LeanLossContainer(lambda_pointer=1.0, lambda_tool=1.0, lambda_abstain=0.5)
    tool_logits = torch.tensor([[2.5, -1.0, 0.2]], requires_grad=True)
    out = loss_fn(
        {"tool_logits": tool_logits},
        {
            "tool_targets": torch.tensor([-1], dtype=torch.long),
            "abstain_mask": torch.tensor([True], dtype=torch.bool),
        },
    )
    assert "abstain" in out and float(out["abstain"]) > 0.0
    out["loss"].backward()
    assert tool_logits.grad is not None and float(tool_logits.grad.abs().sum()) > 0.0
