# SpanCall Agentic & AI Workflow Interface Design

**Status:** Implemented (v4 Agentic SDK & Rust OpenAI Gateway)  
**Target:** Production developer interfaces for integrating SpanCall (`UltraBERT-380M` / `ModernBERT-large` multi-span extractive tool caller) into real-world AI workflows and agentic systems.

> [!NOTE]
> **Implementation Status (2026-12-11):** Layers 0–3 and the Rust OpenAI HTTP Gateway described in this document are now **implemented and tested**:
> - **Layer 0:** [`spancall/runtime.py`](../spancall/runtime.py) (`SpanCallEngine` over `pytorch`, `ct2`, and `remote`)
> - **Layer 1:** [`spancall/policy.py`](../spancall/policy.py) (`PolicyConfig`, `ToolRule`, `classify_tools`) & [`spancall/telemetry.py`](../spancall/telemetry.py) (`SpanCallEvent`, `CallbackSink`, `JsonlEventSink`, `ShadowAggregator`)
> - **Layer 2:** [`spancall/sdk/router.py`](../spancall/sdk/router.py) (`SpanCallRouter`, `SpanCallMeta`) & [`spancall/sdk/prefetch.py`](../spancall/sdk/prefetch.py) (`PrefetchMiddleware`, `PrefetchResult`)
> - **Layer 3 (Python):** [`spancall/sdk/openai_wrapper.py`](../spancall/sdk/openai_wrapper.py) (`wrap_openai`), [`spancall/integrations/mcp.py`](../spancall/integrations/mcp.py) (`MCPToolAdapter`, `SpanCallMCPProxy`), [`spancall/integrations/langgraph.py`](../spancall/integrations/langgraph.py) (`make_prefetch_node`, `SpanCallChatModel`), [`spancall/integrations/openai_agents.py`](../spancall/integrations/openai_agents.py) (`create_spancall_openai_client`)
> - **Layer 3 (Rust HTTP Gateway):** [`rust/crates/spancall-server/src/openai.rs`](../rust/crates/spancall-server/src/openai.rs) & [`policy.rs`](../rust/crates/spancall-server/src/policy.rs) (`POST /v1/chat/completions`, SSE streaming, `GET /metrics`)
> - **Tests:** [`tests/test_sdk_runtime_and_policy.py`](../tests/test_sdk_runtime_and_policy.py), [`tests/test_openai_wrapper.py`](../tests/test_openai_wrapper.py), [`tests/test_prefetch_and_integrations.py`](../tests/test_prefetch_and_integrations.py), [`rust/crates/spancall-server/tests/gateway_tests.rs`](../rust/crates/spancall-server/tests/gateway_tests.rs)

---

## 1. Executive Summary & Design Goals

SpanCall solves a structural inefficiency in modern tool-calling agents: **60–80% of tool calls in production are extractive (Stratum F)**—every argument already appears verbatim or canonically in the user utterance, recent dialogue, tool outputs, or schema enums—yet standard agents pay 1–7 seconds of autoregressive LLM latency and hundreds of prompt/completion tokens on every turn.

With our CTranslate2 FP16 runtime (`52–131 ms/turn` on T4 GPU, `~287 ms/turn` on Apple Silicon MPS/CPU, `2–4 s` cold start) and zero-training LLM collaboration policies (`Router+Schema`, `HybridFill+Schema`, `PrefetchRouter`), SpanCall is ready to move from a benchmark harness into production AI stacks.

However, **adoption depends on ergonomics**. Developers building with OpenAI SDK, LangGraph, PydanticAI, OpenAI Agents SDK, CrewAI, Vercel AI SDK, or MCP will not rewrite their agent loop around a custom `BaseToolEnvironment`.

### Design Principles

1. **Zero-Rewrite Drop-In First:** Meet users at the OpenAI `/v1/chat/completions` boundary (both as an SDK client wrapper and as an HTTP gateway), so any existing agent framework gains SpanCall in 1–3 lines of config.
2. **Runtime-Agnostic Core:** Unify CTranslate2 (`cuda`/`mps`/`cpu`), PyTorch, and remote Rust/Candle (`spancall-server`) behind one `SpanCallEngine` abstraction with sync and async APIs.
3. **Message-Native & Stateless-Friendly:** Accept standard `messages: list[dict]` + OpenAI/MCP `tools` directly; automatically derive `utterance`, `recent_context`, `executed_calls`, and error circuit-breakers from message history rather than requiring a bespoke agent loop.
4. **Safety-First by Default (Fail-Open):** Respect risk tiers, MCP `ToolAnnotations` (`readOnlyHint`, `destructiveHint`), complex-schema gates, and duplicate/error circuit-breakers. If SpanCall times out or errors, transparently fall through to the upstream LLM.
5. **Progressive Production Rollout:** Make `shadow` mode a first-class workflow so teams can measure real-world hit rate, agreement, false-hit-on-prose, and token savings on live traffic before enabling live routing.

---

## 2. Target AI Workflow & Agentic Use Cases

Different AI systems sit at different points on the latency, autonomy, and reliability spectrum. The interface must serve six concrete archetypes cleanly:

| # | Use Case / Archetype | Primary Mode(s) | Integration Surface | Primary Value |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Chat & Multi-Turn Support/Ops Agents** (SaaS copilots, booking, CRM, IT helpdesk) | `router_schema`, `hybrid_fill_schema` | Drop-in OpenAI SDK wrapper or HTTP Gateway | **40–65% LLM token reduction**, 3–10× faster tool turns, higher scalar accuracy |
| **2** | **Reasoning Agents with Speculative Prefetch** (τ-bench style multi-step agents, research/ops) | `prefetch_router` | `PrefetchMiddleware` (LangGraph / Agents SDK / custom loop) | Resolves 1–3 grounded read-only lookups *before* the first LLM call, collapsing 3-turn ReAct chains into 1 LLM call |
| **3** | **Real-Time Voice & Edge / On-Device Agents** (ASR → Tool → TTS, local desktop/mobile) | `router_schema`, `spancall_only` | Local `SpanCallEngine` (CTranslate2 CPU/MPS) | Sub-60 ms GPU / ~280 ms local CPU dispatch; eliminates multi-second LLM TTFT |
| **4** | **High-Volume Deterministic Workflows & Event Routing** (Slack bots, ticket triage, form-to-API, RPA) | `spancall_only` + confidence/margin threshold | Direct `engine.resolve(...)` or `/v1/resolve` | Zero LLM cost, deterministic schema-valid JSON, clean abstention to dead-letter/LLM queue |
| **5** | **MCP (Model Context Protocol) Tool Accelerator** (IDE agents, multi-server MCP hosts) | `router_schema`, `prefetch_router` | MCP Proxy / Client Adapter | Auto-maps MCP `ToolAnnotations` (`readOnlyHint`, `destructiveHint`); handles large tool catalogs without inflating LLM prompts |
| **6** | **Shadow Evaluation & Policy Calibration** (Safe onboarding onto existing LLM agents) | `shadow` | Gateway or SDK wrapper with telemetry hook | Zero user-facing risk; logs exact agreement, false-hit-on-prose, and projected cost/latency savings per tool |

---

## 3. Gap Analysis: Current Codebase vs. Production Needs

The repository already contains strong primitives, but they are split across research/eval modules and lack a unified production interface:

| Existing Module | What Exists Today | Gap for Real-World Users |
| :--- | :--- | :--- |
| [`spancall/combine.py`](../spancall/combine.py) (`SpanCallLLM`) | Clean 1-call API for 6 policies (`router_schema`, `hybrid_fill_schema`, etc.) | Single-turn `utterance: str` only (no `messages` history); PyTorch-only `from_pretrained`; sync-only; no `shadow`, `prefetch`, risk-tier gating, or streaming passthrough. |
| [`spancall/agent/router.py`](../spancall/agent/router.py) (`ToolCallRouter`) | Full routing logic: `PREFETCH_ROUTER`, `SHADOW`, `skip_risk_tiers`, `virtual_routing_tools`, duplicate guard, `s_inject` synthesis | Coupled to internal `BaseLLMBackend` & `ToolDefinition`; no OpenAI `ChatCompletion` response shaping; no async API. |
| [`spancall/agent/loop.py`](../spancall/agent/loop.py) (`ReActAgentLoop`) | Multi-turn loop with context trimming, `rows_from_messages`, speculative prefetch + event-driven chaining, exec-error circuit breaker | Coupled to benchmark `BaseToolEnvironment` (`reset()`, `evaluate_task_success()`); users cannot drop it into LangGraph/Agents SDK/custom apps. |
| [`spancall/infer/ct2_encoder.py`](../spancall/infer/ct2_encoder.py), [`spancall/infer/remote.py`](../spancall/infer/remote.py), `spancall/hub.py` | Three working runtimes (PyTorch, CTranslate2, Rust/Candle HTTP/UDS) | Three different constructors and config paths; no unified `SpanCallEngine.load(backend="auto\|ct2\|pytorch\|remote")` or async batching. |
| [`rust/crates/spancall-server`](../rust/crates/spancall-server/src/api.rs) | Fast `/v1/resolve` & `/v1/resolve/batch` server | Now extended in [`openai.rs`](../rust/crates/spancall-server/src/openai.rs) and [`policy.rs`](../rust/crates/spancall-server/src/policy.rs) with `POST /v1/chat/completions` proxy + SSE + LLM fallback/hybrid-fill orchestration *(originally missing)* |

---

## 4. Layered Interface Architecture

To avoid duplicating routing logic across SDKs, frameworks, and HTTP services, we organize the user-facing surface into **four clean layers**:

```mermaid
flowchart TB
    subgraph L3["Layer 3: External & Framework Surfaces"]
        GW["HTTP OpenAI Gateway<br/>POST /v1/chat/completions<br/>POST /v1/resolve"]
        OAI["Drop-in OpenAI SDK Wrapper<br/>wrap_openai(client) / Async"]
        FW["Framework Adapters<br/>LangGraph · Agents SDK · PydanticAI · MCP"]
    end

    subgraph L2["Layer 2: Agentic Middleware & Session Orchestration"]
        PRE["PrefetchMiddleware<br/>Speculative Read-Only + 2-Hop Chaining<br/>(s_inject into messages)"]
        TURN["SpanCallRouter (Message-Native)<br/>router_schema · hybrid_fill_schema · shadow · spancall_only"]
        CTX["Context Extractor (spancall.agent.context)<br/>utterance · rows_from_messages · executed_calls · error breaker"]
    end

    subgraph L1["Layer 1: Policy, Safety & Telemetry"]
        POL["PolicyConfig & ToolPolicy<br/>risk_tier · MCP annotations · schema gate · margin threshold"]
        OBS["Telemetry & Shadow Sink<br/>SpanCallEvent · OTel · JSONL"]
    end

    subgraph L0["Layer 0: Unified Inference Runtime (SpanCallEngine)"]
        CT2["CTranslate2<br/>(GPU FP16 / INT8 / MPS / CPU)"]
        PT["PyTorch<br/>(HF Hub / Local)"]
        RS["Remote Server<br/>(Rust/Candle or Remote CT2)"]
    end

    GW --> TURN
    OAI --> TURN
    FW --> PRE
    FW --> TURN
    PRE --> TURN
    TURN --> CTX
    TURN --> POL
    TURN --> OBS
    TURN --> L0
    L0 --> CT2
    L0 --> PT
    L0 --> RS
```

### Key Architectural Separation
- **Layer 0 (`SpanCallEngine`)** owns *only* fast neural resolution (`resolve` / `aresolve` / `resolve_batch`) and runtime lifecycle (CTranslate2, PyTorch, or Remote HTTP/UDS).
- **Layer 1 (`PolicyConfig` / `ToolPolicy` / `SpanCallEvent`)** owns safety rules, tool risk metadata, and observability callbacks—shared identically by Python SDK, middleware, and HTTP Gateway.
- **Layer 2 (`SpanCallRouter` + `PrefetchMiddleware`)** owns message-native routing, context extraction from OpenAI `messages`, `hybrid_fill` plain-JSON merging, `shadow` comparison, and speculative read-only prefetching.
- **Layer 3 (Surfaces)** are thin, idiomatic adapters:
  - **OpenAI SDK Wrapper** for Python apps (`wrap_openai`).
  - **HTTP OpenAI Gateway** (`spancall serve`) for polyglot stacks (TypeScript, Go, Rust, Vercel AI SDK, LangChain JS, Claude/MCP gateways).
  - **Framework Adapters** for LangGraph, OpenAI Agents SDK, PydanticAI, and MCP.

---

## 5. Detailed Interface Specifications

### 5.1 Layer 0: Unified Runtime (`SpanCallEngine`)

One entry point to load any backend without exposing PyTorch/CTranslate2/HTTP wiring to end users.

```python
from spancall import SpanCallEngine

# 1. Recommended GPU/CPU production runtime (CTranslate2)
engine = SpanCallEngine.from_pretrained(
    "convoicon/spancall-lean-v4-modernbert-8k",
    backend="ct2",                 # "auto" | "ct2" | "pytorch" | "remote"
    device="cuda",                 # "auto" | "cuda" | "mps" | "cpu"
    compute_type="float16",        # "float16" | "int8_float16" | "float32"
)

# 2. Zero-PyTorch remote runtime (connects to Rust spancall-server or CT2 server)
engine = SpanCallEngine.from_remote(
    base_url="http://127.0.0.1:8080",   # or unix_socket="/tmp/spancall.sock"
    timeout_s=0.5,                       # strict latency budget -> fail-open to LLM
)

# 3. Direct low-level resolution (Use Cases 3 & 4: Voice / Edge / Deterministic APIs)
res = engine.resolve(
    utterance="Cancel order #W92841 because it arrived damaged",
    tools=openai_or_mcp_tools,
    recent_context=[{"key": "user_id", "value": "u_4821", "source": "session"}],
    now="2026-12-11",
)
# Async variant (runs inference in dedicated thread/batcher without blocking event loop)
res = await engine.aresolve(...)
```

**Backend `"auto"` selection rule:**
1. If a CTranslate2 bundle (`model.bin` + `spancall_heads.pt`) exists locally or `ctranslate2` is installed with a converted cache, use `ct2` (`float16` on CUDA, `float32` on CPU/MPS).
2. Otherwise fall back to `pytorch`.
3. `from_remote(...)` never imports `torch` or `transformers` (keeps client containers lightweight).

---

### 5.2 Layer 1: Safety, Tool Annotations & Policy Configuration

Production agents mix safe read-only lookups (`get_order`), state-mutating writes (`cancel_order`), and complex generative tools (`create_chart(spec: object)`). Users need **three ways** to express tool safety without friction:

1. **Zero-config inference from standard schemas:**
   - Complex parameters (`array` / `object`) are automatically detected by `schema_gate=True`.
   - **MCP `ToolAnnotations`** are respected automatically when present:
     - `annotations.readOnlyHint == True` → `risk_tier = "read_only"` (eligible for `router` and `prefetch`).
     - `annotations.destructiveHint == True` → `risk_tier = "high"` (escalated to LLM by default).
2. **Inline OpenAI schema extension (optional):**
   ```json
   {
     "type": "function",
     "function": {
       "name": "refund_order",
       "description": "Issue a refund to the customer",
       "parameters": { "..." : "..." },
       "x-spancall": {
         "risk_tier": "high",
         "allow_prefetch": false
       }
     }
   }
   ```
3. **Centralized `PolicyConfig` with glob rules** (no need to edit third-party tool definitions):
   ```python
   from spancall import PolicyConfig, ToolRule

   policy = PolicyConfig(
       mode="router_schema",              # router_schema | hybrid_fill_schema | prefetch_router | shadow | spancall_only | llm_only
       skip_risk_tiers=("high",),         # never auto-execute high-risk tools via SpanCall
       pre_h1_mask=True,                  # mask gated/complex tools before H1
       min_joint_margin=0.02,             # abstention calibration threshold
       prevent_duplicate_calls=True,      # block repeating identical (tool, args) in history
       circuit_break_on_tool_error=True,  # if a SpanCall tool call errored on this user turn, delegate remainder to LLM
       fail_open=True,                    # on SpanCall timeout/exception, fall back to LLM
       spancall_timeout_ms=250.0,         # hard latency SLA for the fast path
       tool_rules=[
           ToolRule("get_*", risk_tier="read_only", allow_prefetch=True),
           ToolRule("search_*", risk_tier="read_only", allow_prefetch=True),
           ToolRule("list_*", risk_tier="read_only", allow_prefetch=True),
           ToolRule("delete_*", risk_tier="high", mode="llm_only"),
           ToolRule("refund_*", risk_tier="high", mode="llm_only"),
       ],
   )
   ```

---

### 5.3 Layer 2A: Drop-In OpenAI SDK Wrapper (`wrap_openai`)

**Target:** Use Cases 1 & 6 (Chat/Support Agents, Shadow Rollout).  
**Adoption cost:** 1 line of code. Works with both `openai.OpenAI` and `openai.AsyncOpenAI`, and anywhere that accepts an OpenAI client.

```python
from openai import OpenAI
from spancall import SpanCallEngine, PolicyConfig, wrap_openai

engine = SpanCallEngine.from_pretrained("convoicon/spancall-lean-v4-modernbert-8k", backend="ct2")
client = wrap_openai(
    OpenAI(),
    engine=engine,
    policy=PolicyConfig(mode="router_schema", skip_risk_tiers=("high",)),
    on_event=my_telemetry_callback,   # optional observability hook
)

# Existing application code stays 100% unchanged:
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=messages,
    tools=tools,
    tool_choice="auto",
    # Optional per-request override via standard OpenAI extra_body:
    extra_body={"spancall": {"mode": "hybrid_fill_schema", "now": "2026-12-11"}},
)
```

#### Exact OpenAI Contract Semantics

| OpenAI Parameter / Condition | SpanCall Wrapper Behavior |
| :--- | :--- |
| `tools` is empty or `tool_choice == "none"` | Bypass SpanCall completely; pass straight to upstream LLM. |
| `tool_choice == {"type": "function", "function": {"name": X}}` | Restrict SpanCall candidate set to `[X]` (if eligible under policy); otherwise delegate to LLM. |
| `tool_choice == "auto"` or `"required"` | Run SpanCall on eligible tools. On **hit**: synthesize a valid OpenAI `ChatCompletion` object (`finish_reason="tool_calls"`, `usage=CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)`). On **abstain/gate**: pass unmodified `messages` + `tools` to upstream LLM. |
| `stream=True` | On **SpanCall hit**: return an OpenAI-compatible stream yielding 2 synthetic `ChatCompletionChunk` frames (the `tool_calls` delta + `finish_reason="tool_calls"`) immediately in ~50 ms. On **abstain/gate**: transparently return the upstream LLM's live stream! |
| `mode="shadow"` | Call upstream LLM as normal (user sees zero behavior change); run SpanCall (inline or background thread) and emit a `SpanCallEvent` comparing tool name, normalized arguments, false-hit-on-prose, and latency/token delta. |
| Provenance metadata | Attached cleanly on `resp.spancall` (a typed `SpanCallMeta` attribute on the returned `ChatCompletion`, or `X-SpanCall-*` headers on HTTP) without breaking standard `.choices[0].message.tool_calls` access. |

---

### 5.4 Layer 2B: Speculative Read-Only Prefetch Middleware (`PrefetchMiddleware`)

**Target:** Use Case 2 (Multi-step Reasoning Agents, τ-bench / LangGraph / OpenAI Agents SDK).

Why a separate middleware? In OpenAI's stateless `chat.completions.create`, the LLM client does not *execute* tools—the **agent framework** executes tools. `PrefetchMiddleware` sits right before the LLM node in an agent loop, extracts up to `max_prefetch` grounded read-only calls (plus up to `max_chain_hops=2` event-driven chained lookups unlocked by newly returned keys like `user_id` → `get_orders(user_id)`), executes them via the user's tool executor, and injects the results into `messages` using `s_inject` (byte-identical `assistant(tool_calls)` + `tool(content)` pairs).

```python
from spancall import PrefetchMiddleware, SpanCallEngine, PolicyConfig

prefetch = PrefetchMiddleware(
    engine=engine,
    policy=PolicyConfig(
        mode="prefetch_router",
        max_prefetch=3,
        max_chain_hops=2,
        tool_rules=[ToolRule("get_*", risk_tier="read_only", allow_prefetch=True)],
    ),
)

# Inside any agent loop (or as a LangGraph pre-model node):
pf_result = await prefetch.arun(
    messages=messages,
    tools=tools,
    executor=my_async_tool_executor,   # async def (tool_name: str, args: dict) -> ToolExecResult | Any
)

# pf_result.messages now contains the injected assistant(tool_calls) + tool(result) pairs
# ONLY for speculative calls that succeeded (failed speculative calls are silently discarded!).
# Now call the reasoning LLM once with all lookup facts already in context:
resp = await llm_client.chat.completions.create(
    model="gpt-4o",
    messages=pf_result.messages,
    tools=tools,
)
```

**Key safety guarantee (ported directly from `ReActAgentLoop._try_execute_speculative_step`):**
- Only tools marked `read_only` (or MCP `readOnlyHint=True`) with all-scalar schemas are ever prefetched.
- If a speculative execution returns an error, it is **silently discarded** (never injected into `messages`), and prefetching halts for that turn so the LLM sees a clean conversation.
- Already-executed `(tool_name, canonical_args)` pairs in `messages` are automatically skipped to prevent duplicate lookups.

---

### 5.5 Layer 2C: Thin Framework Adapters

Because Layer 2A and 2B speak native OpenAI messages and standard tool schemas, framework integrations stay tiny (<150 LOC each) and live in optional extras (`pip install spancall[langgraph]`, `spancall[mcp]`, etc.):

1. **LangGraph / LangChain (`spancall.integrations.langgraph`):**
   - `SpanCallChatModel` (wraps any `BaseChatModel` / `ChatOpenAI` with `router_schema` / `hybrid_fill_schema` / `shadow`).
   - `make_prefetch_node(prefetch, tool_node)` — drops into a `StateGraph` directly upstream of the `agent` node (`START -> spancall_prefetch -> agent -> tools`).
2. **OpenAI Agents SDK / PydanticAI (`spancall.integrations.openai_agents`):**
   - Simply pass `wrap_openai(AsyncOpenAI(), engine=engine, policy=policy)` as the model client—zero custom agent code required.
3. **MCP (Model Context Protocol) (`spancall.integrations.mcp`):**
   - `MCPToolAdapter.from_mcp_tools(mcp_tools)` automatically converts MCP JSON Schemas + `ToolAnnotations(readOnlyHint, destructiveHint, idempotentHint)` into SpanCall `ToolDefinition` + `risk_tier`.
   - `SpanCallMCPProxy`: an optional middleware between an MCP Host and one or more MCP Servers that accelerates grounded read-only calls and supports speculative prefetching.

---

### 5.6 Layer 3: Rust + CTranslate2 High-Performance Gateway (`spancall-gateway`)

**Target:** Polyglot teams (TypeScript / Vercel AI SDK, Go, Rust, Java, n8n, Dify, Claude/OpenAI clients) and production microservice/sidecar deployments where teams want **maximum throughput, minimal tail latency, and zero Python/GIL overhead**.

#### Why Rust + CTranslate2 (Zero Python in the Hot Path)

We already have the two halves of an ideal native inference gateway in this repository:
- **Rust (`spancall-server` + `spancall-pipeline` + `spancall-model`):**
  - **Axum + Tokio + Reqwest** handles thousands of concurrent OpenAI `/v1/chat/completions` connections and zero-copy SSE pass-through streams with sub-millisecond overhead and ~20–50 MB base RAM.
  - **`spancall-pipeline`** already implements the entire CPU-heavy SpanCall pipeline natively in Rust (template rendering, HuggingFace `tokenizers`, candidate span masks, exclusivity-constrained joint DFS, type casting, schema validation)—10–30× faster than Python with zero GIL contention.
  - **`spancall-model`** already abstracts the transformer backbone behind `pub trait SpanCallEncoder: Send + Sync` (`rust/crates/spancall-model/src/engine.rs`) and runs the 2.89M-param FP32 heads (`ToolHead` + `LeanPointerHead`) in <0.5 ms.
- **Patched CTranslate2 (`libctranslate2` C++17, `patches/ctranslate2_spancall.patch`):**
  - CTranslate2 is natively a **C++ library** (Python only wraps it via pybind11).
  - Delivers **3.0×–3.7× faster CUDA FP16/INT8** inference (`52–131 ms/turn`), **8× faster CPU** inference on Apple Silicon (`Accelerate`/`Ruy`) and x86 (`oneDNN`/`MKL`), **2–3.8 s cold start**, **378–753 MB disk footprint**, and a native lock-free C++ **`EncoderPool`** (`inter_threads`, `intra_threads`, multi-GPU `device_indices`, `forward_batch_async`).

By linking `libctranslate2` directly into Rust via a thin ~150-line C++17 `extern "C"` FFI crate (`crates/spancall-ct2`) implementing `SpanCallEncoder`, **Layer 3 runs as a single native binary with zero Python, zero PyTorch, and zero GIL**.

```mermaid
flowchart LR
    CLIENT["Agent / App / SDK<br/>(Python · TS · Go · MCP)"]
    subgraph GW["spancall-gateway (Single Native Rust Binary)"]
        AXUM["Axum / Tokio Ingress<br/>TCP or Unix Socket<br/>POST /v1/chat/completions<br/>POST /v1/resolve"]
        CACHE["Schema & Prefix Cache<br/>(LRU by tool-catalog hash)"]
        CPU["Rayon / Blocking CPU Pool<br/>(spancall-pipeline)<br/>Context · Tokenize · Masks · DFS · Cast"]
        BATCH["Stage-Decoupled Dynamic Micro-Batcher<br/>Length-bucketed · max_batch=8–16 · max_wait=3ms<br/>Queue-depth load shedding"]
        subgraph ENC["Pluggable SpanCallEncoder Backend"]
            CT2["spancall-ct2 (C++ FFI)<br/>libctranslate2 EncoderPool<br/>CUDA FP16/INT8 · MPS · CPU"]
            CANDLE["Candle Backend (--features candle)<br/>Pure Rust · FlashAttn-2 (L≥1024)"]
        end
        HEADS["FP32 Heads (11 MB)<br/>ToolHead + LeanPointerHead"]
        PROXY["Upstream LLM Client (Reqwest)<br/>Zero-copy SSE passthrough<br/>HybridFill · Async Shadow"]
    end
    UPSTREAM["Upstream LLM API<br/>(OpenAI · vLLM · Anthropic · HF)"]

    CLIENT --> AXUM
    AXUM --> CACHE --> CPU
    CPU -- "Step 1 & Step 2 Token Batches" --> BATCH
    BATCH --> ENC --> HEADS
    HEADS -- "Abstain / Complex / High-Risk" --> PROXY
    HEADS -- "Hit (0 LLM tokens)" --> AXUM
    PROXY <--> UPSTREAM
    PROXY --> AXUM
```

#### Key Systems Optimizations in Layer 3

1. **Direct `libctranslate2` C++ FFI (`crates/spancall-ct2`):**
   - Exposes a minimal C ABI (`ct2_encoder_new`, `ct2_encoder_forward_batch`, `ct2_encoder_free`) gated behind Cargo feature `--features ct2`.
   - Implements `spancall_model::SpanCallEncoder` directly, so `RustResolver` and `SpanCallEngine` work unchanged across both `--backend ct2` (default production) and `--backend candle` (pure-Rust fallback / Ampere+ FlashAttention-2).
   - Eliminates Python IPC hops, JSON tensor serialization, and pybind11/GIL overhead completely.
2. **Stage-Decoupled Dynamic Micro-Batching (Upgrading `batcher.rs`):**
   - Today `rust/crates/spancall-server/src/batcher.rs` executes one `WorkerJob` serially (`B=1`).
   - Instead, decouple **CPU pre/post-processing** (parallel across Tokio/Rayon workers) from **GPU/CPU encoder forward passes**:
     - Accumulate incoming Step-1 and Step-2 token batches up to `max_batch_size` (e.g., `8`–`16`) or `max_tokens_per_batch` (e.g., `8192`) within a `2–5 ms` coalescing window.
     - **Length-bucket** within each micro-batch to minimize padding waste (critical for `L=128` vs `L=512` mixed traffic).
     - Dispatch to `ctranslate2::EncoderPool` (`inter_threads` / multi-GPU `device_indices`), keeping GPU utilization high (~15k–17k tok/s on T4) while CPU workers run `masks.rs` and `decode.rs` in parallel.
3. **Early-Exit Step-2 Bypass:**
   - If Step 1 (`ToolHead`) abstains, selects a high-risk tool (`skip_risk_tiers`), or selects a complex `array`/`object` tool under `router_schema`, **Step 2 is never enqueued**—cutting encoder compute in half on escalated turns.
4. **Tool-Catalog Schema & Prefix Caching:**
   - Agent workflows repeatedly send the exact same 5–50 `tools=[...]` JSON schemas on every turn.
   - Hash the canonical tool list (`xxh3`) to cache coerced `ToolDefinition`s, `ToolRule` / MCP annotation risk classifications, complex-schema flags, and pre-rendered `<|tool|>`/`<|param|>` template segments in an in-memory LRU cache.
5. **Zero-Added-Latency `shadow` Mode & Zero-Copy SSE Passthrough:**
   - In `shadow` mode, Tokio immediately forwards the request to the upstream LLM while spawning SpanCall on a background task (`tokio::spawn`), recording agreement/FPR telemetry asynchronously with **0 ms added user latency**.
   - On LLM fallback with `stream=true`, Reqwest streams SSE bytes directly through Axum without buffering or re-parsing tokens.
   - On SpanCall hit with `stream=true`, Axum emits 2 synthetic OpenAI SSE `chat.completion.chunk` frames immediately (~50 ms TTFT).
6. **Fail-Open Latency SLA & Queue-Depth Load Shedding:**
   - Enforce `spancall_timeout_ms` (e.g., `200 ms`) and `max_queue_depth` (e.g., `32`) at ingress. Under sudden traffic bursts, excess requests bypass SpanCall immediately and route straight to the upstream LLM—SpanCall can never become a bottleneck or single point of failure.
7. **Deployment Topologies:**
   - **Shared GPU Gateway:** One container (`spancall-gateway --backend ct2 --device cuda --compute-type float16`) serving multiple agent microservices over HTTP/2.
   - **Co-Located Pod Sidecar (Unix Domain Socket):** `--unix-socket /run/spancall.sock` alongside a Python/Node/Go agent container (<0.1 ms IPC, zero TCP overhead).
   - **Local / Edge Daemon (Apple Silicon / CPU):** `--backend ct2 --device cpu --compute-type float32` (~620 ms startup, ~287 ms/turn, zero cloud dependency).

#### CLI & Endpoints

```bash
# Start the native Rust + CTranslate2 OpenAI-compatible gateway
spancall-gateway \
  --model-dir results/ct2_v4_modernbert_8k_fp16 \
  --backend ct2 --device cuda --compute-type float16 \
  --upstream-base-url https://api.openai.com/v1 \
  --policy router_schema \
  --max-batch-size 8 --max-batch-wait-ms 3 \
  --config spancall_gateway.yaml \
  --host 0.0.0.0 --port 8080
```

| Endpoint | Purpose |
| :--- | :--- |
| `POST /v1/chat/completions` | **Drop-in OpenAI-compatible smart proxy.** Supports `router_schema`, `hybrid_fill_schema`, `shadow`, `spancall_only`, `llm_only`, plus `stream=true`. |
| `POST /v1/resolve` | Direct low-level SpanCall extraction (100% wire-compatible with existing `spancall-server`). |
| `POST /v1/resolve/batch` | High-throughput batched extraction for offline pipelines / eval / high-QPS services. |
| `GET /health`, `GET /v1/info`, `GET /metrics` | Readiness probe, loaded model/backend metadata, active policy, and Prometheus metrics (hit rate, queue depth, batch size histogram, tokens saved). |

#### Per-Request Overrides & Response Headers (Zero Schema Pollution)

Clients can override policy per call via HTTP headers (or `extra_body.spancall`) and inspect routing decisions via response headers:

- **Request Headers (optional):**
  - `X-SpanCall-Policy: router_schema | hybrid_fill_schema | shadow | llm_only | spancall_only`
  - `X-SpanCall-Now: 2026-12-11`
  - `X-SpanCall-Timeout-Ms: 200`
- **Response Headers (always returned on `/v1/chat/completions`):**
  - `X-SpanCall-Source: spancall | llm | spancall+llm_fill | none`
  - `X-SpanCall-Decision: spancall_hit | llm_fallback | hybrid_fill | shadow_comparison`
  - `X-SpanCall-Latency-Ms: 54.2`
  - `X-SpanCall-Joint-Margin: 0.412`
  - `X-SpanCall-Abstain-Reason: <reason>` (when abstained/gated)

---

## 6. Transparent Multi-Turn Context & State Derivation

A critical lesson from our v3/v4 agentic experiments (`spancall/agent/context.py` and `spancall/agent/loop.py`) is that **stateless single-turn resolution breaks on turn > 0** unless dialogue state is fed cleanly into SpanCall.

To keep the user interface stateless and drop-in (`messages: list[dict]` in, response out), Layer 2 (`SpanCallRouter`) derives all multi-turn state **directly from `messages`**:

1. **Latest User Utterance:** Extracted via `latest_user_utterance(messages)`.
2. **Structured Recent Context ($\Omega_{\text{recent}}$):** Extracted via `rows_from_messages(messages, exclude_last_user=True)` + `select_recent_context(...)` (flattening prior JSON tool outputs into leaf `key=value` rows scored against active tool schemas, with R7 untrusted-marker sanitization and whole-row token budgeting).
3. **Duplicate-Call Detection:** Reconstructed automatically by scanning `assistant.tool_calls` in `messages` since the last state-mutating tool call, preventing infinite repeat loops without requiring external session state.
4. **Prior Execution-Error Circuit Breaker:** If the immediately preceding `role: "tool"` message on the current user turn was a SpanCall-originated call (identifiable via `tool_call_id` prefix `call_spancall_` or error payload heuristics) and returned an error, automatically escalate the remainder of the current user turn to the LLM.
5. **History Synthesis (`s_inject`):** Whenever SpanCall emits a tool call, it uses standard OpenAI `tool_calls` with `id: "call_spancall_<short_uuid>"`. Subsequent LLM turns see a byte-identical native tool transcript.

---

## 7. Observability & Progressive Production Rollout

Production teams rarely enable a new routing model on 100% of traffic on day one. Every Layer 2 & Layer 3 interface emits a structured `SpanCallEvent`:

```python
@dataclass
class SpanCallEvent:
    request_id: str
    policy: str
    decision: str                     # spancall_hit | hybrid_fill | llm_fallback | shadow_comparison | prefetch_hit
    source: str                       # spancall | spancall+llm_fill | llm | none
    spancall_ms: float
    llm_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_tokens_saved: int
    tool_name: Optional[str]
    joint_margin: Optional[float]
    abstain_or_gate_reason: Optional[str]
    # Populated in shadow mode:
    shadow_matched: Optional[bool] = None
    shadow_false_hit_on_prose: Optional[bool] = None
```

### Recommended 4-Stage Rollout Ladder

```mermaid
flowchart LR
    S1["Stage 1: Shadow Mode<br/>mode='shadow'<br/>0% live impact<br/>Measure agreement & prose FPR"]
    S2["Stage 2: Read-Only Fast Path<br/>mode='router_schema'<br/>skip_risk_tiers=('medium','high')<br/>Instant latency & token wins"]
    S3["Stage 3: HybridFill Expansion<br/>mode='hybrid_fill_schema'<br/>Preserve grounded scalars on<br/>partial / complex calls"]
    S4["Stage 4: Speculative Prefetch<br/>PrefetchMiddleware<br/>Pre-resolve read-only lookups<br/>before reasoning LLM wakes up"]

    S1 --> S2 --> S3 --> S4
```

1. **Stage 1 (`shadow`):** Deploy `wrap_openai` or `spancall serve` in `shadow` mode. Inspect per-tool `shadow_matched` and `shadow_false_hit_on_prose` to identify which tools are Stratum F and tune `min_joint_margin` / `ToolRule`s.
2. **Stage 2 (`router_schema` on read-only tools):** Enable live routing for low-risk/read-only tools with `fail_open=True` and a `250 ms` timeout SLA.
3. **Stage 3 (`hybrid_fill_schema`):** Turn on partial-fill for multi-parameter or complex-schema tools so grounded scalars are never discarded.
4. **Stage 4 (`PrefetchMiddleware`):** For multi-step reasoning agents, add speculative read-only prefetching upstream of the LLM node to collapse multi-turn lookup chains.

---

## 8. Phased Implementation Roadmap

Designed to reuse existing, well-tested modules in this repo while keeping `import spancall` lightweight (zero `torch` import at top level) and maintaining full backward compatibility with `SpanCallLLM` and `ToolCallRouter`.

| Phase | Deliverables | Repo Location | Reuses Existing Code |
| :--- | :--- | :--- | :--- |
| **Phase 1: Unified Runtime & Policy** | `SpanCallEngine` (`ct2` / `pytorch` / `remote` + async `aresolve`), `PolicyConfig`, `ToolRule`, MCP `ToolAnnotations` coercion, `SpanCallEvent` | `spancall/runtime.py`, `spancall/policy.py`, `spancall/telemetry.py` | `spancall/hub.py`, `spancall/infer/ct2_encoder.py`, `spancall/infer/remote.py`, `spancall/combine.py` (`coerce_tools`) |
| **Phase 2: Message-Native Router & OpenAI SDK Wrapper** | Message-native `SpanCallRouter`, `wrap_openai(client)` (sync + async + streaming passthrough + `shadow` mode), transparent multi-turn context & circuit-breaker derivation | `spancall/sdk/openai_wrapper.py`, `spancall/sdk/router.py` | `spancall/agent/router.py`, `spancall/agent/context.py`, `spancall/agent/fill.py`, `spancall/eval/hybrid_fill.py` |
| **Phase 3: Speculative Prefetch Middleware & Framework Shims** | `PrefetchMiddleware` (sync + async), LangGraph pre-model node & `SpanCallChatModel`, MCP `ToolAnnotations` adapter | `spancall/sdk/prefetch.py`, `spancall/integrations/langgraph.py`, `spancall/integrations/mcp.py` | `spancall/agent/loop.py` (prefetch + 2-hop chaining logic), `spancall/agent/context.py` (`extract_output_keys`) |
| **Phase 4A: Native Rust + CTranslate2 Engine (`spancall-ct2`)** | Thin C++17 `extern "C"` FFI crate wrapping patched `libctranslate2::Encoder` as a `SpanCallEncoder`; upgrade `spancall-server/src/batcher.rs` to stage-decoupled length-bucketed dynamic micro-batching | `rust/crates/spancall-ct2/`, `rust/crates/spancall-server/src/batcher.rs` | `spancall_model::SpanCallEncoder`, `patches/ctranslate2_spancall.patch`, `spancall-pipeline` |
| **Phase 4B: Native OpenAI HTTP Gateway (`spancall-gateway`)** | Add `POST /v1/chat/completions` (zero-copy SSE passthrough, `router_schema`, `hybrid_fill_schema`, async `shadow`, schema LRU cache, queue-depth load shedding, `/metrics`) directly into `spancall-server` | `rust/crates/spancall-server/src/openai.rs`, `rust/crates/spancall-server/src/policy.rs`, `rust/crates/spancall-server/src/cache.rs` | `spancall-pipeline` (`context.rs`, `resolver.rs`, `cast.rs`), `axum` + `tokio` + `reqwest` |

---

## 9. Open Design Decisions to Confirm Before Implementation

1. **First target surface:** Should we build **Phase 4A + 4B (Rust `spancall-ct2` FFI + OpenAI Gateway)** first so every language/framework (including Python via `RemoteResolver` or standard `openai.OpenAI(base_url=...)`) immediately gets the zero-GIL Rust + CTranslate2 stack, or start with **Phase 1 + 2** (Python `SpanCallEngine` + `wrap_openai`)?
2. **Heads placement with `spancall-ct2`:** Should `ToolHead` + `LeanPointerHead` (11 MB FP32) stay in Rust/Candle CPU FP32 (simplest, ~0.3 ms, avoids CUDA/CTranslate2 device pointer plumbing) or run on GPU when `--device cuda`?
3. **Hybrid backend routing on T4 (`L ≥ 1024`):** Since CTranslate2 on T4 (SM 7.5) is 3.0×–3.7× faster for `L < 512` while FlashAttention/SDPA wins at `L ≥ 1024`, should `spancall-gateway` stay single-backend per deployment (CT2 FP16 on CUDA/CPU; Candle FlashAttn on Ampere+ long-context) to keep VRAM footprint minimal (753 MB)?
