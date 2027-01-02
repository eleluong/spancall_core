# SpanCall Documentation

Organized index for **SpanCall v5** specifications, runtime/deployment guides, and benchmark reports.

## `spec/` — Specifications & Architecture
- [`spec/v5_spec.md`](spec/v5_spec.md) — **Canonical SpanCall v5 specification** (splits, contamination gate, fair evaluation, DecideBench v2, runtime & reproducibility)
- [`spec/architecture.md`](spec/architecture.md) — Codebase layout, module contracts, data flow, and CLI reference
- [`spec/heads.md`](spec/heads.md) — Active $H_1$ tool head and $H_3$ boundary-factorized pointer head
- [`spec/mechanism.md`](spec/mechanism.md) — Span extraction formulation, literal pool $\Omega$, and decoding mechanics
- [`spec/pipeline_io.md`](spec/pipeline_io.md) — Input/output contracts across template rendering, tensorization, and resolution

## `runtime/` — Inference Runtimes, KV Cache & SDK
- [`runtime/agentic_interface_design.md`](runtime/agentic_interface_design.md) — Layered Python SDK (`Layer 0–3`), routing policies, telemetry, and framework adapters
- [`runtime/deployment_candle.md`](runtime/deployment_candle.md) — Rust/Candle engine, OpenAI gateway, HTTP/Unix API, and quantization
- [`runtime/ctranslate2_comparison.md`](runtime/ctranslate2_comparison.md) — CTranslate2 converter and Tesla T4 parity/throughput benchmarks
- [`runtime/kv_cache_and_prefix_reuse_design.md`](runtime/kv_cache_and_prefix_reuse_design.md) — Prefix KV-cache architecture and attention masks
- [`runtime/v4_1_kv_cache_training.md`](runtime/v4_1_kv_cache_training.md) — Prefix-causal continual finetuning and Rust `PrefixKvPool` benchmarks
- [`runtime/rust_python_parity_walkthrough.md`](runtime/rust_python_parity_walkthrough.md) — Step-by-step Rust vs. Python parity verification

## `benchmarks/` — Benchmarks & Experiment Ledger
- [`benchmarks/v5_audit.md`](benchmarks/v5_audit.md) — Check v5 core summaries and paper tables, verify gold files and replay saved predictions
- [`benchmarks/experiments.md`](benchmarks/experiments.md) — Experiment ledger and active **SpanCall v5 reporting contract**
- [`benchmarks/decidebench_full_report.md`](benchmarks/decidebench_full_report.md) — Zero-training DecideBench v2 report & Apple Metal fused shader benchmarks

## `templates/` — Reference Templates
- [`templates/chat_template_gemma4.jinja`](templates/chat_template_gemma4.jinja) — Reference Gemma-4 chat template used by round-trip unit tests
