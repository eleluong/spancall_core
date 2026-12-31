use std::path::PathBuf;
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use clap::Parser;
use serde::Serialize;

use spancall_model::config::{parse_compute_type, resolve_compute_type, select_device, ComputeType, ResolveConfig};
use spancall_model::{
    BackboneEncoder, ChromeTraceCollector, LeanPointerHead, ModernBertEncoder, NoopHook,
    ParityTapCollector, ProfileReport, QuantBundleContext, SpanCallEngine, SummaryCollector,
    ToolHead, UltraBertEncoder,
};

#[derive(Parser, Debug)]
#[command(name = "spancall-bench", about = "SpanCall Rust engine profiler and parity benchmarker")]
struct Args {
    /// Path to exported bundle (model.safetensors, config.json, resolve_config.json)
    #[arg(long)]
    model_dir: Option<PathBuf>,

    /// Build a synthetic engine in memory (no checkpoint required)
    #[arg(long, default_value_t = false)]
    synthetic: bool,

    /// Use production 380M/395M dimensions (24L/28L, d=1024) for --synthetic
    #[arg(long, default_value_t = false)]
    full_scale: bool,

    /// Synthetic backbone architecture: modernbert | ultrabert
    #[arg(long, default_value = "modernbert")]
    backbone: String,

    /// Compute device: auto | cpu | cuda | metal
    #[arg(long, default_value = "cpu")]
    device: String,

    /// Compute type: auto | fp32 | fp16 | bf16 | int8_float32 | int8_float16 | int8_bfloat16
    #[arg(long, default_value = "fp32")]
    compute_type: String,

    /// Comma-separated batch sizes (e.g. 1,4,8)
    #[arg(long, default_value = "1")]
    batch_sizes: String,

    /// Comma-separated sequence lengths (e.g. 128,256)
    #[arg(long, default_value = "128,256")]
    seq_lens: String,

    /// Warmup iterations per (B, L)
    #[arg(long, default_value_t = 2)]
    warmup: usize,

    /// Timed iterations per (B, L)
    #[arg(long, default_value_t = 5)]
    iters: usize,

    /// Print per-op and per-layer breakdown using SummaryCollector
    #[arg(long, default_value_t = false)]
    profile_ops: bool,

    /// Synchronize device around every sub-op during profiling
    #[arg(long, default_value_t = false)]
    sync_per_op: bool,

    /// Optional output path for Chrome/Perfetto trace JSON
    #[arg(long)]
    chrome_trace: Option<PathBuf>,

    /// Run hookless vs hooked parity & FP32 vs target-dtype ParityTapCollector check
    #[arg(long, default_value_t = false)]
    parity_check: bool,

    /// Optional JSON report output path
    #[arg(long)]
    json_out: Option<PathBuf>,

    /// v4.1 ModernBERT KV cache benchmark: prefix length P (runs KV comparison when set)
    #[arg(long)]
    kv_prefix_len: Option<usize>,

    /// v4.1 ModernBERT KV cache benchmark: suffix length S
    #[arg(long, default_value_t = 128)]
    kv_suffix_len: usize,
}

#[derive(Serialize)]
struct SweepPoint {
    batch_size: usize,
    seq_len: usize,
    noop_mean_ms: f64,
    noop_tok_per_s: f64,
    profiled_mean_ms: Option<f64>,
    profile_report: Option<ProfileReport>,
}

fn parse_csv_usize(s: &str) -> anyhow::Result<Vec<usize>> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| Ok(x.trim().parse::<usize>()?))
        .collect()
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn summarize_ms(mut samples: Vec<f64>) -> (f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    samples.sort_by(|a, b| a.total_cmp(b));
    let p50 = percentile_sorted(&samples, 0.50);
    let p95 = percentile_sorted(&samples, 0.95);
    (mean, p50, p95)
}

fn build_synthetic_engine(
    backbone: &str,
    full_scale: bool,
    device: &Device,
    compute_type: ComputeType,
) -> anyhow::Result<SpanCallEngine> {
    let eff_ct = resolve_compute_type(compute_type, compute_type.is_int8(), device);
    let dtype = if device.is_cpu() {
        DType::F32
    } else {
        eff_ct.output_dtype()
    };
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, dtype, device);
    let vb_heads = VarBuilder::from_varmap(&varmap, DType::F32, device);

    let (cfg_json, hidden_dim, head_dim, backbone_type, max_seq_len) =
        if backbone.eq_ignore_ascii_case("ultrabert") {
            if full_scale {
                let mut wins = Vec::with_capacity(24);
                let mut thetas = Vec::with_capacity(24);
                for i in 0..24 {
                    if (i + 1) % 3 == 0 {
                        wins.push("null");
                        thetas.push("2560000.0");
                    } else {
                        wins.push("64");
                        thetas.push("10000.0");
                    }
                }
                let cfg = format!(
                    r#"{{
                        "vocab_size": 1024,
                        "hidden_size": 1024,
                        "num_hidden_layers": 24,
                        "num_attention_heads": 8,
                        "num_key_value_heads": 8,
                        "head_dim": 128,
                        "intermediate_size": 3072,
                        "max_position_embeddings": 8192,
                        "attention_windows": [{}],
                        "rope_theta": [{}]
                    }}"#,
                    wins.join(","),
                    thetas.join(",")
                );
                (cfg, 1024usize, 256usize, "ultrabert", 8192usize)
            } else {
                let cfg = r#"{
                    "vocab_size": 512,
                    "hidden_size": 128,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "head_dim": 32,
                    "intermediate_size": 256,
                    "max_position_embeddings": 1024,
                    "attention_windows": [64, 64, null, 64],
                    "rope_theta": [10000.0, 10000.0, 2560000.0, 10000.0]
                }"#
                .to_string();
                (cfg, 128usize, 64usize, "ultrabert", 1024usize)
            }
        } else if full_scale {
            let cfg = r#"{
                "vocab_size": 1024,
                "hidden_size": 1024,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "intermediate_size": 2624,
                "max_position_embeddings": 8192,
                "local_attention": 128,
                "global_attn_every_n_layers": 3
            }"#
            .to_string();
            (cfg, 1024usize, 256usize, "modernbert", 8192usize)
        } else {
            let cfg = r#"{
                "vocab_size": 512,
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "intermediate_size": 256,
                "max_position_embeddings": 1024,
                "local_attention": 64,
                "global_attn_every_n_layers": 2
            }"#
            .to_string();
            (cfg, 128usize, 64usize, "modernbert", 1024usize)
        };

    // Populate VarMap via initial load, then set deterministic weights, then reload with quant if needed.
    {
        if backbone_type == "ultrabert" {
            let _ = UltraBertEncoder::load(vb.clone(), &cfg_json)?;
        } else {
            let _ = ModernBertEncoder::load(vb.clone(), &cfg_json)?;
        }
        let _ = ToolHead::load(vb_heads.pp("tool_head"), hidden_dim)?;
        let _ = LeanPointerHead::load(vb_heads.pp("pointer_head"), hidden_dim, head_dim, 16)?;
    }

    // Deterministic zero-mean Xavier-scaled weights for meaningful parity/perf checks
    // (keeps all 24-28 layers well within F16 dynamic range with zero NaNs).
    for (name, var) in varmap.data().lock().unwrap().iter() {
        let n = var.elem_count();
        let dims = var.dims();
        let fan_in = dims.last().copied().unwrap_or(1).max(1) as f32;
        let scale = if full_scale {
            0.35 / fan_in.sqrt()
        } else {
            0.5 / fan_in.sqrt()
        };
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        for b in name.bytes() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(b as u64 + 1);
        }
        let vals: Vec<f32> = if name.contains("norm") {
            (0..n).map(|i| 0.95 + ((i % 11) as f32) * 0.01).collect()
        } else {
            (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let u = ((seed >> 40) as f32) / ((1u64 << 24) as f32); // [0, 1)
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let t = Tensor::from_vec(vals, var.shape(), device)?.to_dtype(var.dtype())?;
        var.set(&t)?;
    }

    let qctx = if eff_ct.is_int8() {
        Some(QuantBundleContext::from_bytes(Vec::new(), eff_ct, &[], device.clone()))
    } else {
        None
    };
    let encoder = if backbone_type == "ultrabert" {
        BackboneEncoder::UltraBert(UltraBertEncoder::load_with_quant(
            vb.clone(),
            &cfg_json,
            qctx.as_ref(),
        )?)
    } else {
        BackboneEncoder::ModernBert(ModernBertEncoder::load_with_quant(
            vb.clone(),
            &cfg_json,
            qctx.as_ref(),
        )?)
    };
    let tool_head = ToolHead::load(vb_heads.pp("tool_head"), hidden_dim)?;
    let pointer_head = LeanPointerHead::load(vb_heads.pp("pointer_head"), hidden_dim, head_dim, 16)?;

    let rc: ResolveConfig = serde_json::from_str(&format!(
        r#"{{
            "backbone_type": "{backbone_type}",
            "backbone_name": "synthetic-{backbone_type}",
            "hidden_dim": {hidden_dim},
            "head_dim": {head_dim},
            "max_span_width": 16,
            "max_seq_len": {max_seq_len}
        }}"#
    ))?;

    Ok(SpanCallEngine::from_parts(
        rc,
        device.clone(),
        dtype,
        encoder,
        tool_head,
        pointer_head,
    ))
}

fn make_inputs(b: usize, l: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<i64>>, Vec<Vec<i64>>, Vec<Vec<Vec<i64>>>, Vec<Vec<Vec<i64>>>) {
    let ids: Vec<Vec<u32>> = (0..b)
        .map(|bi| (0..l).map(|ti| ((ti * 7 + bi * 13) % 400 + 1) as u32).collect())
        .collect();
    let mask = vec![vec![1u32; l]; b];
    let tool_pos = vec![vec![1i64, 3, 5]; b];
    let param_pos = vec![vec![2i64, 4]; b];
    let cs: Vec<Vec<Vec<i64>>> = vec![vec![vec![6, 10, 14], vec![8, 12, 16]]; b];
    let ce: Vec<Vec<Vec<i64>>> = vec![vec![vec![7, 11, 15], vec![9, 13, 17]]; b];
    (ids, mask, tool_pos, param_pos, cs, ce)
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    #[cfg(feature = "cuda")]
    if std::env::var("SPANCALL_GEMM_F16_FULL_PRECISION")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        candle_core::cuda_backend::set_gemm_reduced_precision_f16(false);
        candle_core::cuda_backend::set_gemm_reduced_precision_bf16(false);
    }
    let device = select_device(&args.device)?;
    let compute_type = parse_compute_type(&args.compute_type)?;

    let engine = if let Some(ref dir) = args.model_dir {
        SpanCallEngine::load_with_compute_type(dir, device.clone(), compute_type)?
    } else if args.synthetic {
        build_synthetic_engine(&args.backbone, args.full_scale, &device, compute_type)?
    } else {
        anyhow::bail!("Provide --model-dir <path> or --synthetic");
    };

    if let Some(p_len) = args.kv_prefix_len {
        let s_len = args.kv_suffix_len.max(1);
        let prefix_ids: Vec<u32> = (0..p_len).map(|i| 1 + (i as u32 % 400)).collect();
        let suffix_ids: Vec<u32> = (0..s_len).map(|i| 10 + (i as u32 % 400)).collect();
        let mut full_ids = prefix_ids.clone();
        full_ids.extend_from_slice(&suffix_ids);

        // Warmup + parity check
        let full_h = engine.encode_block_causal_modernbert(&full_ids, p_len)?;
        let (_ph, kv) = engine.encode_prefix_modernbert(&prefix_ids)?;
        let suffix_h = engine.encode_suffix_with_kv_modernbert(&suffix_ids, &kv)?;
        device.synchronize()?;

        let full_tail = full_h
            .narrow(1, p_len, s_len)?
            .to_dtype(DType::F32)?
            .to_vec3::<f32>()?;
        let suff_vec = suffix_h.to_dtype(DType::F32)?.to_vec3::<f32>()?;
        let mut max_abs = 0.0_f32;
        let mut dot = 0.0_f64;
        let mut norm_a = 0.0_f64;
        let mut norm_b = 0.0_f64;
        let mut diff_sq = 0.0_f64;
        let mut nan_full = 0usize;
        let mut nan_suff = 0usize;
        let mut inf_full = 0usize;
        let mut inf_suff = 0usize;
        for ti in 0..s_len {
            for di in 0..full_tail[0][ti].len() {
                let a = full_tail[0][ti][di];
                let b = suff_vec[0][ti][di];
                if a.is_nan() {
                    nan_full += 1;
                } else if a.is_infinite() {
                    inf_full += 1;
                }
                if b.is_nan() {
                    nan_suff += 1;
                } else if b.is_infinite() {
                    inf_suff += 1;
                }
                if a.is_finite() && b.is_finite() {
                    let d = (b - a).abs();
                    if d > max_abs {
                        max_abs = d;
                    }
                    let af = a as f64;
                    let bf = b as f64;
                    dot += af * bf;
                    norm_a += af * af;
                    norm_b += bf * bf;
                    diff_sq += (bf - af) * (bf - af);
                }
            }
        }
        let cos_sim = if norm_a > 0.0 && norm_b > 0.0 {
            dot / (norm_a.sqrt() * norm_b.sqrt())
        } else {
            0.0
        };
        let rel_err = if norm_a > 0.0 {
            (diff_sq / norm_a).sqrt()
        } else {
            0.0
        };

        // Benchmark uncached full (P+S), prefill (P), and cached suffix (S)
        let warmup = args.warmup.max(1);
        let iters = args.iters.max(1);
        for _ in 0..warmup {
            let _ = engine.encode_block_causal_modernbert(&full_ids, p_len)?;
            let _ = engine.encode_prefix_modernbert(&prefix_ids)?;
            let _ = engine.encode_suffix_with_kv_modernbert(&suffix_ids, &kv)?;
            device.synchronize()?;
        }
        let mut full_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = engine.encode_block_causal_modernbert(&full_ids, p_len)?;
            device.synchronize()?;
            full_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let (full_ms, full_p50, full_p95) = summarize_ms(full_samples);

        let mut prefill_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = engine.encode_prefix_modernbert(&prefix_ids)?;
            device.synchronize()?;
            prefill_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let (prefill_ms, _pf_p50, _pf_p95) = summarize_ms(prefill_samples);

        let mut cached_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = engine.encode_suffix_with_kv_modernbert(&suffix_ids, &kv)?;
            device.synchronize()?;
            cached_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let (cached_ms, cached_p50, cached_p95) = summarize_ms(cached_samples);
        let kv_mb = kv.bytes as f64 / (1024.0 * 1024.0);
        println!(
            "=== v4.1 KV Cache Bench (P={p_len}, S={s_len}, kv_mb={kv_mb:.1} MB, dtype={:?}) ===",
            kv.dtype
        );
        println!(
            "  uncached_full={full_ms:.2} ms | prefill={prefill_ms:.2} ms | cached_suffix={cached_ms:.2} ms | speedup={:.2}x | max_abs_diff={max_abs:.6} | cos={cos_sim:.6} | rel_err={rel_err:.6} | nans=({nan_full},{nan_suff}) | infs=({inf_full},{inf_suff}) | full_p50={full_p50:.2} | full_p95={full_p95:.2} | kv_p50={cached_p50:.2} | kv_p95={cached_p95:.2}",
            full_ms / cached_ms.max(1e-6)
        );
        return Ok(());
    }

    let batches = parse_csv_usize(&args.batch_sizes)?;
    let lens = parse_csv_usize(&args.seq_lens)?;
    let mut sweep = Vec::new();
    let mut trace_collector = ChromeTraceCollector::new(args.sync_per_op);

    for &b in &batches {
        for &l in &lens {
            let (ids, mask, tool_pos, param_pos, cs, ce) = make_inputs(b, l);
            for _ in 0..args.warmup {
                let mut h = NoopHook;
                let _ = engine.forward_step1_with_hook(&ids, &mask, &tool_pos, None, &mut h)?;
                let _ = engine.forward_step2_with_hook(&ids, &mask, &param_pos, &cs, &ce, &mut h)?;
            }
            device.synchronize()?;

            let t0 = Instant::now();
            for _ in 0..args.iters {
                let mut h = NoopHook;
                let _ = engine.forward_step1_with_hook(&ids, &mask, &tool_pos, None, &mut h)?;
                let _ = engine.forward_step2_with_hook(&ids, &mask, &param_pos, &cs, &ce, &mut h)?;
            }
            device.synchronize()?;
            let noop_mean_ms = t0.elapsed().as_secs_f64() * 1000.0 / (args.iters.max(1) as f64);
            let tok_per_s = if noop_mean_ms > 0.0 {
                (2 * b * l) as f64 / (noop_mean_ms / 1000.0)
            } else {
                0.0
            };

            let (profiled_mean_ms, profile_report) = if args.profile_ops || args.chrome_trace.is_some() {
                let mut summary = SummaryCollector::new(args.sync_per_op);
                let tp0 = Instant::now();
                let _ = engine.forward_step1_with_hook(&ids, &mask, &tool_pos, None, &mut summary)?;
                let _ = engine.forward_step2_with_hook(&ids, &mask, &param_pos, &cs, &ce, &mut summary)?;
                device.synchronize()?;
                let pms = tp0.elapsed().as_secs_f64() * 1000.0;

                if args.chrome_trace.is_some() {
                    let _ = engine.forward_step1_with_hook(
                        &ids,
                        &mask,
                        &tool_pos,
                        None,
                        &mut trace_collector,
                    )?;
                    let _ = engine.forward_step2_with_hook(
                        &ids,
                        &mask,
                        &param_pos,
                        &cs,
                        &ce,
                        &mut trace_collector,
                    )?;
                }

                let rep = summary.report();
                println!("=== (B={b}, L={l}) | NoopHook: {noop_mean_ms:.2} ms ({tok_per_s:.0} tok/s) | Profiled: {pms:.2} ms ===");
                println!("{}", rep.to_markdown_table());
                (Some(pms), Some(rep))
            } else {
                println!("(B={b}, L={l}) | NoopHook: {noop_mean_ms:.2} ms ({tok_per_s:.0} tok/s)");
                (None, None)
            };

            sweep.push(SweepPoint {
                batch_size: b,
                seq_len: l,
                noop_mean_ms,
                noop_tok_per_s: tok_per_s,
                profiled_mean_ms,
                profile_report,
            });
        }
    }

    if let Some(ref trace_path) = args.chrome_trace {
        std::fs::write(trace_path, trace_collector.to_json_string()?)?;
        println!("Wrote Chrome/Perfetto trace to {}", trace_path.display());
    }

    if args.parity_check {
        let (ids, mask, tool_pos, _, _, _) = make_inputs(1, lens[0].min(192));
        let ref_engine = if args.synthetic {
            build_synthetic_engine(&args.backbone, args.full_scale, &Device::Cpu, ComputeType::Float32)?
        } else {
            let dir = args.model_dir.as_ref().unwrap();
            SpanCallEngine::load_with_compute_type(dir, Device::Cpu, ComputeType::Float32)?
        };
        let mut ref_taps = ParityTapCollector::layers_and_final();
        let ref_out = ref_engine.forward_step1_with_hook(&ids, &mask, &tool_pos, None, &mut ref_taps)?;

        let mut cand_taps = ParityTapCollector::layers_and_final();
        let cand_out = engine.forward_step1_with_hook(&ids, &mask, &tool_pos, None, &mut cand_taps)?;

        let mut max_logit_diff = 0.0_f32;
        for (a, b) in ref_out.tool_logits[0].iter().zip(cand_out.tool_logits[0].iter()) {
            max_logit_diff = max_logit_diff.max((a - b).abs());
        }
        let diffs = ref_taps.compare(&cand_taps);
        println!("=== Parity Check (FP32 ref vs target) | max_tool_logit_diff={max_logit_diff:.6} ===");
        for d in &diffs {
            println!(
                "  layer={:?} op={} max_abs={:.6} mean_abs={:.6} cos={:.6} nans=({},{})",
                d.layer_idx,
                d.op.as_str(),
                d.max_abs_diff,
                d.mean_abs_diff,
                d.cosine_sim,
                d.ref_nan_count,
                d.cand_nan_count
            );
        }
    }

    if let Some(ref json_path) = args.json_out {
        std::fs::write(json_path, serde_json::to_string_pretty(&sweep)?)?;
        println!("Wrote JSON report to {}", json_path.display());
    }

    Ok(())
}
