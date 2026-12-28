// SPDX-License-Identifier: Apache-2.0
//! `ds41-asm-server` — 100% AOT Pure-Rust `O(ΔN)` Incremental Gateway & Bare Runtime Host.
//!
//! Zero runtime Python / Cargo / rustc / nvcc dependencies (`PATH=""` verified).

mod dsml_stream;
mod ffi;
mod inc_tokenizer;
mod metrics;
mod radix_prefix;
mod server;
mod vision_sentinel;

use crate::dsml_stream::{DsmlStreamFsm, StreamEvent};
use crate::ffi::{asm_lib, RuntimeBackend};
use crate::inc_tokenizer::{ChatEncodeOptions, IncrementalTokenizer};
use crate::metrics::GatewayMetrics;
use crate::radix_prefix::RadixTreeCore;
use crate::server::{build_router, NoDelayListener, ServerState};
use crate::vision_sentinel::{decode_image_source, VisionSentinelCache};
use base64::Engine as _;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;

#[derive(Debug, Default)]
struct CliArgs {
    bind: String,
    model_dir: Option<PathBuf>,
    tokenizer_path: Option<PathBuf>,
    core_dir: Option<PathBuf>,
    pool_manifest: Option<PathBuf>,
    seed_profile: Option<PathBuf>,
    backend_lib: Option<PathBuf>,
    rest_repo_dir: Option<PathBuf>,
    served_model_name: String,
    model_aliases: Vec<String>,
    api_key: Option<String>,
    hot_slots: i32,
    lanes_per_node: i32,
    prestash_k: i32,
    dyn_swaps: i32,
    engram_cache_gib: i32,
    engram_workers: i32,
    host_kv_gib: i32,
    enable_vision: bool,
    no_warmup: bool,
    self_check: bool,
    bench_inc_tok: bool,
    bench_turns: usize,
    bench_1m_tokens: usize,
    bench_out: Option<PathBuf>,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = CliArgs {
        bind: "127.0.0.1:29528".to_string(),
        served_model_name: "DeepSeek-V4.1-Flash-1214".to_string(),
        model_aliases: vec![
            "DeepSeek-V4.1-Flash".to_string(),
            "DeepSeek-V4.1-Flash-1017".to_string(),
        ],
        hot_slots: 61,
        lanes_per_node: 14,
        prestash_k: 2,
        dyn_swaps: 3,
        engram_cache_gib: 16,
        engram_workers: 4,
        host_kv_gib: 16,
        enable_vision: true,
        no_warmup: false,
        bench_turns: 100,
        bench_1m_tokens: 1_000_000,
        ..Default::default()
    };

    let argv: Vec<String> = std::env::args().collect();
    let mut host_override: Option<String> = None;
    let mut port_override: Option<String> = None;
    let mut i = 1usize;
    let next_val = |argv: &[String], idx: &mut usize, flag: &str| -> Result<String, String> {
        *idx += 1;
        argv.get(*idx)
            .cloned()
            .ok_or_else(|| format!("missing value for {flag}"))
    };

    while i < argv.len() {
        match argv[i].as_str() {
            "--bind" => args.bind = next_val(&argv, &mut i, "--bind")?,
            "--host" => host_override = Some(next_val(&argv, &mut i, "--host")?),
            "--port" => port_override = Some(next_val(&argv, &mut i, "--port")?),
            "--model-dir" => args.model_dir = Some(PathBuf::from(next_val(&argv, &mut i, "--model-dir")?)),
            "--tokenizer" => args.tokenizer_path = Some(PathBuf::from(next_val(&argv, &mut i, "--tokenizer")?)),
            "--core" => args.core_dir = Some(PathBuf::from(next_val(&argv, &mut i, "--core")?)),
            "--pool" => args.pool_manifest = Some(PathBuf::from(next_val(&argv, &mut i, "--pool")?)),
            "--seed-profile" => args.seed_profile = Some(PathBuf::from(next_val(&argv, &mut i, "--seed-profile")?)),
            "--backend-lib" => args.backend_lib = Some(PathBuf::from(next_val(&argv, &mut i, "--backend-lib")?)),
            "--rest-repo" => args.rest_repo_dir = Some(PathBuf::from(next_val(&argv, &mut i, "--rest-repo")?)),
            "--served-model-name" => args.served_model_name = next_val(&argv, &mut i, "--served-model-name")?,
            "--model-aliases" => {
                let raw = next_val(&argv, &mut i, "--model-aliases")?;
                args.model_aliases = raw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--api-key" => args.api_key = Some(next_val(&argv, &mut i, "--api-key")?),
            "--api-key-file" => {
                let p = next_val(&argv, &mut i, "--api-key-file")?;
                let key = std::fs::read_to_string(&p)
                    .map_err(|e| format!("failed to read --api-key-file '{p}': {e}"))?
                    .trim()
                    .to_string();
                if !key.is_empty() {
                    args.api_key = Some(key);
                }
            }
            "--hot-slots" => args.hot_slots = next_val(&argv, &mut i, "--hot-slots")?.parse().map_err(|e| format!("{e}"))?,
            "--lanes-per-node" => args.lanes_per_node = next_val(&argv, &mut i, "--lanes-per-node")?.parse().map_err(|e| format!("{e}"))?,
            "--prestash-k" => args.prestash_k = next_val(&argv, &mut i, "--prestash-k")?.parse().map_err(|e| format!("{e}"))?,
            "--dyn-swaps" => args.dyn_swaps = next_val(&argv, &mut i, "--dyn-swaps")?.parse().map_err(|e| format!("{e}"))?,
            "--engram-cache-gib" => args.engram_cache_gib = next_val(&argv, &mut i, "--engram-cache-gib")?.parse::<f64>().map(|v| v.round() as i32).map_err(|e| format!("{e}"))?,
            "--engram-workers" => args.engram_workers = next_val(&argv, &mut i, "--engram-workers")?.parse().map_err(|e| format!("{e}"))?,
            "--host-kv-gib" => args.host_kv_gib = next_val(&argv, &mut i, "--host-kv-gib")?.parse::<f64>().map(|v| v.round() as i32).map_err(|e| format!("{e}"))?,
            "--enable-vision" => args.enable_vision = true,
            "--disable-vision" => args.enable_vision = false,
            "--no-warmup" => args.no_warmup = true,
            "--self-check" => args.self_check = true,
            "--bench-inc-tok" => args.bench_inc_tok = true,
            "--bench-turns" => args.bench_turns = next_val(&argv, &mut i, "--bench-turns")?.parse().map_err(|e| format!("{e}"))?,
            "--bench-1m-tokens" => args.bench_1m_tokens = next_val(&argv, &mut i, "--bench-1m-tokens")?.parse().map_err(|e| format!("{e}"))?,
            "--bench-out" => args.bench_out = Some(PathBuf::from(next_val(&argv, &mut i, "--bench-out")?)),
            "--version" | "-V" => {
                println!("ds41-asm-server 0.1.0");
                std::process::exit(0);
            }
            "--help" | "-h" => {
                println!(
                    "ds41-asm-server v0.1.0 — Pure-Rust AOT O(delta-N) Gateway & Bare Runtime Host\n\
                     Flags:\n  \
                     --bind <HOST:PORT>           Listen address (default 127.0.0.1:29528)\n  \
                     --model-dir <DIR>            Model directory containing tokenizer.json\n  \
                     --tokenizer <FILE>           Explicit path to tokenizer.json\n  \
                     --core <DIR>                 Compiled SM120a core directory\n  \
                     --pool <MANIFEST>            4-drive striped expert pool manifest.json\n  \
                     --seed-profile <JSON>        40L hot-slot seed profile JSON\n  \
                     --backend-lib <SO>           In-process C-ABI runtime driver (.so)\n  \
                     --served-model-name <NAME>   Primary model ID (default DeepSeek-V4.1-Flash-1214)\n  \
                     --model-aliases <CSV>        Additional served aliases\n  \
                     --self-check                 Run zero-PATH AOT self-check and exit 0 on PASS\n  \
                     --bench-inc-tok              Run 100-turn parity + 1M+256 blake3 CPU benchmark"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    if host_override.is_some() || port_override.is_some() {
        let (cur_h, cur_p) = args
            .bind
            .rsplit_once(':')
            .unwrap_or(("127.0.0.1", "29528"));
        let h = host_override.as_deref().unwrap_or(cur_h);
        let p = port_override.as_deref().unwrap_or(cur_p);
        args.bind = format!("{h}:{p}");
    }
    Ok(args)
}

fn resolve_tokenizer_path(args: &CliArgs) -> Option<PathBuf> {
    if let Some(p) = &args.tokenizer_path {
        if p.is_file() {
            return Some(p.clone());
        }
    }
    if let Some(mdir) = &args.model_dir {
        let cand = mdir.join("tokenizer.json");
        if cand.is_file() {
            return Some(cand);
        }
    }
    if let Some(cdir) = &args.core_dir {
        let cand = cdir.join("tokenizer.json");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn make_synthetic_test_png_data_url(seed_byte: u8) -> String {
    let mut img = image::RgbImage::new(64, 64);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = image::Rgb([
            ((x as u8).wrapping_mul(3)).wrapping_add(seed_byte),
            ((y as u8).wrapping_mul(5)).wrapping_add(seed_byte),
            ((x ^ y) as u8).wrapping_add(seed_byte),
        ]);
    }
    let mut buf = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
        .expect("encode test png");
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&buf)
    )
}

/// Zero-toolchain (`PATH=""`) AOT self-check verifying:
/// 1) `libds41_asm.so` C-ABI symbols & host meminfo + AVX-512 prefix block matcher
/// 2) `blake3` incremental tokenizer parity (if `--tokenizer`/`--model-dir` supplied)
/// 3) `248-bit` (`0xFE`) image sentinel invariance & 1-pixel sensitivity
/// 4) `<｜DSML｜>` streaming FSM immediate parameter-close emission (< 1.0 ms)
/// 5) Optional bare-CUcontext VRAM dry-run probe & GPU backend self-check.
fn run_self_check(args: &CliArgs) -> Result<(), String> {
    let t0 = Instant::now();
    let path_env = std::env::var("PATH").unwrap_or_default();
    let asm = asm_lib();
    let asm_loaded = asm.is_loaded();
    let mem = asm.read_host_mem();

    // 1. AVX-512 prefix common 64-token blocks check (`DS41_M4A_PREFIX_BLOCK_TOKENS = 64`)
    let a: Vec<u32> = (0..1024).collect();
    let mut b = a.clone();
    b[517] = 999_999;
    let common_blocks = asm.prefix_common_blocks(&a, &b);
    let avx_prefix_ok = common_blocks == 8; // 8 * 64 = 512 tokens before mismatch at 517

    // 2. 248-bit (0xFE) image-hash wide sentinel check
    let url_a = make_synthetic_test_png_data_url(7);
    let url_a_wrapped = format!(
        "data:image/png;base64,\n{}\n",
        url_a.split_once(',').unwrap().1
    );
    let url_b = make_synthetic_test_png_data_url(8);
    let img_a = decode_image_source(&url_a)?;
    let img_a2 = decode_image_source(&url_a_wrapped)?;
    let img_b = decode_image_source(&url_b)?;
    let sentinel_ok = img_a.sentinel_id[0] == 0xFE
        && img_a.sentinel_id == img_a2.sentinel_id
        && img_a.sentinel_words == img_a2.sentinel_words
        && img_a.sentinel_id != img_b.sentinel_id
        && img_a.sentinel_words.iter().all(|&w| w >= 0xFE00_0000);

    // 3. <｜DSML｜> streaming FSM immediate flush check
    let mut fsm = DsmlStreamFsm::new("selfcheck".to_string(), true);
    let dsml_sample = "plan</think><｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"read_file\">\n\
        <｜DSML｜ parameter name=\"path\" string=\"true\">src/main.rs</｜DSML｜ parameter>\n\
        <｜DSML｜ parameter name=\"line\" string=\"false\">42</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let mut flush_lat_us = Vec::new();
    let mut args_out = String::new();
    for ch in dsml_sample.chars() {
        for ev in fsm.push_text(&ch.to_string()) {
            if let StreamEvent::ToolCallArguments {
                arguments_delta,
                param_close_at,
                ..
            } = ev
            {
                if let Some(ts) = param_close_at {
                    flush_lat_us.push(ts.elapsed().as_micros() as u64);
                }
                args_out.push_str(&arguments_delta);
            }
        }
    }
    let _ = fsm.finish();
    let parsed_args: Value =
        serde_json::from_str(&args_out).map_err(|e| format!("DSML args invalid JSON: {e}"))?;
    let dsml_ok = parsed_args["path"] == "src/main.rs"
        && parsed_args["line"] == 42
        && flush_lat_us.iter().all(|&u| u < 1000);

    // 4. Optional tokenizer check (if tokenizer path available)
    let tok_ok = if let Some(tp) = resolve_tokenizer_path(args) {
        let tok = IncrementalTokenizer::from_tokenizer_json(&tp)?;
        let msgs = vec![
            json!({"role": "developer", "content": "You are concise."}),
            json!({"role": "user", "content": "Say OK"}),
        ];
        let opts = ChatEncodeOptions::default();
        let full = tok.encode_chat_full(&msgs, &opts)?;
        let inc = tok.encode_chat_incremental(&msgs, &opts, None)?;
        // Also verify Tier-2 MessageChainIncremental when sharing system prompt with a new user turn
        let msgs_b = vec![
            json!({"role": "developer", "content": "You are concise."}),
            json!({"role": "user", "content": "Different user turn"}),
        ];
        let full_b = tok.encode_chat_full(&msgs_b, &opts)?;
        let inc_b = tok.encode_chat_incremental(&msgs_b, &opts, None)?;
        full.token_ids == inc.token_ids
            && full.message_boundaries == inc.message_boundaries
            && full_b.token_ids == inc_b.token_ids
            && full_b.message_boundaries == inc_b.message_boundaries
            && !full.token_ids.is_empty()
    } else {
        true
    };

    // 5. Bare CUcontext VRAM dry-run probe via libds41_asm.so
    let vram_probe = asm.probe_vram_dry_run();
    let vram_probe_ok = vram_probe.as_ref().is_ok_and(|&ev| ev == 0);

    let all_pass = asm_loaded && avx_prefix_ok && sentinel_ok && dsml_ok && tok_ok && vram_probe_ok;
    let report = json!({
        "self_check": "ds41-asm-server",
        "path_env": path_env,
        "zero_path_verified": path_env.is_empty(),
        "libds41_asm_loaded": asm_loaded,
        "libds41_asm_source": asm.loaded_path,
        "avx512_prefix_common_blocks_ok": avx_prefix_ok,
        "vision_sentinel_248bit_0xfe_ok": sentinel_ok,
        "dsml_zero_buffer_fsm_ok": dsml_ok,
        "dsml_param_close_us": flush_lat_us,
        "tokenizer_parity_ok": tok_ok,
        "vram_dry_run_evictions": vram_probe.ok(),
        "vram_dry_run_ok": vram_probe_ok,
        "host_memory": {
            "hugepages_total": mem.hugepages_total,
            "mlocked_kb": mem.mlocked_kb,
            "swap_free_kb": mem.swap_free_kb,
        },
        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
        "pass": all_pass,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    if all_pass {
        Ok(())
    } else {
        Err("ds41-asm-server --self-check FAILED".to_string())
    }
}

/// Built-in 100-turn multimodal+tool+thinking-strip parity AND `1M + 256` blake3 CPU latency bench.
fn run_bench_inc_tok(args: &CliArgs) -> Result<(), String> {
    let tp = resolve_tokenizer_path(args)
        .ok_or_else(|| "--bench-inc-tok requires --tokenizer or --model-dir".to_string())?;
    let tok = IncrementalTokenizer::from_tokenizer_json(&tp)?;
    let radix = RadixTreeCore::new(16);
    let vcache = VisionSentinelCache::new(64);

    // Part A: 100-turn mixed multimodal + DSML tool call + tool response + thinking-strip parity
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read_symbol",
            "description": "Inspect symbol definition",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "line": {"type": "integer"}
                },
                "required": ["path"]
            }
        }
    })];
    let img_a = make_synthetic_test_png_data_url(11);
    let img_b = make_synthetic_test_png_data_url(22);

    let mut parity_mismatches = 0usize;
    let mut turns_checked = 0usize;

    // Test both thinking_mode with drop_thinking=true (no tools) AND with tools (drop_thinking=false)
    for &with_tools in &[false, true] {
        tok.clear_cache();
        let mut history: Vec<Value> = vec![json!({
            "role": "developer",
            "content": "You are DS41-ASM coding & vision assistant."
        })];
        let n_turns = (args.bench_turns / 2).max(10);
        for t in 0..n_turns {
            if t % 5 == 0 {
                let img = if (t / 5) % 2 == 0 { &img_a } else { &img_b };
                history.push(json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": format!("Turn {t}: inspect chart region and verify checksum {}.", t * 97)},
                        {"type": "image_url", "image_url": {"url": img}}
                    ]
                }));
            } else {
                history.push(json!({
                    "role": "user",
                    "content": format!("Turn {t}: explain modular arithmetic step {} in kernel k6.", t * 13 + 7)
                }));
            }

            let mut req_obj = json!({
                "model": "DeepSeek-V4.1-Flash-1214",
                "messages": history,
                "max_tokens": 128,
                "stream": true
            });
            if with_tools {
                req_obj["tools"] = Value::Array(tools.clone());
            }
            let raw_body = serde_json::to_vec(&req_obj).unwrap();
            let (_top, inc) = tok.encode_chat_from_raw_json(&raw_body)?;
            let opts = ChatEncodeOptions::from_request_obj(req_obj.as_object().unwrap());
            let full = tok.encode_chat_full(&history, &opts)?;
            if inc.token_ids != full.token_ids {
                parity_mismatches += 1;
            }
            turns_checked += 1;

            // Append assistant reply (with reasoning + optional DSML tool call & tool response)
            if with_tools && t % 3 == 1 {
                history.push(json!({
                    "role": "assistant",
                    "reasoning_content": format!("Need to inspect symbol at turn {t}."),
                    "content": format!("Checking file for turn {t}."),
                    "tool_calls": [{
                        "id": format!("call_{t}"),
                        "type": "function",
                        "function": {
                            "name": "read_symbol",
                            "arguments": format!("{{\"path\": \"src/mod_{t}.rs\", \"line\": {}}}", t * 10 + 1)
                        }
                    }]
                }));
                history.push(json!({
                    "role": "tool",
                    "tool_call_id": format!("call_{t}"),
                    "content": format!("fn mod_{t}() -> u64 {{ {} }}", t * 100)
                }));
            } else {
                history.push(json!({
                    "role": "assistant",
                    "reasoning_content": format!("Internal chain-of-thought for turn {t} that gets stripped when drop_thinking=true."),
                    "content": format!("Answer {t}: verified step {}.", t * 13 + 7)
                }));
            }
        }
    }

    // Part B: 1M-token history + 256-token new turn gateway frontend CPU benchmark (real blake3 + delta BPE + Radix)
    tok.clear_cache();
    radix.clear();
    let target_1m = args.bench_1m_tokens;
    let unit_text = "fn step_kernel(idx: usize, acc: f32) -> f32 { let v = acc * 1.0001 + (idx as f32); v }\n";
    let unit_ids = tok.encode_raw_text(unit_text, false)?;
    let reps_per_msg = (4096 / unit_ids.len().max(1)).max(1);
    let chunk_text = unit_text.repeat(reps_per_msg);
    let chunk_tok_len = tok.encode_raw_text(&chunk_text, false)?.len();
    let n_hist_msgs = ((target_1m / chunk_tok_len.max(1)) + 2).next_multiple_of(2); // even -> ends on assistant!

    let mut big_history: Vec<Value> = vec![json!({"role": "system", "content": "You are a systems code agent."})];
    for m in 0..n_hist_msgs {
        big_history.push(json!({
            "role": if m % 2 == 0 { "user" } else { "assistant" },
            "content": format!("// Block {m}\n{chunk_text}")
        }));
    }
    // Cold seed turn (>= 1,000,000 tokens, ending on assistant!)
    let seed_req = json!({
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": big_history,
        "tools": tools,
        "max_tokens": 64,
        "stream": true
    });
    let seed_bytes = serde_json::to_vec(&seed_req).unwrap();
    let t_seed = Instant::now();
    let (_top0, enc0) = tok.encode_chat_from_raw_json(&seed_bytes)?;
    let seed_ms = t_seed.elapsed().as_secs_f64() * 1000.0;
    let _ = radix.match_and_insert_fast(&enc0.token_ids, &[], 0);
    let base_tokens = enc0.token_ids.len();

    // Measure 25 consecutive `+256` token incremental turns growing cleanly on top of 1M history!
    let delta_unit = "Explain how the 32 MiB online hash table preserves Turn-1 anchors using atomicCAS without allocating extra VRAM. ";
    let delta_base = delta_unit.repeat(10); // ~240 tokens + wrapper ~= 256 tokens
    let mut fe_us_samples: Vec<u64> = Vec::with_capacity(25);
    let mut b3_us_samples: Vec<u64> = Vec::with_capacity(25);
    let mut tok_us_samples: Vec<u64> = Vec::with_capacity(25);
    let mut rad_us_samples: Vec<u64> = Vec::with_capacity(25);
    let mut last_delta_tokens = 0usize;
    let mut inc_1m_parity_ok = true;

    for step in 0..25usize {
        if step > 0 {
            big_history.push(json!({
                "role": "assistant",
                "content": format!("Step {step} acknowledged.")
            }));
        }
        big_history.push(json!({
            "role": "user",
            "content": format!("Delta turn {step}: {delta_base}")
        }));
        let req = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": big_history,
            "tools": tools,
            "max_tokens": 64,
            "stream": true
        });
        let raw_bytes = serde_json::to_vec(&req).unwrap();
        let t_fe = Instant::now();
        let (_top, enc) = tok.encode_chat_from_raw_json(&raw_bytes)?;
        let rmatch = radix.match_and_insert_fast(&enc.token_ids, &[], enc.reused_tokens);
        let total_us = t_fe.elapsed().as_micros() as u64;

        fe_us_samples.push(total_us);
        b3_us_samples.push(enc.blake3_verify_us);
        tok_us_samples.push(enc.tokenize_us);
        rad_us_samples.push(rmatch.lookup_us);
        last_delta_tokens = enc.token_ids.len().saturating_sub(enc.reused_tokens);

        // On first & last 1M delta turn, cross-check bit-exact token parity against full cold encode!
        if step == 0 || step == 24 {
            let opts = ChatEncodeOptions::from_request_obj(req.as_object().unwrap());
            let full = tok.encode_chat_full(&big_history, &opts)?;
            if full.token_ids != enc.token_ids {
                inc_1m_parity_ok = false;
            }
        }
    }

    // Part C: 65-turn multimodal image sentinel stability check (0 false prefix invalidations!)
    let mut mm_false_invalidations = 0usize;
    let mut mm_sentinel_hits = 0usize;
    radix.clear();
    let img_orig = make_synthetic_test_png_data_url(42);
    let b64_body = img_orig.split_once(',').unwrap().1;
    let mut mm_tokens: Vec<u32> = (1000..1512).collect();
    mm_tokens[128] = tok.image_token_id;
    let mut prev_matched = 0usize;
    for turn in 0..65usize {
        let wrapped = if turn % 2 == 0 {
            format!("data:image/png;base64,{b64_body}")
        } else {
            format!("data:image/png;base64,\n{b64_body}\n")
        };
        let (pimg, _hit) = vcache.decode_and_sentinel(&wrapped)?;
        let sentinels = vec![(128usize, pimg.sentinel_id, pimg.sentinel_words)];
        let mm_arc = Arc::new(mm_tokens.clone());
        let m = radix.match_and_insert_fast(&mm_arc, &sentinels, 0);
        if turn > 0 {
            if m.matched_tokens < prev_matched || m.matched_images == 0 {
                mm_false_invalidations += 1;
            } else {
                mm_sentinel_hits += 1;
            }
        }
        prev_matched = mm_tokens.len();
        for k in 0..64u32 {
            mm_tokens.push(2000 + (turn as u32) * 64 + k);
        }
    }

    fe_us_samples.sort_unstable();
    b3_us_samples.sort_unstable();
    tok_us_samples.sort_unstable();
    rad_us_samples.sort_unstable();
    let p50_fe_ms = fe_us_samples[fe_us_samples.len() / 2] as f64 / 1000.0;
    let p95_fe_ms = fe_us_samples[fe_us_samples.len() * 95 / 100] as f64 / 1000.0;
    let p99_fe_ms = fe_us_samples[fe_us_samples.len() * 99 / 100] as f64 / 1000.0;
    let p50_b3_ms = b3_us_samples[b3_us_samples.len() / 2] as f64 / 1000.0;
    let p50_tok_ms = tok_us_samples[tok_us_samples.len() / 2] as f64 / 1000.0;
    let p50_rad_ms = rad_us_samples[rad_us_samples.len() / 2] as f64 / 1000.0;

    let pass = parity_mismatches == 0
        && inc_1m_parity_ok
        && base_tokens >= target_1m
        && p50_fe_ms <= 3.0
        && mm_false_invalidations == 0;

    let report = json!({
        "benchmark": "m5_inc_tokenizer_and_vision_sentinel",
        "synthetic": false,
        "parity_100turns": {
            "turns_checked": turns_checked,
            "mismatches": parity_mismatches,
            "pass": parity_mismatches == 0,
        },
        "perf_1m_plus_256": {
            "base_history_tokens": base_tokens,
            "delta_tokens": last_delta_tokens,
            "cold_seed_1m_ms": seed_ms,
            "samples": fe_us_samples.len(),
            "frontend_total_cpu_p50_ms": p50_fe_ms,
            "frontend_total_cpu_p95_ms": p95_fe_ms,
            "frontend_total_cpu_p99_ms": p99_fe_ms,
            "blake3_verify_p50_ms": p50_b3_ms,
            "delta_tokenize_p50_ms": p50_tok_ms,
            "radix_match_p50_ms": p50_rad_ms,
            "parity_at_1m_ok": inc_1m_parity_ok,
            "gate_p50_max_ms": 3.0,
            "pass": p50_fe_ms <= 3.0 && inc_1m_parity_ok && base_tokens >= target_1m,
        },
        "vision_sentinel_65turns": {
            "turns": 65,
            "sentinel_hits": mm_sentinel_hits,
            "false_prefix_invalidations": mm_false_invalidations,
            "pass": mm_false_invalidations == 0 && mm_sentinel_hits == 64,
        },
        "pass": pass,
    });
    let pretty = serde_json::to_string_pretty(&report).unwrap();
    if let Some(out_p) = &args.bench_out {
        std::fs::write(out_p, format!("{pretty}\n"))
            .map_err(|e| format!("failed to write {}: {e}", out_p.display()))?;
    }
    println!("{pretty}");
    if pass {
        Ok(())
    } else {
        Err("M5 incremental tokenizer benchmark FAILED gate".to_string())
    }
}

fn find_default_backend_lib(args: &CliArgs) -> Option<PathBuf> {
    if let Some(p) = &args.backend_lib {
        return Some(p.clone());
    }
    if let Ok(env_p) = std::env::var("DS41_RUNTIME_BACKEND_LIB") {
        if !env_p.is_empty() {
            let pb = PathBuf::from(env_p);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let cand = dir.join("libds41_rt_backend.so");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn local_timestamp() -> String {
    #[cfg(unix)]
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&now, &mut tm);
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec
        )
    }
    #[cfg(not(unix))]
    {
        "1970-01-01 00:00:00".to_string()
    }
}

fn spawn_batch_telemetry_logger(
    backend: Arc<RuntimeBackend>,
    stop: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("ds41-telemetry".to_string())
        .spawn(move || {
            let mut prev_gen: u64 = 0;
            let mut prev_ver_rounds: u64 = 0;
            let mut prev_prefill: u64 = 0;
            let mut prev_gpu_ns: u64 = 0;
            let mut prev_t = Instant::now();
            if let Some(m) = backend.metrics_json() {
                prev_gen = m.get("generated_tokens").and_then(Value::as_u64).unwrap_or(0);
                prev_ver_rounds = m.get("verification_rounds").and_then(Value::as_u64).unwrap_or(0);
                prev_prefill = m.get("prefill_tokens").and_then(Value::as_u64).unwrap_or(0);
                prev_gpu_ns = m.get("replay_gpu_ns").and_then(Value::as_u64).unwrap_or(0);
            }
            while !stop.load(Ordering::Relaxed) {
                for _ in 0..10 {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                let Some(m) = backend.metrics_json() else {
                    continue;
                };
                let now = Instant::now();
                let dt = now.duration_since(prev_t).as_secs_f64().max(0.1);
                prev_t = now;
                let gen_tok = m.get("generated_tokens").and_then(Value::as_u64).unwrap_or(prev_gen);
                let ver_rounds = m
                    .get("verification_rounds")
                    .and_then(Value::as_u64)
                    .unwrap_or(prev_ver_rounds);
                let prefill = m.get("prefill_tokens").and_then(Value::as_u64).unwrap_or(prev_prefill);
                let gpu_ns = m.get("replay_gpu_ns").and_then(Value::as_u64).unwrap_or(prev_gpu_ns);
                let active = m.get("active").and_then(Value::as_u64).unwrap_or(0);
                let pending = m.get("pending").and_then(Value::as_u64).unwrap_or(0);
                let cached_pages = m.get("cached_pages").and_then(Value::as_u64).unwrap_or(0);
                let page_tok = m.get("page_tokens").and_then(Value::as_u64).unwrap_or(128);

                let d_gen = gen_tok.saturating_sub(prev_gen);
                let d_ver = ver_rounds.saturating_sub(prev_ver_rounds);
                let d_pre = prefill.saturating_sub(prev_prefill);
                let d_gpu_s = (gpu_ns.saturating_sub(prev_gpu_ns) as f64) * 1e-9;
                prev_gen = gen_tok;
                prev_ver_rounds = ver_rounds;
                prev_prefill = prefill;
                prev_gpu_ns = gpu_ns;

                if d_pre > 0 {
                    let eff_pre_dt = if active > 0 && d_gen == 0 {
                        dt
                    } else {
                        d_gpu_s.clamp(0.05, dt)
                    };
                    let ptps = (d_pre as f64) / eff_pre_dt;
                    eprintln!(
                        "[{}] Prefill batch, #new-seq: {}, #new-token: {}, #cached-token: {}, #running-req: {}, input throughput (token/s): {:.1}",
                        local_timestamp(),
                        active.max(1),
                        d_pre,
                        cached_pages * page_tok,
                        active,
                        ptps
                    );
                }
                if d_gen > 0 {
                    let eff_dt = if active > 0 { dt } else { d_gpu_s.clamp(0.02, dt) };
                    let tps = (d_gen as f64) / eff_dt;
                    let acc = if d_ver > 0 {
                        (d_gen as f64) / (d_ver as f64)
                    } else {
                        1.0
                    };
                    eprintln!(
                        "[{}] Decode batch, #running-req: {}, #full token: {}, accept len: {:.2}, #queue-req: {}, gen throughput (token/s): {:.1}",
                        local_timestamp(),
                        active.max(1),
                        cached_pages * page_tok + d_gen,
                        acc,
                        pending,
                        tps
                    );
                }
            }
        })
        .expect("spawn ds41-telemetry thread")
}

fn main() {
    // Bounded 4-worker HTTP runtime avoids spawning 128 Tokio threads & 128 cold glibc arenas
    // on dual-socket EPYC hosts where 112 compute cores are dedicated to the MoE engine.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("build tokio runtime");
    rt.block_on(async_main());
}

async fn async_main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("[ds41-asm-server] ERROR: {e}");
            std::process::exit(2);
        }
    };

    if args.self_check {
        if let Err(e) = run_self_check(&args) {
            eprintln!("[ds41-asm-server] {e}");
            std::process::exit(1);
        }
        return;
    }

    if args.bench_inc_tok {
        if let Err(e) = run_bench_inc_tok(&args) {
            eprintln!("[ds41-asm-server] {e}");
            std::process::exit(1);
        }
        return;
    }

    let t_boot = Instant::now();
    let tok_path = match resolve_tokenizer_path(&args) {
        Some(p) => p,
        None => {
            eprintln!("[ds41-asm-server] FATAL: missing --tokenizer or --model-dir containing tokenizer.json");
            std::process::exit(1);
        }
    };
    let tokenizer = match IncrementalTokenizer::from_tokenizer_json(&tok_path) {
        Ok(t) => Arc::new(t),
        Err(e) => {
            eprintln!("[ds41-asm-server] FATAL: {e}");
            std::process::exit(1);
        }
    };
    let _ = asm_lib();

    // Load in-process C-ABI GPU/CPU bare runtime backend when --core is specified
    let backend: Option<Arc<RuntimeBackend>> = if let Some(core_dir) = &args.core_dir {
        let blib = match find_default_backend_lib(&args) {
            Some(p) => p,
            None => {
                eprintln!("[ds41-asm-server] FATAL: --core given without --backend-lib or DS41_RUNTIME_BACKEND_LIB");
                std::process::exit(1);
            }
        };
        eprintln!(
            "[ds41-asm-server] Loading in-process bare runtime backend {} (core={})...",
            blib.display(),
            core_dir.display()
        );
        match RuntimeBackend::open(
            Path::new(&blib),
            &core_dir.to_string_lossy(),
            args.pool_manifest.as_deref().map(|p| p.to_str().unwrap_or("")),
            args.seed_profile.as_deref().map(|p| p.to_str().unwrap_or("")),
            args.model_dir.as_deref().map(|p| p.to_str().unwrap_or("")),
            &args.served_model_name,
            args.rest_repo_dir.as_deref().map(|p| p.to_str().unwrap_or("")),
            args.hot_slots,
            args.lanes_per_node,
            args.prestash_k,
            args.dyn_swaps,
            args.engram_cache_gib,
            args.engram_workers,
            args.host_kv_gib,
            args.enable_vision,
            args.no_warmup,
        ) {
            Ok(b) => Some(Arc::new(b)),
            Err(e) => {
                eprintln!("[ds41-asm-server] FATAL: failed to open runtime backend: {e}");
                std::process::exit(1);
            }
        }
    } else {
        None
    };

    let mut listed_models = Vec::new();
    let mut accepted_models = HashSet::new();
    listed_models.push(args.served_model_name.clone());
    accepted_models.insert(args.served_model_name.clone());
    for alias in &args.model_aliases {
        if accepted_models.insert(alias.clone()) {
            listed_models.push(alias.clone());
        }
    }
    accepted_models.insert("auto".to_string());

    let state = Arc::new(ServerState {
        primary_model: args.served_model_name.clone(),
        listed_models,
        accepted_models,
        api_key: args.api_key.clone(),
        max_context_tokens: 1_048_576,
        vision_enabled: args.enable_vision,
        tokenizer,
        vision_cache: Arc::new(VisionSentinelCache::new(128)),
        radix: Arc::new(RadixTreeCore::new(16)),
        metrics: Arc::new(GatewayMetrics::new()),
        backend,
        req_counter: AtomicU64::new(1),
    });

    let tcp = match TcpListener::bind(&args.bind).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[ds41-asm-server] FATAL: bind {} failed: {e}", args.bind);
            std::process::exit(1);
        }
    };
    let local_addr = tcp.local_addr().unwrap();
    eprintln!(
        "[ds41-asm-server] READY on http://{} (v0.1.0, models={:?}, vision={}, boot={:.2}s, PATH={:?})",
        local_addr,
        state.listed_models,
        state.vision_enabled,
        t_boot.elapsed().as_secs_f64(),
        std::env::var("PATH").unwrap_or_default(),
    );
    let batch_log_enabled = std::env::var("DS41_DISABLE_BATCH_LOG").ok().as_deref() != Some("1");
    if batch_log_enabled {
        eprintln!("[{}] The server is fired up and ready to roll!", local_timestamp());
    }
    let telemetry_stop = Arc::new(AtomicBool::new(false));
    let telemetry_handle = if batch_log_enabled {
        state
            .backend
            .as_ref()
            .map(|b| spawn_batch_telemetry_logger(Arc::clone(b), Arc::clone(&telemetry_stop)))
    } else {
        None
    };

    let router = build_router(state);
    let listener = NoDelayListener::new(tcp);

    let shutdown = async {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        #[cfg(unix)]
        let terminate = async {
            if let Ok(mut sig) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            {
                sig.recv().await;
            }
        };
        #[cfg(not(unix))]
        let terminate = std::future::pending::<()>();
        tokio::select! {
            _ = ctrl_c => {},
            _ = terminate => {},
        }
        eprintln!("[ds41-asm-server] Shutting down cleanly...");
    };

    let serve_res = axum::serve(listener, router)
        .with_graceful_shutdown(shutdown)
        .await;
    telemetry_stop.store(true, Ordering::Relaxed);
    if let Some(th) = telemetry_handle {
        let _ = th.join();
    }
    if let Err(e) = serve_res {
        eprintln!("[ds41-asm-server] Server error: {e}");
        std::process::exit(1);
    }
}
