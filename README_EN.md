# DS41-ASM ⚡

[简体中文](README.md) | **English**

**DS41-ASM** (*DeepSeek-V4.1-Flash Assembly & Bare-Metal `1M` Super Single-Stream Engine*) is a **`c=1 · 1M` dedicated assembly-level hybrid bare-metal super single-stream engine** purpose-built for a **single NVIDIA Blackwell workstation GPU (`SM120a`, `72 GB GDDR7`) + dual-socket Zen 4 `AVX-512` `8-NUMA` host DDR5 + dual-tier NVMe (`2× Optane` + `4× PCIe 5.0 SSD`)**.

Steady-state inference is driven by a custom `SM120a` PTX + dual-socket Zen 4 `AVX-512` `8-NUMA` engine (`libds41_asm.so`) running [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai) at lossless `0-ULP` weight precision and exact causal pyramid tail across GPU GDDR7, host DDR5, Optane `io_uring`, and `4× PCIe 5.0 NVMe`, served end-to-end by the pure-Rust AOT zero-toolchain incremental gateway **`ds41-asm-server`** (`rust_gateway/`, cold-booting under `env -i PATH=""` for OpenAI `/v1/chat/completions` and `/v1/responses`).

Release **`v0.2.0` · Milestone `M0–M6` Complete & Sealed ✅ (`M6` Deterministic `0-ULP` `c=1 · 1M` Speedup & Cross-Topology Generalization: `384-CTA w_buf[5]` Fused Pre-Gate + Single-Pass `N=16` Shared Expert `-1.26 ms/step` @ 40L + `4-stage w13` + Exact Power-of-2 Quant + Zen 4 Dynamic `24 KiB` L1D/`FAST_SYNC` + Zero-RFO `_mm512_stream_si512` Stage-DMA `55.7 GB/s` · `171` Kernels `0` Spill · `50.9K |ΔNLL|=7e-6` · `1K +20.8%` / `128K 11,682 tok/s (+6.25%)` / `1M 10,750 tok/s` · `128K M=10 26.77 ms` · `VmSwap=0`)** · [M6 Empirical JSON](bench/m6_empirical_results.json) · [M5 Final Verification Report](docs/14-M5-FINAL-VERIFICATION-REPORT.md) · [256→1M Curves JSON](bench/m5_context_prefill_decode_curves.json) · [M5 Empirical JSON](bench/m5_empirical_results.json) · [M4b Verification Report](docs/13-M4B-VERIFICATION-REPORT.md) · [Architecture](#️-system-architecture) · [Build & Verify](#-build--verify) · [Repository Layout](#-repository-layout) · [Porting Guide](#-hardware-porting--calibration) · [Docs](#-docs)

---

## ✨ Key Features

- **`M6` Deterministic `0-ULP` `SM120a` + Zen 4 + Zero-RFO Stage-DMA Speedup & Cross-Topology Generalization:** All `171` `sm_120a` (`0x6007802`) kernels compile with **`0` stack / `0` spill**; `k3_mhc_pregate_fused_top8_kernel` scales to `384-CTA` (1 expert/CTA + `w_buf[5]` preload + GPU-scoped acquire/release without `__threadfence()`); original **single-pass `N=16` shared-expert kernels** (`9 <= M <= 16`, covering `c=1` `--draft-tokens 9` wide speculative steps) drop 40L `M=10` from `67.77` to **`36.32 µs/L` (`-1.26 ms/step`)**; `w13` upgrades to `4-stage cp.async.cg` (`32 KiB` SMEM, `1079 GB/s`) with exact power-of-2 reciprocal quant; Zen 4 adds dynamic `24 KiB` L1D stack (`n_tok <= 256 && n_tok * width <= 6144`), whole-expert lock-free `FAST_SYNC`, `DS41_ZEN4_MAX_LANES=48`, dynamic SM prefetch grids, `DS41_PERSISTING_L2_MIB`, dynamic online-CPU SAM pinning, and **zero-RFO `_mm512_stream_si512` 128-row Stage-DMA swizzle** (**`55.7 GB/s` DMA / `95.9 GB/s` repack**). End-to-end on 51-graph `m6_vl_core`: `50.9K |ΔNLL| = 0.000007` (`0.995946` vs same-core `xflare-serve` `0.995939`, improving over M5 `1.015940`), `copy_test 0/8`, `<｜DSML｜> 9/9 (p99=36 µs)`, resident `32L ViT 6/6`, cold prefill `1K` **`+20.83%`**, `128K` **`11,682 tok/s (+6.25%)`**, `1M` **`10,750 tok/s (+0.93%)`**, `128K M=10` **`26.77 ms`**, `VmSwap = 0 kB`.

- **Pure-Rust AOT zero-toolchain incremental gateway (`ds41-asm-server`), `<｜DSML｜>` `<40 µs` zero-buffer SSE & `248-bit` vision sentinel:** `rust_gateway/` passes self-check and live streaming cold boot under `env -i PATH=""` (`0` child procs, `0` Python/Torch libs, multi-alias routing); dual-tier `blake3` incremental chat tokenization achieves `0/100` token mismatches and **`0.949 ms` p50 frontend CPU at `1M + 256`** (`2.221 ms` live HTTP frontend, **`413.70 ms <= 568.2 ms`** client E2E TTFT); `<｜DSML｜>` streaming FSM flushes closed parameters over `TCP_NODELAY` in **`p99 = 30.0 µs / max = 37 µs`** (`9/9` tool & reasoning PASS); `248-bit (0xFE)` semantic image-hash sentinels survive PNG re-encoding with **`0` false prefix invalidations across `65` multimodal turns** and **`6/6` resident `32L ViT` QA PASS**; `50,868`-token deterministic parity vs the full-path engine hits **`|ΔNLL| = 0.000066 <= 0.001`** (`470/471` exact first tokens).
- **100% lossless & all-43L deterministic `W4A16TopKSum` default (`0-ULP` + `TVD <= 5e-5` + `20K` zero-dirty rollbacks):** `s2b` routed experts reconstruct bit-for-bit (`0-ULP`); `L20..39` enforces the exact `2,541 → 128` causal pyramid tail (`|ΔNLL| = 4.41e-5`); the faster fixed-order **`W4A16TopKSumKernel`** is promoted to production default across all 43 layers (`nsys`: `4,975` calls, `MoETinyDecode = 0`). With full Tri-Draft enabled: official `copy_test (c=1, T=0)` passes **`0/8` bad chunks ($\tau = 9.22$)**; `1.2B`-draw Philox Monte Carlo SpecInfer achieves **`TVD = 3.86e-5 / 2.12e-5 <= 5e-5`** at `T=0.6 / 1.0`; **`20,000` consecutive adversarial tree-fork rollbacks leave `0` dirty bytes**; and `M=1 / M=4 / M=6` + `Tri-Draft` odd snapshots (`505/1027/2053`) pass **`0.00e+00`** cross-process bit-exact parity with `0` $\tau$ collapse.
- **Tri-source lossless draft engine (`Full-1M GPU SAM + Pageable REST + Session N-Gram`) & `22.4 µs` zero-poll sync:** Device `81.01 MiB` `Full-1M SAM` (with in-place `32 MiB` `8.39M`-slot parallel `ht6` + `atomicCAS` Turn-1 anchor retention) + host `274 MiB` pageable DDR5 `REST` dual-corpus index (`0 B VmLck`, pinned to 16 idle non-compute SMT CPUs) + in-graph `k6_apply_session_ngram_prior_kernel` (`336 > 0`); `Op-2A (684) + 128-CTA Op-2B (336) + Op-2C (672)` execute in-graph with `MONITORX/MWAITX` compressing `host_inter_graph_gap` to **`22.4 µs`** (`nsys 12/12 PASS`), clearing both **`M=4 = 19.431 / 19.375 ms <= 19.45 ms`** and **`M=6 = 22.296 / 22.363 ms <= 23.29 ms` (`PASS`)**.
- **Strict 4-arm monotonic ablation, `1M` Coding Agent `268 tok/s` (`2.35× v0.6.0`) & `5,649`-step zero-Swap soak:** On the frozen `46`-graph core, single-factor 4-arm ablation climbs monotonically **`202.01 → 228.01 → 230.68 → 234.40 tok/s`** ($\tau: 5.020 → 7.367 → 7.539 → 7.699$, open prose `101.30 → 101.81` zero regression, same-config beating `v0.6.0` on both prose `103.05 vs 101.44` and code `130.12 vs 111.59`); **`1M` Coding Agent reaches `256.99 / 268.37 tok/s` (peak `282.78 tok/s`, $\tau = 8.65$, `PASS`)**; **`1M +256` incremental TTFT drops to `499.19 ms` client / `483.38 ms` pure GPU `<= 568.2 ms` (`PASS`)** with dual `10/10` monotonicity; single-PID **`5,649`-step full Tri-Draft soak passes `12/12`** (`118.98 tok/s`, `1.58%` drift, `0.0 MiB` VRAM drift, `VmLck = 20.593 GiB`, **`Swap = 0 kB`**, `--prestash-k 2` abort rate `0.13%`).
- **Dual-bus heterogeneous MoE (`PCIe 5.0 ∥ 8-NUMA Zen 4`) & static bare-metal VRAM pool:** Single `72 GB` card holds uncompressed FP8 dense weights, BF16 `lm_head`, `1.19M–1.24M` FP4 KV, `81.01 MiB` GPU SAM, uniform `S=63` hot slots across all 40 layers, and `1.284–1.288 GiB` free VRAM (`0` VMM evictions); cold routes run on an L3-resident **`8.52 TFLOP/s`** (`8.31 µs/route`, cold-DDR5 slope **`c_route = 6.58 µs/route`**) `AVX-512 BF16` microkernel, splitting `<16K` prefill continuously at **$M_e^* = 48.46\text{ tokens}$**.

---

## 📊 Performance

Measured on the reference single-GPU workstation (`1× RTX PRO 5000 Blackwell 72 GB SM120a` @ `300 W`, `2× 32-Core Zen 4 8-NUMA DDR5-4800`, `2× Optane P5800X`, `4× PCIe 5.0 NVMe`, CUDA 13.2 `sm_120a`, OS Scheme B). All numbers are real hardware measurements (`"synthetic": false`).

### Continuous `256 → 2K → 1M` Cold Prefill & Coding Agent Decode Curves (`m5_vl_core` with Resident `32L ViT`)

![DS41-ASM Continuous 256→2K→1M Cold Prefill & Coding Agent Decode Curves](assets/ds41_asm_prefill_decode_curves_en.svg)

> Raw 15-knot empirical dataset (`256, 512, 1K, 1.5K, 2K` small dual-bus regime + `4K → 512K → 768K → 1M` exact causal pyramid regime, including incremental TTFT and Rust `blake3` frontend latency): [bench/m5_context_prefill_decode_curves.json](bench/m5_context_prefill_decode_curves.json).

### Verified Milestone Results (`M0` → `M5`, Strict Zero-Asterisk Verdicts)

| Benchmark / Gate | Measured Result | Gate / Reference | Status |
| :--- | ---: | ---: | :---: |
| **`M5` Pure-Rust AOT Zero-Toolchain Boot (`PATH=""`) & Aliases** | **Boot `28.64 s` · `--self-check 611.7 ms` · 5 Aliases `5/5`** | `0` child procs, `0` Python/Torch, `163` `sm_120a` kernels `0` spill, `38/38 SHA-256` aligned | PASS |
| **`M5` `blake3 O(ΔN)` Incremental Tokenizer & `1M+256` E2E** | **`100/100` `0` diff · `1M+256` FE `0.949 ms` / E2E `413.70 ms`** | Frontend `<= 3.0 ms` (HTTP `2.221 ms`), TTFT `<= 568.2 ms` (`1,004,629` cached tok) | PASS |
| **`M5` `<｜DSML｜>` Zero-Buffer SSE & Tool/Reasoning (`9/9`)** | **Param-close → SSE `p50 11 µs / p99 30 µs / max 37 µs`** | `<= 1,000 µs` (`TCP_NODELAY` `526 ms` live frame spread), `9/9 PASS` | PASS |
| **`M5` `248-bit (0xFE)` Vision Sentinel & Resident `32L ViT` (`6/6`)** | **`65`-turn `0` false invalidations · PNG re-encode hit · `6/6` QA** | `60+` turns `false_prefix_invalidations == 0`; resident `32L ViT` OCR/chart/code `6/6` | PASS |
| **`M5` `50.9K` `|ΔNLL|`, `8K–1M` Matrix, Agent Soak & Restore** | **`|ΔNLL|=0.000066` (`470/471`) · `copy_test 0/8` · Agent `233.57 tok/s`** | `<= 0.001`; `30`-turn `0` err/`Swap=0`/`HugePages=0`; stop restores `2 MiB` + `128/128 schedutil` | PASS |
| **`M4b` `1M` Coding Agent (`c=1`, `999K` ctx, 8 unique segs)** | **`256.99` pooled / `268.37 tok/s` seg-med** *(peak `282.78`, $\tau=8.65$)* | `>= 243.2 tok/s` (**`2.35×`** vs `v0.6.0` `113.9 tok/s`, 0 leakage / 0 Swap) | PASS |
| **`M4b` 4-Arm Ablation & Same-Config `v0.6.0` A/B (`7/7`)** | **Code `202.01 → 228.01 → 230.68 → 234.40 tok/s`** · Same-cfg **`103.05 / 130.12`** | Strict monotonic ladder; prose `101.30 → 101.81` zero reg; beats `v0.6.0` (`101.44/111.59`) + $\tau$ recovered | PASS |
| **`M4b` `128K` Fixed-Width Step (`43L W4A16TopKSum` default)** | **`M=4`: `19.431 / 19.375 ms`** · **`M=6`: `22.296 / 22.363 ms`** | `M=4 <= 19.45 ms` & `M=6 <= 23.29 ms` (`2,369 / 2,785` steps, closes `M4a` `M=4` item) | PASS |
| **`M4b` `nsys` Node Audit (`12/12`) & `Op-2/k6` In-Graph** | **`gap = 22.4 µs`** · `Op2A/B/C = 684/336/672` · **`k6 = 112/118/336`** | `<= 35 µs`; `TopKSum=4975`, `DSAFusedIndexer=0`, `kv=1,237,888`, `evictions=0` | PASS |
| **`M4b` Lossless Parity (`TVD` + `20K` Rollback + `copy_test` + Odd)** | **`TVD 3.86e-5 / 2.12e-5`** · `20K` `0` dirty · **`copy_test 0/8` (`tau=9.22`)** | Standalone `5/5`; `M=1/4/6` & `Tri-Draft` odd snapshots (`505/1027/2053`) **`6/6` `0.00e+00`** & `0` $\tau$ collapse | PASS |
| **`M4b` Single-PID `5,649`-Step Full Tri-Draft Soak (`12/12`)** | **`118.98 tok/s`** ($\tau=2.719$) · drift **`1.58%`** · **`Swap = 0 kB`** | `>= 5,000` steps, `0.0 MiB` VRAM drift, `VmLck = 20.593 GiB <= 22 GiB`, `0` timeouts/evictions | PASS |
| **`M4b` Other 4 Domains (`1×M*` linear chain, honest disclosure)** | **Prose `110.71 / 100.95`** · NewCode `167.10` · `256K` `248.25` · `1M` QA `138.18` | `3.8%–9.3%` physical residual vs `M0-3` multi-branch DP tree gate; resource/safety `6/6 PASS` | Resource `6/6` PASS / 3-dom residual |
| **`M4b` `46`-Graph Cold Prefill & `1M` Incremental (`34` Slabs)** | **`1M+256: 499.19 / 483.38 ms`** · `64K/512K: 11,580/11,731` · Dual `10/10` | **`+256` / `+8K` / `64K` / `512K` / Dual `10/10` PASS**; `128K (11,995)` / fresh-PID `1M (11,240)` / `+1K/+4K` `0.3%–3.5%` tradeoff | `+256` & Dual `10/10` PASS / 4 tradeoffs |
| **Toolchain, `SM120a` `Op-1/k2`, Zen 4, Optane & Tiered KV** | **`k6` 14 kernels `0` spill** · **`Op-1 5.456 ms`** · **`k2 0.349 ms`** · **L3 `8.52 TFLOP/s` (`8.31 µs`)** | Cold-DDR5 `c_route = 6.58 µs/route`; Optane `1.125M IOPS`; `4×NVMe 17.06 GB/s`; `36/36 SHA-256` match | PASS |

### End-State Calibrated Targets (`M0-3` & `M3.2` `nsys` Recalibration → `M4a → M4b → M5` Closure)

| Workload (`c=1`, 100% Exact Pyramid & `0-ULP`) | Baseline (`T2/T9/T11/T12`) | `DS41-ASM` Calibrated Target (`Hard Gate`) | Primary Mechanism & Closure Stage |
| :--- | ---: | ---: | :--- |
| **`64K` / `128K` Cold Prefill** | `9,466` / `11,533 tok/s` | **`10,562` (`>= 10.01K`)** / **`12,697` (`>= 12.03K`)** | Dual-bank ring DMA (`57.4 GB/s`) + export VRAM reclaim (`M4a` restores `M1` speed) |
| **`512K` / `1M` Cold Prefill** | `10,956` / `10,563 tok/s` | **`12,338` (`>= 11.69K`)** / **`12,042` (`>= 11.41K`)** | Continuous ring DMA + native `SM120a` `k2` + full `5-Tile` tail (`M4a`) |
| **`1M` Multi-Turn `+256` / `+1K` TTFT (`M3.2` Recal.)** | `0.487 s` *(c128)* / `1.439 s` | **`0.526 s` (`<= 0.568 s`)** / **`0.944 s` (`<= 1.020 s`)** | Exact `2,541→128` pyramid + online `cold_counts` Top-K + `<=3 ms` Rust `O(ΔN)` (`M4a/M5`) |
| **`1M` Multi-Turn `+4K` / `+8K` TTFT (`M3.2` Recal.)** | `2.913 s` / `3.147 s` | **`1.778 s` (`<= 1.920 s`)** / **`2.644 s` (`<= 2.855 s`)** | `5-Tile` online Top-K (`64.5–72.8 GB` vs `121.45 GB` cliff) + `O(ΔN)` gateway (`M4a/M5`) |
| **Fixed-Width Step @ `128K` (`M=4` / `M=6`)** | `24.21 ms` / `28.67 ms` | **`18.04 ms` (`<= 19.45 ms`)** / **`21.56 ms` (`<= 23.29 ms`)** | `Op-1..5` native kernels + in-graph draft/verify compression & zero-poll sync (`M4a`) |
| **`c=1` Open Prose (`zh/en`, `128K`, $M^*=4..6$)** | `107.4–109.4 tok/s` | **`118.5 tok/s` (`>= 109.7 tok/s`)** | Sustaining **`116.4 tok/s`** across `51,089` steps (`121.3 tok/s` peak); inter-step closure (`M4a/M4b`) |
| **`c=1` New Code / Math (`128K`, $M^*=6$)** | `127.7–145.0 tok/s` | **`188.0 tok/s` (`>= 173.7 tok/s`)** | `22.69 ms` tight step + tri-source draft $\tau = 4.27$ (`M4b`) |
| **`c=1` Repo Edit / Agent (`256K` / `1M`, $M^*=8$)** | `149.2` / `113.9 tok/s` | **`288.2` (`>= 266.6`)** / **`262.5 tok/s` (`>= 243.2`)** | `Full-1M SAM + REST` (`T9` measured `83.94%` hit rate at `1M`, $\tau = 6.88–7.60$, `M4b`) |

[M5 Final Report](docs/14-M5-FINAL-VERIFICATION-REPORT.md) · [M4b Full Report](docs/13-M4B-VERIFICATION-REPORT.md) · [M4a Report](docs/12-M4A-VERIFICATION-REPORT.md) · [M3 / M3.2 Report](docs/11-M3-VERIFICATION-REPORT.md) · [M2 Report](docs/10-M2-VERIFICATION-REPORT.md) · [M1 Report](docs/09-M1-VERIFICATION-REPORT.md) · [M0-3 15-Test Calibration](docs/07-M0-3-FULL-TEST-REPORT.md)

---

## 🚀 Build & Verify

Requires **CUDA 13.2+** (`sm_120a` support), **CMake 3.24+**, a **C++20** compiler with `-march=znver4` (`AVX-512 BF16 + VBMI`), `libnuma`, and `liburing`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16

# 1. SM120a K2 PTX parity (17.04M A2 + 16.78M A3 memcmp==0) & 1M 4-layer Top-512 latency
./build/test_m1_k2_indexer

# 2. Real-weight 40-layer SM120a Op-1 dense megakernel + 3-layer DSpark Op-2 inter-step audit
./build/test_m2_sm120_megakernel \
  --model-dir /path/to/DeepSeek-V4.1-Flash \
  --draft-dir /path/to/DeepSeek-V4.1-Flash-draft

# 3. Root-FS ('/') refusal guard, 16G ZKV1 + 100G 4xNVMe 1M memcmp==0, odd non-128 snapshots
./build/test_m3_tiered_kv_and_snapshot \
  --nvme-dir /mnt/nvme0/kv --nvme-dir /mnt/nvme1/kv \
  --nvme-dir /mnt/nvme2/kv --nvme-dir /mnt/nvme3/kv

# 4. Real 8-NUMA XFW2-s2b M_e*=48.46 256..8192 dual-bus sweep, W-TinyLFU (0 evictions) & 10x EBD
./build/test_m3_dualbus_and_ebd --s2b-manifest /path/to/s2b_pool/manifest.json

# 5. M4a 1-CTA k2 radix select (3072/3072), DSpark E=128 fused router, StreamWriteValue32 + Zen 4 MWAITX & AVX-512 O(dN) parity
./build/test_m4a_bare_runtime

# 6. M4b 81 MiB Full-1M GPU SAM, 274 MiB pageable REST, T=0 parity, 1.2B-draw T=0.6/1.0 TVD <= 5e-5 & 20,000 zero-dirty tree rollbacks
./build/test_m4b_tridraft_specinfer

# 7. M5 pure-Rust AOT zero-toolchain gateway (ds41-asm-server): build, PATH="" self-check & 1M+256 inc-tok microbench
cargo build --release --manifest-path rust_gateway/Cargo.toml
env -i PATH="" LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu" \
  ./rust_gateway/target/release/ds41-asm-server --self-check --model-dir /path/to/DeepSeek-V4.1-Flash
./rust_gateway/target/release/ds41-asm-server --bench-inc-tok --model-dir /path/to/DeepSeek-V4.1-Flash

# 8. End-to-end host runtime backend (libds41_rt_backend.so), 0-ULP s2b packing, 51-graph Core export & production launch
#    See host_integration/README.md (skip setup_upstream_env.sh if hyperflare-inference/recipes venv already exists)
bash host_integration/scripts/setup_upstream_env.sh && source .upstream_env/env.sh
bash host_integration/scripts/build_backend.sh
DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash DS41_OUT_DIRS=/path/to/pools/s2b \
  bash host_integration/scripts/pack_s2b_experts.sh
DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash DS41_EXPORT_DIR=/path/to/cores/m5_vl_core \
  bash host_integration/scripts/export_m5_vl_core.sh
DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash DS41_CORE=/path/to/cores/m5_vl_core \
  DS41_POOL=/path/to/pools/s2b/manifest.json PORT=8000 \
  bash host_integration/scripts/run_ds41_asm_server.sh
```

---

## 🏛️ System Architecture

### Five Calibrated Architectural Pillars

1. **Five Native Operator Rewrites + `MONITORX/MWAITX` Zero-Lock Inter-Step Sync + OS Scheme `B` De-Jittering**
   - **OS Scheme `B` (`T14` optimal) & strict physical thread isolation**: enables `performance` governor and `pm_qos_resume_latency_us = 2..10 µs` strictly on the `112` compute logical CPUs (`[base+0..7, 64+base+0..5]`, blocking `C2` `800 µs` deep sleep), pins host I/O and runtime threads strictly onto the `16` separate SMT logical CPUs (`[64+base+6, 64+base+7]`, `schedutil`), and replaces `cuEventQuery` mutex polling with hardware `cuStreamWriteValue32_v2` + Zen 4 `MONITORX / MWAITX (C0)`, compressing `host_inter_graph_gap` from **`737.0 → 25.8 µs`**;
   - **`Op-1` Fused Dense Megakernel + `60 MiB` Persisting-L2 Window Prefetch (`5.456 ms`) & `Op-2` Device-Closed Inter-Step (`2.25–2.45 ms` GDDR7 physical floor)**: eliminates `~29` micro-launches/layer and prefetches next-layer uncompressed `FP8` weights (`wqa_wkva + wq_b + wo_a = 78.5 MiB` across persisting + normal L2) inside `gpu_wait_cpu`; the inter-step boundary runs uncompressed `BF16 lm_head` (`1.104 ms` @ `1.14 TB/s`) + `3L DSpark` `E=128` `MoETinyDecode` + `64-CTA` fused router + `NVFP4` draft/Markov heads (`M4a` `nsys` calibrated the GDDR7 physical floor at `2.25–2.45 ms` when `7..9` routed `E=128` experts activate per layer);
   - **`Op-3 + Op-4` Zen 4 `ds41_hybrid` `BF16` `0-ULP` Microkernel (L3 `8.52 TFLOP/s` [`8.31 µs/route`], cold-DDR5 regression slope `c_route = 6.58 µs/route`) + Pre-Attention `mHC` Pre-Gate L3 Prestash (`T3` 40-layer `recall@8..12 = 36.0%–48.5%`, deep layers `60%+`)**;
   - **`Op-5` Native `SM120a` MLA + Streaming `MXFP4` Exact `Top-512` Indexer (`k2`)**: `0.349–0.452 ms` across 4 layers at `1M` (`100%` exact `Top-512`).
2. **Bare `CUcontext` `70.50 GiB` Static Three-Tier VRAM Map (`S=61..63` Resident Hot Slots, `0` VMM Evictions)**
   Bare CUDA Driver context exposes **`70.50 GiB`** allocatable VRAM on a `72 GB` card—directly fitting uncompressed trunk non-routed weights (`6.41 GiB`), uncompressed `BF16 lm_head` (`1.23 GiB`), 3-layer draft weights (`7.39 GiB`), `890 B/tok` `1M` FP4 KV pages, and **`S=61..63` resident hot slots/layer** without runtime `cuMemUnmap` churn.
3. **Mandatory Exact `2,541 → 128` Causal Pyramid Tail (`T13`) + $M_e^* = 48.46$ Per-Expert `PCIe ∥ CPU` Split**
   - `T13` proved that `128`-row tail truncation diverges at token `1` on `20/20` samples (`ΔNLL = +0.119 ~ +0.316`), making the exact `L20..39` `2,541 → 128` pyramid + `Reindex` candidate key fill mandatory;
   - Replaces the global `2,048`-token Stage-DMA cliff with continuous per-expert online `cold_counts` Top-K load balancing at **$M_e^* = 48.46\text{ tokens}$** across all `10` fine buckets (`256..8192`).
4. **Tri-Source Lossless Draft Engine (`Full-1M SAM` + `REST` Repo Suffix Store + Session N-Gram) & Dynamic Width ($M^* = 4..10$)**
   - At `~69.5%–71.7%` dynamic `W-TinyLFU` hit rate (`S=63`), each speculative candidate costs `~1.95 ms` marginal step latency; unguided prose/code stays tight at **`M* = 4..6`**, expanding to **`M* = 8..10`** only when `Full-1M SAM + REST` hits high-confidence chains (`T9`: `83.94%` hit steps at `1M`, $\tau = 6.88–7.69$).
5. **Odd Non-`128` `Compressor` Exact Snapshots + `O(ΔN)` AOT Gateway + Immediate DSML Tool Streaming**
   Captures `L2/8/14` `c=2 Compressor` half-group residuals and `L20..39` sliding-window ring state at any token boundary (`mod 128 != 0`), paired with `blake3` prefix caching, `248-bit` image hash sentinels, and RFC-8259 fast token scanning (`<= 3 ms` parse at `1M`).

```mermaid
flowchart TD
    subgraph L0["Layer 0: OS Scheme B De-Jittering & Hardware Base (T14 Verified)"]
        B1["112 Compute CPUs: performance + pm_qos=2..10us block C2 (16 I/O CPUs: schedutil, 0 cpuidle POLL contention)"]
        B2["BIOS: APBDIS=1 + DF C-states disabled + [Optional Maintenance] Above-4G & 64G Resizable BAR"]
    end

    subgraph L1["Layer 1: Pure Rust AOT Incremental Gateway (ds41-asm-server, M5 Delivered) & Dual-Source Suffix Retrieval"]
        R1["100% AOT Tokenizer/32L ViT + blake3 O(dN) (1M+256 p50=0.95ms) + <40us Immediate DSML tool_use SSE"]
        R2["Host REST Dual-Corpus Suffix Store (Repo + Session Output, T9 1M 83.94% hit rate) + Session N-gram Prior"]
        R3["1M Prefix Table (248-bit wide sentinel) + Non-128 Exact Snapshot (L2/8/14 c=2 Compressor half-group residual)"]
    end

    subgraph L2["Layer 2: C++20 Bare-Metal Control Plane, 70.50 GiB VRAM Pool & Dual-Bus Split (libds41_asm.so)"]
        C1["70.50 GiB Bare CUcontext VRAM Pool: Uncompressed FP8 Dense + BF16 lm_head (1.05-1.22 TB/s) + S=61..63 Hot Slots"]
        C2["Mandatory Exact Causal Pyramid Tail (2541->128 + Reindex, 0.000 dNLL) + Me*=48.46 PCIe || CPU Continuous Split"]
        C3["Continuous Ring Pinned Stage-DMA (57.2-57.6 GB/s) + W-TinyLFU (ds=4) Zero-Blocking Hot-Slot Swapper"]
    end

    subgraph L3["Layer 3: Five-Operator Bare-Metal Heterogeneous Compute Layer"]
        G1["SM120a Megakernel: 60 MiB Persist-L2 Prefetch in gpu_wait_cpu (Op-1 5.46ms) + 25.8us MWAITX Inter-Step + 3L DSpark Loop (2.25-2.45ms floor)<br/>Native m16n8k64 MXFP4 32-Head Streaming Exact Top-512 Indexer + 1-CTA Select (1M 4L: 0.35-0.45ms, 0 legacy indexer)<br/>82MB Full-1M SAM + REST Gated Tree Width (M*=4..6 unguided, M*=8..10 on chain hit) + Calibrated ConfidenceHead"]
        P1["Dual-Socket Zen 4 8-NUMA ds41_hybrid BF16 0-ULP Microkernel (L3 8.52 TFLOP/s [8.31us], DDR5 c_route=6.58us/route)<br/>512b L1D LUT + <=16 ZMM Zero-Spill Unpack + Pre-Attention mHC Pre-Gate L3 Prestash (recall@12 48.5%->63.5%)"]
    end

    subgraph L4["Layer 4: 5.72 GiB RAM Scale Table & Dual-Tier NVMe Direct Storage"]
        S1["5.72 GiB Engram Scales in THP RAM + 2x Optane 4-Ring io_uring READ_FIXED (1.125M IOPS / 0.00ms exposed wait)"]
        S2["16 GiB DDR5 ZKV1 + 4x PCIe 5.0 NVMe (100G Striped O_DIRECT KV Pool, 17.06 GB/s + XFW2-s2b 0-ULP Expert Shards)"]
    end

    L0 --> L1 --> L2 --> L3
    R2 -.->|"High-score suffix candidates"| G1
    G1 <-->|"ld.acquire.sys / 3.5us sync"| P1
    L2 <--> L4
```

---

## 📂 Repository Layout

```text
DS41-ASM/
├── CMakeLists.txt                       # Builds libds41_asm.so, standalone {k2,k3,k6}.sm_120a.cubin & test binaries (-gencode arch=compute_120a,code=sm_120a + Zen 4 AVX-512)
├── README.md                            # Default Chinese README (简体中文)
├── README_EN.md                         # English README
├── include/
│   └── ds41_asm_abi.h                   # Zero-copy C ABI (VRAM map, SM120a kernels, Zen 4 pool, ZKV1/NVMe KV, odd snapshots, Me* split)
├── csrc/
│   ├── vram_c1_1m_layout.cpp            # 70.50 GiB bare CUcontext VRAM allocator (S=61..63 uncompressed) + 112-core pm_qos control
│   ├── prefill_dualbus_pyramid.cpp      # Exact 2541->128 causal pyramid tail + Me*=48.46 per-cold-expert PCIe || CPU continuous split
│   ├── engine_zen4.cpp                  # ds41_hybrid BF16 0-ULP zero-spill microkernel (8.52 TFLOP/s) + mHC pre-gate L3 prestash
│   ├── stage_dma_and_nvme_p2p.cpp       # Continuous ring pinned Stage-DMA + W-TinyLFU (ds=4) zero-eviction background hot-slot swapper
│   ├── optane_engram_uring.cpp          # 5.72 GiB RAM scale table + dual-Optane 4-Ring io_uring READ_FIXED engine
│   ├── tiered_kvstore_uring.cpp         # 16G ZKV1 + 100G 4xNVMe O_DIRECT KV pool ('/' guard) + non-128 c=2 Compressor exact snapshot
│   ├── rest_dual_corpus.cpp             # M4b host 274 MiB pageable DDR5 REST dual-corpus suffix index (0 B VmLck, <15 us async query)
│   ├── m0_full_checkpoint_0ulp_audit.cpp# M0 full-checkpoint 0-ULP s2b & quantization bit-parity auditor
│   ├── m0_sm120_gpu_audit.cu            # M0 SM120a hardware capability, L2 persistence & Tensor Core microbenchmark
│   └── m0_zen4_bf16_bench.cpp           # M0 8-NUMA Zen 4 AVX-512 BF16 microkernel & memory-bandwidth benchmark
├── kernels_sm120/
│   ├── megakernel_decode_sm120.cu       # Op-1 fused 40L dense decode + 60 MiB persisting-L2 prefetch + Op-2A/2B/2C fused inter-step
│   ├── k1_mhc_norm_mxfp8.cu             # Batch-invariant 20-iter dynamic Sinkhorn mHC + RMSNorm + MXFP8 quantization
│   ├── k2_fp4_mla_stream_topk.cu        # Native SM120a A2/A3 PTX quant + 32-head m16n8k64 MXFP4 streaming exact Top-512 indexer
│   ├── k3_invrope_woa_wob_post.cu       # Fused router/pre-gate + FP8 TC shared expert + GPU-L2-synced 78.5 MiB combine prefetch
│   ├── k5_moe_m16n8k32_and_ebd.cu       # Hot-slot grouped MXFP4 MoE (L2::evict_first) + 3-limb EBD deterministic reduction kernel
│   └── k6_tridraft_funnel_specinfer.cu  # M4b 81 MiB Full-1M GPU SAM (32 MiB in-place ht6) + N-gram prior + T8 gate & tree rollback
├── tests/
│   ├── test_m1_vram_layout.cpp          # M1 G1: 70.50 GiB bare CUcontext & 60.0 MiB persisting-L2 clamp gate
│   ├── test_m1_k2_indexer.cu            # M1 G2/G3: A2/A3 33.8M-element PTX memcmp==0 & 1M 4-layer k2 <= 0.50 ms gate
│   ├── test_m1_optane_engram.cpp        # M1 G4: Dual-Optane 4-Ring io_uring 1.125M IOPS & L1+L14 memcmp==0 gate
│   ├── test_m1_pyramid_prefill.cu       # M1 G5: Exact 2541->128 causal pyramid tail mathematical parity test
│   ├── test_m2_sm120_megakernel.cu      # M2: Real-weight 40L Op-1 (<=5.85 ms), Op-2 (<=1.58 ms), Sinkhorn & Persist-L2 A/B
│   ├── test_m2_zen4_engine.cpp          # M2: 8-NUMA ds41_hybrid 0-ULP, 8.52 TFLOP/s & 50,000-step stability gate
│   ├── test_m3_tiered_kv_and_snapshot.cpp # M3: '/' refusal guard, 1M ZKV1/4xNVMe memcmp==0 & odd non-128 0-bit snapshot gate
│   ├── test_m3_dualbus_and_ebd.cu       # M3: Real-s2b 256..8192 dual-monotonic sweep, 0-eviction W-TinyLFU & 10x EBD SHA-256 gate
│   ├── test_m4a_bare_runtime.cu         # M4a: 1-CTA k2 select (3072/3072), DSpark E=128 router, StreamWriteValue32+MWAITX & AVX-512 O(dN) gate
│   └── test_m4b_tridraft_specinfer.cu   # M4b: Full-1M SAM, REST, T=0 parity, 1.2B-draw TVD <= 5e-5 & 20,000 zero-dirty tree rollbacks
├── rust_gateway/                        # M5 pure-Rust AOT zero-toolchain incremental gateway (ds41-asm-server)
│   ├── Cargo.toml / build.rs            # Single-binary build (zero Python/Cargo runtime dependencies)
│   └── src/                             # main / server / inc_tokenizer (blake3 O(dN)) / dsml_stream / vision_sentinel (248-bit 0xFE) / radix_prefix / ffi / metrics
├── host_integration/                    # End-to-end CUDA Graph capture hooks & C-ABI runtime backend (libds41_rt_backend.so)
│   ├── crates/                          # ds41-rt-backend (C-ABI driver) / xflare-cpu (8-NUMA + MWAITX + s2b packer) / xflare-runtime
│   ├── csrc/ & python/                  # xflare_hybrid_ops.cu & xflare_recipes graph fusion hooks (K2/K3/K6 + Op-2A/2B/2C + 43L TopKSum)
│   ├── patches/ & profiles/             # helios-ds41-asm.patch (zero-polling sync + cubin hot-loader + 1xM* gate) & 40L hot-seed JSON
│   └── scripts/ & tools/                # One-command upstream setup, backend build, s2b packing, m5_vl_core/m4b_unified_core export & PATH="" launcher
├── tools/                               # Roofline solver, T13 verifier, T8 calibrator, 256->1M curve bench & M0–M5 hardware gate verification scripts
├── bench/                               # Non-synthetic ("synthetic": false) sanitized hardware JSONs (M0-3, M1, M2, M3/M3.2, M4a, M4b & M5)
└── docs/                                # 15 architecture specs, porting guide, handoff gates, and M0–M5 milestone verification reports
```

---

## 🔧 Hardware Porting & Calibration

`DS41-ASM` locks all routing and graph-scheduling constants directly to the reference single-GPU workstation (`SM120a 72 GB PCIe 5.0 x16` + dual-socket `Zen 4 64C 8-NUMA` + `2× Optane` + `4× PCIe 5.0 NVMe`) with **zero startup probing overhead**. When porting to different GPU / PCIe / CPU / NVMe specs, follow **[15 · Porting & Hardware Recalibration Guide](docs/15-PORTING-AND-HARDWARE-RECALIBRATION.md)** to recalibrate these core parameters and pass the Fail-Closed gates:

- **Dual-Bus Crossover $M_e^*$ & Online `Top-K`**: Recompute $M_e^* = (t_{\text{PCIe}} - t_{\text{mem}}) / c_{\text{route}}$ from cold-DDR5 measurements (`48.46` on reference) and verify `10/10` strict dual-monotonic `TTFT` and `tok/s` across `256..8192`.
- **GPU Target Suffix & Side-Stream `K3` SMEM Co-Residency**: Match `sm_120a` / `sm_100a` and persisting-L2 caps, size side-stream `K3` SMEM (`144 CTA × 16 KiB` 2-stage XOR-swizzled on `99 KiB`/SM `SM120a`) so main-stream MoE CTAs co-reside without stalls (`0` stack / `0` spill), and keep all `43L` on deterministic `W4A16TopKSumKernel` + Multi-CTA `Op-2A/2B/2C`.
- **Hot Slots $S$, `CE0` Landing Window & Tri-Draft Gate**: Resize hot slots $S$ (`72 GB → S=63`, `96 GB → S=92..95`, reserving `81.01 MiB` `Full-1M GPU SAM` and `>= 1.25 GiB` driver margin with `0` VMM evictions), cap `dyn_swaps` to fit the `post_l39` `CE0` landing window (`<= 1,180 µs`: `3` on PCIe 5.0, `1` on PCIe 4.0), and re-fit the `T8` 10-bin isotonic LUT via `calibrate_confidence_and_probe.py`.
- **NUMA Asymmetric Weights, OS Scheme `B` & Dual-Tier NVMe**: Re-shard `XFW2-s2b` per NUMA count with `19 : 10` solo-vs-SMT lane weights and `MPOL_INTERLEAVE` scratch buffers; apply `performance + pm_qos` only to compute cores (never global `cpu_dma_latency=0`), evict clean pool page cache before boot (`VmLck <= 22.0 GiB`, `HugePages == 0`, `SwapDelta == 0 B`), and tune Engram `io_uring` `QD` for non-Optane SSDs.
- **Scaling 3-Tier KV Capacity & Concurrency (`c = 1 → c = 2..8`) Quick Guide** (full step-by-step operations in **[Doc 15 §3](docs/15-PORTING-AND-HARDWARE-RECALIBRATION.md#三扩展并发度c--1--c--1与扩展三级-kv-容量操作指南)**):
  - **3-Tier KV Scaling (`890 B/tok` ≈ `0.83 GiB / 1M tok`)**: (1) *Zero-reexport Tier-1 DDR5 `ZKV1`*: raise `ds41-asm-server --host-kv-gib 64..128` (`64 GiB ≈ +77.2M tok`, pageable `MPOL_INTERLEAVE` RAM with **`0 B VmLck` delta**); (2) *Tier-0 VRAM KV*: each `--hot-slots` step `ΔS = -1` trades `0.70 GiB` VRAM for `~+880K` active VRAM KV tokens (`96 GB` GPUs fit `S=88` + `4M+` VRAM KV simultaneously; `--disable-vision` frees the resident `32L ViT` on text-only deployments); (3) *Tier-2 `4×NVMe` pool*: scale `ds41_tiered_kv_config_t::nvme_tier_bytes` (`100 GiB → 2 TiB` on non-`'/'` mounts).
  - **Concurrency Scaling (`c = B`)**: (1) Re-export `--core` CUDA Graphs with `B ∈ {1,2,4,8}` batch capacities while bounding total verified tokens/step **$M_{\text{tot}} = B \times M \le 12..16$** (`B=2` at `2×4/2×6`, `B=4` at `4×2/4×3`, `B=8` at `M=1..2`) to stay within the 8-NUMA CPU cold-expert roofline; (2) size VRAM KV $\ge \sum_{b=1}^{B} L_{\text{active},b}$ and tighten `--dyn-swaps` to `1..2` under heterogeneous concurrent streams to prevent hot-slot thrashing; (3) scale `rust_gateway` `IncrementalTokenizer` / `RadixTreeCore` session slots to `>= 4B` while keeping all Tokio threads pinned strictly inside the `16` non-compute I/O SMT CPUs.

---

## 📚 Docs

| Milestone Reports | Empirical Data (`"synthetic": false`) | Architecture & Specs |
| :--- | :--- | :--- |
| [14 · M5 Final Verification Report (Pure-Rust AOT Gateway / 1M+256 0.95ms / 32L ViT / 8/8 PASS ✅)](docs/14-M5-FINAL-VERIFICATION-REPORT.md) | [M5 Empirical JSON](bench/m5_empirical_results.json) / [256→1M Curves JSON](bench/m5_context_prefill_decode_curves.json) | [host_integration · End-to-End Export & Backend Guide](host_integration/README.md) / [15 · Porting Guide](docs/15-PORTING-AND-HARDWARE-RECALIBRATION.md) |
| [13 · M4b Verification Report (Tri-Source Draft / 1M Agent 268 tok/s / 7-Item Closure)](docs/13-M4B-VERIFICATION-REPORT.md) | [M4b Ablation, `nsys`, Soak & 5-Domain Empirical JSON](bench/m4b_empirical_results.json) | [08 · M1→M5 Handoff & Review Gates](docs/08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md) |
| [12 · M4a Verification Report (Paired A/B PASS / Roofline Recalibrated)](docs/12-M4A-VERIFICATION-REPORT.md) | [M4a Unified Core, `v0.6.0` Paired A/B & Determinism JSON](bench/m4a_empirical_results.json) | [01 · Roofline, `S=63` VRAM Map & OS/BIOS](docs/01-ROOFLINE-AND-MEMORY-MAP.md) |
| [11 · M3 / M3.2 Verification Report](docs/11-M3-VERIFICATION-REPORT.md) / [10 · M2 Verification Report](docs/10-M2-VERIFICATION-REPORT.md) | [M3/M3.2 JSON](bench/m3_empirical_results.json) / [M2 JSON](bench/m2_empirical_results.json) | [02 · `890 B/tok` FP4 KV, `0-ULP` & Pyramid](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md) |
| [09 · M1 Verification Report (6/6)](docs/09-M1-VERIFICATION-REPORT.md) | [M1 Hardware Results JSON](bench/m1_empirical_results.json) | [03 · `SM120a` PTX & Zen 4 `BF16` Kernels](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md) |
| [07 · M0-3 Full 15-Test Report ✅](docs/07-M0-3-FULL-TEST-REPORT.md) / [06 · M0 Empirical Summary ✅](docs/06-M0-EMPIRICAL-RESULTS.md) | [M0-3 Full Calibration JSON](bench/m0_3_empirical_results.json) | [04 · Tri-Draft (`1M SAM+REST`) & Gateway](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md) / [05 · M0→M5 Roadmap & Gates](docs/05-ROADMAP-AND-VERIFICATION-GATES.md) |

---

## 📄 License

Licensed under the [Apache-2.0 License](LICENSE). Model weights remain subject to their upstream license terms.
