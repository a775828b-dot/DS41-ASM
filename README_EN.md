# DS41-ASM ⚡

[简体中文](README.md) | **English**

**DS41-ASM** (*DeepSeek-V4.1-Flash Assembly & Bare-Metal `1M` Super Single-Stream Engine*) is a **`c=1 · 1M` dedicated assembly-level hybrid bare-metal super single-stream engine** purpose-built for a **single NVIDIA Blackwell workstation GPU (`SM120a`, `72 GB GDDR7`) + dual-socket Zen 4 `AVX-512` `8-NUMA` host DDR5 + dual-tier NVMe (`2× Optane` + `4× PCIe 5.0 SSD`)**.

Steady-state inference is driven by a custom `SM120a` PTX + dual-socket Zen 4 `AVX-512` `8-NUMA` engine (`libds41_asm.so`) running [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai) at lossless `0-ULP` weight precision and exact causal pyramid tail across GPU GDDR7, host DDR5, Optane `io_uring`, and `4× PCIe 5.0 NVMe`; `M1–M4` end-to-end benchmarks currently run on the transitional native host service layer, while the zero-allocation pure-Rust HTTP/SSE incremental gateway (`ds41-asm-server`) and standalone Python-free runtime loader are scheduled for `M5`.

Milestone **`M4a` Core Architecture & Paired `v0.6.0` A/B `PASS` · `3L DSpark` Inter-Step Roofline Recalibrated · `M4b` (Tri-Source Draft) Ready** · [M4a Verification Report](docs/12-M4A-VERIFICATION-REPORT.md) · [M4a Empirical JSON](bench/m4a_empirical_results.json) · [Architecture](#️-system-architecture) · [Build & Verify](#-build--verify) · [Repository Layout](#-repository-layout) · [Porting Guide](#-hardware-porting--calibration) · [Docs](#-docs)

---

## ✨ Key Features

- **100% lossless & three-tier determinism contract (`0-ULP` weights + explicit `M=1` vs `M>1` reduction modes):** `s2b` routed experts reconstruct bit-for-bit (`0-ULP`); `L20..39` enforces the exact `2,541 → 128` causal pyramid tail (`|ΔNLL| = 4.41e-5`, eliminating the `128`-row truncation divergence proven in `T13`); official `copy_test (c=1, T=0)` passes **`0/8` bad chunks**. Three precision/determinism modes are explicitly distinguished and benchmarked: **(1) `M=1` `100%` bit-exact (`0.00e+00` logprob diff, cross-process `SHA-256` identical, `70.44–77.81 tok/s`, `+35.1%..+49.2%` effective `ms/tok` vs fast speculative)**; **(2) `M>1` production fast path (`atomicAdd` reduction, `copy_test 0/8` lossless)**; **(3) `M>1` `W4A16TopKSumKernel` deterministic fixed-order speculative audit (`-1.52%..-2.23%` step latency, zero step penalty)**.
- **Native `SM120a` PTX kernels & `25.8 µs` zero-poll inter-step sync:** `nsys` node-level CUDA Graph audit confirms `0` legacy `DSAFusedIndexerKernel` launches across prefill and decode—100% replaced by the `32`-head `m16n8k64` `MXFP4` streaming exact `Top-512` indexer + single-CTA fused radix select (`1.83 µs`, `-15` launches/step), paired with `60 MiB` persisting-L2 dense prefetch (`Op-1 = 5.456 ms`), hardware `cuStreamWriteValue32_v2` + Zen 4 `MONITORX / MWAITX (C0)` zero-lock completion wait (compressing `host_inter_graph_gap` from **`737.0 → 25.8 µs`**, **`-711.2 µs`**), and `3L DSpark` `E=128` `MoETinyDecode` + `64-CTA` fused router (`nsys`-calibrated GDDR7 physical inter-step lower bound **`2.25–2.45 ms`** across `1.104 ms BF16 lm_head + 3L DSpark E=128 routed MoE & Markov heads`).
- **Dual-bus heterogeneous MoE (`PCIe 5.0 ∥ 8-NUMA Zen 4`) with `M4b` VRAM headroom:** Bare `CUcontext` holds uncompressed FP8 dense weights, BF16 `lm_head`, `1.22M+` `890 B/tok` FP4 KV pages, and uniform **`S=63` hot experts/layer** across all 40 layers (`0` VMM evictions, reserving **`1.284–1.288 GiB` free VRAM** on the `72 GB` card so `M4b`'s `82 MiB Full-1M SAM + M=8` graphs fit); cold routes run on an L3-resident **`8.52 TFLOP/s`** (`8.31 µs/route`, cold-DDR5 3-term regression slope **`c_route = 6.58 µs/route`**) `AVX-512 BF16` microkernel across 112 isolated compute threads, while `<16K` prefill splits cold experts continuously across all-40L `5-Tile` Stage-DMA and CPU via online `cold_counts` Top-K at **$M_e^* = 48.46\text{ tokens}$**.
- **Bit-exact odd non-`128` snapshots & `50K+ / 6K+`-step zero-Swap continuous stability:** `16 GiB DDR5 ZKV1` + `100 GiB 4×NVMe io_uring O_DIRECT` (`16.50–17.06 GB/s` read, fail-closed `/` root-disk refusal guard) with `L2/8/14` `c=2 Compressor` half-group residual + `40+3` layer SWA ring snapshots—verified **`1024/1024` tokens bit-exact (`0.00e+00` logprob diff)** at `M=1` and **`6/6` exact odd cache hits with `0` draft-acceptance ($\tau$) collapse** under `M=4 / M=6` speculative decoding (`505 / 1027 / 2053`), plus **`51,089` (`M3.2`) and `6,182` (`M4a`, `13/13 PASS`, `-0.39%` p50 drift, `0 B` Swap, `0.0 MiB` VRAM drift) continuous single-PID `verify_steps`**.
- **Unified `42`-graph `M1` cold-prefill reclaim, `1M` incremental & paired `v0.6.0` speedup:** Virtual `ScratchPool` unmapping during graph export reclaims `~4.6 GiB` VRAM, restoring unified `42`-graph cold prefill to **`64K (11,740) / 128K (12,195) / 512K (11,887 tok/s)`** above `M1` hard gates (`34 vs 30` slabs `< 0.52%` dropoff; clean fresh-PID `1M` cold re-measurement scheduled in `M4b`); same-corpus **100% same-config (`recall=ON`)** `128K` paired A/B beats production `v0.6.0` across both `open_prose` (**`101.67 vs 95.25 tok/s, +6.74%`**) and `new_code` (**`131.34 vs 120.19 tok/s, +9.28%`**; internal `recall=OFF` ablation reaches `105.11 / 141.30 tok/s`); `<16K` short-cold (`488 → 1,840 ms`) and `1M` incremental (`597 → 2,313 ms`) hold **`10/10` strict dual-monotonicity** with **`+1024 (951 ms) / +4096 (1,825 ms) / +8192 (2,313 ms)` passing recalibrated hard gates** (`+256` GPU `574.4 ms > 568.2 ms` missed by `+6.2 ms`).

---

## 📊 Performance

Measured on the reference single-GPU workstation (`1× RTX PRO 5000 Blackwell 72 GB SM120a` @ `300 W`, `2× 32-Core Zen 4 8-NUMA DDR5-4800`, `2× Optane P5800X`, `4× PCIe 5.0 NVMe`, CUDA 13.2 `sm_120a`, OS Scheme B). All numbers are real hardware measurements (`"synthetic": false`).

### Verified Milestone Results (`M0` → `M4a`, Strict Zero-Asterisk Verdicts)

| Benchmark / Gate | Measured Result | Gate / Reference | Status |
| :--- | ---: | ---: | :---: |
| **Same-Config `128K` Paired Net `tok/s` A/B vs `v0.6.0`** | **Prose `101.67` (`+6.74%`) / Code `131.34 tok/s` (`+9.28%`)**<br>*(Note: internal `recall=OFF` ablation `105.11 / 141.30 tok/s`, not same-config)* | Active `v0.6.0` `recall=ON` `95.25 / 120.19 tok/s` (`128K`, `T=0`, 6×2 segments) | PASS |
| **`nsys` Host Inter-Graph Gap Elimination (`MONITORX/MWAITX`)** | **`host_inter_graph_gap = 25.8 µs`** (`-711.2 µs`) | Down from `737.0 µs`; `0` legacy indexer/combine, `k2` 1-CTA `1.83 µs` (`8/8`) | PASS |
| **Unified `42`-Graph `128K` Steady Decode (`>=2,100` steps, 6 segs)** | **`M=6`: `23.214 / 23.239 ms`** · **`M=4`: `19.959 / 19.995 ms`** | `M=6 <= 23.29 ms` (`PASS`); `M=4 > 19.45 ms` (`TopKSum 19.692 ms`, ~125 `Op-2` micro-kernels queued for `M4b`) | `M=6` PASS / `M=4` FAIL (`M4b`) |
| **Determinism Tier Latency Cost (`M=1` vs `M>1` `TopKSum`)** | **`M=1` `0.00e+00`: `+35.1%..+49.2%` `ms/tok`** (`70.4–77.8 tok/s`) | `M=4/6` `W4A16TopKSum` fixed-order **`19.692 / 22.696 ms` (`-1.5%..-2.2%`, promoted default in `M4b`)** | PASS |
| **Unified `42`-Graph Cold Prefill (`34 vs 30` Slabs, `cached=0`)** | **`11,740 / 12,195 / 11,887 tok/s`** (`1M` same-PID `11,144` w/ spill) | `64K >= 10.01K`, `128K >= 12.03K`, `512K >= 11.69K` reclaim `M1`; clean fresh-PID `1M` retest in `M4b` | `64K–512K` PASS / `1M` RETEST |
| **`<16K` `5-Tile` & `1M` Incremental Sweep (`256..8192`, 10 buckets)** | **Cold `488 → 1,840 ms`** · **`1M` Inc `597 → 2,313 ms`** | **Dual `10/10` monotonic**; **`+1K (951) / +4K (1,825) / +8K (2,313 ms)` PASS**; `+256` GPU `574.4 > 568.2 ms` | 3/4 PASS (`+256` FAIL `+6.2ms`) |
| **`SM120a` `Op-1` 40L Dense & `Op-2` Inter-Step Calibration** | **`Op-1`: `5.456 ms`** · **Standalone skeleton `Op-2`: `1.570 ms`** | Measured E2E inter-step `3.30 ms` vs `2.25–2.45 ms` GDDR7 floor (~`0.9 ms` Triton micro-kernels queued for `M4b`) | PASS |
| **`SM120a` `k2` `1M` 4L Exact `Top-512` Indexer** | **`0.349 ms` (`M=6`)** · **`0.452 ms` (`M=8`)** | `<= 0.50 ms` (`A2/A3 memcmp == 0`, 1-CTA select `3072/3072` exact) | PASS |
| **Zen 4 `8-NUMA` `ds41_hybrid` `0-ULP` Microkernel** | **L3 `8.52 TFLOP/s` (`8.31 µs/route`)** · **DDR5 `c_route = 6.58 µs`** | `0-ULP` vs reference, `ASan+UBSan` clean, 112-thread zero SMT host clash | PASS |
| **Optane `4-Ring io_uring` Engram (`L1 + L14`)** | **`1.125M IOPS`** · **`0.000 ms` exposed wait** | `memcmp == 0` (`5.72 GiB` RAM scale table) | PASS |
| **Tiered `1M` KV (`16G ZKV1` + `100G 4×NVMe`)** | **ZKV1 `73.6 / 95.9 ms`** · **NVMe `16.50–17.06 GB/s`** | `memcmp == 0`, fail-closed `/` refusal guard | PASS |
| **Single-PID `51,089`-Step (`M3.2`) & `6,182`-Step (`M4a`) Soak** | **`116.36` / `115.51 tok/s`** · **`0 B` Swap** · **`0.0 MiB` drift** | `M4a` `6,182` steps `13/13 PASS` (`-0.39%` p50 drift, `242,433` CPU MoE `0` timeouts) | PASS |
| **Odd Non-`128` Snapshots (`M=1` & `M=4/M=6` MTP)** | **`M=1`: `1024/1024` (`0.00e+00`)** · **`M=4/6`: `6/6` odd hit** | `505 / 1027 / 2053`, `0` $\tau$ collapse (`0.93×–1.02×` first-32, `prefill1` + `resume1`) | PASS |
| **Official `copy_test` (`c=1, T=0`) & Cold `EBD`** | **`0 / 8` bad chunks** · **`2/2` cold `SHA-256` match** | Lossless greedy + cross-process determinism (`4ff3514ba9c672ab...`) | PASS |
| **Resource Redlines, `M4b` Headroom & Factory Restoration** | **`1.284–1.288 GiB` free VRAM** · **`VmLck 18.35–20.59 GiB <= 22 GiB`** | `0` VMM evictions, `HugePages=0`, `Swap=0`, post-run GPU `2.0 MiB` & `128/128` `schedutil + n/a` | PASS |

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

[M4a Full Report](docs/12-M4A-VERIFICATION-REPORT.md) · [M3 / M3.2 Report](docs/11-M3-VERIFICATION-REPORT.md) · [M2 Report](docs/10-M2-VERIFICATION-REPORT.md) · [M1 Report](docs/09-M1-VERIFICATION-REPORT.md) · [M0-3 15-Test Calibration](docs/07-M0-3-FULL-TEST-REPORT.md)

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

    subgraph L1["Layer 1: Pure Rust Standard Gateway (ds41-asm-server, M5 Target) & Dual-Source Suffix Retrieval"]
        R1["100% AOT Official Tokenizer/Vision + blake3 O(dN) & RFC-8259 Fast Scan (<=3ms) + Immediate DSML tool_use SSE"]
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
├── CMakeLists.txt                       # Builds libds41_asm.so & test binaries (-gencode arch=compute_120a,code=sm_120a + Zen 4 AVX-512)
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
│   ├── m0_full_checkpoint_0ulp_audit.cpp# M0 full-checkpoint 0-ULP s2b & quantization bit-parity auditor
│   ├── m0_sm120_gpu_audit.cu            # M0 SM120a hardware capability, L2 persistence & Tensor Core microbenchmark
│   └── m0_zen4_bf16_bench.cpp           # M0 8-NUMA Zen 4 AVX-512 BF16 microkernel & memory-bandwidth benchmark
├── kernels_sm120/
│   ├── megakernel_decode_sm120.cu       # Op-1 fused 40L dense decode + 60 MiB persisting-L2 prefetch + Op-2 BF16 lm_head & draft loop
│   ├── k1_mhc_norm_mxfp8.cu             # Batch-invariant 20-iter dynamic Sinkhorn mHC + RMSNorm + MXFP8 quantization
│   ├── k2_fp4_mla_stream_topk.cu        # Native SM120a A2/A3 PTX quant + 32-head m16n8k64 MXFP4 streaming exact Top-512 indexer
│   ├── k3_invrope_woa_wob_post.cu       # Fused router/pre-gate + FP8 TC shared expert + GPU-L2-synced 78.5 MiB combine prefetch
│   └── k5_moe_m16n8k32_and_ebd.cu       # Hot-slot grouped MXFP4 MoE (L2::evict_first) + 3-limb EBD deterministic reduction kernel
├── tests/
│   ├── test_m1_vram_layout.cpp          # M1 G1: 70.50 GiB bare CUcontext & 60.0 MiB persisting-L2 clamp gate
│   ├── test_m1_k2_indexer.cu            # M1 G2/G3: A2/A3 33.8M-element PTX memcmp==0 & 1M 4-layer k2 <= 0.50 ms gate
│   ├── test_m1_optane_engram.cpp        # M1 G4: Dual-Optane 4-Ring io_uring 1.125M IOPS & L1+L14 memcmp==0 gate
│   ├── test_m1_pyramid_prefill.cu       # M1 G5: Exact 2541->128 causal pyramid tail mathematical parity test
│   ├── test_m2_sm120_megakernel.cu      # M2: Real-weight 40L Op-1 (<=5.85 ms), Op-2 (<=1.58 ms), Sinkhorn & Persist-L2 A/B
│   ├── test_m2_zen4_engine.cpp          # M2: 8-NUMA ds41_hybrid 0-ULP, 8.52 TFLOP/s & 50,000-step stability gate
│   ├── test_m3_tiered_kv_and_snapshot.cpp # M3: '/' refusal guard, 1M ZKV1/4xNVMe memcmp==0 & odd non-128 0-bit snapshot gate
│   ├── test_m3_dualbus_and_ebd.cu       # M3: Real-s2b 256..8192 dual-monotonic sweep, 0-eviction W-TinyLFU & 10x EBD SHA-256 gate
│   └── test_m4a_bare_runtime.cu         # M4a: 1-CTA k2 select (3072/3072), DSpark E=128 router, StreamWriteValue32+MWAITX & AVX-512 O(dN) gate
├── tools/                               # Roofline solver, T13 real-weight pyramid verifier, K2 weight auditor & OS Scheme B A/B scripts
├── bench/                               # Non-synthetic ("synthetic": false) sanitized hardware JSONs (M0-3, M1, M2, M3/M3.2 & M4a)
└── docs/                                # 12 architecture specifications, handoff gates, and milestone verification reports
```

---

## 🔧 Hardware Porting & Calibration

`DS41-ASM` locks all routing and scheduling constants directly to the reference single-GPU workstation (`SM120a 72 GB PCIe 5.0 x16` + dual-socket `Zen 4 64C 8-NUMA DDR5-4800` + `2× Optane` + `4× PCIe 5.0 NVMe`) with zero runtime probing overhead. When porting to another machine, recalibrate and verify these **5 hardware parameters**:

1. **Recalibrate the Dual-Bus Cold-Expert Crossover $M_e^*$ (Prevents `1K–8K` Prefill Craters)**
   - **Formula**: $M_e^* = (t_{\text{PCIe}} - t_{\text{mem}}) / c_{\text{route}}$, where $t_{\text{PCIe}}$ is single cold-expert (`18.89 MiB`) pinned H2D time (`350.6 µs` on PCIe 5.0 x16 `56.5 GB/s`; `~760 µs` on PCIe 4.0 x16 `~26 GB/s`), and $t_{\text{mem}}, c_{\text{route}}$ are host DDR5 cold-expert read time and per-route CPU microkernel cost (`31.83 µs` and `6.58 µs` on reference 8-NUMA → `DS41_ME_STAR_CROSSOVER_DEFAULT = 48.46`).
   - **Porting & Test Check**: On machines with **faster multi-channel DDR5 CPUs** or **PCIe 4.0 / cross-socket links**, $M_e^*$ shifts upward significantly (e.g. `t_mem = 18 µs, c_route = 4.5 µs` over PCIe 4.0 gives $M_e^* \approx 165$); pass the new value via `ds41_dualbus_plan_layer_split_bounded` (`me_star_override`, ranking **all `k_gpu >= 1` Stage-DMA tiles** strictly by online prompt-actual `cold_counts` Top-K rather than static offline `zipf_top_tile`), sweep `256 → 512 → 768 → 1024 → 1536 → 2048 → 3072 → 4096 → 6144 → 8192`, and verify **both `TTFT` and `tok/s = ΔN / TTFT` increase monotonically with zero `1K–4K` dip** while PCIe negotiates full `Gen5 x16` (`55–57.6 GB/s`).
2. **Match GPU Target Architecture Suffix & Persisting-L2 Cap**
   - **Porting & Test Check**: `CMakeLists.txt` targets Blackwell workstation `-gencode=arch=compute_120a,code=sm_120a` (`mma.sync.aligned.kind::mxf4...m16n8k64` and `cvt.rn.satfinite.e2m1x2.f32`); switch to `sm_100a` on datacenter Blackwell. Run `test_m1_vram_layout` and `test_m1_k2_indexer` to confirm `persistingL2CacheMaxSize` clamping (`60.0 MiB` on reference) and `100.0%` `A2/A3` + `Top-512` parity.
3. **Resize Resident Hot Slots $S$ and Tree Width $M^*$ to Physical VRAM**
   - **Porting & Test Check**: `72 GB` (`~70.5 GiB` bare `CUcontext`) fits uncompressed trunk + `1M` KV + **`S = 61..63` hot slots/layer** (`~70%` hit rate → unguided $M^* = 4..6$). On `96 GB` cards, expand the extra `~24 GiB` to **`S ≈ 92..95` hot slots/layer**; `< 72 GB` cards cannot hold unpruned `1M + S >= 58`. Verify `hot_slot_vmm_evictions == 0` with `>= 1.25–1.5 GiB` free driver margin.
4. **Adapt NUMA Shard Count, OS Scheme `B` Core Masks & `VmLck` Cap**
   - **Porting & Test Check**: Host CPU requires **`AVX-512 BF16` + `AVX-512 VBMI`** (`Zen 4 / Zen 5` or equivalent). Re-export `XFW2-s2b` shards matching `numactl -H` node count, apply `performance + pm_qos = 2..10 µs` only to compute cores while isolating I/O and control threads on spare SMT cores (**never open global `/dev/cpu_dma_latency = 0`**), and verify `HugePages_Total == 0`, `SwapDelta == 0 B`, `VmLck <= 22.0 GiB`, and `100%` `schedutil + n/a` restoration on exit.
5. **Validate Engram Random-Read IOPS & Striped KV NVMe Throughput**
   - **Porting & Test Check**: Reference hardware uses `2× Optane P5800X` (`4-Ring QD=256 io_uring READ_FIXED`, `1.125M IOPS`) for `L1 + L14` Engram tables (`5.72 GiB` scales in RAM). On TLC/QLC NVMe SSDs with higher 4KB random-read latency, lower `QD` and enlarge the pageable RAM row cache, then verify `memcmp == 0` and near-`0 ms` exposed wait via `test_m1_optane_engram`.

---

## 📚 Docs

| Milestone Reports | Empirical Data (`"synthetic": false`) | Architecture & Specs |
| :--- | :--- | :--- |
| [12 · M4a Verification Report (Paired A/B PASS / Roofline Recalibrated)](docs/12-M4A-VERIFICATION-REPORT.md) | [M4a Unified Core, `v0.6.0` Paired A/B & Determinism JSON](bench/m4a_empirical_results.json) | [08 · M1→M5 Handoff & Review Gates](docs/08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md) |
| [11 · M3 & M3.2 Verification Report](docs/11-M3-VERIFICATION-REPORT.md) | [M3 / M3.2 Hardware Results & 50K/MTP/nsys JSONs](bench/m3_empirical_results.json) | [01 · Roofline, `S=63` VRAM Map & OS/BIOS](docs/01-ROOFLINE-AND-MEMORY-MAP.md) |
| [10 · M2 Verification Report](docs/10-M2-VERIFICATION-REPORT.md) | [M2 Hardware Results JSON](bench/m2_empirical_results.json) | [02 · `890 B/tok` FP4 KV, `0-ULP` & Pyramid](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md) |
| [09 · M1 Verification Report (6/6)](docs/09-M1-VERIFICATION-REPORT.md) | [M1 Hardware Results JSON](bench/m1_empirical_results.json) | [03 · `SM120a` PTX & Zen 4 `BF16` Kernels](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md) |
| [07 · M0-3 Full 15-Test Report ✅](docs/07-M0-3-FULL-TEST-REPORT.md) | [M0-3 Full Calibration JSON](bench/m0_3_empirical_results.json) | [04 · Tri-Draft (`1M SAM+REST`) & Gateway](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md) |
| [06 · M0 Empirical Summary ✅](docs/06-M0-EMPIRICAL-RESULTS.md) | — | [05 · M0→M5 Roadmap & Fail-Closed Gates](docs/05-ROADMAP-AND-VERIFICATION-GATES.md) |

---

## 📄 License

Licensed under the [Apache-2.0 License](LICENSE). Model weights remain subject to their upstream license terms.
