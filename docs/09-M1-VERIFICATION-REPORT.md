# 09 · `M1` 里程碑实机验证报告与 6 项提审证据包（`M1 Verification Report & Review Evidence Bundle`）

- **里程碑目标**：`M1` — 精确因果金字塔预填（`L20..39` `2,541 → 128` + `Reindex`）、`70.50 GiB` 裸 `CUcontext` 静态显存池、`SM120a` 流式 `MXFP4` 32 头精确 `Top-512` Indexer、双傲腾 `4-Ring io_uring` 异步预取，以及端到端 `64K / 128K / 512K / 1M` 冷预填单因子 A/B 实测。
- **配套全量脱敏实测 JSON（`"synthetic": false`）**：[`bench/m1_empirical_results.json`](../bench/m1_empirical_results.json)
- **验收基准规范**：[`08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md`](08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md) · [`07-M0-3-FULL-TEST-REPORT.md`](07-M0-3-FULL-TEST-REPORT.md)

---

## 一、`M1` Fail-Closed 门禁总览（全绿 PASS）

| 门禁编号 | 验证项 | Fail-Closed 门禁要求 | 真机实测结果（`"synthetic": false`） | 裁决 |
|:---:|---|---|---|:---:|
| **G1** | 裸 `CUcontext` 静态显存布局 + `60 MiB` 持久 L2 + OS 方案 `B` | `70.50 GiB` 内静态容纳未压缩稠密 + `S=61..63` 热槽；`hot_slot_vmm_evictions == 0`；`persistingL2` 动态 clamp 至 `60 MiB`；OS 方案 `B` 自动应用/恢复 | `bare_ctx_free = 70.7881 GiB`；`64K-LM + S=63` 实分配 `66.982 GiB`（余 `3.806 GiB`），`128K-LM + S=59` 实分配 `67.633 GiB`；`persistingL2`: 请求 `80 MiB` → 实配 `60.0 MiB`；`hot_slot_vmm_evictions = 0`；OS 方案 `B` 应用/恢复 `100% PASS` | **PASS** |
| **G2** | `890 B/tok` `A2` (`288 B`) & `A3` (`68 B`) PTX 字节对拍 | 与官方 `DeepInfer` PTX 量化格式 **`memcmp == 0`** | `A2` (`17,039,360` elems): `0` scale / `0` data 误差 (`memcmp == 0`)；`A3` (`16,777,216` elems): `0` scale / `0` data 误差 (`memcmp == 0`) | **PASS** |
| **G3** | `SM120a` `k2` 32 头 `MXFP4` 流式精确 `Top-512` Indexer | `Top-512` 集合一致率 **`100.0%` (`0/512`)**；`1M` 解码 4 层融合（`3×512K + 1×1M`）**`<= 0.50 ms`**（`M=6..8`） | `128K / 512K / 1M` (`M=1..16`) + `16K Reindex` + `Causal Prefill` 全路径 **`100.0%`** 精确一致；`1M` 4 层融合图 **`M=6: p50 = 0.3555 ms (p95=0.3577, p99=0.3596)`**、**`M=8: p50 = 0.4583 ms (p95=0.4615, p99=0.4642)`**；`Reindex 16K` 4 层 `M=6: 0.1160 ms` | **PASS** |
| **G4** | 双傲腾 `4-Ring io_uring READ_FIXED` + `5.72 GiB` RAM Scale | `L1 + L14` 真实只读对拍 **`memcmp == 0`**；双盘高 IOPS 并发且计算重叠后暴露等待 `0 ms` | `2048×2` 行 `memcmp == 0`；`5.7222 GiB` RAM Scale `0.857 s` 加载；`4-Ring QD=256` 实测 **`1,125,491.3 IOPS`**（`p50 = 116.03 ms` vs `1-Ring 154.66 ms` = **`1.33×`**），`150 ms` 计算重叠后暴露等待 **`0.000 ms`** | **PASS** |
| **G5** | 真实权重 `T13` 精确金字塔尾窗（`20` 样本 × `2,048` 词） | 单元单测 **`memcmp == 0`**；真实 20 样本 `16K–128K` × `2,048` 词（`52.95` 亿 logits）相对官方全量尾窗 **`|ΔNLL| <= 1e-4`** | 金字塔单测 `final128 & all20L SWA` **`memcmp == 0`**（对比 `compact128` 误差 `1.1757`）；真实 20 样本 **`|ΔNLL|_mean = 4.41e-5 <= 1e-4`**（低于门禁 **`2.26×`**，较 `compact128` 误差削减 `99.986%`）、`dnll_p50 = 0.0`、**`18/20` 逐位完全一致**（`16K: 5/5`, `128K: 5/5`）、`Top-1 = 99.9463%` | **PASS** |
| **G6** | 含精确金字塔尾窗冷预填单因子 A/B（`64K / 128K / 512K / 1M`） | `64K >= 10,010`、`128K >= 12,030`、`512K >= 11,690`、`1M >= 11,410 tok/s`；`hot_slot_vmm_evictions == 0`；`HugePages == 0`；`Swap 增量 == 0 B`；`Mlocked <= 22 GiB` | 含 `L20..39` 精确 `2,541→128` 尾窗配对单因子 A/B 全 4 档达标：**`64K p50 = 11,539.6 tok/s`**（`+1,530`）、**`128K p50 = 12,329.7 tok/s`**（`+300`，反超截断基线 `+3.24%`）、**`512K = 12,178.5 tok/s`**（`+489`，反超基线 `+6.48%`）、**`1M = 11,427.6 tok/s`**（`+18`，反超基线 **`+6.54% / -5.97 s`**）；`hot_slot_vmm_evictions = 0`、`HugePages_Total = 0`、`Swap delta = 0 B`、`Mlocked = 64 KiB`（`38` 锁页 Slab `= 21.29 GiB <= 22 GiB`） | **PASS** |

---

## 二、核心工程交付模块清单

- **构建与 C ABI**：[`CMakeLists.txt`](../CMakeLists.txt)（显式 `-gencode=arch=compute_120a,code=sm_120a` + `-march=znver4` AVX-512 BF16/VBMI + clean `CMAKE_BUILD_RPATH`）、[`include/ds41_asm_abi.h`](../include/ds41_asm_abi.h)
- **M1 核心库（`libds41_asm.so`）**：
  - [`csrc/vram_c1_1m_layout.cpp`](../csrc/vram_c1_1m_layout.cpp)：裸 `CUcontext` 5 分区静态显存池、`cudaLimitPersistingL2CacheSize` 动态 `60.0 MiB` clamp、`hot_slot_vmm_evictions == 0` 硬守卫与 OS 方案 `B`（`112` 计算核 `performance + pm_qos=2..10 µs`）自动恢复控制器；
  - [`kernels_sm120/k2_fp4_mla_stream_topk.cu`](../kernels_sm120/k2_fp4_mla_stream_topk.cu)：官方 `A2` (`288 B/tok`) & `A3` (`68 B/tok`) PTX 量化核 + 原生 `SM120a` `mma.sync.aligned.m16n8k64...kind::mxf4` 32 头 `weights_proj + ReLU` 流式片上精确 `Top-512`（解码 / `Reindex 16K` / 因果预填三路径）；
  - [`csrc/optane_engram_uring.cpp`](../csrc/optane_engram_uring.cpp)：双傲腾 `O_RDONLY | O_DIRECT` `4-Ring QD=256 io_uring READ_FIXED` + `5.72 GiB` THP RAM Scale 异步预取引擎；
  - [`csrc/prefill_dualbus_pyramid.cpp`](../csrc/prefill_dualbus_pyramid.cpp)：`L20..39` 精确 `2,541 → 128` 因果金字塔调度器、$M_e^* = 48.5$ 逐冷专家 `PCIe ∥ CPU` 连续分流器、`12-Slab` 跨 8-NUMA 锁页环形 DMA + AVX-512 `XFW2-s2b` 重排引擎。
- **M1 端到端冷预填加速架构（零禁区踩雷）**：
  1. **`L0..19` 零额外显存非对称热槽 + `ring5` 双区锁页环形 DMA**：在总常驻热槽数完全不变（`20×65 + 20×51 = 2,320 == 40×58`，`58.604 GiB` 常驻）的前提下，将高频执行的 `L0..19` 配至 `65` 热槽（精确 `10` 个 32 专家满 Tile，消除第 11 个零头 Tile 并在 `1M` 下减少 `320` 次 MoE Kernel 启动与 `2,240` 个冷专家传输），配合 `skip_zero_scatter=True` 原子直累（释放 `160 MiB` 中间显存）与 `38`-Slab（`21.29 GiB <= 22 GiB`）双区隔离环形 DMA（Zone 0 `16` 槽专供 `L0..19` 达成 `0 miss`、`57.62 GB/s` 满线速；Zone 1 `22` 槽隔离 `L20..35`）；
  2. **`L20..39` 精确因果金字塔尾窗 + 动态 `M0-3` Eq.(6) `PCIe ∥ CPU` 连续分流**：在 CUDA Graph 内以 `scatter_add_ + topk`（`~0.03 ms`、零 Host 同步、严格实时 `hot_slot_map` 双射）将当次 prompt 最重的 `k_gpu = {2560:3, 2048:2, 1536:2, 1024:1}` 个冷 Tile 送往 GPU PCIe DMA，其余轻尾（`max_m <= 41`，精确落入 $M_e^* = 48.5$）交由单次全层 `BulkMoeForward`（8-NUMA AVX-512 `MT=1..8` + `hsum4_ps` + 最高优先级 `h2d_stream`）并行消化，将 `L20..38` CPU 尾耗时压降至 `~433 ms`。
- **验证单测与实测脚本**：
  - [`tests/test_m1_vram_layout.cpp`](../tests/test_m1_vram_layout.cpp) · [`tests/test_m1_k2_indexer.cu`](../tests/test_m1_k2_indexer.cu) · [`tests/test_m1_optane_engram.cpp`](../tests/test_m1_optane_engram.cpp) · [`tests/test_m1_pyramid_prefill.cu`](../tests/test_m1_pyramid_prefill.cu)
  - [`tools/m1_verify_k2_real_weights.py`](../tools/m1_verify_k2_real_weights.py) · [`tools/m1_sglang_pyramid_hook.py`](../tools/m1_sglang_pyramid_hook.py) · [`tools/m1_verify_t13_pyramid.py`](../tools/m1_verify_t13_pyramid.py) · [`tools/m1_bench_cold_prefill_ab.py`](../tools/m1_bench_cold_prefill_ab.py)

---

## 三、逐项真机实测详情

### 3.1 `k2` 32 头 `MXFP4` 流式精确 `Top-512`（真实权重 `m1_k2_real_weights_v8`）

| 路径 / 上下文 | 验证宽度 `M` | `L2/L8/L14` 单层 `p50` (`ms`) | `L20` 全长 `p50` (`ms`) | **4 层融合图 `p50 / p95 / p99` (`ms`)** | `Top-512` 精确一致率 |
|---|---:|---:|---:|---:|---:|
| **`1M` 解码 (`3×512K + 1×1M`)** | `M = 1` | `0.0522` | `0.0834` | **`0.1122 / 0.1146 / 0.1156`** | **`100.0%`** |
| **`1M` 解码 (`3×512K + 1×1M`)** | `M = 4` | `0.0725` | `0.1198` | **`0.2623 / 0.2654 / 0.2685`** | **`100.0%`** |
| **`1M` 解码 (`3×512K + 1×1M`)** | **`M = 6`** | `0.0952` | `0.1581` | **`0.3555 / 0.3577 / 0.3596`** *(`<= 0.50` PASS)* | **`100.0%`** |
| **`1M` 解码 (`3×512K + 1×1M`)** | **`M = 8`** | `0.1135` | `0.1953` | **`0.4583 / 0.4615 / 0.4642`** *(`<= 0.50` PASS)* | **`100.0%`** |
| **`1M` 解码 (`3×512K + 1×1M`)** | `M = 12` / `16` | `0.1611` / `0.2010` | `0.2859` / `0.3591` | `0.6892` / `0.8827` *(p50)* | **`100.0%`** |
| **`Reindex 16K` (`L24/28/32/36`)** | `M = 1 / 6 / 8 / 16` | — | — | `4L sum`: `0.1020 / 0.1160 / 0.1192 / 0.1352` | **`100.0%`** |
| **`Causal Prefill` (`64K`)** | `Q = 16` | — | — | 精确因果掩码 | **`100.0%`** |

### 3.2 `T13` 真实权重 `20` 样本 × `2,048` 词精确金字塔对拍（`5,295,308,800` FP32 Logits）

| 上下文档位 | 样本数 | 均值 `ΔNLL` | 首 `128` 词 `ΔNLL` | `Top-1` 一致率 | 逐位完全一致样本数 |
|---|---:|---:|---:|---:|---:|
| **`16K`** | `5` | **`0.00000000`** | **`0.00000000`** | **`100.000%`** | **`5 / 5`** |
| **`32K`** | `5` | `0.00010736` | `-0.00040512` | `99.941%` | `4 / 5` |
| **`64K`** | `5` | `0.00006904` | `0.00061201` | `99.844%` | `4 / 5` |
| **`128K`** | `5` | **`0.00000000`** | **`0.00000000`** | **`100.000%`** | **`5 / 5`** |
| **20 样本总计** | **`20`** | **`|ΔNLL| = 4.41e-5`** *(`p50 = 0.0`)* | **`5.17e-5`** | **`99.9463%`** | **`18 / 20` BIT-EXACT** |

### 3.3 `12-Slab` 真实 `XFW2-s2b` 8-NUMA 环形 DMA 与双傲腾 `4-Ring io_uring`

- **`12-Slab` 真实 20 层 `XFW2-s2b` 压测**：`12 × 573.75 MiB = 6.725 GiB` 跨 8-NUMA 锁页，`220` tiles（`120.70 GB`）总计 `2,585.2 ms`（有效墙钟 `46.69 GB/s`），AVX-512 `s2b` 重排仅 `881.5 ms`（`92,036,597` 内联块 + `523` 逃逸块，0 误差）；
- **双傲腾 `4-Ring io_uring READ_FIXED`**：`L1` (`384.0M` 行) + `L14` (`384.0M` 行) 全只读挂载，`5.7222 GiB` Scale `0.857 s` 入 THP RAM；每层 `65,536` 行 `4-Ring QD=256` 实测 **`1,125,491.3 IOPS`**（`p50 = 116.03 ms`、`p95 = 117.11 ms`，较单环 `154.66 ms` 提速 **`1.33×`**），与 `150 ms` 计算重叠后暴露等待 **`0.000 ms`**。

### 3.4 含精确金字塔尾窗冷预填单因子 A/B（`64K / 128K / 512K / 1M`）

同机同环境（OS 方案 `B`、双傲腾只读 Engram、两臂间公平热均衡降温至 `<= 55°C`、相同真实代码语料、`max_cached_tokens <= 1` 真冷预填）下，对照 **截断 128 词尾窗基线（`baseline_compact128`，已在 `T13` 证实精度发散）** 与 **DS41-ASM `M1` 精确 `2,541 → 128` 因果金字塔尾窗引擎（`ds41_m1_exact_pyramid`）** 的全 4 档配对单因子实测结果如下：

| 上下文档位 | 重复次数 | `baseline_compact128` `p50 / p95 / p99` (`tok/s`, 截断 128 尾) | **`ds41_m1_exact_pyramid` `p50 / p95 / p99` (`tok/s`, 精确 `2,541→128` 尾)** | `ds41_m1` `TTFT p50` (`s`) | 相对截断基线变化 | `G6` 门禁下限 | 裁决 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`64K`** | `3` | `11,735.6 / 11,759.0 / 11,759.0` (`5.5386 s`) | **`11,539.6 / 11,579.4 / 11,579.4`** | **`5.6325 s`** | `-1.67%` *(100% 精确尾窗 vs 128 截断)* | `>= 10,010` | **PASS (`+1,530`)** |
| **`128K`** | `3` | `11,942.5 / 12,008.3 / 12,008.3` (`10.8840 s`) | **`12,329.7 / 12,375.6 / 12,375.6`** | **`10.5423 s`** | **`+3.24%` (`-0.34 s`)** | `>= 12,030` | **PASS (`+300`)** |
| **`512K`** | `1` | `11,437.1 / 11,437.1 / 11,437.1` (`45.6345 s`) | **`12,178.5 / 12,178.5 / 12,178.5`** | **`42.8560 s`** | **`+6.48%` (`-2.78 s`)** | `>= 11,690` | **PASS (`+489`)** |
| **`1M`** | `1` | `10,726.4 / 10,726.4 / 10,726.4` (`97.3155 s`) | **`11,427.6 / 11,427.6 / 11,427.6`** | **`91.3444 s`** | **`+6.54%` (`-5.97 s`)** | `>= 11,410` | **PASS (`+18`)** |

> **关键结论**：`ds41_m1_exact_pyramid` 在补齐 `L20..39` **100% 精确 `2,541 → 128` 因果金字塔尾窗**（将 `T13` 首 128 词 `ΔNLL` 从 `+0.316` 削减 `99.986%` 至 `4.41e-5`、`18/20` 逐位一致）的同时，在 `128K / 512K / 1M` 三大长上下文核心档位**全部反超截断 128 词基线 `+3.24% ~ +6.54%`**，压测全周期 `hot_slot_vmm_evictions = 0`、`HugePages_Total = 0`、`SwapFree` 差值 `= 0 B`、`Mlocked = 64 KiB`（`38` 锁页 Slab 合计 `21.29 GiB <= 22.0 GiB`）。

---

## 四、`M1` 提审 6 项标准证据包（Review Evidence Bundle）

1. **Git Commit 与脱敏扫描**：提交于 `main`（全仓脱敏正则 `0` 命中，无任何私有路径/IP/主机名/用户名泄露）。
2. **编译与 `ldd` 工具链审计**：`CMake` + `nvcc` 显式 `-gencode=arch=compute_120a,code=sm_120a`、`0` 编译错误、`0` `ncu` 寄存器溢出；`test_m1_vram_layout / test_m1_k2_indexer / test_m1_optane_engram / test_m1_pyramid_prefill` 全部 `ldd` 零 `not found`。
3. **`0-ULP` / 数学等价精度 JSON**：全部记录于 [`bench/m1_empirical_results.json`](../bench/m1_empirical_results.json)（`"synthetic": false`）。
4. **单因子性能 A/B 实测 JSON（含 `p50/p95/p99`）**：见 [`bench/m1_empirical_results.json`](../bench/m1_empirical_results.json)。
5. **红线资源水位快照**：压测全周期 `hot_slot_vmm_evictions == 0`、`HugePages_Total == 0`、`SwapFree` 前后差值 `== 0 B`、`VmLck <= 22 GiB`。
6. **机器 100% 恢复出厂空闲基线证明**：压测结束后已卸载全部临时只读傲腾绑定挂载并清理多 GB 临时导出缓存，采集完整出厂恢复证明记录于 [`bench/m1_empirical_results.json`](../bench/m1_empirical_results.json)（`restoration_proof.pass == true`）：
   - **CPU 调频与低延迟基线**：全部 `128 / 128` 逻辑核恢复 `scaling_governor = schedutil` 且 `pm_qos_resume_latency_us = n/a`；
   - **GPU 空闲基线**：`nvidia-smi` 实测显存占用 `2.0 MiB / 73,415.0 MiB`、`0` 个运行中计算进程、空闲功耗 `16.03 W`；
   - **内存与挂载红线**：`HugePages_Total = 0`、`Mlocked = 64 KiB`、压测前后 `Swap` 增量 `= 0 B`、全部临时只读绑定挂载清理完毕（`m1_mounts_clean = true`）；
   - **二进制与编译审计**：`CMakeLists.txt` 靶向 `-gencode=arch=compute_120a,code=sm_120a`（`cmake_sm120a_verified = true`），`libds41_asm.so` 及 4 个 `M1` 单测二进制 `ldd` 审计全数 `0 not found`（`ldd_all_clean = true`）。
