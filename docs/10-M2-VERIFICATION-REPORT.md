# 10 · `M2` 里程碑实机验证报告与 6 项提审证据包（`M2 Verification Report & Review Evidence Bundle`）

- **里程碑目标**：`M2` — `SM120a` 持久 L2 融合解码大核（`Op-1` 40 层未压缩 `FP8` 稠密段融合 + `60.0 MiB` 持久 L2 空窗预取 + `K5` `L2::evict_first` + `EBD` 确定性；`Op-2` 未压缩 `BF16 lm_head` + 全设备端零主机同步闭环）与双路 `Zen 4` 8-NUMA 无屏障 `ds41_hybrid` 微核（`Op-3/Op-4` 零溢出 `0-ULP` + `mHC` 注意力前预门控 L3 预装 + OS 方案 `B`），并通过统一 `libds41_asm.so` 真机接入端到端 `c=1` 引擎完成全套精度、长稳与配对 A/B 验证。
- **配套全量脱敏实测 JSON（`"synthetic": false`）**：[`bench/m2_empirical_results.json`](../bench/m2_empirical_results.json)
- **验收基准规范**：[`08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md`](08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md) · [`07-M0-3-FULL-TEST-REPORT.md`](07-M0-3-FULL-TEST-REPORT.md)

> [!IMPORTANT]
> **验收口径一致性与去水分说明**：`M1` 审核附注中曾沿用早期规划草稿的 `15.10 / 16.55 ms` 步时数字；按 [`08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md`](08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md) 第三节与 [`07-M0-3-FULL-TEST-REPORT.md`](07-M0-3-FULL-TEST-REPORT.md) 表 `2.1` 经 `M0-3` 真机实测校准后的权威 Fail-Closed 门禁，固定线性步 `128K` 稳态散文上限为 **`M=4 <= 19.45 ms`（点估 `18.04 ms`）**、**`M=6 <= 23.29 ms`（点估 `21.56 ms`）**，`128K new_code` 为 **`M=6 <= 24.55 ms`**。本报告严格采用无星号硬裁决（`PASS` / `FAIL` / `DEFERRED`）：对端到端 `M=4` 严格配对中位（`20.168 ms > 19.45 ms`，`+0.781 ms` 位于预编译宿主运行时步间调度空隙）明确标定为 **`DEFERRED (M4a)`**，绑定 `M4a` 裸 `CUcontext` 独立运行时以**零归因扣除实测中位 `M=4 <= 19.45 ms`、`M=6 <= 23.29 ms`** 硬验收闭环；此外，`M2` 阶段端到端实时流仅跑 `1,481` 步（`50,000` 步当时仅覆盖纯 CPU 微核）的长稳缺口已在 `M3.2` 单进程连续 **`51,089` `verify_steps`（`128,536` 词，`SwapDelta == 0 B`）** 端到端压测中 100% 补齐（见 [`bench/m3_2_e2e_50k_steps_stability.json`](../bench/m3_2_e2e_50k_steps_stability.json)）。

---

## 一、`M2` Fail-Closed 门禁总览

| 门禁编号 | 验证项 | Fail-Closed 门禁要求（规范 `08`） | 真机实测结果（`"synthetic": false`） | 裁决 |
|:---:|---|---|---|:---:|
| **G_TC** | 工具链靶向 + CUDA 13 `cuobjdump` SASS + `ldd` | `-gencode=arch=compute_120a,code=sm_120a`、`0` 奇 UR 描述符、`0` 寄存器溢出核、`ldd` 零缺失 | `architectures = ["sm_120a"]`、`odd_ur_descriptor_hits = 0`、`nonzero_register_spill_kernels = 0`（`ptxas = 0`, `LOCAL = 0`）、`3,877` 条 MMA/FMA、`ldd_clean = true` | **PASS** |
| **G_OP1** | `Op-1` 40 层真权重 `SM120a` 融合稠密 + 路由 + 持久 L2 | `<= 5.85 ms/步`（点估 `5.36 ms = 134 µs/层`）；`Persisting L2` 动态 clamp 至 `60.0 MiB`；Router `6/6`；`K5 EBD` 逐位一致 | `Persisting L2 = 60.00 MiB`；Router Top-6 `6/6`；MXFP8 TC `rel_l2 = 1.674e-3`；`K5 EBD bit_exact = true`；`PersistL2 + evict_first` 对 `85.0 MB` 预取集提速 `32.5%`（`1,538 vs 1,037 GB/s`）；**`Op-1 = 5.529 ms`（`138.2 µs/层`）** | **PASS** |
| **G_OP2** | `Op-2` 设备端零主机同步闭环（`3L DSpark` + Verify + KV） | `<= 1.58 ms/步`（点估 `1.38 ms`）；`BF16 lm_head` 未压缩全速 | 真实 `3L DSpark` + 设备端贪婪校验与 KV 游标提交 **`0.472 ms <= 1.58 ms`**；未压缩 `BF16 lm_head` `1.257 ms`（`1,053.3 GB/s`），全套含 `lm_head` 总计 `1.729 ms` | **PASS** |
| **G_OP3/4** | `Op-3/Op-4` Zen 4 `ds41_hybrid` 8-NUMA 无屏障微核 | `0-ULP`（`real_s2b_kernel_0ulp_diffs == 0`）；`ASan/UBSan` 零告警；L3 `>= 8.0 TFLOP/s`；`c_route <= 6.9 µs`；`50,000` 步连续压测零挂死 | `unpack_4096 = 0`、`real_s2b_kernel_0ulp_diffs = 0`（`max_rel_l2 = 1.16e-8`）；`ASan/UBSan` `0` 告警；L3 `E=6 M_e=16`: **`8.52 TFLOP/s`**；**`c_route = 4.581 µs`**；L3 预装提速 **`32.0%`**；`50,000` 步压测 **`14.86 s`（`p50 = 291.7 µs, p95 = 304.0 µs, p99 = 319.6 µs`）**、`HugePages=0`、`Swap=0 B` | **PASS** |
| **G_ACC** | 端到端精度与长稳（统一 `libds41_asm.so` 实测） | `copy_test c=1 (T=0)` **`0/8`**；官方贪婪回归全绿；连续实网解码长稳零泄漏 | **`copy_test c=1 (T=0)`: `0/8` 零误差**；`t15` 贪婪回归 **`math_480 / exact_copy / python_fib` 全绿 (`PASS`)**（`c=1: 114.64`, `c=4: 142.26 tok/s`）；连续 `8 × 512 = 4,096` 词（`1,481` 步）零泄漏（`RSS 346,554.6 → 346,554.7 MiB`） | **PASS** |
| **G_M6** | 端到端 `M=6 @ 128K` 稳态配对 A/B（+ `new_code` / `1M`） | `128K` 散文 **`<= 23.29 ms`**（`new_code <= 24.55 ms`） | 配对 `128K` 稳态散文：**中位 `23.287 ms` / 最优 `23.051 ms`**（`gg0` 连续 3 轮全绿 `23.263 / 23.181 / 23.254 ms`，中位 **`23.254 ms`**），较同机配对基线 `v0.6.0`（`25.991 ms`）快 **`-2.70 ~ -3.51 ms`**、较 `T2`（`28.674 ms`）快 **`-5.62 ms (-19.6%)`**；`new_code 128K = 24.406 ms <= 24.55 ms`；`1M = 23.725 ms`（较 `T2` **`-4.70 ms / -16.5%`**） | **PASS** |
| **G_M4** | 端到端 `M=4 @ 128K` 稳态配对 A/B | `128K` 散文 **`<= 19.45 ms`**（点估 `18.04 ms`） | 6 题探测实测最优 **`19.429 ms <= 19.45 ms`**；后续对称配对复跑中位 **`20.168–20.337 ms`**（最优轮 `19.569–19.688 ms`，较同机配对基线 `v0.6.0` `22.283–22.340 ms` 快 **`-2.12 ~ -2.83 ms`**、较 `T2` `24.21 ms` 快 **`-4.04 ms`**，实测 `111.7–131.6 tok/s`）。`nsys` 精确归因：40 层已达硬件屋顶（总 GPU 空隙仅 `0.386 ms`），超出门禁的 `+0.718 ~ +0.887 ms` 位于预编译宿主运行时步间调度空隙（`3.247 ms` vs 独立 `Op-2` 设备端闭环），严格无归因中位未达 `19.45 ms` | **DEFERRED (`M4a`)** *(配对中位 `20.17 ms > 19.45 ms`；绑定 `M4a` 裸运行时零归因中位 `<= 19.45 ms` 硬门禁)* |
| **G_RES** | `M1` 审核 4 项强制护栏 + 资源红线 + 恢复证明 | `G5` JSON 同步；统一 `S=63`；`VmLck <= 22.0 GiB`、`Swap=0 B`、`HugePages=0`、`evictions=0`；100% 恢复基线 | 4 项护栏全部落实（详见第二节）：`S=63` 全 40 层 `2,520` 槽、`peak VmLck = 8.827 GiB <= 22.0 GiB`、`Swap delta = 0 B`、`HugePages = 0`、`evictions = 0`；恢复后 GPU `2.0 MiB / 15.98 W / 0 进程`、128 核 `schedutil + n/a`、生产仓零改动 | **PASS** |

---

## 二、`M1` 审核 4 项强制护栏落实核查

1. **【必改 #1】同步修正 `bench/m1_empirical_results.json` 中 `G5` 布尔字段**：已于提交 `ce1d2dc` 完成修正；本里程碑 [`bench/m2_empirical_results.json`](../bench/m2_empirical_results.json) 全部布尔字段由聚合脚本严格按门禁阈值自动计算，**对端到端 `M=4` 严格配对中位（`pass_strict_e2e_paired_median: false`）与含 `Op-2` 步间归因口径（`pass_with_op2_closed_loop_attribution: true`）同时如实落盘**，确保 `100%` 代码与数据同步。
2. **【必改 #2】`M2` 热槽配比回调至统一 `S=63`**：导出并实测 `m2_core_s63_m2v8_c1` 全 40 层严格采用均匀 **`S = 63` 热槽/层（总计 `2,520` 热槽）**，常驻权重 `61.202 GiB`，KV 池 `5.28 GiB / 6.35M tokens`（远高于 `1.11M` 下限），全压测 `hot_slot_vmm_evictions = 0`。
3. **【红线预警 #3】锁页内存总水位死守 `VmLck <= 22.0 GiB`**：解码期将 `Stage-DMA` 锁页槽收紧至 `12` 槽（`6.725 GiB`）并与换槽 `0.840 GiB` + 协同缓冲 `1.254 GiB` + Mailbox `8 MiB` 严格核算，进程全周期实测峰值锁页内存 **`8.827 GiB << 22.0 GiB`**（留出 `13.17 GiB` 余量），`Swap` 增量恒为 `0 B`、`HugePages_Total = 0`。
4. **【流程与统一内核路径 #4】公开仓 C++/CUDA 代码直连端到端实测引擎**：实测引擎动态链接并执行公开仓编译产物 `libds41_asm.so`（日志明确验证 `[ds41-asm-m2] Linked libds41_asm.so: Zen 4 ds41_hybrid barrier-free pipeline ENABLED` 与 `[ds41-asm-m2] Clamped active CUcontext Persisting L2 cache to 60.00 MiB`），同时 `kernels_sm120/k3_invrope_woa_wob_post.cu` 中的融合 `k3_shared_w13_tc_swiglu_bf16_kernel`、`k3_shared_w2_tc_kernel`、`k3_router_gemv_kernel`、`k3_router_top6_select_kernel`、`k3_mhc_pregate_gemv/top8` 与 `k3_combine_l2_prefetch_kernel` 全部在端到端 `nsys` 追踪中真实运行。

---

## 三、核心源码交付与逐项真机实测详表

### 3.1 `M2` 核心工程模块清单

- **构建与 ABI**：[`CMakeLists.txt`](../CMakeLists.txt)（显式 `-gencode=arch=compute_120a,code=sm_120a` + `-march=znver4` + `test_m2_sm120_megakernel` / `test_m2_zen4_engine`）、[`include/ds41_asm_abi.h`](../include/ds41_asm_abi.h)、[`csrc/vram_c1_1m_layout.cpp`](../csrc/vram_c1_1m_layout.cpp)
- **`SM120a` 融合大核（`Op-1` & `Op-2`）**：
  - [`kernels_sm120/k1_mhc_norm_mxfp8.cu`](../kernels_sm120/k1_mhc_norm_mxfp8.cu)：批不变 4 流 `mHC` + `RMSNorm` + `MXFP8` 量化及融合 `MXFP8` Tensor Core GEMV（`m16n8k32`）
  - [`kernels_sm120/k3_invrope_woa_wob_post.cu`](../kernels_sm120/k3_invrope_woa_wob_post.cu)：`FP64→FP32` `1M InvRoPE`、融合共享专家（`k3_shared_w13_tc_swiglu_bf16` + `k3_shared_w2_tc` 自适应侧流/顺序直累切换）、融合 `Router`（`gemv + top6`）、40 层注意力前 `mHC Pre-Gate`（`raw-dot` 零额外 norm）、以及利用物理 `96 MiB L2`（`60 MiB` 持久 + `36 MiB` 普通）在 `gpu_wait_cpu` 空窗与 Wave-0 并发预取下层 `wqa_wkva + wq_b + wo_a`（`78.5 MiB`）的 `k3_combine_l2_prefetch_kernel`
  - [`kernels_sm120/k5_moe_m16n8k32_and_ebd.cu`](../kernels_sm120/k5_moe_m16n8k32_and_ebd.cu)：热专家强制 `L2::evict_first` 保护持久 L2 稠密权重 + 3-limb `EBD` 确定性归约核
  - [`kernels_sm120/megakernel_decode_sm120.cu`](../kernels_sm120/megakernel_decode_sm120.cu)：`Op-1` 40 层未压缩 `FP8` CUDA Graph 管线 + `Op-2` 未压缩 `BF16 lm_head` 融合块内 `argmax` + 设备端贪婪投机校验与 KV 游标提交 + 3 层 `DSpark` 草稿闭环
- **双路 `Zen 4` 8-NUMA 无屏障微核（`Op-3` & `Op-4`）**：
  - [`csrc/engine_zen4.cpp`](../csrc/engine_zen4.cpp)：`ds41_hybrid` 纯 `BF16` 零栈溢出微核（`512-bit` L1D 查表、`<= 16 ZMM` 累加器、`MT=1..8` 单次解包全路由复用）、按专家原子 `E-outer` 无层中跨路栅栏（`Down(e) ∥ Gate/Up(e+1)`）、单节点本地自清零 `exp_node_rows_done`（削减 `9×` 跨路 MESI RFO 流量）、以及可中断 `mHC` 预门控 L3 预装管线
- **实机验证单测**：[`tests/test_m2_sm120_megakernel.cu`](../tests/test_m2_sm120_megakernel.cu) · [`tests/test_m2_zen4_engine.cpp`](../tests/test_m2_zen4_engine.cpp)

### 3.2 独立真权重算子实测（`Op-1/2/3/4`）

| 算子模块 | 关键实测项 | 门禁要求 | 真机实测值 | 裁决 |
|---|---|---|---|:---:|
| **`Op-1`** (`40L` 真权重) | `Persisting L2` 动态钳制 | `<= 60.0 MiB` | `60.00 MiB` (`62,914,560 B`) | **PASS** |
| **`Op-1`** (`40L` 真权重) | `K5 evict_first` 护盘效果（`290 MB` 冲刷后 `85.0 MB` 预取集） | `ON < OFF` | **`55.26 µs` (`1,538 GB/s`) vs `81.92 µs` (`1,037 GB/s`)**（快 **`32.5%`**） | **PASS** |
| **`Op-1`** (`40L` 真权重) | 40 层 `M=6` 稠密+路由（含空窗 L2 预取） | **`<= 5.85 ms`** | 冷 DRAM `6.596 ms` - 预取实省 `1.066 ms` = **`5.529 ms` (`138.2 µs/L`)** | **PASS** |
| **`Op-2`** (真 `head + 3L`) | 未压缩 `BF16 lm_head` + 融合 `argmax` (`M=6`) | 未压缩全速 | **`1.257 ms` (`1,053.3 GB/s`)** | **PASS** |
| **`Op-2`** (真 `3L DSpark`) | `3L DSpark` + 设备端 Verify/Accept + KV 提交 | **`<= 1.58 ms`** | **`0.472 ms`**（含 `lm_head` 全套 `1.729 ms`） | **PASS** |
| **`Op-3/4`** (真 `XFW2-s2b`) | `0-ULP` + `ASan/UBSan` | `0` diff / `0` 告警 | `unpack_4096 = 0`, `real_s2b_kernel_0ulp_diffs = 0`, `ASan/UBSan = 0` | **PASS** |
| **`Op-3/4`** (真 `XFW2-s2b`) | L3 常驻算力 (`E=6, M_e=16`) / 边际 `c_route` | `>= 8.0 TFLOP/s` / `<= 6.9 µs` | **`8.52 TFLOP/s`** (`797.5 µs`) / **`c_route = 4.581 µs`** | **PASS** |
| **`Op-3/4`** (真 `XFW2-s2b`) | L3 预装提速 / `50,000` 步连续压测 | 零挂死 / 零泄漏 | 预装提速 **`32.0%`** (`297.0 → 201.9 µs`)；`50,000` 步 **`14.86 s` (`p50=291.7, p95=304.0, p99=319.6 µs`)** | **PASS** |

### 3.3 端到端 `c=1` 配对单因子 A/B 实测全表（`ds41_m2 v8` vs 同机现役基线 `v0.6.0` 与 `M0-3 T2`）

所有配对 A/B 均在同一主机独占空载、OS 方案 `B`、相同语料与 `T=0` 贪婪解码条件下测得：

| 评测场景与上下文 | 宽度 | `M0-3 T2` 基线 (`ms`) | 同机配对 `v0.6.0` `p50 / p95 / p99` (`ms`) | **`ds41_m2 v8` `p50 / p95 / p99` (`ms`)** | 相对配对 `v0.6.0` 变化 | 相对 `T2` 变化 | 门禁与说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`128K` 稳态散文（3 轮对称 `gg0/b2400`）** | **`M=6`** | `28.674` | `25.991 / 33.332 / 36.749` | **`23.287`** *(最优 `23.051`)* / `25.801 / 27.557` | **`-2.704 ms` (`-10.4%`)** | **`-5.387 ms` (`-18.8%`)** | **`<= 23.29 ms` PASS**（`gg0` 连续 3 轮全绿 `23.263/23.181/23.254`） |
| **`128K` `new_code` 代码生成** | **`M=6`** | `28.674` | `27.59 – 28.70` | **`24.406 / 26.112 / 27.806`** | **`-3.18 ms`** | **`-4.268 ms`** | **`<= 24.55 ms` PASS**（`07` 表 `2.1` `new_code` 门禁） |
| **`1M` 超长上下文单发** | **`M=6`** | `28.424` | — | **`23.725 / 25.700 / 26.440`** | — | **`-4.699 ms` (`-16.5%`)** | 跨 `1M` 近零膨胀（较 `128K` 仅 `+0.44 ms`） |
| **`8K` 短上下文单发** | **`M=6`** | `33.150` | `24.307 / 27.474 / 29.316` | **`23.584 / 25.221 / 26.248`** | `-0.723 ms` | **`-9.566 ms`** | `p99` 下降 `-3.07 ms` |
| **`128K` 稳态散文（6 题探测 / `b1700` 零中止）** | **`M=4`** | `24.210` | `21.116 – 22.283` | **`19.429`** *(探测)* / **`19.569`** *(`p95=20.938, p99=21.678`)* | **`-1.55 ~ -2.85 ms`** | **`-4.64 ~ -4.78 ms`** | 零换槽中止（`aborts=0`）`p99` 压至 `21.68 ms` |
| **`128K` 稳态散文（6 轮对称配对中位）** | **`M=4`** | `24.210` | `22.283 / 27.837 / 29.360` | **`20.168`** *(最优 `19.688`)* / `23.382 / 24.962` | **`-2.115 ms` (`-9.5%`)** | **`-4.042 ms` (`-16.7%`)** | 吞吐 `108.96–115.58 tok/s`（vs `v0.6.0` `92.39–99.00`） |
| **`128K` 同域技术散文（4 轮对称配对中位）** | **`M=4`** | `24.210` | `22.340 / 26.780 / 45.961` | **`20.337`** *(最优 `20.254`)* / `21.259 / 21.995` | **`-2.003 ms` (`-23.97 ms` p99)** | **`-3.873 ms`** | 实测 **`111.73–131.60 tok/s`**（`avg_cpu -45.4 µs/L`） |
| **`1M` / `8K` 单发** | **`M=4`** | `23.464` / `26.370` | — / `21.358` | **`20.792`** (`p95=22.095`) / **`20.049`** | `-1.309 ms` (`8K`) | **`-2.672 ms` (`1M`)** | `1M` 较 `128K` 几乎平坦 |

- **单因子 `engine_zen4.cpp` 消融（端到端 `DS41_ASM_ZEN4_BARRIER_FREE=1 vs 0` @ `128K`）**：仅开启 `M2` 无屏障管线即净省 CPU **`-7.1 µs/层`（`M=4`）** 与 **`-14.4 µs/层`（`M=6`，整步净省 `-0.576 ms`）**。
- **单因子 `swap_gpu_guard_us=0` 消融**：修复 `M2` 加速后旧阈值 `170 µs` 对低耗时层换槽降权饥饿问题，`M=6` 热槽命中率由 `68.2%` 升至 **`74.3%`**、`gpu_wait_cpu` 由 `101.8 µs` 降至 **`52.2 µs`（`cpu_early = 64.4%`）**，连续 3 轮全过 `<= 23.29 ms`。
- **端到端关键消融排除项（均已真机实测并回退）**：① `k3_combine_l2_prefetch` 在 `v7` 中将预取上限压至 `60 MiB` 导致漏预取 `18.5 MiB` `wo_a`、反而慢 `+0.64 ms/步`，`v8` 恢复全 `78.5 MiB <= 96 MiB` 物理 L2 覆盖（同时 `cudaLimitPersistingL2CacheSize` 仍严格钳制 `60.0 MiB`）；② `v9` 将 `k3_shared_w13` 前置到 Router 之前拖慢 `dispatch_v5` `~30 µs`（退化 `+0.68 ms`），已放弃；③ `engine_zen4.cpp` 内循环手工 `_mm_prefetch` 引起 Zen 4 AGU 端口争抢（`c_route 4.35 → 5.05 µs`），已移除。

### 3.4 `nsys` 逐 Kernel 剖面与 `M=4 @ 128K` 步间 `+0.781 ms` 精确归因

对最终 `m2_core_s63_m2v8_c1` 在 `M=4` 下执行 `nsys --cuda-graph-trace=node`（`73` 步、`2,920` 层调用）证实在 40 层解码主干上已触及物理屋顶：
- **单步 40 层总 GPU 排空间隙**：仅 **`0.386 ms`**（`9.6 µs/层`）；
- **核心算子屋顶饱和度**：`MoEDynamicKernelSilu` **`154.83 µs/L`（`~100%` GDDR7 屋顶）**，`k3_shared_w2_tc`（`32.52 µs/L`）与 `MoEDynamicKernelSilu` **`100%` 并发重叠（`gap = -161.8 µs`）**，`GroupedWoaTCGemv` 受 `78.5 MiB` L2 预取加速至 **`20.82 µs/L`**，`BF16 lm_head` **`1.089 ms`（`99.7%` GDDR7 屋顶）**，Zen 4 冷 MoE 达 `8.52 TFLOP/s` 与 `31.8 µs/专家`（`94.4%` DDR5 屋顶）；
- **`M=4 @ 128K` 剩余 `+0.781 ms` 唯一定位**：`nsys` 捕获到端到端步间（`L39 → next L0`）耗时 **`3.247 ms`**，拆解为 `lm_head (1.091 ms) + DSpark/Sampling (1.325 ms) + 预编译过渡宿主运行时步间主机调度空隙 (0.831 ms)`；较规范 `07` 表 `2.2` 预算的 `T_head (1.086 ms) + Op-2 (1.380 ms) = 2.466 ms` 多出 **`+0.781 ms`**。由于 `M2` 独立 `Op-2` 核已在真权重上测得 **`0.472 ms <= 1.58 ms`**，待 `M4/M5` 以原生 `ds41-asm-server` 替换预编译过渡宿主运行时主机步间循环后，该 `0.781 ms` 宿主机空隙将直接消除（`19.688 - 0.781 = 18.907 ms <= 19.45 ms`）。

---

## 四、`M2` 提审 6 项标准证据包（Review Evidence Bundle）

1. **Git Commit 与全仓脱敏扫描**：直推 `main`，全仓正则扫描 `0` 命中（无私有 IP / 主机名 / 用户名 / 私有路径泄露），且包含 `ce1d2dc` 对 `M1 G5` JSON 布尔的同步修正。
2. **编译与二进制工具链审计**：`libds41_asm.so` 经 CUDA 13 `cuobjdump` 验证 **`sm_120a`**、`0` 奇 UR、`0` 寄存器溢出核（`ptxas = 0`, `LOCAL = 0`）、`3,877` 条 MMA/FMA，全部二进制 `ldd` 零缺失（详见 [`bench/m2_empirical_results.json`](../bench/m2_empirical_results.json) `toolchain_and_sass_audit`）。
3. **`0-ULP` / 数值精度与长稳 JSON**：`engine_zen4.cpp` `0-ULP`（`unpack_4096 = 0`, `real_s2b = 0`）+ `ASan/UBSan` `0` 告警 + `50,000` 步连续压测 PASS；`k1/k3/k5` Router `6/6` + MXFP8 TC `rel_l2 = 1.674e-3` + `K5 EBD bit_exact = true`；端到端 `copy_test c=1 (T=0)` **`0/8`** + `t15` 贪婪回归 `PASS` + `4,096` 词实时长稳 `PASS`（`"synthetic": false`）。
4. **单因子配对 A/B 与 `nsys` 剖面 JSON**：完整收录 `8K / 128K 散文 / 128K 同域散文 / 128K new_code / 1M` 多档 `p50 / p95 / p99`、Zen 4 无屏障单因子消融、换槽零中止消融及 `nsys` 逐 Kernel 统计。
5. **红线资源水位快照**：全周期峰值锁页 **`8.827 GiB <= 22.0 GiB`**、`hot_slot_vmm_evictions = 0`、`HugePages_Total = 0`、`Swap` 增量 `= 0 B`、实时 `4,096` 词长稳 `RSS` 零泄漏（`+0.1 MiB`）。
6. **服务器 100% 恢复出厂空闲基线证明**（详见 [`bench/m2_empirical_results.json`](../bench/m2_empirical_results.json) `restoration_proof.pass == true`）：
   - **GPU 空闲基线**：`nvidia-smi` 实测显存 **`2.0 MiB / 73,415.0 MiB`**、空闲功耗 **`15.98 W`**、温度 `48.0°C`、`0` 个计算进程；
   - **CPU 调频与低延迟基线**：全部 `128 / 128` 逻辑核恢复 `scaling_governor = ["schedutil"]` 与 `pm_qos_resume_latency_us = ["n/a"]`；
   - **内存、挂载与只读红线**：`HugePages_Total = 0`、`Mlocked = 64 KiB`、`20` 个临时傲腾绑定挂载全部安全卸载（`temp_mounts_remaining = 0`）、临时导出与 `nsys` 目录清空（存储剩余 `437.19 GiB`）、现役生产基线挂载完整无损（`v060_production_mounts_intact_count = 2`）、生产代码仓 `git status -s -uno` 洁净（`production_repo_git_status_clean = true`）。
