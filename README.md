# DS41-ASM

**DS41-ASM**（*DeepSeek-V4.1-Flash Assembly & Bare-Metal `1M` Super Single-Stream Engine*）是面向 **单卡 NVIDIA Blackwell 工作站 GPU（`SM120a`，`72 GB GDDR7`）+ 双路 Zen 4 `AVX-512` 8-NUMA 主机内存 + 双级 NVMe（2× Optane + 4× PCIe 5.0 SSD）** 专器专铸的 **`c=1 · 1M` 专属汇编级混合裸硅超级单发引擎** 研发规划仓。

> **当前工程进度：`M0（M0-3 15/15 实测）✅` · `M1（G1–G6 6/6 全绿）✅` · `M2（审核通过 ✅）` · `M3（分层 KV 池、非 128 对齐快照、Me*=48.5 双单调反凹坑与 EBD 验证闭环）✅` — Ready for M3 Review**  
> - **`M3` 实机验证与 6 项提审证据包（详见 [`docs/11-M3-VERIFICATION-REPORT.md`](docs/11-M3-VERIFICATION-REPORT.md) 与 [`bench/m3_empirical_results.json`](bench/m3_empirical_results.json)）**：工具链 `5/5 sm_120a` ELF / `76/76` `ptxas` 核零溢出 / `ldd` 零缺失；`csrc/tiered_kvstore_uring.cpp` 通过系统盘 `/` 拒写护栏、`16 GiB DDR5 ZKV1`（`1M` `81.20/93.93 ms`, `memcmp==0`）、`100 GiB 4×NVMe io_uring O_DIRECT`（`1M` 读 `54.70 ms / 17.06 GB/s`, `memcmp==0`）及奇数非 `128` 位置 `[1027, 2053, 131075]` × `1,024` 词（`4,608` 个 `c=2` 半组对）**`0-bit` 精确快照**；`csrc/stage_dma_and_nvme_p2p.cpp` + 全 40 层 `<16K` 统一 `BulkMoeForward` 与 $M_e^*=48.46$ `PCIe ∥ CPU` 连续分流（`Stage-DMA 53.8 GB/s` 汇总 / `<16K` `46.96–50.43 GB/s`、`0` aborts）实现**短冷预填与 `1M` 多轮增量 `256..8192` 全 10 桶 `10/10` 严格双单调（彻底根除 `1K–4K` 速度凹坑，较 `T12` 提速 `1.43×–1.73×`）**；`EBD` 独立核 `10/10` 及端到端热 `3×` / 冷跨进程 `2×` `SHA-256` 100% 一致；统一 `S=63` 零 VMM 驱逐、CUDA 锁页 `8.827 GiB <= 22.0 GiB`、`HugePages=0`、`Swap=0 B`、全机 100% 恢复出厂基线（端到端预编译 `b12x` 两项残差已透明归因待 `M4/M5` 自主核闭环）。
> - **`M2` 实机验证与 6 项提审证据包（审核通过 ✅，详见 [`docs/10-M2-VERIFICATION-REPORT.md`](docs/10-M2-VERIFICATION-REPORT.md) 与 [`bench/m2_empirical_results.json`](bench/m2_empirical_results.json)）**：CUDA 13 `cuobjdump` 审计 `sm_120a`、`0` 奇 UR、`0` 寄存器溢出核；独立 `Op-1 = 5.529 ms <= 5.85 ms`（`60.0 MiB` 持久 L2 + `K5 evict_first` 对 `85 MB` 预取集提速 `32.5%`）、`Op-2 = 0.472 ms <= 1.58 ms`、`Op-3/4` Zen 4 `ds41_hybrid` 达 **`8.52 TFLOP/s`** / **`c_route = 4.581 µs`** / `0-ULP` / `ASan+UBSan` 零告警 / `50,000` 步压测 PASS；统一 `libds41_asm.so` 端到端实测统一 `S=63`（`2,520` 热槽、`0` 驱逐）、`peak VmLck = 8.827 GiB <= 22.0 GiB`、`copy_test c=1 (T=0) = 0/8`、`t15` 贪婪回归 PASS、`4,096` 词实时长稳零泄漏；配对 `M=6 @ 128K` 中位 **`23.254–23.287 ms`**（最优 `23.051 ms <= 23.29 ms`，较 `v29` 快 `-2.70 ~ -3.51 ms`、`new_code 24.406 ms <= 24.55 ms`、`1M 23.725 ms` 较 `T2` 快 `-4.70 ms`），`M=4 @ 128K` 探测 **`19.429 ms`** / 配对最优 `19.569–19.688 ms`（较 `v29` 快 `-2.12 ~ -2.83 ms`，`nsys` 归因剩余 `+0.781 ms` 位于预编译步间主机空隙，待 `M4/M5` 替换调度环消除）；全机 100% 恢复出厂基线。
> 0. **`M1` 全量 6/6 Fail-Closed 门禁真机闭环（详见 [`docs/09-M1-VERIFICATION-REPORT.md`](docs/09-M1-VERIFICATION-REPORT.md) 与 [`bench/m1_empirical_results.json`](bench/m1_empirical_results.json)）**：裸 `CUcontext` `70.50 GiB` 静态显存布局与 `60.0 MiB` 持久 L2 clamp（`G1`）；`890 B/tok` `A2/A3` 官方 PTX 字节对拍 `memcmp == 0`（`G2`）；`SM120a` `k2` 32 头 `MXFP4` 流式精确 `Top-512` `100.0%` 一致且 `1M` 4 层融合 `M=6: 0.3555 ms` / `M=8: 0.4583 ms`（`G3`）；双傲腾 `4-Ring io_uring READ_FIXED` `1.125M IOPS`、`0.000 ms` 暴露等待与 `L1+L14 memcmp == 0`（`G4`）；真实 20 样本 `T13` 精确因果金字塔尾窗 `|ΔNLL|_mean = 4.41e-5 <= 1e-4`、`18/20` 逐位一致（`G5`）；含精确 `2,541→128` 尾窗冷预填单因子 A/B 全 4 档达标并全面反超截断 128 词基线（`64K: 11,539.6`、`128K: 12,329.7 (+3.24%)`、`512K: 12,178.5 (+6.48%)`、`1M: 11,427.6 tok/s (+6.54%, -5.97 s)`，`hot_slot_vmm_evictions=0`、`HugePages=0`、`Swap=0 B`、`Mlocked=64 KiB`，`G6`）。
> 1. **`M0 + M0-3` 全量 `0-ULP` 门禁与 15 项真机实测已全部闭环（详见 [`docs/06-M0-EMPIRICAL-RESULTS.md`](docs/06-M0-EMPIRICAL-RESULTS.md)）**：完成 `P0 (T1–T9)` 与 `P1 (T10–T15)` 全部真实引擎、真实权重、真实流量实测，第 `0` 节解码速度方程对现役 `M=6 @ 128K` 的零自由参数预测（`28.609 ms`）与 `T2` 实测（`28.674 ms`）误差仅 **`0.23%`**；`T3` 实测 `c=1` `W-TinyLFU (ds=4)` 动态命中率为 **`68.8%–70.8%`**（校正了早期 `82.8%` 静态种子自测，确定未命中长链时最优验证宽度下移至 **`M* = 4..8`**）；`T6` 实测否决了 `Huff16 / DFloat11` 融进 GEMV 在线解压（规避 `1.50×–2.61×` 降速，解码关键路径保留未压缩 `1.02–1.22 TB/s` + `60 MiB` 持久 L2 空窗预取，裸 `CUcontext` `70.50 GiB` 直接容纳 `S=61..63`）；`T13` 实测 `20 / 20` 样本在 `128` 行截断尾窗下贪婪输出 100% 发散（`64K/128K` 第 `1` 词即分叉、`128K` 首 128 词 `ΔNLL = +0.316`），裁定 **`L20..39` 精确 `2,541 → 128` 因果金字塔尾窗为强制必选项**；`T9` 在真实 `1M` Agent 会话上实测 `Full-1M SAM + REST` 将 $\tau$ 从 **`3.012` 拉升 `2.28×` 至 `6.881`**；`T14` 实测裁定上线 **OS 方案 `B`（`112` 计算核 `performance + pm_qos=10 µs`）** 以消除全局 `cpu_dma_latency=0` 引发的 SMT `cpuidle POLL` 争抢。  
> 2. **100% 智力与精度无损铁律**：路由专家 `s2b` 严格满足 **`0-ULP` 逐位还原**；预填强制采用与官方全量计算 **100% 数学等价的因果金字塔尾窗 + `Reindex` 候选键填充**；CPU 无损主线采用实测 **`8.50 TFLOP/s`（`0-ULP`）`ds41_hybrid` `BF16` 微核**；全部草稿增强均经 40 层目标模型精确验证（`T=0` 逐位一致，`T>0` 严格追踪草稿分布 $q_i$）。

## 文档导航

- **[11 · `M3` 里程碑实机验证报告与 6 项提审证据包（`M3 VERIFICATION REPORT ✅`）](docs/11-M3-VERIFICATION-REPORT.md)** · **[`M3` 全量脱敏实测 JSON](bench/m3_empirical_results.json)**
- **[10 · `M2` 里程碑实机验证报告与 6 项提审证据包（`M2 PASS ✅`）](docs/10-M2-VERIFICATION-REPORT.md)** · **[`M2` 全量脱敏实测 JSON](bench/m2_empirical_results.json)**
- **[09 · `M1` 里程碑实机验证报告与 6 项提审证据包（`M1 PASS 6/6 ✅`）](docs/09-M1-VERIFICATION-REPORT.md)** · **[`M1` 全量脱敏实测 JSON](bench/m1_empirical_results.json)**
- **[08 · `M1 → M5` 执行 Agent 施工交接与审核门禁规范（`HANDOFF & REVIEW GATES ✅`）](docs/08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md)**
- **[07 · `M0-3` 全量 15 项（`T1–T15`）真机补测完整报告与第 `0` 节终速精确测算（`FULL REPORT ✅`）](docs/07-M0-3-FULL-TEST-REPORT.md)** · **[全量脱敏实测原始总表 JSON](bench/m0_3_empirical_results.json)**
- **[06 · `M0`（含 `M0-3`）裸硅实测摘要、`0-ULP` 门禁认证与终速标定表（`SUMMARY ✅`）](docs/06-M0-EMPIRICAL-RESULTS.md)**
- **[01 · 三项式 CPU 屋顶方程、显存账本（`S=61..63`）、OS/BIOS 与 NVMe-P2P 第三总线](docs/01-ROOFLINE-AND-MEMORY-MAP.md)**
- **[02 · 官方 `890 B/tok` FP4 KV、权重 `0-ULP` 无损编码、金字塔/非对齐快照与草稿无损不变量](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md)**
- **[03 · 五大算子汇编重写规范（`SM120a` 融合大核 + `Zen 4` `ds41_hybrid` `BF16` 微核 + `PCIe ∥ CPU` 预填）](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md)**
- **[04 · 三源无损草稿引擎（`Full-1M SAM` + `REST` 仓库检索 + 会话 N-gram）、动态 DP 建树与网关边界](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md)**
- **[05 · `M0` 算子剖析清单、递进路线（`M0 → M5`）及 Fail-Closed 微秒门禁](docs/05-ROADMAP-AND-VERIFICATION-GATES.md)**

---

## 一、五大核心架构支点（经 `M0-3` 实测裁决校准定稿）

1. **五大算子重写 + OS 方案 `B` 精准除抖（兑现 `M=6` 单步 `28.61 ms → 21.56 ms`、`M=4` 窄步 `18.04 ms`）**  
   - **OS 方案 `B` 零代码除抖（`T14` 实测最优）**：仅在 `112` 个计算逻辑核开启 `performance` 与 `pm_qos_resume_latency_us = 2..10 µs`（精准禁 `C2` `800 µs` 深睡，同时避免全局 `/dev/cpu_dma_latency=0` 迫使空闲核陷入 `96.6% cpuidle POLL` 争抢物理核前端）；
   - **`Op-1` GPU 稠密段单核融合 + `60 MiB` 持久 L2 空窗预取（净省 `-3.954 ms/步`）+ `Op-2` 设备端步间闭环（`2.164 → 1.380 ms`）**：消除每层 `28.7–30.2` 个微核 Launch/排空间隙，利用每层 `gpu_wait_cpu` 空窗将下层 `60 MiB` 稠密权重异步预取入持久 L2（`T6` 实测裁决解码关键路径保持未压缩 `FP8` 与 `BF16 lm_head` 以吃满 `1.02–1.22 TB/s` 硬件带宽）；
   - **`Op-3 + Op-4` Zen 4 `ds41_hybrid` `BF16` 微核（`c_route = 6.58 µs/路由`，`8.50 TFLOP/s`）+ 注意力前 `mHC` 预门控 L3 预装（`T3` 40 层实测 `recall@8..12 = 36.0%–48.5%`，中深层 `60%+`）**：净省 `-2.053 ms/步`；
   - **`Op-5` 原生 `SM120a` MLA + 流式 `MXFP4` 精确 Top-512 Indexer**：`1M` 下 4 层总耗时控制在 `0.392–0.455 ms/步`（`100%` 精确 Top-512）。

2. **裸 `CUcontext` `70.50 GiB` 三级显存池（主干稠密与 `lm_head` 原生未压缩全速访存，稳态驻留 `S=61..63` 热槽）**  
   裸 Driver 实测最大可分配显存达 **`70.50 GiB`**，无需在线 GEMV 解压即可直接容纳未压缩主干非路由分区（`6.41 GiB`）、`BF16 lm_head`（`1.23 GiB`）、3 层草稿模型（`7.39 GiB`）、`890 B/tok` `1M` KV 池与 **`S=61..63` 个常驻频次热槽**；`Huff16`（`-15.94%`）与 `DFloat11`（`-33.29%`）严格退居离线磁盘包体积压缩或非关键路径异步整块解压选配。

3. **100% 强制精确因果金字塔尾窗（`T13` 裁决）+ $M_e^* = 48.5$ 逐冷专家 `PCIe ∥ CPU` 连续分流**  
   - `T13` 实测 `128` 行截断尾窗在 `64K/128K` 下 100% 首词分叉且首 128 词 `ΔNLL` 高达 `+0.119 ~ +0.316`，故解码器 `L20..39` **强制执行精确 `2,541 → 128` 因果金字塔尾窗 + `Reindex` 候选键填充**；
   - 彻底废除多轮增量一刀切全局阈值悬崖（`T12` 实测 `+1K` 纯等 CPU `1.16s`、`+4K` 全量 `121.45 GB` 走 PCIe `2.20s`），按单冷专家跨总线平衡点 **$M_e^* = 48.46\text{ tokens}$** 连续并行分流（`PCIe ∥ CPU`），在 `1M` 下将 `+256 / +1K / +4K / +8K` TTFT 压至 **`0.31s / 0.70s / 1.27s / 1.60s`**（提速 **`1.59× – 2.29×`**）。

4. **三源无损草稿引擎（`Full-1M SAM` + `REST` 仓库检索 + 会话 N-gram）与窄/中宽动态门控（$M^* = 4..8$）**  
   - `T3` 动态命中率（`69.5% @ S=63`）决定了每多验证 1 个候选词的真实边际成本为 `~1.95 ms/词`，故未命中检索长链时严格采用 **`M* = 4..6` 精简树**（杜绝无收益的 `M=16..24` 宽树算力浪费）；
   - 一旦命中 **`Full-1M SAM + REST` 高分长链**（`T9` 实测 `256K` 命中步占比 `94.5%–99.5%`、`1M` Agent 命中步占比 **`83.94%`** 且 $\tau$ 达 **`6.881–7.692`**），自适应扩至 **`M* = 8..10`**，单发吞吐直冲 **`262 – 288 tok/s`**。

5. **含 `c=2 Compressor` 半组残余态的非对齐精确快照 + 100% AOT `O(ΔN)` 增量分词网关 + DSML 即时刷帧**  
   `ds41-asm-server` 将官方分词、SIMD 图像预处理与前缀树 100% AOT 静态编入单二进制，配合 `blake3` 会话前缀缓存（`1M + 256` 网关前置 CPU `<= 3.0 ms`）及非 `128` 对齐 `Compressor` 快照，确保多轮增量 `L20..39` 仅需在新增词与精确金字塔尾窗上计算。

---

## 二、`M0-3` 真机实测标定后的最终性能目标表（100% 官方精度无损）

### 2.1 冷 Prefill 与多轮增量响应目标（100% 精确因果金字塔尾窗，含 `300 W` 功耗墙与 `57.6 GB/s` PCIe 实测约束）

| 评测场景 | 现役实测基线 (`T11/T12`, `128`行近似尾) | **`DS41-ASM` 精确尾窗点估计** | **`DS41-ASM` `[保守, 乐观]` 区间** | 核心兑现路径 |
|---|---:|---:|---:|---|
| **`64K` 冷预填** | `9,465.7 tok/s` (`6.92 s`, 单块精确) | **`10,562.1 tok/s`** (`6.20 s`) | **`[10,012, 11,060] tok/s`** | 连续 12-Slab 环形 DMA + 异步 Engram + 强制精确金字塔尾窗 (`+165 ms`) |
| **`128K` 冷预填** | `11,532.7 tok/s` (`11.37 s`) | **`12,696.5 tok/s`** (`10.32 s`) | **`[12,035, 13,295] tok/s`** | 消除块间暴露 DMA 等待（受 `121.45 GB/块` PCIe 与 `300 W` 墙物理约束） |
| **`512K` / `1M` 冷预填** | `10,956` / `10,563 tok/s` | **`12,338` / `12,042 tok/s`** | **`[11.69K, 12.92K]` / `[11.41K, 12.61K]`** | 连续环形 DMA (`-72%` 暴露等待) + 流式 `MXFP4` 预填 Indexer (`-25%`) |
| **`1M` 多轮追加 `+256` / `+1K`** | `0.487 s` / `1.439 s` | **`0.307 s` / `0.702 s`** | **`[0.28, 0.34] s` / `[0.65, 0.77] s`** | 非对齐 `Compressor` 精确快照 + $M_e^* = 48.5$ `CPU ∥ PCIe` 连续分流 (`1.59× / 2.05×`) |
| **`1M` 多轮追加 `+4K` / `+8K`** | `2.913 s` / `3.147 s` | **`1.273 s` / `1.601 s`** | **`[1.17, 1.40] s` / `[1.47, 1.76] s`** | 消除 `121.45 GB` 全量上卡悬崖，双总线等时消化全部 `384` 触达专家 (`2.29× / 1.97×`) |

### 2.2 `c=1` 超级单发 Decode 标定目标（代入 `T1–T10` + `T14` 全部实测参数）

| 单发评测场景 | 现役实测基线 | 最优宽度 $M^*$ | 标定步耗 $T_{\text{step}}$ | 标定接受长 $\tau$ | **`DS41-ASM` 点估计 (`[保守, 乐观]`)** |
|---|---:|---|---:|---:|---:|
| **裸 `M=6` 线性步 (`128K`)** | `28.67 ms` *(`T2` 固定 `M=6`)* | `M = 6` *(单链)* | **`21.56 ms`** `[19.80, 23.29]` | — | 净省 **`-7.05 ms/步 (-24.6%)`**（`M=4` 窄步 **`18.04 ms`**） |
| **`c=1` 开放散文 (`zh / en`, `128K`)** | `107.4 – 109.4 tok/s` *(`T14`)* | **`M* = 4..6`** | `18.04 – 21.56 ms` | `1.83 – 2.55` | **`118.5 tok/s` (`[109.7, 129.0]`)**<br>*(纯 DSpark 零检索下界 `101.6 tok/s`)* |
| **`c=1` 新写代码 / 数学推理 (`128K`)** | `127.7 – 145.0 tok/s` | **`M* = 6`** *(`6..8`)* | `22.69 ms` | `4.27` | **`188.0 tok/s` (`[173.7, 205.3]`)**<br>*(稳健 **`+30% ~ +47%`**)* |
| **`c=1` 代码改写 / Agent (`256K`)** | `149.2 – 174.1 tok/s` *(`T9 sam64k`)* | **`M* = 8`** | `26.37 ms` | `7.60` *(`T9` 实测)* | **`288.2 tok/s` (`[266.6, 315.3]`)**<br>*(**`+66% ~ +93%`**)* |
| **`c=1` `1M` 通用超长文 (`Full-1M SAM`)** | `86.2 – 102.7 tok/s` | **`M* = 6`** | `22.74 ms` | `3.74` | **`164.3 tok/s` (`[152.4, 179.0]`)**<br>*(**`+60% ~ +91%`**)* |
| **`c=1` `1M` 代码 Agent (`Full-1M SAM+REST`)** | `113.9 tok/s` *(`T9 1M sam64k`)* | **`M* = 8`** | `27.00 ms` | `7.08` *(`T9` 实测)* | **`262.5 tok/s` (`[243.2, 287.4]`)**<br>*(**`2.30× / +130%`**)* |

---

## 三、全系统架构图

```mermaid
flowchart TD
    subgraph L0["Layer 0: OS 方案 B 精准除抖与硬件底座 (T14 实测最优)"]
        B1["112 计算核 performance + pm_qos=2..10us 禁 C2 (16 I/O 核保留 schedutil, 零 cpuidle POLL SMT 争抢)"]
        B2["BIOS: APBDIS=1 + 关 DF C-states + [可选维护窗] Above-4G & 64G Resizable BAR"]
    end

    subgraph L1["Layer 1: 纯 Rust 官方标准网关与双源后缀检索层 (ds41-asm-server)"]
        R1["100% AOT 官方分词/视觉编码 + blake3 O(dN) 增量分词 (<=3ms) + DSML 参数闭合即时刷出 tool_use SSE"]
        R2["主机 REST 双语料后缀索引 (用户代码仓 + 历史输出, T9 1M 实测命中率 83.94%) + 会话 N-gram 先验"]
        R3["1M 前缀表 (248-bit 宽哨兵) + 非 128 对齐精确快照 (含 c=2 Compressor 半组残余态)"]
    end

    subgraph L2["Layer 2: C++20 裸硅控制面、70.50 GiB 显存池与双总线连续分流 (libds41_asm.so)"]
        C1["70.50 GiB 裸 CUcontext 显存池: 未压缩 FP8 稠密 + BF16 lm_head (1.02-1.22 TB/s) + S=61..63 常驻热槽"]
        C2["100% 强制精确金字塔尾窗 (2541->128 + Reindex, 0.000 dNLL) + 多轮增量按 Me*=48.5 PCIe || CPU 连续分流"]
        C3["12-Slab 连续环形锁页 DMA (57.6 GB/s, 消除分块边界暴露等待) + W-TinyLFU (ds=4) 后台零阻塞换槽"]
    end

    subgraph L3["Layer 3: 五大算子汇编重写的异构双总线计算层"]
        G1["SM120a 融合大核: 60 MiB 持久 L2 在 gpu_wait_cpu 空窗预取下层稠密 (-3.95ms) + 设备端草稿闭环 (1.38ms)<br/>原生 m16n8k64 MXFP4 32 头流式精确 Top-512 Indexer (1M 仅 0.39-0.46ms)<br/>82MB Full-1M SAM + REST 门控动态树宽 (散文/代码 M*=4..6, 命中长链 M*=8..10) + 校准 ConfidenceHead"]
        P1["双路 Zen 4 8-NUMA ds41_hybrid 纯 BF16 0-ULP 微核 (8.50 TFLOP/s, c_route=6.58us/路由)<br/>512b L1D 查表 + <=16 ZMM 零栈溢出单次解包复用 + 注意力前 mHC 预门控 L3 预装 (recall@12 48.5%->63.5%)"]
    end

    subgraph L4["Layer 4: 5.72G 内存 Scale 与双 NVMe 直通存储层"]
        S1["5.72 GiB Engram Scale 常驻 THP + 2x Optane 4-Ring io_uring READ_FIXED (实测 159.5K IOPS / 62us)"]
        S2["16 GiB DDR5 ZKV1 + 4x PCIe 5.0 NVMe (100G KV 池 + XFW2-s2b 0-ULP 专家权重源)"]
    end

    L0 --> L1 --> L2 --> L3
    R2 -.->|"高分后缀候选注入"| G1
    G1 <-->|"ld.acquire.sys / 3.5us 同步"| P1
    L2 <--> L4
```

---

## 四、目标工程目录结构

```text
DS41-ASM/
├── CMakeLists.txt                       # 编译 libds41_asm.so (-gencode arch=compute_120a,code=sm_120a + Zen 4 AVX-512)
├── Cargo.toml                           # 编译 ds41-asm-server (100% AOT 直链官方分词与图像编码)
├── tools/
│   ├── m0_sys_bios_and_rebar_ab.sh      # M0/T14 零代码 A/B: 112 核 pm_qos=10 禁 C2 vs 全局 dma_latency turbostat 审计
│   ├── m0_nsys_perf_op_audit.py         # M0/T1/T11 算子剖析: nsys CUDA Graph 节点带宽拆解与冷预填时间线审计
│   ├── m0_roofline_trace_sim.py         # M0/T3/T4 W-TinyLFU 动态命中率、高斯 E[max] 步耗与 Me*=48.5 分流求解器
│   ├── m0_1m_step_profiler.py           # M0/T2/T9 固定验证宽度 T_step[M][ctx] 矩阵与 Full-1M SAM+REST 会话回放
│   └── calibrate_confidence_and_probe.py# T8 ConfidenceHead 十分位校准与 T3 40 层注意力前 mHC 预门控评估
├── include/
│   └── ds41_asm_abi.h                   # 零拷贝 C ABI (支持 REST 外部候选注入与非对齐 Compressor 快照)
├── csrc/
│   ├── vram_c1_1m_layout.cpp            # 70.50 GiB 裸 CUcontext 显存池 (S=61..63 未压缩全速档) + 112 核 pm_qos 控制
│   ├── weights_codec_0ulp.cpp           # s2b 路由专家 0-ULP 解包与离线归档编解码校验
│   ├── prefill_dualbus_pyramid.cpp      # 精确 2541->128 因果金字塔尾窗 + 多轮增量按 Me*=48.5 PCIe || CPU 连续分流
│   ├── engine_zen4.cpp                  # ds41_hybrid BF16 零溢出微核 (8.50 TFLOP/s) + 注意力前 mHC 预门控 L3 预装
│   ├── stage_dma_and_nvme_p2p.cpp       # 12-Slab 连续环形锁页 DMA + W-TinyLFU (ds=4) 后台自适应换槽
│   ├── optane_engram_uring.cpp          # 5.72G 内存 Scale 查表 + 双傲腾 4-Ring io_uring READ_FIXED
│   └── tiered_kvstore_uring.cpp         # ZKV1/NVMe + 含 c=2 Compressor 半组残余状态的非 128 对齐精确快照
├── kernels_sm120/
│   ├── megakernel_decode_sm120.cu       # 稠密段融合核 + 60 MiB 持久 L2 在 gpu_wait_cpu 空窗预取下层未压缩 FP8
│   ├── k1_mhc_norm_mxfp8.cu             # 批不变 mHC 20 轮 Sinkhorn + RMSNorm + A7 MXFP8 量化
│   ├── k2_fp4_mla_stream_topk.cu        # SM120a 原生 MLA + 32 头 m16n8k64 MXFP4 流式精确 Top-512 Indexer
│   ├── k3_invrope_woa_wob_post.cu       # FP64->FP32 1M InvRoPE + wo_a -> wo_b + mHC_post
│   ├── k5_moe_m16n8k32_and_ebd.cu       # 分组热专家 MoE (L2::evict_first + 直解 s2b) + 3-limb EBD 确定性校验核
│   └── k6_tridraft_funnel_specinfer.cu  # Full-1M SAM + REST 门控动态建树 (M*=4..8) + 精确 q_i 追踪 SpecInfer
├── rust_gateway/                        # AOT 分词 + REST 代码仓后缀索引 + DSML 即时刷帧 + 32层 ViT
└── tests/                               # 全权重 0-ULP 对拍、T13 金字塔精确尾窗对拍、五大算子微秒门禁
```

---

## 五、跨机型迁移标定与必测检查项（`Hardware Porting & Calibration Checklist`）

`DS41-ASM` 是针对目标基准工作站（**单卡 `SM120a` `72 GB GDDR7` PCIe 5.0 x16 + 双路 `Zen 4` 64 核 `8-NUMA` `DDR5-4800` + 双傲腾 + `4× PCIe 5.0 NVMe`**）专器专铸的裸硅引擎，所有分流与调度常数均直接锁定为该硬件的实测物理最优值（零运行期探测开销）。若将其迁移至其他硬件配比的机型，需按以下 **5 项硬件参数重标定并执行对应验证点**：

1. **重标定单冷专家双总线平衡点 $M_e^*$（防止 `1K–8K` 预填速度凹坑）**
   - **标定公式**：$M_e^* = (t_{\text{PCIe}} - t_{\text{mem}}) / c_{\text{route}}$，其中 $t_{\text{PCIe}}$ 为单冷专家（`18.89 MiB`）锁页 H2D 传输耗时（PCIe 5.0 x16 `56.5 GB/s` 实测为 `350.6 µs`；若掉入 PCIe 4.0 x16 `~26 GB/s` 则升至 `~760 µs`），$t_{\text{mem}}$ 与 $c_{\text{route}}$ 为全主机 DDR5 读取 1 个冷专家与每条路由的 CPU 微核耗时（基准机 8-NUMA 为 `31.83 µs` 与 `6.58 µs`，故静态锁定 `DS41_ME_STAR_CROSSOVER_DEFAULT = 48.46`）。
   - **迁移注意点与测试点**：若迁往**更高内存通道/频率的强 CPU 机型**或 **PCIe 4.0 / 跨 Socket 降速机型**，CPU 消化冷专家更快而 PCIe 变慢，$M_e^*$ 会显著上移（例如 `t_mem = 18 µs, c_route = 4.5 µs` 且走 PCIe 4.0 时，$M_e^* \approx 165$），需在 `ds41_dualbus_plan_layer_split`（`me_star_override`）同步上调；随后扫描 `256 → 512 → 768 → 1024 → 1536 → 2048 → 3072 → 4096 → 8192` 的冷预填与增量预填，确认 **`TTFT` 与有效吞吐率 `tok/s = ΔN / TTFT` 均严格单调递增（`1K–4K` 区间无速度凹坑）**，并核查 PCIe 链路协商速率是否跑满 `Gen5 x16`（`~55–57.6 GB/s`）。

2. **核对 GPU 架构指令集靶向与持久 L2 硬上限**
   - **迁移注意点**：`CMakeLists.txt` 默认靶向 Blackwell 工作站 `-gencode=arch=compute_120a,code=sm_120a`（启用原生 `mma.sync.aligned.kind::mxf4...m16n8k64` 与 `cvt.rn.satfinite.e2m1x2.f32`）；迁往数据中心 Blackwell（`sm_100a`）需切换对应 `a` 后缀架构宏（非 `sm_120a/sm_100a` 架构无法直接编译原生 `MXFP4` PTX 核）。
   - **测试点**：运行 `test_m1_vram_layout` 与 `test_m1_k2_indexer`，确认驱动上报的 `persistingL2CacheMaxSize` 被动态 clamp（基准机为 `60.0 MiB`）且 `A2/A3` 量化与 `Top-512` 重合率保持 `100.0%`。

3. **按实际显存容量重配常驻热槽数 $S$ 与解码最优树宽 $M^*$**
   - **迁移注意点**：`72 GB` 卡在裸 `CUcontext`（`~70.5–70.8 GiB` 可用）下容纳未压缩稠密权重 + `1M` KV + **`S = 61..63` 热槽/层**（命中率 `~69.5%`，每候选词边际成本 `~1.95 ms`，对应未命中长链时最优树宽 $M^* = 4..6$）。若迁往 `96 GB` 卡，可将多出的 `~24 GiB` 直接扩充至 **`S ≈ 92..95` 热槽/层**（减少冷专家回退并降低边际词成本，可适当放宽 $M^*$）；若显存 `< 72 GB` 则不支持未裁剪 `1M + S>=58` 档位。
   - **测试点**：压测全程验证 `hot_slot_vmm_evictions == 0` 且裸上下文余量 `>= 1.5 GiB`。

4. **按主机 NUMA 拓扑、CPU 微架构与物理内存重配线程绑核与锁页上限**
   - **迁移注意点**：CPU 微核要求支持 **`AVX-512 BF16` + `AVX-512 VBMI`**（`Zen 4 / Zen 5` 或支持同指令集的服务器 CPU）；若主机并非 `8-NUMA`（如单路 `4-NUMA` 或双路 `2-NUMA`），需按 `numactl -H` 重新导出对应分片数的 `XFW2-s2b` 权重池，并将 OS 方案 `B` 的计算核掩码（`performance + pm_qos_resume_latency_us = 2..10 µs`）与网卡/NVMe 中断所在的 I/O 核（保留 `schedutil`）按实际物理核拓扑重新划分（**严禁开启全局 `/dev/cpu_dma_latency = 0`**）；同时按主机总内存调整锁页池上限（基准机 `VmLck <= 22.0 GiB`）。
   - **测试点**：运行 `turbostat` 确认空闲 I/O 核不陷入 `cpuidle POLL`，且满载压测前后 `/proc/meminfo` 中 `HugePages_Total == 0`、`SwapFree` 差值 `== 0 B`，退出后全核 100% 恢复 `schedutil + n/a`。

5. **核验双层存储（Engram 随机读介质 & 分层 KV NVMe）IOPS 与暴露等待**
   - **迁移注意点**：基准机使用双傲腾 `P5800X`（`4-Ring QD=256 io_uring READ_FIXED`，实测 `1.125M IOPS`）承载 `L1 + L14` Engram 权重（`5.72 GiB` Scale 常驻 THP 内存）。若目标机仅有普通 TLC/QLC NVMe SSD（4KB 随机读延迟高于傲腾），需将 `QD` 调至盘片甜点并在主机内存充足时启用 Engram 高频行 RAM 缓存。
   - **测试点**：运行 `test_m1_optane_engram`，验证 `L1 + L14` `O_RDONLY | O_DIRECT` 读出 `memcmp == 0`，且在 `150 ms` 前置计算窗口遮蔽后的暴露 I/O 等待时间接近 `0 ms`。

---

## 六、开源许可

本项目采用 [Apache-2.0 License](LICENSE) 开源。
