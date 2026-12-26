# DS41-ASM ⚡

**简体中文** | [English](README_EN.md)

**DS41-ASM**（*DeepSeek-V4.1-Flash Assembly & Bare-Metal `1M` Super Single-Stream Engine*）是面向 **单卡 NVIDIA Blackwell 工作站 GPU（`SM120a`，`72 GB GDDR7`）+ 双路 Zen 4 `AVX-512` 8-NUMA 主机内存 + 双级 NVMe（2× Optane + 4× PCIe 5.0 SSD）** 专器专铸的 **`c=1 · 1M` 专属汇编级混合裸硅超级单发引擎**。

稳态推理关键计算路径由自定义 `SM120a` PTX 融合大核与双路 Zen 4 `AVX-512` `8-NUMA` 微核引擎（`libds41_asm.so`）跨 GPU GDDR7、主机 DDR5、傲腾 `io_uring` 与 `4× PCIe 5.0 NVMe` 协同驱动 [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)（`0-ULP` 权重无损还原 + 精确因果金字塔尾窗）；当前 `M1–M4` 端到端运行于过渡原生宿主服务层，零分配纯 Rust HTTP/SSE 增量网关（`ds41-asm-server`）与脱离 Python 导图器的独立裸运行时定于 `M5` 收口交付。

当前里程碑：**`M4a` 核心架构与 `v0.6.0` 配对吞吐 A/B `PASS` · 步间 `3L DSpark` 屋顶重标定闭环 · `M4b`（三源无损草稿）启动就绪** · [M4a 验证报告](docs/12-M4A-VERIFICATION-REPORT.md) · [M4a 实测 JSON](bench/m4a_empirical_results.json) · [系统架构](#️-系统架构与五大核心支点) · [编译与验证](#-编译与验证) · [仓库架构](#-仓库目录架构) · [跨机型迁移指南](#-跨机型迁移与硬件重标定指南) · [文档导航](#-文档导航)

---

## ✨ 核心特性

- **100% 智力无损与三级确定性精度契约（`0-ULP` 权重还原 + 显式区分 `M=1` / `M>1` 归约）：** `s2b` 路由专家严格按位还原（`0-ULP`）；`L20..39` 强制执行 `2,541 → 128` 精确因果金字塔尾窗与 `Reindex` 候选键填充（`|ΔNLL| = 4.41e-5`，根除 `T13` 证实的 `128` 行截断尾窗首词发散）；官方 `copy_test (c=1, T=0)` 实测 **`0/8` 错误块**。严格区分三级精度与确定性模式：**① `M=1` `100%` 逐位确定性（`0.00e+00` logprob 差，跨进程 `SHA-256` 恒等，实测 `70.44–77.81 tok/s`，相对快速投机有效延迟 `+35.1%..+49.2%` `ms/tok`）**；**② `M>1` 生产快速核（`atomicAdd` 高并发归约，`copy_test 0/8` 语义无损）**；**③ `M>1` `W4A16TopKSumKernel` 确定性顺序归约审计核（实测单步耗时 `-1.52%..-2.23%`，零步耗惩罚）**。
- **原生 `SM120a` PTX 融合核与 `25.8 µs` 零轮询步间同步：** `nsys` 图节点级审计确认预填与解码全程 `0` 次旧版 `DSAFusedIndexerKernel` 启动——100% 替换为 `32` 头 `m16n8k64` `MXFP4` 流式精确 `Top-512` 索引核 + 单 CTA 融合基数选择核（`1.83 µs`，每步 `-15` launches），配合 `60 MiB` 持久 L2 空窗预取（`Op-1 = 5.456 ms`）、硬件 `cuStreamWriteValue32_v2` + Zen 4 `MONITORX / MWAITX (C0)` 零锁步间等待（宿主图间空隙从 **`737.0 µs` 压至 `25.8 µs`**，净省 **`-711.2 µs`**），以及 `3L DSpark` `E=128` `MoETinyDecode` + `64-CTA` 融合路由（实测校核 `1.104 ms BF16 lm_head + 3L DSpark E=128 路由 MoE/Markov` 步间 GDDR7 带宽物理下限为 **`2.25–2.45 ms`**）。
- **双总线异构 MoE（`PCIe 5.0 ∥ 8-NUMA Zen 4`）与 `M4b` 显存留白：** 裸 `CUcontext` 常驻未压缩 FP8 稠密权重、BF16 `lm_head`、`1.22M+` `890 B/tok` FP4 KV 池与全 40 层均匀 **`S=63` 个热专家槽**（`0` VMM 驱逐，同时在 `72 GB` 卡上预留 **`1.284–1.288 GiB` 空闲显存** 供 `M4b` 装入 `82 MiB Full-1M SAM + M=8` 图集）；冷路由运行于 L3 常驻 **`8.52 TFLOP/s`**（`8.31 µs/route`，冷 DDR5 三项式回归斜率 **`c_route = 6.58 µs/route`**）`AVX-512 BF16` 微核（112 计算核物理隔离于 16 个宿主 I/O SMT 核），`<16K` 预填在 **$M_e^* = 48.46\text{ tokens}$** 交点处按全 40 层 `5-Tile` 在线 `cold_counts` Top-K 连续分流。
- **非 `128` 奇数位逐位精确快照与 `50K+ / 6K+` 步连续零 Swap 长稳：** `16 GiB DDR5 ZKV1` + `100 GiB 4×NVMe io_uring O_DIRECT`（读取 `16.50–17.06 GB/s`，内置根分区 `/` 拒写护栏）保存 `L2/8/14` `c=2 Compressor` 半组残差与 `40+3` 层 SWA 环状态——`M=1` 下奇数位（`505 / 1027 / 2053`）恢复续写 **`1024/1024` token 逐位一致（`0.00e+00` logprob 差）**，`M=4 / M=6` 投机解码下 **`6/6` 精确命中奇数快照且接受率 $\tau$ 零坍塌**；单 PID 连续 **`51,089` 步（`M3.2`）与 `6,182` 步（`M4a`，`13/13 PASS`，`p50` 漂移 `-0.39%`，`0 B` Swap，`0.0 MiB` 显存漂移）**。
- **统一 `42` 图核心 `M1` 冷预填恢复、`1M` 增量与同配置 `v0.6.0` 配对净提速：** 导图期 `ScratchPool` 虚拟解绑回收 `~4.6 GiB` 显存，使统一 `42` 图核心冷预填在 **`64K (11,740) / 128K (12,195) / 512K (11,887 tok/s)`** 全面重回 `M1` 硬门禁（`34 vs 30` Slabs 掉速 `< 0.52%`；`1M` 独立新进程冷测归入 `M4b` 补齐）；`128K` 同语料 **100% 同配置（`recall=ON`）** 配对 A/B 击败现役 `v0.6.0`（散文 **`101.67 vs 95.25 tok/s (+6.74%)`**、代码 **`131.34 vs 120.19 tok/s (+9.28%)`**；`M4a` 内部关 `recall` 消融为 `105.11 / 141.30 tok/s`）；`<16K` 短冷（`488 → 1,840 ms`）与 `1M` 增量（`597 → 2,313 ms`）保持**双 `10/10` 严格双单调**，其中 **`+1024 (951 ms) / +4096 (1,825 ms) / +8192 (2,313 ms)` 三档过重标定门禁**（`+256` GPU `574.4 ms > 568.2 ms` 未过线）。

---

## 📊 实测性能与终局目标

测试平台为参考单卡工作站（`1× RTX PRO 5000 Blackwell 72 GB SM120a` @ `300 W`、`2× 32 核 Zen 4 8-NUMA DDR5-4800`、`2× Optane P5800X`、`4× PCIe 5.0 NVMe`、CUDA 13.2 `sm_120a`、OS 方案 B）。全部数据均为真机实测（`"synthetic": false`）。

### 已验收里程碑实测结果（`M0` → `M4a`，零星号严格判定）

| 测试项 / 门禁 | 真机实测值 | 门禁 / 对照基准 | 状态 |
| :--- | ---: | ---: | :---: |
| **`128K` 同语料同配置对现役 `v0.6.0` 配对净吞吐 A/B** | **散文 `101.67` (`+6.74%`) / 代码 `131.34 tok/s` (`+9.28%`)**<br>*(注：内部关 `recall` 消融为 `105.11 / 141.30 tok/s`，非同配置对比)* | 现役 `v0.6.0` 同配置 `recall=ON` `95.25 / 120.19 tok/s` (`128K`, `T=0`, 6×2 段) | PASS |
| **`nsys` 宿主图间空隙消除 (`MONITORX/MWAITX`)** | **`host_inter_graph_gap = 25.8 µs`** (`-711.2 µs`) | 旧 `737.0 µs`；`0` 旧版 Indexer/Combine，`k2` 单 CTA `1.83 µs` (`8/8`) | PASS |
| **统一 `42` 图 `128K` 稳态解码单步 (`>=2,100` 步 6 段)** | **`M=6`: `23.214 / 23.239 ms`** · **`M=4`: `19.959 / 19.995 ms`** | `M=6 <= 23.29 ms` (`PASS`)；`M=4 > 19.45 ms` (`TopKSum 19.692 ms`，`Op-2` ~125 微核待 `M4b` 入图融合) | `M=6` PASS / `M=4` FAIL (`M4b`) |
| **确定性模式分级延迟代价 (`M=1` vs `M>1` `TopKSum`)** | **`M=1` `0.00e+00`: `+35.1%..+49.2%` `ms/tok`** (`70.4–77.8 tok/s`) | `M=4/6` `W4A16TopKSum` 顺序归约 **`19.692 / 22.696 ms` (`-1.5%..-2.2%`, `M4b` 转正默认)** | PASS |
| **统一 `42` 图核心冷预填 (`34 vs 30` Slabs, `cached=0`)** | **`11,740 / 12,195 / 11,887 tok/s`** (`1M` 同进程 `11,144` 触发换出) | `64K >= 10.01K`, `128K >= 12.03K`, `512K >= 11.69K` 重回 `M1`；`1M` 需新进程独立重测 (`M4b`) | `64K–512K` PASS / `1M` RETEST |
| **`<16K` `5-Tile` 与 `1M` 增量扫描 (`256..8192` 全 10 桶)** | **短冷 `488 → 1,840 ms`** · **`1M` 增量 `597 → 2,313 ms`** | **双 `10/10` 双单调**；**`+1K (951) / +4K (1,825) / +8K (2,313 ms)` 过线**；`+256` GPU `574.4 > 568.2 ms` | 3/4 PASS (`+256` FAIL `+6.2ms`) |
| **`SM120a` `Op-1` 40 层稠密大核 & `Op-2` 步间标定** | **`Op-1`: `5.456 ms`** · **独立骨架 `Op-2`: `1.570 ms`** | 完整步间实测 `3.30 ms` vs GDDR7 屋顶 `2.25–2.45 ms`（约 `0.9 ms` Triton 微核余量待 `M4b` 融合） | PASS |
| **`SM120a` `k2` `1M` 4 层精确 `Top-512` 索引核** | **`0.349 ms` (`M=6`)** · **`0.452 ms` (`M=8`)** | `<= 0.50 ms` (`A2/A3 memcmp == 0`, 单 CTA 选择 `3072/3072` 精确) | PASS |
| **Zen 4 `8-NUMA` `ds41_hybrid` `0-ULP` 微核** | **L3 `8.52 TFLOP/s` (`8.31 µs/route`)** · **DDR5 `c_route = 6.58 µs`** | `0-ULP` 逐位对齐，`ASan+UBSan` 零告警，112 核零 SMT 宿主争抢 | PASS |
| **傲腾 `4-Ring io_uring` Engram (`L1 + L14`)** | **`1.125M IOPS`** · **`0.000 ms` 暴露等待** | `memcmp == 0` (`5.72 GiB` 内存缩放表常驻) | PASS |
| **分层 `1M` KV (`16G ZKV1` + `100G 4×NVMe`)** | **ZKV1 `73.6 / 95.9 ms`** · **NVMe `16.50–17.06 GB/s`** | `memcmp == 0`，根分区 `/` Fail-Closed 拒写护栏 | PASS |
| **单 PID `51,089` 步 (`M3.2`) 与 `6,182` 步 (`M4a`) 长稳** | **`116.36` / `115.51 tok/s`** · **`0 B` Swap** · **`0.0 MiB` 漂移** | `M4a` `6,182` 步 `13/13 PASS` (`p50` 漂移 `-0.39%`, `242,433` 次 CPU MoE `0` 超时) | PASS |
| **非 `128` 奇数位快照 (`M=1` & `M=4/M=6` MTP)** | **`M=1`: `1024/1024` (`0.00e+00`)** · **`M=4/6`: `6/6` 命中** | `505 / 1027 / 2053`，$\tau$ 零坍塌 (`0.93×–1.02×` 首 32 步，`prefill1` + `resume1`) | PASS |
| **官方 `copy_test` (`c=1, T=0`) 与冷启动 `EBD`** | **`0 / 8` 错误块** · **`2/2` 冷启动 `SHA-256` 一致** | 无损贪婪生成 + 跨进程确定性 (`4ff3514ba9c672ab...`) | PASS |
| **资源红线、`M4b` 显存留白与出厂恢复** | **空闲显存 `1.284–1.288 GiB`** · **`VmLck 18.35–20.59 GiB <= 22 GiB`** | `0` VMM 驱逐，`HugePages=0`，`Swap=0`，收尾 GPU `2.0 MiB`、`128/128` 核 `schedutil + n/a` | PASS |

### 终局标定目标（`M0-3` 与 `M3.2` `nsys` 物理重标定 → `M4a → M4b → M5` 收口）

| 负载场景（`c=1`，100% 精确金字塔 & `0-ULP`） | 现役基线 (`T2/T9/T11/T12`) | `DS41-ASM` 标定目标（`硬门禁`） | 核心机制与收口阶段 |
| :--- | ---: | ---: | :--- |
| **`64K` / `128K` 冷启动预填** | `9,466` / `11,533 tok/s` | **`10,562` (`>= 10.01K`)** / **`12,697` (`>= 12.03K`)** | 连续环锁页 DMA (`57.4 GB/s`) + 回收导图显存 (`M4a` 恢复 `M1` 吞吐) |
| **`512K` / `1M` 冷启动预填** | `10,956` / `10,563 tok/s` | **`12,338` (`>= 11.69K`)** / **`12,042` (`>= 11.41K`)** | 连续环 DMA + 原生 `SM120a` `k2` + 全 40 层 `5-Tile` 精确尾窗 (`M4a`) |
| **`1M` 多轮增量 `+256` / `+1K` TTFT (`M3.2` 重标定)** | `0.487 s` *(c128)* / `1.439 s` | **`0.526 s` (`<= 0.568 s`)** / **`0.944 s` (`<= 1.020 s`)** | 精确 `2,541→128` 金字塔 + 在线 `cold_counts` Top-K + `<=3 ms` Rust `O(ΔN)` (`M4a/M5`) |
| **`1M` 多轮增量 `+4K` / `+8K` TTFT (`M3.2` 重标定)** | `2.913 s` / `3.147 s` | **`1.778 s` (`<= 1.920 s`)** / **`2.644 s` (`<= 2.855 s`)** | `5-Tile` 在线 Top-K (`64.5–72.8 GB` vs 旧 `121.45 GB` 悬崖) + `O(ΔN)` 网关 (`M4a/M5`) |
| **`128K` 固定宽度单步 (`M=4` / `M=6`)** | `24.21 ms` / `28.67 ms` | **`18.04 ms` (`<= 19.45 ms`)** / **`21.56 ms` (`<= 23.29 ms`)** | `Op-1..5` 原生算子 + 图内草稿/采样压缩与零轮询步间同步 (`M4a`) |
| **`c=1` 开放散文 (`zh/en`, `128K`, $M^*=4..6$)** | `107.4–109.4 tok/s` | **`118.5 tok/s` (`>= 109.7 tok/s`)** | `51,089` 步持续实测 **`116.4 tok/s`**（峰值 `121.3 tok/s`）；图内步间收口 (`M4a/M4b`) |
| **`c=1` 新写代码 / 数学 (`128K`, $M^*=6$)** | `127.7–145.0 tok/s` | **`188.0 tok/s` (`>= 173.7 tok/s`)** | `22.69 ms` 紧致单步 + 三源草稿 $\tau = 4.27$ (`M4b`) |
| **`c=1` 仓库改写 / Agent (`256K` / `1M`, $M^*=8$)** | `149.2` / `113.9 tok/s` | **`288.2` (`>= 266.6`)** / **`262.5 tok/s` (`>= 243.2`)** | `Full-1M SAM + REST`（`T9` 实测 `1M` 命中率 `83.94%`，$\tau = 6.88–7.60$，`M4b`） |

[M4a 完整验证报告](docs/12-M4A-VERIFICATION-REPORT.md) · [M3 / M3.2 验证报告](docs/11-M3-VERIFICATION-REPORT.md) · [M2 验证报告](docs/10-M2-VERIFICATION-REPORT.md) · [M1 验证报告](docs/09-M1-VERIFICATION-REPORT.md) · [M0-3 15 项真机标定总表](docs/07-M0-3-FULL-TEST-REPORT.md)

---

## 🚀 编译与验证

环境依赖：**CUDA 13.2+**（支持 `sm_120a`）、**CMake 3.24+**、支持 `-march=znver4`（`AVX-512 BF16 + VBMI`）的 **C++20** 编译器、`libnuma` 与 `liburing`。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16

# 1. SM120a K2 PTX 字节对拍 (17.04M A2 + 16.78M A3 memcmp==0) 与 1M 4 层 Top-512 延迟门禁
./build/test_m1_k2_indexer

# 2. 真实权重 40 层 SM120a Op-1 稠密融合核 + 3 层 DSpark Op-2 步间延迟审计
./build/test_m2_sm120_megakernel \
  --model-dir /path/to/DeepSeek-V4.1-Flash \
  --draft-dir /path/to/DeepSeek-V4.1-Flash-draft

# 3. 根分区 ('/') 拒写护栏、16G ZKV1 + 100G 4xNVMe 1M memcmp==0 与奇数非 128 对齐精确快照校验
./build/test_m3_tiered_kv_and_snapshot \
  --nvme-dir /mnt/nvme0/kv --nvme-dir /mnt/nvme1/kv \
  --nvme-dir /mnt/nvme2/kv --nvme-dir /mnt/nvme3/kv

# 4. 真实 8-NUMA XFW2-s2b M_e*=48.46 256..8192 双总线扫描、W-TinyLFU (0 驱逐) 与 10x EBD 确定性
./build/test_m3_dualbus_and_ebd --s2b-manifest /path/to/s2b_pool/manifest.json

# 5. M4a 单 CTA k2 基数选择 (3072/3072)、DSpark E=128 融合路由、cuStreamWriteValue32 + Zen 4 MWAITX 零锁等待与 AVX-512 O(dN) 校验
./build/test_m4a_bare_runtime
```

---

## 🏛️ 系统架构与五大核心支点

### 五大实测校准架构支点

1. **五大原生算子重写 + `MONITORX/MWAITX` 零锁步间同步 + OS 方案 `B` 精准除抖**
   - **OS 方案 `B`（`T14` 实测最优）与严格核隔离**：仅在 `112` 个计算逻辑核（`[base+0..7, 64+base+0..5]`）开启 `performance` 调速器与 `pm_qos_resume_latency_us = 2..10 µs`（阻断 `C2` `800 µs` 深睡），将宿主 I/O 与运行时线程严格绑在 `16` 个独立 SMT 核（`[64+base+6, 64+base+7]`，`schedutil`），并采用硬件 `cuStreamWriteValue32_v2` + Zen 4 `MONITORX / MWAITX (C0)` 消除 `cuEventQuery` 互斥锁争抢，将宿主图间空隙从 **`737.0 µs` 压至 `25.8 µs`**；
   - **`Op-1` 稠密融合大核 + `60 MiB` 持久 L2 空窗预取（`5.456 ms`）与 `Op-2` 设备闭环步间（GDDR7 物理屋顶 `2.25–2.45 ms`）**：消除每层 `~29` 次微核启动，利用 `gpu_wait_cpu` 窗口将下一层未压缩 `FP8` 权重（`wqa_wkva + wq_b + wo_a = 78.5 MiB`）预取入持久+普通 L2；步间由未压缩 `BF16 lm_head`（`1.104 ms` @ `1.14 TB/s`）与 `3L DSpark` `E=128` `MoETinyDecode` + `64-CTA` 融合路由 + `NVFP4` 草稿/Markov 头闭环驱动（`M4a` `nsys` 实测校准 `3L DSpark` 激活 `7..9` 路由专家时的 GDDR7 带宽下限为 `2.25–2.45 ms`）；
   - **`Op-3 + Op-4` Zen 4 `ds41_hybrid` `BF16` `0-ULP` 微核（L3 `8.52 TFLOP/s` [`8.31 µs/route`]，冷 DDR5 回归斜率 `c_route = 6.58 µs/route`）+ 注意力前 `mHC` Pre-Gate L3 预装（`T3` 40 层平均 `recall@8..12 = 36.0%–48.5%`，深层 `60%+`）**；
   - **`Op-5` 原生 `SM120a` MLA + 流式 `MXFP4` 精确 `Top-512` 索引核（`k2`）**：`1M` 下 4 层合计仅 `0.349–0.452 ms`（`100%` 精确 `Top-512`）。
2. **裸 `CUcontext` `70.50 GiB` 三层静态显存池（常驻 `S=61..63` 热槽，`0` VMM 驱逐）**
   `72 GB` 显卡在裸 CUDA Driver 上下文下可静态规划 **`70.50 GiB`** 显存——直接装下未压缩主干非路由权重（`6.41 GiB`）、未压缩 `BF16 lm_head`（`1.23 GiB`）、3 层草稿模型权重（`7.39 GiB`）、`890 B/tok` `1M` FP4 KV 页池，以及每层 **`S=61..63` 个常驻热专家槽**，运行期零 `cuMemUnmap` 抖动。
3. **强制精确 `2,541 → 128` 因果金字塔尾窗（`T13`）+ $M_e^* = 48.46$ 按冷专家粒度 `PCIe ∥ CPU` 连续分流**
   - `T13` 在 `20/20` 真实样本上证实 `128` 行截断尾窗在第 `1` 个生成词即发散（`ΔNLL = +0.119 ~ +0.316`），因此强制启用与全量计算数学等价的 `L20..39` `2,541 → 128` 因果金字塔尾窗与 `Reindex` 候选键填充；
   - 废除 `2,048` token 全局一刀切 Stage-DMA 阈值，在 `256..8192` 全 10 个细粒度桶上按在线 `cold_counts` Top-K 与 **$M_e^* = 48.46\text{ tokens}$** 交点平滑切分 `PCIe ∥ CPU` 负载，彻底消除 `1K–4K` 吞吐凹坑。
4. **三源无损草稿引擎（`Full-1M SAM` + `REST` 仓库双语料后缀库 + 会话 N-gram）与动态树宽（$M^* = 4..10$）**
   - 在 `S=63` 动态 `W-TinyLFU` `~69.5%–71.7%` 命中率下，每增加 1 个投机候选词的边际步耗约 `1.95 ms`；无高分检索命中时锁死窄树 **`M* = 4..6`** 避开双路 CPU 算力墙，仅当 `82 MiB` 显存 `Full-1M SAM` 或 `REST` 命中高置信长链时动态扩至 **`M* = 8..10`**（`T9` 实测 `1M` 命中步占比 `83.94%`，$\tau = 6.88–7.69$）。
5. **非 `128` 奇数位 `Compressor` 精确快照 + `O(ΔN)` 纯 Rust AOT 网关 + `<｜DSML｜>` 即时工具流**
   在任意非 `128` 对齐边界精确捕获 `L2/8/14` `c=2 Compressor` 半组残差及 `L20..39` 滑窗环指针，配合 `blake3` 前缀缓存、`248-bit` 图像哈希哨兵与 RFC-8259 快速扫描（`1M` 解析 `<= 3 ms`）。

```mermaid
flowchart TD
    subgraph L0["第 0 层：OS 方案 B 精准除抖与硬件底座 (T14 实测闭环)"]
        B1["112 计算核: performance + pm_qos=2..10us 阻断 C2 (16 I/O 核保留 schedutil, 0 cpuidle POLL 争抢)"]
        B2["BIOS: APBDIS=1 + 关 DF C-states + [可选维护窗] Above-4G 与 64G Resizable BAR"]
    end

    subgraph L1["第 1 层：纯 Rust 标准增量网关 (ds41-asm-server, M5 交付) 与主机后缀检索层"]
        R1["100% AOT 官方分词/视觉预处理 + blake3 O(dN) 与 RFC-8259 快速扫描 (<=3ms) + 即时 DSML tool_use SSE"]
        R2["主机 REST 双语料后缀库 (仓库代码 + 会话已生成文本, T9 1M 83.94% 命中率) + 会话 N-gram 先验"]
        R3["1M 前缀表 (248-bit 宽哨兵) + 非 128 对齐精确快照 (L2/8/14 c=2 Compressor 半组残差)"]
    end

    subgraph L2["第 2 层：C++20 裸硅控制面、70.50 GiB 显存池与双总线连续分流 (libds41_asm.so)"]
        C1["70.50 GiB 裸 CUcontext 显存池: 未压缩 FP8 稠密 + BF16 lm_head (1.05-1.22 TB/s) + S=61..63 热槽"]
        C2["强制精确因果金字塔尾窗 (2541->128 + Reindex, 0.000 dNLL) + Me*=48.46 PCIe || CPU 连续分流"]
        C3["连续环锁页 Stage-DMA (57.2-57.6 GB/s) + W-TinyLFU (ds=4) 零阻塞热槽异步换入"]
    end

    subgraph L3["第 3 层：五大算子裸硅异构计算层"]
        G1["SM120a 融合大核: gpu_wait_cpu 空窗 60 MiB 持久 L2 预取 (Op-1 5.46ms) + 25.8us MWAITX 零轮询步间 + 3L DSpark 闭环 (屋顶 2.25-2.45ms)<br/>原生 m16n8k64 MXFP4 32 头流式精确 Top-512 Indexer + 单 CTA 选择核 (1M 4L: 0.35-0.45ms, 0 旧版 Indexer)<br/>82MB Full-1M SAM + REST 门控动态树宽 (无命中 M*=4..6, 命中长链 M*=8..10) + 校准置信度头"]
        P1["双路 Zen 4 8-NUMA ds41_hybrid BF16 0-ULP 微核 (L3 8.52 TFLOP/s [8.31us], DDR5 c_route=6.58us/route)<br/>512b L1D 查表 + <=16 ZMM 零溢出解包 + 注意力前 mHC Pre-Gate L3 预装 (recall@12 48.5%->63.5%)"]
    end

    subgraph L4["第 4 层：5.72 GiB 内存缩放表与双级 NVMe 直通存储层"]
        S1["5.72 GiB Engram Scales 常驻 THP 内存 + 双傲腾 4-Ring io_uring READ_FIXED (1.125M IOPS / 0.00ms 暴露等待)"]
        S2["16 GiB DDR5 ZKV1 + 4x PCIe 5.0 NVMe (100G 条带化 O_DIRECT KV 池, 17.06 GB/s + XFW2-s2b 0-ULP 专家分片)"]
    end

    L0 --> L1 --> L2 --> L3
    R2 -.->|"高分后缀候选链"| G1
    G1 <-->|"ld.acquire.sys / 3.5us 同步"| P1
    L2 <--> L4
```

---

## 📂 仓库目录架构

```text
DS41-ASM/
├── CMakeLists.txt                       # 构建 libds41_asm.so 与测试集 (-gencode arch=compute_120a,code=sm_120a + Zen 4 AVX-512)
├── README.md                            # 项目主页说明（默认简体中文）
├── README_EN.md                         # 项目英文版说明（English README）
├── include/
│   └── ds41_asm_abi.h                   # 零拷贝 C ABI（显存表、SM120a 算子、Zen 4 线程池、ZKV1/NVMe KV、奇数快照、Me* 分流）
├── csrc/
│   ├── vram_c1_1m_layout.cpp            # 70.50 GiB 裸 CUcontext 显存规划器 (S=61..63 未压缩) + 112 核 pm_qos 除抖控制
│   ├── prefill_dualbus_pyramid.cpp      # 精确 2541->128 因果金字塔尾窗 + Me*=48.46 冷专家在线 Top-K PCIe || CPU 连续分流
│   ├── engine_zen4.cpp                  # ds41_hybrid BF16 0-ULP 零溢出微核 (8.52 TFLOP/s) + mHC Pre-Gate L3 预装引擎
│   ├── stage_dma_and_nvme_p2p.cpp       # 连续环锁页 Stage-DMA + W-TinyLFU (ds=4) 零驱逐后台热槽替换器
│   ├── optane_engram_uring.cpp          # 5.72 GiB 内存缩放表 + 双傲腾 4-Ring io_uring READ_FIXED 直通引擎
│   ├── tiered_kvstore_uring.cpp         # 16G ZKV1 + 100G 4xNVMe O_DIRECT KV 池 ('/' 拒写护栏) + 非 128 c=2 Compressor 精确快照
│   ├── m0_full_checkpoint_0ulp_audit.cpp# M0 全量权重 0-ULP s2b 与量化位级无损审计器
│   ├── m0_sm120_gpu_audit.cu            # M0 SM120a 硬件能力、持久 L2 与 Tensor Core 微基准
│   └── m0_zen4_bf16_bench.cpp           # M0 8-NUMA Zen 4 AVX-512 BF16 微核与内存带宽基准
├── kernels_sm120/
│   ├── megakernel_decode_sm120.cu       # Op-1 40 层稠密融合解码 + 60 MiB 持久 L2 预取 + Op-2 BF16 lm_head 与草稿校验环
│   ├── k1_mhc_norm_mxfp8.cu             # 批不变 20 步动态 Sinkhorn mHC + RMSNorm + MXFP8 量化核
│   ├── k2_fp4_mla_stream_topk.cu        # 原生 SM120a A2/A3 PTX 量化 + 32 头 m16n8k64 MXFP4 流式精确 Top-512 索引核
│   ├── k3_invrope_woa_wob_post.cu       # 融合路由/Pre-Gate + FP8 TC 共享专家 + GPU-L2 同步 78.5 MiB Combine 预取核
│   └── k5_moe_m16n8k32_and_ebd.cu       # 热槽分组 MXFP4 MoE (L2::evict_first) + 3-limb EBD 确定性归约核
├── tests/
│   ├── test_m1_vram_layout.cpp          # M1 G1: 70.50 GiB 裸 CUcontext 与 60.0 MiB 持久 L2 clamp 门禁
│   ├── test_m1_k2_indexer.cu            # M1 G2/G3: A2/A3 33.8M 元素 PTX memcmp==0 与 1M 4 层 k2 <= 0.50 ms 门禁
│   ├── test_m1_optane_engram.cpp        # M1 G4: 双傲腾 4-Ring io_uring 1.125M IOPS 与 L1+L14 memcmp==0 门禁
│   ├── test_m1_pyramid_prefill.cu       # M1 G5: 精确 2541->128 因果金字塔尾窗数学等价性测试
│   ├── test_m2_sm120_megakernel.cu      # M2: 真实权重 40 层 Op-1 (<=5.85 ms)、Op-2 (<=1.58 ms)、Sinkhorn 与持久 L2 A/B
│   ├── test_m2_zen4_engine.cpp          # M2: 8-NUMA ds41_hybrid 0-ULP、8.52 TFLOP/s 与 50,000 步稳定性门禁
│   ├── test_m3_tiered_kv_and_snapshot.cpp # M3: '/' 拒写护栏、1M ZKV1/4xNVMe memcmp==0 与奇数非 128 0-bit 快照门禁
│   ├── test_m3_dualbus_and_ebd.cu       # M3: 真实 s2b 256..8192 双单调扫描、0 驱逐 W-TinyLFU 与 10x EBD SHA-256 门禁
│   └── test_m4a_bare_runtime.cu         # M4a: 单 CTA k2 选择 (3072/3072)、DSpark E=128 路由、StreamWriteValue32+MWAITX 与 AVX-512 O(dN) 门禁
├── tools/                               # 屋顶方程求解器、T13 真实权重金字塔校验器、K2 权重审计与 OS 方案 B A/B 脚本
├── bench/                               # 非合成 ("synthetic": false) 全量脱敏真机实测 JSON（M0-3、M1、M2、M3/M3.2 与 M4a）
└── docs/                                # 12 份核心架构规范、执行交接门禁与里程碑实机验证报告
```

---

## 🔧 跨机型迁移与硬件重标定指南

`DS41-ASM` 是针对参考单卡工作站（`SM120a 72 GB PCIe 5.0 x16` + 双路 `Zen 4 64C 8-NUMA DDR5-4800` + `2× Optane` + `4× PCIe 5.0 NVMe`）专器专铸的专项引擎，所有路由与分流常数均按真机物理实测直接固化，**零启动期探测开销**。若迁移至其他硬件配置，请重新标定并验证以下 **5 个硬件参数与必测点**：

1. **重标定双总线冷专家分流交点 $M_e^*$（防止 `1K–8K` 预填速度凹坑）**
   - **标定公式**：$M_e^* = (t_{\text{PCIe}} - t_{\text{mem}}) / c_{\text{route}}$，其中 $t_{\text{PCIe}}$ 为单个冷专家（`18.89 MiB`）锁页 H2D 传输耗时（PCIe 5.0 x16 `56.5 GB/s` 下为 `350.6 µs`；PCIe 4.0 x16 `~26 GB/s` 下约 `760 µs`），$t_{\text{mem}}, c_{\text{route}}$ 分别为主机 DDR5 读取单专家耗时与 CPU 微核单路由计算耗时（参考机 8-NUMA 下为 `31.83 µs` 与 `6.58 µs` → `DS41_ME_STAR_CROSSOVER_DEFAULT = 48.46`）。
   - **迁移注意与必测点**：在 **更高通道 DDR5 强 CPU** 或 **PCIe 4.0 / 跨路慢总线** 机型上，$M_e^*$ 会显著上移（例如 `t_mem = 18 µs, c_route = 4.5 µs` 配 PCIe 4.0 时 $M_e^* \approx 165$）；请通过 `ds41_dualbus_plan_layer_split_bounded`（`me_star_override`）传入新交点，确保所有 `k_gpu >= 1` 的 Stage-DMA Tile 严格按当轮真实 `cold_counts` 在线 Top-K 选入，并在 `256 → 512 → 768 → 1024 → 1536 → 2048 → 3072 → 4096 → 6144 → 8192` 全 10 桶实测确认 **`TTFT` 与 `tok/s = ΔN / TTFT` 严格双单调递增（`1K–4K` 零凹坑）** 且 PCIe 跑满协商带宽。
2. **对齐 GPU 架构编译后缀与持久 L2 上限**
   - **迁移注意与必测点**：`CMakeLists.txt` 默认针对工作站 Blackwell `-gencode=arch=compute_120a,code=sm_120a`（启用原生 `mma.sync.aligned.kind::mxf4...m16n8k64` 与 `cvt.rn.satfinite.e2m1x2.f32`）；数据中心 Blackwell 请切换为 `sm_100a`。迁移后运行 `test_m1_vram_layout` 与 `test_m1_k2_indexer`，验证 `persistingL2CacheMaxSize`（参考卡 `60.0 MiB`）与 `A2/A3` + `Top-512` `100.0%` 精度对齐。
3. **按物理显存容量重设常驻热槽数 $S$ 与默认树宽 $M^*$**
   - **迁移注意与必测点**：`72 GB` 显卡（裸 `CUcontext` `~70.5 GiB`）容纳未压缩主干 + `1M` KV + 每层 **`S = 61..63` 个热槽**（动态命中率 `~70%` → 无检索引导时最优 $M^* = 4..6$）。`96 GB` 显卡可将多出的 `~24 GiB` 扩至 **`S ≈ 92..95` 热槽/层**；`< 72 GB` 显卡无法在不裁剪 `1M` KV 的前提下维持 `S >= 58`。务必核验 `hot_slot_vmm_evictions == 0` 且驱动留有 `>= 1.25–1.5 GiB` 安全余量。
4. **适配 NUMA 分片数、OS 方案 `B` 绑核掩码与 `VmLck` 上限**
   - **迁移注意与必测点**：主机 CPU 需支持 **`AVX-512 BF16` + `AVX-512 VBMI`**（`Zen 4 / Zen 5` 或同级处理器）。按 `numactl -H` 实际节点数重新导出 `XFW2-s2b` 分片，仅对计算核施加 `performance + pm_qos = 2..10 µs`、将 I/O 与控制线程隔离在空闲 SMT 核（**严禁打开全局 `/dev/cpu_dma_latency = 0`**），并核验 `HugePages_Total == 0`、`SwapDelta == 0 B`、`VmLck <= 22.0 GiB` 及退出后 `100%` 恢复 `schedutil + n/a`。
5. **核验 Engram 随机读 IOPS 与条带化 KV NVMe 带宽**
   - **迁移注意与必测点**：参考机使用 `2× Optane P5800X`（`4-Ring QD=256 io_uring READ_FIXED`，`1.125M IOPS`）承载 `L1 + L14` Engram 表（`5.72 GiB` 缩放表常驻内存）。若替换为普通 TLC/QLC NVMe SSD（4KB 随机读延迟较高），请调低 `QD` 并放大可分页内存行缓存，随后通过 `test_m1_optane_engram` 确认 `memcmp == 0` 且暴露等待接近 `0 ms`。

---

## 📚 文档导航

| 里程碑验证报告 | 脱敏真机实测数据 (`"synthetic": false`) | 核心架构与施工门禁规范 |
| :--- | :--- | :--- |
| [12 · M4a 实机验证报告 (配对 A/B PASS / 步间重标定闭环)](docs/12-M4A-VERIFICATION-REPORT.md) | [M4a 统一核心、`v0.6.0` 配对 A/B 与确定性 JSON](bench/m4a_empirical_results.json) | [08 · M1→M5 执行交接与审核门禁规范](docs/08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md) |
| [11 · M3 & M3.2 实机验证报告](docs/11-M3-VERIFICATION-REPORT.md) | [M3 / M3.2 真机结果与 50K/MTP/nsys JSON](bench/m3_empirical_results.json) | [01 · 屋顶方程、`S=63` 显存表与 OS/BIOS](docs/01-ROOFLINE-AND-MEMORY-MAP.md) |
| [10 · M2 实机验证报告](docs/10-M2-VERIFICATION-REPORT.md) | [M2 真机实测 JSON](bench/m2_empirical_results.json) | [02 · `890 B/tok` FP4 KV、`0-ULP` 与金字塔尾窗](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md) |
| [09 · M1 实机验证报告 (6/6)](docs/09-M1-VERIFICATION-REPORT.md) | [M1 真机实测 JSON](bench/m1_empirical_results.json) | [03 · `SM120a` PTX 与 Zen 4 `BF16` 算子规范](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md) |
| [07 · M0-3 全量 15 项补测报告 ✅](docs/07-M0-3-FULL-TEST-REPORT.md) | [M0-3 全量标定总表 JSON](bench/m0_3_empirical_results.json) | [04 · 三源草稿 (`1M SAM+REST`) 与增量网关](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md) |
| [06 · M0 裸硅实测摘要 ✅](docs/06-M0-EMPIRICAL-RESULTS.md) | — | [05 · M0→M5 递进路线与 Fail-Closed 门禁](docs/05-ROADMAP-AND-VERIFICATION-GATES.md) |

---

## 📄 开源许可

本项目采用 [Apache-2.0 License](LICENSE) 开源许可；模型权重遵循其上游发布许可条款。
