# 05 · `M0` 零代码 OS/BIOS 先行与算子剖析清单、递进路线（`M0 → M5`）及 Fail-Closed 微秒门禁

本文档规定 **`DS41-ASM`（`c=1 · 1M` 超级单发引擎）** 在 **100% 保持官方智力与精度无损** 前提下的完整执行顺序：**等现役测试收工后，第 0 步先做零代码 OS/BIOS 与 ReBAR A/B，再用 `M0` 算子级剖析与实测锁死全部常数，最后按五大算子微秒门禁单因子闯关至 `M5` 封板**。

---

## 一、五条全局安全红线与已证伪/排除主线清单

### 1.1 五条不可突破的工程红线
1. **现役环境绝对零干扰**：现役测试运行期间，**严禁在服务器启动任何 GPU 任务、占满 CPU 的微基准或修改系统调频/BIOS**（仅允许本地写脚本或纯离线小日志解析）；`safetensors` 与傲腾分片一律 `O_RDONLY` 只读。
2. **100% 官方智力与精度无损红线**：一切权重编码（`s2b`、稠密 `FP8-ExpCodec`、`DFloat11` `lm_head`）必须 **`0-ULP` 逐位还原**；预填默认采用 **100% 数学等价的金字塔尾窗**；一切草稿增强（`Full-1M SAM`、`REST`、会话 N-gram、`L20` 漏斗）必须满足 `T=0` 逐位恒等、`T>0` 严格追踪 $q_i$ 保 **`TVD <= 5e-5`**。
3. **内存与零 Swap 铁律**：严禁静态 `nr_hugepages`（`HugePages_Total == 0`，全走 `2 MiB THP`，停机 `< 5 s` 清零）；显式锁页硬控 **`VmLck <= 22 GiB`**（定稿 `16.96 GiB`），压测全程 **`Swap 增量 == 0 B`**。
4. **系统盘写入隔离与 4 盘均衡**：严禁向无 DRAM 缓存系统盘写日志或 KV 池；大文件跨 4× PCIe 5.0 NVMe 条带均分。
5. **单因子 A/B 与公开脱敏铁律**：每项机制设独立开关，无净正收益即关；公开仓严禁出现任何内网 IP、主机名、用户名、私有路径或凭据。

### 1.2 已证伪或排除出默认主线的方案
- **❌ Gumbel 共享噪声耦合采样进入默认主线**：会使 `T > 0` 接受率下界从 $1 - \operatorname{TV}$ 恶化至 $\frac{1-\operatorname{TV}}{1+\operatorname{TV}}$，而 `DFloat11` 无损压缩词表头已零代价省掉 `-34%` 耗时；仅保留关闭态实验开关；
- **❌ 将 `[N, K/32]` 权重 `UE8M0` Scale 预折入全行共享 `[M, K]` 激活**（维度不兼容）及 **不改 `inter→hidden` 分片就直接删掉 CPU 层中跨路栅栏**（会读到未完成脏数据，必须配合全 `inter/8` 同维切分或按专家计数流水）；
- **❌ 稠密压缩收益与 `gpu_wait_cpu` L2 预取收益重复相加**、**无 `L2::evict_first` 保护的稠密预取**、**无锁页暖层的 `M_e >= 4` 临时提升**、**违背 ~323 冷专家物理下界的 `+4K TTFT < 0.45s` 空想门禁**、**FP4 专家无损熵编码（`3.895/4 bit`）**、**柯西-施瓦茨范数剪枝**。

---

## 二、`M0` 先行执行清单（按优先级：`OS/BIOS 零代码 A/B → 离线挖掘 → 算子剖析 & 真机标定`）

### `M0-0`：零代码系统 / 内核 / BIOS 与 Resizable BAR 可行性 A/B（XTier 收工后第一时间跑！）
1. **OS 运行时零重启 A/B（`tools/m0_sys_bios_and_rebar_ab.sh`）**：
   - 在 112 个计算逻辑核上**禁用 `C2` 深度睡眠**（持有 `/dev/cpu_dma_latency = 0`，消除 `800 µs` 退出延迟）、切换调频器 `schedutil → performance`、将网卡/NVMe 中断亲和迁至 16 个隔离 I/O 核，并测试 GPU 锁频（`nvidia-smi -lgc`），直接在现役引擎上实测 `c=1` 平均步时、p99 尾延迟与每层 `41.5 µs` 固定开销的即时降幅！
2. **BIOS 维护窗与 `NVMe → GPU BAR1` 真第三总线可行性验证**：
   - 开启 **`Above-4G Decoding + Resizable BAR`**（确认 `BAR1` 从 `256 MiB` 扩至 `64 / 128 GiB`），同时 A/B 测试 `APBDIS = 1`（固定 SOC P-state）、关闭 `DF C-states`、`Performance Determinism` 与内核 `nohz_full`；
   - 测试 GDS / `4× PCIe 5.0 NVMe → GPU BAR1` P2P 直写带宽：**必须在 64 核并发跑满 `514 GB/s` DDR5 负载下实测 P2P 带宽 `>= 40 GB/s` 且 DDR5 掉速 `< 3%`**（确认 EPYC IOD 零主机内存暗中回弹），通过即解锁 `NVMe P2P` 零锁页预填与 `ds = 32..48` 后台极速换槽轨道！

### `M0-1`：零 GPU 占用的离线遥测、稠密块指数分布与双源检索命中挖掘
1. 导出现役 TP1 逐层 `gpu_wait_cpu` 遥测，精确算出 `L2` 空窗稠密预取毫秒上限；
2. 扫描全 40 层非路由 `FP8 E4M3` 的 `32×32` 块内 `4-bit` 指数分布（验证“众数 2/3-bit 窗口+侧表” vs Warp 定长表 rANS 的压缩率与解码指令数）及 `lm_head` `DFloat11` 精确体积；
3. 基于既有路由种子与长代码/Agent 会话日志，离线统计 **“编辑断链 `1~4` 词重续占比”**、**“`64K` 扩至 `Full-1M SAM` 远距命中增量”** 与 **“`REST` 工作区代码仓跨文件命中增量”**。

### `M0-2`：算子级 `nsys/CUPTI + perf stat` 深度剖析与五大真机基准（独占整机）
1. **算子级剖析（`tools/m0_nsys_perf_op_audit.py`）**：对现役 `v0.6.0` `c=1` 采 `nsys/CUPTI`（逐 Kernel 耗时、每层 Kernel 数、有效字节带宽、步间拆解）+ CPU `perf stat`（IPC、每 32 权重实际 µop 数、L3 驻留 vs 冷 DDR 对比）；
2. **CPU `M_e = 1..16` 扫描与新微核原型对决**：实测拟合 `t03` 三项式系数（$T_{\text{fixed}}, t_{\text{mem}}, c_{\text{route}}, c_{\text{L3}}$），对比道内 `vpshufb + vpaddw` 指数直加核、`VNNI` 块后缩放核及 **全 `inter/8` 无层中栅栏切分**；
3. **三域全树宽路由 Trace（`M = 6/12/16/24`）+ `+256/+1K/+4K` 增量块唯一专家数 $U_{\text{inc}}$ 统计**；
4. **`DFlash` `τ(M)` 目标 logits 离线回放（含第 `6..11` 位衰减与会话 N-gram 增益）+ `ConfidenceHead` Isotonic 校准**；
5. **`8K / 128K / 512K / 1M` 固定 $\tau$ 步时拆解 + 金字塔尾窗 vs `compact128` 精度对拍 & `64K` 预填时间线剖析**。

---

## 三、递进里程碑（`M0 → M5`）与 Fail-Closed 硬门禁总表

| 里程碑 | 核心研发交付内容 | Fail-Closed 验收门禁（100% 精度无损 + 定量微秒门禁） |
|:---:|---|---|
| **`M0`<br>OS/BIOS 除抖、算子剖析与 `0-ULP` 压缩底座** | 1. 跑完 **`M0-0 ~ M0-2`** 全部实测并回填 `m0_roofline_trace_sim.py`；导出 DeepInfer TileLang `store_kv_cache` PTX；<br>2. 实现 `weights_codec_0ulp.cpp`（`s2b` + **稠密 `FP8-ExpCodec` [`-17.4%`] + `lm_head` `DFloat11` [`-34%`]**）与 `vram_c1_1m_layout.cpp`（三级退避 **`S=60..64`** + `Full-1M SAM` + `3.50G` 锁页暖层 + `/dev/cpu_dma_latency=0`）。 | - **`0-ULP` 铁门禁**：`15,360` 专家 `s2b`、40 层稠密 `FP8` 与 `BF16 lm_head` 解压与原始 `safetensors` **`memcmp == 0`（`0-ULP`）**；<br>- `1,702` 万量化中点与 TileLang PTX `memcmp == 0`；金字塔尾窗与 40 层全算 **100% 逐位一致**；`VmLck <= 22 GiB`，`Swap = 0 B`。 |
| **`M1`<br>原生 `SM120a` 预填、`PCIe ∥ CPU` 分流与 `1M` 融合 Indexer** | 1. 实现 `K1`、`K2`（**原生 `SM120a` `m16n8k32` MLA** + **`m16n8k64` 流式融合 `Top-512` [`Op-5`]** + 扁平页表）、`K3a/b`、`K5`；<br>2. 实现 `prefill_dualbus_pyramid.cpp`（每层 `<0.2ms` 单次解压稠密权重 + `L20..39` 金字塔尾窗 `PCIe ∥ CPU` 按 `M_e` 最优分流 + 双傲腾 `4-Ring` + `[若 M0-0 通过]` `NVMe → BAR1` P2P 冷专家流）。 | - **`Op-5` 硬门禁**：固定 $\tau$ 下 **`1M` 单步相对 `128K` 增量 `<= +1.3 ms`**（根治 `+9 ms` 退化，直赚 `+25%+`）；流式 `Top-512` **`0/512` 误差**；<br>- `64K–1M` 冷预填 NIAH `100% PASS`，`50K+` 语料 **`|ΔNLL| <= 0.003`**（冷预填达 `13.8–16.5K tok/s`）。 |
| **`M2`<br>常驻融合大核（`Op-1/2`）+ Zen 4 无栅栏微核（`Op-3/4`）** | 1. 构建 `megakernel_decode_sm120.cu`：**层内小矩阵融合 + 寄存器直解 `FP8-Exp` + `gpu_wait_cpu` 空窗 `L2` 预取（热专家强制 `L2::evict_first`）[`Op-1`]** + **步间设备端全闭环与 `DFloat11` 词表头 [`Op-2`]**；<br>2. 构建 `engine_zen4.cpp`：**零内存表道内 `vpshufb + vpaddw` / `VNNI` 全 `M_e` 微核 [`Op-3`]** + **全 `inter/8` 无层中栅栏切分（或跨专家计数流水）[`Op-4`]**。 | - **四大算子微秒门禁**：**`Op-1` 稠密段 `<= 120 µs/层`**；**`Op-2` 步间 `<= 1.8 ms`**；**`Op-3` L3 `5–6E <= 90 µs`（`M_e=4 >= 8 TFLOP/s`）**；**`Op-4` CPU 固定开销 `<= 15–20 µs/层`**（线性 `M=6` 步压入 **`16.5–18.8 ms`**）；<br>- `ASan/UBSan/TSan` 0 告警，连续 `50,000` 步 `0` 超时，`copy_test c=1` `0/8`。 |
| **`M3`<br>三项式动态漏斗树、非对齐 `Compressor` 快照与多轮增量** | 1. 落地 `tiered_kvstore_uring.cpp`：`16G ZKV1` + `100G` 4×NVMe + **含 `c=2 Compressor` 半组残余态的非 `128` 对齐精确快照（`0` 尾重算）** + `PCIe ∥ CPU` 增量分流；<br>2. 实现基于 `t03` 三项式的动态实时 DP 建树（`0.07 → 0.09..0.13`）+ `L20` 漏斗剪枝 + `EBD` 精确整数核。 | - **多轮增量门禁**：`1M` 已命中会话 **`+256` 词 `TTFT <= 0.52 s`**、**`+4K` 词 `TTFT <= 1.55–1.85 s`**；奇数非对齐结束点恢复与连续会话 **100% 逐位一致**；<br>- **`EBD`/批不变档** `1,024` tok `SHA-256` 100% 一致；`T>0` 漏斗 **`TVD <= 5e-5`**。 |
| **`M4`<br>三源无损草稿（`Full-1M SAM + REST + N-gram`）与暖层/P2P 换槽** | 1. 合入 **显存 `82 MiB` `Full-1M SAM` + 主机 `REST` 代码仓/历史输出后缀索引 + 在线会话 N-gram 软先验（严格同步 $q_i$）** + 编辑断链门控嫁接；<br>2. 合入 **`3.50 GiB` 锁页暖层 `M_e >= 4..5` 零拷贝提升**（及 `[ReBAR 通过时]` `NVMe P2P` `ds = 32..48` 后台换槽）。 | - `20,000` 步分叉、双源检索嫁接与回滚 **0 KV 脏写**；**含 N-gram 偏置的 `T>0` 采样 `TVD <= 5e-5`**；<br>- 单因子 A/B 证实 `Full-1M SAM` 与 `REST` 各自带来显著 $\tau$ 净增长，纯散文 **0 负向回退**（单发散文 `130–158`、新代码 `190–235`、Agent `220–325+`、`1M` `130–168+ tok/s`）。 |
| **`M5`<br>纯 Rust 官方网关、工具提前派发/流式预填、ViT 与封板** | 1. 完成 `ds41-asm-server`（直链官方 `deepseek-recipe-encoding/image`、**工具参数闭合提前派发执行 + `stdout` 边产边算流式微块预填**、有效交付 `Fork 2–4`）；<br>2. 迁入常驻 32 层 ViT 与 `248-bit` 多模态缓存；执行 `8K–1M` 全矩阵与 70 分钟 Coding Agent 沙箱终验。 | - Rust 分词/模板与官方 `encoding/test_encoding.py` **100% 逐字节一致**；<br>- 智力+工具 `9/9`、多模态 `6/6`、`50K+` 语料 `|ΔNLL| <= 0.003`、`copy_test` `0/28`、`1M` 长程多轮 **0 OOM / `Swap = 0 B`**。 |