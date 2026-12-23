# 05 · `M0` 零代码 OS/BIOS 先行与算子剖析清单、递进路线（`M0 → M5`）及 Fail-Closed 微秒门禁

> [!IMPORTANT]
> **`M0 + M0-3`（全量 15 项真机补测）已 100% 完成封板！**  
> `M1 → M5` 执行 Agent 施工与审核验收请以 **[`08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md`](08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md)**（及 [`07-M0-3-FULL-TEST-REPORT.md`](07-M0-3-FULL-TEST-REPORT.md) 实测标定门禁）为**最高优先级执行准绳**：其中已正式剔除 `T6` 否决的 `Huff16/DFloat11` 融进 GEMV 在线解压、固化 `ds41_hybrid` 微核与 OS 方案 `B`（112 核 `pm_qos=2..10 µs`）、强制 `T13` 精确因果金字塔尾窗，并将冷预填、多轮增量（$M_e^* = 48.5$）与各域解码门禁全部校准至真机物理实测区间。

本文档为 **`DS41-ASM`（`v7` 规划冻结终版）** 的唯一施工准绳：**规划至此正式冻结**，待同机现役测试收工后，严格按 **`M0-0`（零代码 OS/BIOS A/B）→ `M0-1/2`（算子级剖析与真机标定）→ `M1..M5`（单因子闯关）** 推进。

---

## 一、五条全局安全红线与已排除方案冻结清单

### 1.1 五条不可突破的工程红线
1. **现役环境绝对零干扰**：现役测试运行期间，**严禁在服务器启动任何 GPU 任务、占满 CPU 的微基准或修改 `pm_qos`/调频/BIOS**；原始 `safetensors` 与傲腾分片一律 `O_RDONLY` 只读。
2. **100% 官方智力与精度无损红线**：
   - `s2b`、稠密 `FP8-ExpCodec`、`DFloat11 lm_head` 解压必须 **`0-ULP`（`memcmp == 0`）**；
   - CPU 无损性能主线**唯一采用精确 `BF16` 路径**（带 `(uint8_t)(s_w - 2) > 250` 极值慢路径保护的 `vpaddw` 指数直加 + `vdpbf16ps`），**严禁将 `MXFP8` 激活有损重量化为 `int8` 跑单条 `vpdpbusd`**；
   - 预填默认采用 **100% 数学等价的金字塔尾窗**；草稿增强满足 `T=0` 逐位一致、`T>0` 严格追踪 $q_i$ 保 **`TVD <= 5e-5`**。
3. **内存与零 Swap 铁律**：`HugePages_Total == 0`（全走 `2 MiB THP`），显式锁页 **`VmLck <= 22 GiB`**（定稿 `16.96 GiB`），压测全程 **`Swap 增量 == 0 B`**。
4. **磁盘写入隔离与 4 盘均衡**：严禁向无 DRAM 缓存系统盘写日志或 KV 池；大文件跨 4× PCIe 5.0 NVMe 条带均分。
5. **单因子 A/B 与公开脱敏铁律**：每项优化设独立开关，实测无净正收益即关；公开仓严禁出现任何内网 IP、主机名、用户名、私有路径或凭据。

### 1.2 冻结排除清单（严禁在实现期死灰复燃）
- **❌ 单条 `vpdpbusd` `int8 VNNI` 充当无损主线**（有损重采样 `MXFP8` 激活）与 **CPU 每路由 `< 4.0 µs` 的超物理峰值假设**（Zen 4 `14.3 TFLOP/s` `BF16` 满峰值下限即 `~5.0 µs/路由`）；
- **❌ 增量预填一刀切全局 Batch 阈值（如 `GPU_PREFILL_MIN = 640`）与运行期弹性 `cuMemUnmap` 临时踢常驻热槽**（引发 `+500 → +650` 词 `+1.9 s` TTFT 非线性悬崖，并将真实 Agent 热槽命中率从 `76%` 拖垮至 `54%`；必须走静态预留工作区 + 逐专家 $M_e \ge 46$ 连续分流）；
- **❌ 运行期依赖外部 `cargo`/JIT 工具链、静默退化慢路径，以及每轮 `O(N_ctx)` 全量历史重分词**（`170K` 白烧 `+1.3~1.9 s`、`1M` 将恶化至 `~8~11 s`；必须 100% AOT 静态编译 + `blake3` 消息前缀 `O(ΔN)` 增量分词）；
- **❌ Gumbel 共享噪声耦合采样进入默认主线**（恶化 `T > 0` 接受率，已被无损 `DFloat11` 替代）；
- **❌ 把需客户端/自研框架配合的“工具提前执行 / `stdout` 流式推送”塞进标准 OpenAI/Anthropic 引擎门禁**；
- **❌ 将理论香农熵（`-17.4% / -34%`）直接当作实际编解码体积不留余量**、**与 `L2` 预取重复计账**、**无 `L2::evict_first` 的稠密预取**、**无锁页暖层的 `M_e >= 4` 临时提升**、**`+4K TTFT < 0.45s` 空想门禁**、**FP4 专家熵编码**、**柯西-施瓦茨范数剪枝**。

---

## 二、`M0` 执行清单（先写脚本，等现役收工后从零代码 `M0-0` 点火）

### `M0-0`：零代码系统 / 内核 / BIOS 与 Resizable BAR 可行性 A/B
1. **OS 运行时零重启 A/B（`tools/m0_sys_bios_and_rebar_ab.sh`）**：
   - 优先通过每核 `/sys/devices/system/cpu/cpu<N>/power/pm_qos_resume_latency_us` **仅在 112 个计算逻辑核上禁用 `C2`（`800 µs`）**（并与全局 `/dev/cpu_dma_latency = 0` 对比功耗与延迟），将 112 计算核切至 `performance` 调频，将网卡/NVMe IRQ 亲和隔离至 16 个 I/O 核，测试 GPU `-lgc` 锁频，在现役引擎上直接量化平均步时与 p99 尖峰降幅；
2. **BIOS 维护窗与 `4× NVMe → GPU BAR1` 真第三总线验证**：
   - 开启 `Above-4G + Resizable BAR`（确认 `BAR1` 扩至 `64/128 GiB`），A/B 测试 `APBDIS=1`、关 `DF C-states`、`Performance Determinism` 与 `nohz_full`；
   - 在 **64 核并发跑满 `514 GB/s` DDR5 负载下** 实测 `4× NVMe → BAR1` P2P 带宽 `>= 40 GB/s` 且 DDR5 掉速 `< 3%`（确认无主机内存暗中回弹）。

### `M0-1`：零 GPU 占用离线挖掘
1. 导出既有 TP1 逐层 `gpu_wait_cpu` 遥测，算出 `L2` 空窗稠密预取毫秒上限；
2. 扫描全 40 层非路由分区真实张量类型占比与 `FP8` `32×32` 块 `4-bit` 指数分布（实测窗口+侧表 vs 定长表 ANS 的**真实压缩率**，验证 `-12%~-15%` 与 `DFloat11 -31%` 精确显存节省）；
3. 基于既有路由种子与长代码/Agent 日志，离线统计“编辑断链 `1~4` 词重续占比”、“`Full-1M SAM` 远距命中增量”与“`REST` 代码仓命中增量”。

### `M0-2`：算子级 `nsys/CUPTI + perf stat` 剖析与五大真机基准（独占整机）
1. **算子级剖析（`tools/m0_nsys_perf_op_audit.py`）**：采 `nsys/CUPTI`（逐 Kernel 耗时、每层 Kernel 数、有效带宽、步间拆解）+ CPU `perf stat`（IPC、每 32 权重实际 µop 数、L3 vs 冷 DDR）；
2. **CPU `M_e = 1..16` 扫描与纯 `BF16` 新微核对决**：拟合三项式与 L3 解包/乘加分离系数，验证 **道内 `vpshufb + 安全 vpaddw` 指数直加核**（含全部 `4,096` 种 `(scale, nibble)` 极值 `0-ULP` 穷举校验！）与 **全 `inter/8` 无层中栅栏切分**；
3. **三域全树宽路由 Trace（`M = 6/12/16/24`）+ `+256/+1K/+4K` 增量块唯一专家数 $U_{\text{inc}}$ 统计**；
4. **`DFlash` `τ(M)` 目标 logits 回放（含第 `6..11` 位衰减与会话 N-gram）+ `ConfidenceHead` Isotonic 校准**；
5. **`8K / 128K / 512K / 1M` 固定 $\tau$ 步时拆解 + 金字塔尾窗 vs `compact128` 对拍 & `64K` 预填时间线 + TileLang PTX 导出**。

---

## 三、冻结里程碑（`M0 → M5`）与 Fail-Closed 硬门禁总表

| 里程碑 | 核心研发交付内容 | Fail-Closed 验收门禁（100% 精度无损 + 物理可行微秒门禁） |
|:---:|---|---|
| **`M0`<br>OS/BIOS 除抖、算子剖析与 `0-ULP` 压缩底座** | 1. 跑完 **`M0-0 ~ M0-2`** 并回填 `m0_roofline_trace_sim.py`；导出 DeepInfer TileLang `store_kv_cache` PTX；<br>2. 实现 `weights_codec_0ulp.cpp`（`s2b` + 稠密 `FP8-ExpCodec` [`-12~15%`] + `lm_head` `DFloat11` [`-31%`]）与 `vram_c1_1m_layout.cpp`（稳妥三级退避 **`S=59..63`** + `Full-1M SAM` + `3.50G` 锁页暖层 + 每核 `pm_qos` 控制）。 | - **`0-ULP` 极值铁门禁**：`15,360` 专家 `s2b`、40 层稠密 `FP8`、`BF16 lm_head` 解压及 **`vpaddw` 全部 `4,096` 种 `(scale∈[0..255], nibble)` 极值组合** 与参考 **`memcmp == 0`（`0-ULP`）**；<br>- `1,702` 万量化中点与导出 PTX `memcmp == 0`；金字塔尾窗与 40 层全算 **100% 逐位一致**；`VmLck <= 22 GiB`，`Swap = 0 B`。 |
| **`M1`<br>原生 `SM120a` 预填、`PCIe ∥ CPU` 分流与 `1M` 融合 Indexer** | 1. 实现 `K1`、`K2`（原生 `SM120a` `m16n8k32` MLA + **`m16n8k64` 流式融合 `Top-512` [`Op-5`]** + 扁平页表）、`K3a/b`、`K5`；<br>2. 实现 `prefill_dualbus_pyramid.cpp`（每层 `<0.2ms` 单次解压稠密权重 + `L20..39` 金字塔尾窗 `PCIe ∥ CPU` 按 `M_e` 最优分流 + 双傲腾 `4-Ring` + `[若 M0-0 通过]` `NVMe → BAR1` P2P 冷专家流）。 | - **`Op-5` 硬门禁**：固定 $\tau$ 下 **`1M` 单步相对 `128K` 增量 `<= +1.3 ms`**（根治 `+9 ms` 退化，直赚 `+25%+`）；流式 `Top-512` **`0/512` 误差**；<br>- `64K–1M` 冷预填 NIAH `100% PASS`，`50K+` 语料 **`|ΔNLL| <= 0.003`**（冷预填达 `13.8–16.5K tok/s`）。 |
| **`M2`<br>常驻融合大核（`Op-1/2`）+ Zen 4 纯 `BF16` 无栅栏微核（`Op-3/4`）** | 1. 构建 `megakernel_decode_sm120.cu`：**层内小矩阵融合 + 寄存器直解 `FP8-Exp` + `gpu_wait_cpu` 空窗 `L2` 预取（热专家强制 `L2::evict_first`）[`Op-1`]** + **步间设备端闭环与 `DFloat11` 词表头 [`Op-2`]**；<br>2. 构建 `engine_zen4.cpp`：**纯 `BF16` 道内 `vpshufb + 安全 vpaddw` 全 `M_e` 单次解包微核 [`Op-3`]** + **全 `inter/8` 无层中栅栏切分 [`Op-4`]**。 | - **四大算子微秒门禁**：**`Op-1` 稠密段 `<= 120 µs/层`**；**`Op-2` 步间 `<= 1.8 ms`**；**`Op-3` L3 `5–6E <= 90 µs`（`M_e=4 >= 8.0 TFLOP/s`）**；**`Op-4` CPU 固定开销 `<= 15–20 µs/层`**（线性 `M=6` 步压入 **`16.8–19.0 ms`**）；<br>- `ASan/UBSan/TSan` 0 告警，连续 `50,000` 步 `0` 超时，`copy_test c=1` `0/8`。 |
| **`M3`<br>动态漏斗树、非对齐 `Compressor` 快照与多轮增量门禁** | 1. 落地 `tiered_kvstore_uring.cpp`：`16G ZKV1` + `100G` 4×NVMe + **含 `c=2 Compressor` 半组残余态的非 `128` 对齐精确快照（`0` 尾重算）** + 零全局阈值逐专家 $M_e \ge 46$ 连续分流（静态工作区，`0` 弹性踢热槽）；<br>2. 实现动态实时 DP 建树（`0.07 → 0.08..0.12`）+ `L20` 漏斗剪枝 + 3-limb `VNNI` `EBD` 确定性校验档。 | - **标准整块多轮增量与零悬崖门禁**：`1M` 已命中会话 **`+256` 词 `TTFT <= 0.52 s`**、**`+4K` 词 `TTFT <= 1.55–1.85 s`**；扫描 `+256 / +500 / +650 / +1,500 / +4,096` 新增词 **TTFT 严格单调无跳变悬崖（相邻档无异常激增）**，且全程 **`hot_slot_vmm_evictions == 0`（`0` 次解映射踢常驻热槽）**；<br>- 奇数非对齐结束点恢复与连续会话 **100% 逐位一致**；`EBD`/批不变档 `1,024` tok `SHA-256` 100% 一致；`T>0` 漏斗 **`TVD <= 5e-5`**。 |
| **`M4`<br>三源无损草稿（`Full-1M SAM + REST + N-gram`）与暖层/P2P 换槽** | 1. 合入 **显存 `82 MiB` `Full-1M SAM` + 主机 `REST` 代码仓/历史后缀索引 + 在线会话 N-gram 软先验（严格同步 $q_i$）** + 编辑断链门控嫁接；<br>2. 合入 **`3.50 GiB` 锁页暖层 `M_e >= 4..5` 零拷贝提升**（及 `[ReBAR 通过时]` `NVMe P2P` `ds = 32..48` 后台换槽）。 | - `20,000` 步分叉、双源检索嫁接与回滚 **0 KV 脏写**；**含 N-gram 偏置的 `T>0` 采样 `TVD <= 5e-5`**；<br>- 单因子 A/B 证实 `Full-1M SAM` 与 `REST` 各自净增 $\tau$，纯散文 **0 负向回退**（散文 `128–155`、新代码 `188–232`、Agent `215–320+`、`1M` `128–165+ tok/s`）。 |
| **`M5`<br>纯 Rust AOT 增量分词网关、DSML 即时刷帧、ViT 与正式封板** | 1. 完成 `ds41-asm-server`（**100% AOT 静态编入**官方 `deepseek-recipe-encoding/image` 与 Rust `RadixTreeCore`、**`blake3` 会话消息前缀 `O(ΔN)` 增量分词**、`TCP_NODELAY` 零缓冲 SSE、**`<｜DSML｜>` 参数闭合即时刷出 `tool_use` 结束帧**、有效交付 `Fork 2–4`；另提供可选自研 Harness 流式扩展接口）；<br>2. 迁入常驻 32 层 ViT 与 `248-bit`（`0xFE` 词表外）多模态图像内容哈希缓存；执行 `8K–1M` 全矩阵与 70 分钟 Coding Agent 终验。 | - **零外部工具链 & `O(ΔN)` 增量分词门禁**：清空 `PATH`（无 `cargo / rustc / python3`）冷起自检 `100% PASS`（`0` 静默慢路径回退）；**`1M` 历史追加 `+256` 词网关前置总 CPU（解析 + `blake3` 校验 + 增量分词 + Radix 匹配）`<= 3.0 ms`**，且 100 轮多模态/工具会话增量编码与全量 `encode_chat` **`100%` 逐 token 一致**；<br>- Rust 分词与官方 `encoding/test_encoding.py` **100% 逐字节一致**；60+ 轮带图长会话 **`0` 次图像引发前缀失效重算**；智力+工具 `9/9`、多模态 `6/6`、`50K+` 语料 `|ΔNLL| <= 0.003`、`copy_test` `0/28`、`1M` 长程 **0 OOM / `Swap = 0 B`**。 |