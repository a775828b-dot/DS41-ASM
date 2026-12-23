# DS41-ASM

**DS41-ASM**（*DeepSeek-V4.1-Flash Assembly & Bare-Metal `1M` Super Single-Stream Engine*）是面向 **单卡 NVIDIA Blackwell 工作站 GPU（`SM120a`）+ 双路 Zen 4 `AVX-512` 8-NUMA 主机内存 + 双级 NVMe（2× Optane + 4× PCIe 5.0 SSD）** 专器专铸的 **`c=1 · 1M` 专属汇编级混合裸硅超级单发引擎** 研发规划仓。

> **当前工程进度：`M0 裸硅实测与全权重 0-ULP 门禁 100% 完成（M0 Complete ✅ — Ready for M1 Execution）`**  
> 1. **`M0` 全量 `0-ULP` 与真机算子门禁已全部实测通关（详见 [`docs/06-M0-EMPIRICAL-RESULTS.md`](docs/06-M0-EMPIRICAL-RESULTS.md)）**：全量 `15,360` 路由专家 `s2b`（逃逸率 `0.0045%`）、全 40 层 `328` 个非路由 `FP8` 张量 `Huff16`（`65.22` 亿元素实省 **`-15.94%`**，全分区净省 `0.968 GiB`）、全量 `6.62` 亿元素 `BF16 lm_head` `DFloat11`（实省 **`-33.29% = 0.410 GiB`**）、Zen 4 `4,096` 种极值解包、DeepInfer `1,704` 万元素 `SM120a` FP4 PTX 对拍以及 20 层金字塔尾窗对拍 **全部 `memcmp == 0`（`0-ULP`）**；裸 `CUcontext` 实测最大可分配显存达 **`70.50 GiB`**（三级阶梯含 `128K-LM + S=63` 全部物理通过）；Zen 4 新 `BF16` 混合零溢出微核实测冲上 **`8.50 TFLOP/s`（周期数 `-37.2%`、冷 DDR5 `M_e=8..16` 提速 `-41%~-42%`）**；并查明 `1M` 掉速 100% 源于 $\tau$ 从 `2.920 → 2.044` 塌缩（`Full-1M SAM + REST` 实测将覆盖率从 `12.41%` 拉升 `4.84×` 至 `60.05%`）。  
> 2. **100% 智力与精度无损铁律**：所有权重压缩严格满足 **`0-ULP` 逐位还原**；预填采用与官方 `YOCO=off` **100% 数学等价的金字塔尾窗**；CPU 无损主线仅保留精确 **`BF16` 解包乘加路径**；全部草稿增强均经 40 层目标模型精确验证（`T=0` 逐位一致，`T>0` 严格追踪草稿分布 $q_i$ 保 `TVD <= 5e-5`）。现在直接从 **`M1`（原生 `SM120a` 预填、`PCIe ∥ CPU` 分流与 `1M` 融合 Indexer）** 启动工程落地。

## 文档导航

- **[06 · `M0` 裸硅实测报告、全权重 `0-ULP` 门禁认证与模型标定表（`NEW ✅`）](docs/06-M0-EMPIRICAL-RESULTS.md)**
- **[01 · 三项式 CPU 屋顶方程、实际无损压缩显存账本（`S=59..63`）、OS/BIOS 与 NVMe-P2P 第三总线](docs/01-ROOFLINE-AND-MEMORY-MAP.md)**
- **[02 · 官方 `890 B/tok` FP4 KV、稠密/词表头 `0-ULP` 指数压缩、金字塔/非对齐快照与草稿无损不变量](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md)**
- **[03 · 五大算子汇编重写规范（`SM120a` 融合大核 + `Zen 4` 安全指数直加 `BF16` 微核/无栅栏切分 + `PCIe ∥ CPU` 预填）](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md)**
- **[04 · 三源无损草稿引擎（`Full-1M SAM` + `REST` 仓库检索 + 会话 N-gram）、动态 DP 建树与网关边界](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md)**
- **[05 · `M0` 零代码 OS/BIOS 先行与算子剖析清单、递进路线（`M0 → M5`）及 Fail-Closed 微秒门禁](docs/05-ROADMAP-AND-VERIFICATION-GATES.md)**

---

## 一、五大核心架构支点（冻结定稿）

1. **五大低效算子汇编重写 + 零代码 OS/BIOS 除抖（兑现 `24 ms → 16.8–19.0 ms` 基准步跃迁）**  
   - **OS/BIOS 零代码先行除抖**：通过每核 `pm_qos_resume_latency_us` 在 112 个计算逻辑核上精准禁用 **`C2` 深度睡眠（消除 `800 µs` 唤醒尖峰，不拉高 16 个 I/O 核功耗）**、`schedutil → performance`、`nohz_full` 中断隔离，配合 BIOS `APBDIS=1` / 关 `DF C-states`；
   - **GPU 稠密段融合（`227–260 → <= 115–120 µs/层`）+ 步间设备端闭环（`3.7–4.1 → <= 1.5–1.8 ms`）**：常驻 Megakernel 消除每层十余个 `2–5 µs` 小核的 Launch/排空开销，趁 **`166–245 µs/层` `gpu_wait_cpu` 空窗** 预取下层稠密权重入 `96 MB L2`（热专家强制 `L2::evict_first`），并将 3 层 `DFlash` + 建树 + 采样全留设备端；
   - **`Zen 4` 精确 `BF16` 道内解包微核（`L3` 5–6 专家 `161–182 → <= 90 µs`）+ 层中跨路栅栏消除（`42 → <= 15 µs/层`）**：保留 100% 无损的 `BF16` 主线（`MXFP8` 激活转 `BF16` 零损失），用 **1 常量寄存器 + 单周期道内 `vpshufb / 256b-vpermb` + 带 `(uint8_t)(s_w-2)>250` 极值慢路径保护的 `vpaddw` 指数位直加** 消除 `8 KiB` 内存表读取与 `512-bit` 跨道洗牌，L1 微块一次解包复用给该专家全部 `M_e` token（压掉每专家解包成本，每路由 `vdpbf16ps` 乘加诚实遵从 Zen 4 `14 TFLOP/s` 物理下限 `~5–6.5 µs`）；并以 **全 `inter/8` 同维切分**（或按专家完成计数流水）砍掉层中跨双路 xGMI 栅栏；
   - **`1M` 全融合流式 Indexer/Top-512（`+9 ms → <= +1.3 ms/步`）**：单核融合 `m16n8k64` 打分 + 片上 Radix Top-512 + 设备扁平页表，直接拿回 `1M` 下 `7–8 ms/步`。

2. **稠密 `FP8` 与 `BF16 lm_head` 的 `0-ULP` 无损指数压缩（按实际编码率净省 `~1.0–1.2 GiB` 显存，稳妥升至 `S=63/59`）**  
   实测非路由 `FP8 E4M3` 4-bit 指数熵下界为 `-17.4%`、`BF16 lm_head` 8-bit 指数熵下界为 `-34.0%`。扣除分区 A 中 `~5–10%` 非 FP8 张量（`BF16 gate/compressor`、`F32 hc_fn`）与实际定长窗口/表编码开销后：
   - **实际可兑现压缩率**：非路由分区整体无损缩减 **`~12% – 15%`**（解码省 `-0.8 ~ -1.0 ms/步` HBM 读并与 `L2` 空窗预取协同，不重复计账），`DFloat11 lm_head` 实际无损缩减 **`~31%`**（`T > 0` 独立净省 **`~0.35 ms/步`**）；预填期每层单次解压至 `0.20 GiB` 缓冲（`< 8 ms/40层`），零算力掉速；
   - **稳妥显存收益**：扣除 `0.20 GiB` 解压缓冲后净省 **`~1.0 – 1.2 GiB`**，常驻频次热槽稳妥提升 **`+1` 槽至 `S=63`（`64K-LM`）/`S=59`（`128K-LM`）**（`S=64/60` 作为 `cuMemGetInfo` 实测充裕时的上沿选配）。

3. **100% 精确金字塔尾窗 + 零悬崖逐专家 `M_e` 连续分流（`0` 弹性踢热槽）+ `NVMe → GPU BAR1` 真第三总线轨道**  
   - 解码器 `L20..39` 计算精确因果金字塔尾窗（`2,541 → 128` 行）；**彻底废除一刀切全局 Batch 预填阈值（如 `640` tok 悬崖）与运行期弹性 `cuMemUnmap` 踢热槽**，静态预留 Layer-Major 工作区并按每个冷专家实际词数 $M_e \ge 46$ 连续分流（`PCIe ∥ CPU`），确保 `+256 → +650 → +1,500 → +4K` TTFT 严格单调平滑、常驻热槽零抖动；
   - BIOS 开启 `Above-4G + Resizable BAR` 并验证 Genoa IOD 并发 DDR5 零回弹后，`4× PCIe 5.0 NVMe`（`45–50 GB/s`）可绕过 DDR5 直灌显存（预填免 `6.73G` 锁页池与 `115 GB` DDR5 流量，解码后台零 CPU 自适应换槽升至 `ds = 32..48` 专家/步）。

4. **三源无损草稿引擎（`Full-1M SAM` + `REST` 仓库/历史检索 + 会话 N-gram 软先验）与 `t03` 三项式动态建树**  
   - 融合 **显存 `82 MiB` 全上下文 `Full-1M SAM`** + **主机 `256–512 MiB` `REST` 双语料后缀索引（用户代码仓 + 历史输出）** + **在线会话 `Bigram/Trigram` 马尔可夫头偏置**（`T>0` 同步计入 $q_i$ 保 `0` 分布偏移）；
   - 重写微核后宽树每多 1 个候选词的真实边际成本为 **`~0.55 – 0.80 ms`**，建树 DP 按实时边际收益在**窄批段 `0.07` → 宽树段 `0.08..0.12`** 动态准入，配合 `L20` 漏斗剪枝与 **`3.50 GiB` 锁页暖专家层（`M_e >= 4..5` 零拷贝提升）**。

5. **含 `c=2 Compressor` 半组残余态的非对齐精确快照 + 100% AOT `O(ΔN)` 增量分词网关 + DSML 即时刷帧**  
   - `ds41-asm-server` 将官方分词、SIMD 图像预处理与 Rust `RadixTreeCore` **100% AOT 静态编入单二进制（`0` 运行期 `cargo`/Python/PIL 依赖与回退）**，并以 **`blake3` 会话消息前缀缓存实现 `O(ΔN)` 增量分词（`1M +256` 词网关前置 CPU `<= 3.0 ms`，彻底杜绝每轮全量历史重分词）** + `248-bit` 图像内容哈希缓存（60+ 轮带图 `0` 误重算）；
   - 标准 OpenAI/Anthropic 网关在 `<｜DSML｜>` 参数闭合瞬间零缓冲刷出 `tool_use` 结束帧（不越权代执行客户端工具）；“工具提前执行”与“`stdout` 流式微块预填”明确归入可选自研 Agent Harness 配套项，不占引擎标准门禁。

---

## 二、物理终审冻结性能目标表（100% 官方精度无损，严格区分实测与 `[估]`）

### 2.1 `1M` 冷 Prefill 与多轮增量响应目标（标准 API 整块请求口径，100% 精确金字塔尾窗）

| 评测场景 | 现役 `v0.6.0` 实测 | 物理理论屋顶 / 下界 | **`DS41-ASM` 冻结目标 / 门禁** | 核心兑现路径 |
|---|---:|---:|---:|---|
| **`64K` 冷预填** | `11,219 – 11,911` *(128行近似)* | `~16,800 tok/s` | **`13,800 – 15,800 tok/s`** | `SM120a` 原生 `m16n8k32` MLA + 金字塔尾窗 `PCIe ∥ CPU` 并行 (`~0.35–0.45s` `[估]`) |
| **`128K` 冷预填** | `11,859 – 12,015` *(128行近似)* | `~18,000 tok/s` | **`15,000 – 16,500 tok/s`** | `128K` 单块 (`S=59`) + 每层单次解压稠密权重 (`<8ms`) + 尾窗双路分流 |
| **`512K` / `1M` 冷预填** | `11.4K` / `10.9K` | `~15.8K` / `~14.0K` | **`13.5–14.8K` / `12.2–13.6K`** | `m16n8k64` `FP4×FP4` 流式打分 + 片上融合 Radix `Top-512` |
| **`1M` 多轮追加 `+256` 词** | `~0.7–1.0 s` `[估]` | `~0.42 – 0.52 s` `[估]` | **`TTFT <= 0.52 s`** | 非 `128` 对齐 `Compressor` 快照 `0` 尾重算 + `PCIe ∥ CPU` 分流 |
| **`1M` 多轮追加 `+4K` 词** | `~1.5 – 2.2 s` *(近均匀下界)* | **`~1.45 – 1.85 s`** `[估]` | **`TTFT <= 1.55 – 1.85 s`**<br>*(自研 Harness 流式扩展体感 `<0.5s`)* | 标准整块门禁贴紧 `PCIe ∥ CPU` 双路物理下界（同域局部性 `<384` `[M0 待测]`） |

### 2.2 `c=1` 超级单发 Decode 目标（扣除现役 `64K SAM` 与 `prestash-k=6` 基线，$M^*$ 由 `M0` 定档）

| 单发评测场景 | 现役 `v0.6.0` 实测基线 | 最优宽度 $M^*$ 区间 | 目标步耗 $T$ | 目标接受词数 $\tau$ | **`DS41-ASM` 冻结目标 ($\tau / T$)** |
|---|---:|---|---:|---:|---:|
| **裸 `M=6` 线性基准 (`8K–128K`)** | `23.70 – 24.45 ms` | `M = 6` (单链) | **`16.8 – 19.0 ms`** | — | 每核禁 `C2` + 五大算子重写 + 实际稠密/词表头无损压缩 (`S=63`) |
| **`c=1` 开放散文 (`zh / en`)** | `107 – 118 tok/s` ($\tau\approx 2.65$) | `M* ≈ 10..15`<br>*(动态 `0.07→0.12` + `12→6` 漏斗)* | `19.2 – 21.8 ms` | `2.85 – 3.25` | **`128 – 155 tok/s`**<br>*(稳健 **`+16% ~ +32%`**)* |
| **`c=1` 新写代码 / 数学推理** | `130 – 158 tok/s` ($\tau\approx 3.45$) | `M* ≈ 12..18`<br>*(会话 N-gram + `16→8` 漏斗)* | `20.2 – 23.2 ms` | `4.15 – 5.00` | **`188 – 232 tok/s`**<br>*(**`+34% ~ +52%`**)* |
| **`c=1` 代码改写 / JSON / Agent** | `161 – 177 tok/s`<br>*($\tau\approx 4.25$, 含 `64K SAM`)* | `M* ≈ 14..26`<br>*(`Full-1M SAM` + `REST` 仓库索引)* | `22.0 – 27.0 ms` | `5.20 – 7.80` `[估]`<br>*(由 `M0` 双源命中定档)* | **`215 – 320 tok/s`**<br>*(跨文件/重试命中峰值 `355+` `[待测]`)* |
| **`c=1` `950K / 1M` 超长文单发** | `86.4 tok/s` *(异常慢 `+9ms`)* | `M* ≈ 10..16`<br>*(融合 Indexer + `Full-1M SAM`)* | `18.2 – 22.0 ms` | `2.85–3.45` *(通用)*<br>`5.2+` *(`1M` Agent `[估]`)* | **`128 – 165 tok/s`** *(通用 **`+48%+`**)*<br>**`215+ tok/s`** *(`1M` 代码 Agent `[待测]`)* |
| **Agent 并行子请求 (`Fork 2–4`)** | *(不支持)* | `B = 2..4` *(仅计真实并行交付)* | `31.0 – 38.0 ms` | `10.0 – 13.5` | **`305 – 380 tok/s`** *(任务语义等价)* |

---

## 三、全系统架构图

```mermaid
flowchart TD
    subgraph L0["Layer 0: 零代码 OS / 内核 / BIOS 确定性硬件底座"]
        B1["112 计算核每核 pm_qos_resume_latency_us 禁 C2 + performance + nohz_full & IRQ 隔离"]
        B2["BIOS: APBDIS=1 + 关 DF C-states + Above-4G & Resizable BAR (解锁 64/128G BAR1)"]
    end

    subgraph L1["Layer 1: 纯 Rust 官方标准网关与可选自研 Harness 扩展 (ds41-asm-server)"]
        R1["官方 deepseek-recipe-encoding/image + DSML 参数闭合即时刷出 tool_use SSE (可选 Harness 流式扩展)"]
        R2["主机 REST 双语料后缀索引 (用户代码库 + 历史输出, 256-512MB) + 会话 N-gram 软先验"]
        R3["1M 前缀表 (248-bit 宽哨兵) + 非 128 对齐精确快照 (含 c=2 Compressor 半组残余态)"]
    end

    subgraph L2["Layer 2: C++20 裸硅控制面、无损压缩显存池与双通道 DMA (libds41_asm.so)"]
        C1["三级退避显存池: 0-ULP 压缩稠密 FP8 (-12~15%) & DFloat11 lm_head (-31%) -> S=59..63 稳妥热槽"]
        C2["预填引擎: L0..19 每层单次解压 (<8ms) + 金字塔尾窗/增量块 PCIe || CPU 按 M_e 最优分流"]
        C3["3.50 GiB 锁页暖层 (M_e>=4..5 零拷贝提升) + [ReBAR 解锁后] 4xNVMe -> GPU BAR1 真第三总线直灌"]
    end

    subgraph L3["Layer 3: 五大算子汇编重写的异构双总线计算层"]
        G1["SM120a 常驻 Megakernel (<=120us/层稠密融合, <=1.8ms 步间闭环, <=+1.3ms 1M 融合 Indexer)<br/>寄存器直解压缩指数 + 热专家 L2::evict_first + gpu_wait_cpu 空窗 L2 预取<br/>82MB Full-1M SAM + 动态 DP 建树 (0.07->0.08..0.12) + L20 漏斗 + 严格 q_i 追踪 SpecInfer"]
        P1["双路 EPYC 9334 8-NUMA 纯 BF16 无损微核 (<=15us/层固定开销, L3 5-6E <=90us, c_route 5-6.5us)<br/>1 常量寄存器道内 vpshufb + 带极值保护 vpaddw 指数直加 + vdpbf16ps 全 M_e 复用 + 全 inter/8 无栅栏切分"]
    end

    subgraph L4["Layer 4: 5.72G 内存 Scale 与双 NVMe 直通存储层"]
        S1["5.72 GiB Engram Scale 常驻 THP + 2x Optane P5800X 4-Ring READ_FIXED (IOPS -50%)"]
        S2["16 GiB DDR5 ZKV1 + 4x PCIe 5.0 NVMe (100G KV 池 + GDS/BAR1 冷专家 P2P 直供轨道)"]
    end

    L0 --> L1 --> L2 --> L3
    R2 -.->|"异步检索草稿候选"| G1
    G1 <-->|"ld.acquire.sys / MONITORX"| P1
    L2 <--> L4
```

---

## 四、目标工程目录结构

```text
DS41-ASM/
├── CMakeLists.txt                       # 编译 libds41_asm.so (CUDA sm_120a + C++20 Zen 4 AVX-512 BF16/VBMI)
├── Cargo.toml                           # 编译 ds41-asm-server (直链官方 deepseek-recipe crates)
├── tools/
│   ├── m0_sys_bios_and_rebar_ab.sh      # M0-0 零代码 A/B: 每核 pm_qos 禁 C2 / performance / IRQ 隔离 / BAR1 P2P
│   ├── m0_nsys_perf_op_audit.py         # M0 算子剖析: nsys 逐核带宽/步间拆解 + perf stat 每32权重 uop + 稠密块指数分布
│   ├── m0_roofline_trace_sim.py         # M0 三项式 CPU 模型 (解包 vs 乘加分离) + PCIe||CPU M_e 切分 + 双源 SAM 模拟
│   ├── m0_1m_step_profiler.py           # M0 1M 专项拆解: 8K/128K/512K/1M 固定 tau 测纯步时 vs 接受率衰减
│   └── calibrate_confidence_and_probe.py# ConfidenceHead 非最优分支 Isotonic 校准 + L20 Tuned-Lens 漏斗探针拟合
├── include/
│   └── ds41_asm_abi.h                   # 零拷贝 C ABI (支持 REST 外部候选注入与非对齐 Compressor 快照)
├── csrc/
│   ├── vram_c1_1m_layout.cpp            # 三级退避显存池 (S=59..63 稳妥档) + 3.5G 锁页暖层 + 每核 pm_qos 控制
│   ├── weights_codec_0ulp.cpp           # s2b + 稠密 FP8 指数编解码 (-12~15%) + BF16 DFloat11 (-31%) 极值 0-ULP 校验
│   ├── prefill_dualbus_pyramid.cpp      # 每层单次解压 + 金字塔尾窗/多轮增量 PCIe || CPU 按 M_e 最优双路分流
│   ├── engine_zen4.cpp                  # 纯 BF16 道内解包 (带 s_w 极值保护) + 全 inter/8 无层中栅栏切分 + 3-limb EBD 校验档
│   ├── stage_dma_and_nvme_p2p.cpp       # 12-Slab / 3.5G 暖层 DMA + [ReBAR 解锁后] 4xNVMe -> GPU BAR1 P2P 直灌引擎
│   ├── optane_engram_uring.cpp          # 5.72G 内存 Scale 查表 + 双傲腾 4-Ring io_uring READ_FIXED
│   └── tiered_kvstore_uring.cpp         # ZKV1/NVMe + 含 c=2 Compressor 半组残余状态的非 128 对齐精确快照
├── kernels_sm120/
│   ├── megakernel_decode_sm120.cu       # 常驻融合大核 (<=120us/层稠密流水 + 寄存器直解 FP8/DFloat11 + L2 空窗预取)
│   ├── k1_mhc_norm_mxfp8.cu             # 批不变 mHC 20 轮 Sinkhorn + RMSNorm + A7 MXFP8 量化
│   ├── k2_fp4_mla_stream_topk.cu        # SM120a 原生 m16n8k32 MLA + m16n8k64 流式融合 Top-512 + 1M 无落盘解码核
│   ├── k3_invrope_woa_wob_post.cu       # FP64->FP32 1M InvRoPE + wo_a -> wo_b + mHC_post
│   ├── k5_moe_m16n8k32_and_ebd.cu       # m16n8k32 分组 MoE (强制 L2::evict_first + 直解 s2b) + 3-limb EBD 确定性核
│   └── k6_tridraft_funnel_specinfer.cu  # Full-1M SAM + REST 嫁接 + 会话 N-gram 偏置 + 动态 DP + 精确 q_i SpecInfer
├── rust_gateway/                        # 官方分词 + REST 代码仓后缀索引 + DSML 即时刷帧 + 32层 ViT (+ 可选 Harness 扩展)
└── tests/                               # 极值块 0-ULP 对拍、金字塔/Compressor 快照对拍、五大算子微秒门禁、TVD/SHA 门禁
```

---

## 五、开源许可

本项目采用 [Apache-2.0 License](LICENSE) 开源。