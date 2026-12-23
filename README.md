# DS41-ASM

**DS41-ASM**（*DeepSeek-V4.1-Flash Assembly & Bare-Metal `1M` Super Single-Stream Engine*）是面向 **单卡 NVIDIA Blackwell 工作站 GPU（`SM120a`）+ 双路 Zen 4 `AVX-512` 8-NUMA 主机内存 + 双级 NVMe（2× Optane + 4× PCIe 5.0 SSD）** 专器专铸的 **`c=1 · 1M` 专属汇编级混合裸硅超级单发引擎** 研发规划仓。

> **战略聚焦与第一铁律（All-In `c=1 · 1M` + 100% 官方智力精度无损对齐）**  
> 1. **100% 智力与精度无损**：所有权重存储压缩（`s2b` Scale、稠密 `FP8` 指数压缩、`BF16 lm_head` `DFloat11` 指数压缩）严格满足 **`0-ULP` 逐位还原**；预填采用与官方 `YOCO=off` **100% 数学等价的金字塔尾窗**；所有草稿增强（`Full-1M SAM`、`REST` 代码库检索、会话 N-gram 偏置、`L20` 漏斗）均经 40 层目标模型精确验证（`T=0` 逐位一致，`T>0` 严格追踪草稿概率 $q_i$ 保 `TVD <= 5e-5`），**绝不接纳牺牲接受率或偏离官方分布的有损捷径**。  
> 2. **算子级 + 系统级 + 存储级全栈榨干**：将现役仅达硬件极限 `35%–65%` 的五大核心算子推向汇编屋顶，叠加 **零代码 OS/BIOS 确定性调优（禁 `C2 800µs` 睡眠）**、**稠密/词表头无损指数压缩（省 `~1.47 GiB` 显存 = `+2` 热槽）**、**全窗 `1M SAM + REST` 双源检索**，以及 **BIOS 开启 ReBAR 后的 `4× NVMe → GPU BAR1` 真第三总线探索轨道**。  
> 当前仓库处于 **`架构规划版（v6 · 五大算子微秒门禁 + 稠密无损压缩 + OS/BIOS & NVMe-P2P 全栈版，Planning Only）`**，待现役测试空闲后按 `M0` 实测驱动推进。

## 文档导航

- **[01 · 三项式 CPU 屋顶方程、稠密无损压缩显存账本（`S=60..64`）、OS/BIOS 与 NVMe-P2P 第三总线](docs/01-ROOFLINE-AND-MEMORY-MAP.md)**
- **[02 · 官方 `890 B/tok` FP4 KV、稠密/词表头 `0-ULP` 指数压缩、金字塔/非对齐快照与草稿无损不变量](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md)**
- **[03 · 五大算子汇编重写规范（`SM120a` 融合大核 + `Zen 4` 零内存表解包/全 `inter` 无栅栏 + `PCIe ∥ CPU` 预填）](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md)**
- **[04 · 三源无损草稿引擎（`Full-1M SAM` + `REST` 仓库检索 + 会话 N-gram）、动态 DP 建树与流式 Agent 网关](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md)**
- **[05 · `M0` 零代码 OS/BIOS 先行与算子剖析清单、递进路线（`M0 → M5`）及 Fail-Closed 微秒门禁](docs/05-ROADMAP-AND-VERIFICATION-GATES.md)**

---

## 一、五大核心架构支点（架构红利 × 算子重写 × 硬件潜能全面闭合）

1. **五大低效算子汇编重写 + 零代码 OS/BIOS 除抖（兑现 `24 ms → 16.5–18.8 ms` 基准步跃迁）**  
   直击现役算子仅达物理极限 `35%–65%` 的 `7–10 ms/步` 真实缺口（加 `1M` 下 `7–8 ms`）：
   - **OS/BIOS 零代码先行除抖**：计算核禁用 **`C2` 深度睡眠（消除 `800 µs` 唤醒尖峰）**、`schedutil → performance`、`nohz_full` 中断隔离，配合 BIOS `APBDIS=1` / 关 `DF C-states`；
   - **GPU 稠密段融合（`227–260 → <= 110–120 µs/层`）+ 步间设备端闭环（`3.7–4.1 → <= 1.5–1.8 ms`）**：常驻 Megakernel 消除每层十余个 `2–5 µs` 小矩阵乘的 Launch/排空开销，趁 **`166–245 µs/层` `gpu_wait_cpu` 空窗** 预取下层稠密权重入 `96 MB L2`（热专家强制 `L2::evict_first`），并将 3 层 `DFlash` + 建树 + 采样全留设备端；
   - **`Zen 4` 零内存 LUT 道内解包微核（`L3` 5–6 专家 `161–182 → <= 90 µs`）+ 层中跨路栅栏消除（`42 → <= 15 µs/层`）**：用 1 个常量寄存器 + 单周期道内 `vpshufb / 256b-vpermb` + **`vpaddw` `BF16` 指数位直加**（或 `VNNI` 块后单次缩放）根除 Zen 4 `512-bit vpermb` 跨道裂变与 `8 KiB` 内存表端口争抢，L1 微块一次解包扫完全部 `M_e` token；并以 **全 `inter/8` 同维切分**（或按专家完成计数流水）砍掉层中跨双路 xGMI 栅栏；
   - **`1M` 全融合流式 Indexer/Top-512（`+9 ms → <= +1.3 ms/步`）**：单核融合 `m16n8k64` 打分 + 片上 Radix Top-512 + 设备扁平页表，直接拿回 `1M` 下 `7–8 ms/步`。

2. **稠密 `FP8` 与 `BF16 lm_head` 的 `0-ULP` 无损指数压缩（已由实测熵锚定：再省 `~1.47 GiB` 显存 = `+2` 热槽！）**  
   FP4 专家无损熵已饱和（`3.895/4 bit`），但实测**非路由稠密 `FP8 E4M3` 的 4-bit 指数熵仅 `2.61/4 bit`（原样保留符号与尾数即可无损省 `-17.4%`）**，**`BF16 lm_head` 的 8-bit 指数熵仅 `2.58/8 bit`（`DFloat11` 式无损省 `-34%`）**：
   - **解码带宽双赢**：非路由权重每步读取从 `6.88 GB` 降至 `~5.70 GB`（与 `L2` 空窗预取协同，让更多层完整塞入 `96 MB L2`，不重复计账），`T > 0` 读全词表头实打实再省 **`~0.37 ms/步`**；预填期每层仅解压 1 次至 `200 MiB` 临时缓冲，**零算力损耗**；
   - **显存净省 `~1.27–1.47 GiB`**：永久常驻频次热槽免费从 **`S=62/58` 升至 `S=64/60`**！

3. **100% 精确金字塔尾窗 + `PCIe ∥ CPU` 按 `M_e` 双路分流 + `NVMe → GPU BAR1` 真第三总线轨道**  
   - 预填计算 `L20..39` 精确因果金字塔尾窗（`2,541 → 128` 行，与 40 层全算 **100% 逐位等价**），尾窗与多轮增量均按 $\min(330\,\mu\text{s}_{\text{PCIe}},\; 25.6 + c_{\text{route}} M_e\,\mu\text{s}_{\text{CPU}})$ 执行 **`PCIe ∥ CPU` 双路并行切分**；
   - **真第三总线硬件解锁轨道**：在 BIOS 开启 `Above-4G + Resizable BAR`（将当前 `256 MiB BAR1` 扩至 `64/128 GiB`）并验证 Genoa IOD P2P 零 DDR5 绕行后，`4× PCIe 5.0 NVMe`（`45–50 GB/s`）可**完全绕过主机内存直接灌入显存**——预填省去 `6.73 GiB` 锁页池与 `115 GB` DDR5 流量，解码背景换槽预算从 `ds = 4` 跃升至 **`ds = 32..48` 专家/步（`0` CPU 开销）**！

4. **三源无损草稿引擎（`Full-1M SAM` + `REST` 仓库/历史检索 + 会话 N-gram 软先验）与 `t03` 三项式动态建树**  
   - 融合 **显存 `82 MiB` 全上下文 `Full-1M SAM`**（破除 `64K` 盲区）+ **主机内存 `REST` 双语料后缀索引（用户整个代码仓 + 历史轮次/重试输出）** + **在线会话 `Bigram/Trigram` 马尔可夫头对数偏置**（`T>0` 严格同步计入 $q_i$ 保持 `0` 分布偏移）；
   - 按 `t03` 三项式真实边际成本（`0.6–0.9 ms/词`，微核重写后 `0.45–0.65 ms/词`）由 DP 实时动态放行候选枝（`0.07 → 0.09..0.13`），配合 `L20` 漏斗剪枝与 **`3.50 GiB` 锁页暖专家层（`M_e >= 4..5` 零拷贝提升）**。

5. **含 `c=2 Compressor` 半组状态的非对齐精确快照 + Agent 工具提前派发与 `stdout` 流式微块预填**。

---

## 二、物理终审定稿性能目标表（100% 官方精度无损，严格区分实测与 `[估]`）

### 2.1 `1M` 冷 Prefill 与多轮增量响应目标（100% 精确金字塔尾窗）

| 评测场景 | 现役 `v0.6.0` 实测 | 物理理论屋顶 / 下界 | **`DS41-ASM` 定稿目标 / 门禁** | 核心兑现路径 |
|---|---:|---:|---:|---|
| **`64K` 冷预填** | `11,219 – 11,911` *(128行近似)* | `~16,800 tok/s` | **`13,800 – 15,800 tok/s`**<br>*(冲 `16.5K` [待测])* | `SM120a` 原生 `m16n8k32` MLA + 金字塔尾窗 `PCIe ∥ CPU` 并行 (`~0.35–0.45s` [估]) |
| **`128K` 冷预填** | `11,859 – 12,015` *(128行近似)* | `~18,000 tok/s` | **`15,000 – 16,500 tok/s`** | `128K` 单块 (`S=60`) + 每层单次解压稠密权重 (`<8ms`) + 尾窗双路分流 |
| **`512K` / `1M` 冷预填** | `11.4K` / `10.9K` | `~15.8K` / `~14.0K` | **`13.5–14.8K` / `12.2–13.6K`** | `m16n8k64` `FP4×FP4` 流式打分 + 片上融合 Radix `Top-512` |
| **`1M` 多轮追加 `+256` 词** | `~0.7–1.0 s` `[估]` | `~0.42 – 0.52 s` `[估]` | **`TTFT <= 0.52 s`** | 非 `128` 对齐 `Compressor` 快照 `0` 尾重算 + `PCIe ∥ CPU` 分流 |
| **`1M` 多轮追加 `+4K` 词** | `~1.5 – 2.2 s` *(近均匀下界)* | **`~1.45 – 1.85 s`** `[估]` | **`TTFT <= 1.55 – 1.85 s`**<br>*(工具流式预填体感 `<0.45s`)* | `PCIe ∥ CPU` 按 `M_e` 切分 + 工具参数闭合并发执行 & `stdout` 边产边算 |

### 2.2 `c=1` 超级单发 Decode 目标（扣除现役 `64K SAM` 与 `prestash-k=6` 基线，$M^*$ 由 `M0` 定档）

| 单发评测场景 | 现役 `v0.6.0` 实测基线 | 最优宽度 $M^*$ 区间 | 目标步耗 $T$ | 目标接受词数 $\tau$ | **`DS41-ASM` 目标 ($\tau / T$)** |
|---|---:|---|---:|---:|---:|
| **裸 `M=6` 线性基准 (`8K–128K`)** | `23.70 – 24.45 ms` | `M = 6` (单链) | **`16.5 – 18.8 ms`** | — | 禁 `C2` + 五大算子重写 + 稠密/词表头无损压缩 (`S=64`) |
| **`c=1` 开放散文 (`zh / en`)** | `107 – 118 tok/s` ($\tau\approx 2.65$) | `M* ≈ 10..15`<br>*(动态 `0.07→0.11` + `12→6` 漏斗)* | `18.8 – 21.5 ms` | `2.85 – 3.25` | **`130 – 158 tok/s`**<br>*(稳健 **`+18% ~ +34%`**)* |
| **`c=1` 新写代码 / 数学推理** | `130 – 158 tok/s` ($\tau\approx 3.45$) | `M* ≈ 12..18`<br>*(会话 N-gram + `16→8` 漏斗)* | `19.8 – 22.8 ms` | `4.15 – 5.00` | **`190 – 235 tok/s`**<br>*(**`+35% ~ +55%`**)* |
| **`c=1` 代码改写 / JSON / Agent** | `161 – 177 tok/s`<br>*($\tau\approx 4.25$, 含 `64K SAM`)* | `M* ≈ 14..28`<br>*(`Full-1M SAM` + `REST` 仓库索引)* | `21.5 – 26.5 ms` | `5.20 – 7.80` `[估]`<br>*(由 `M0` 双源命中定档)* | **`220 – 325 tok/s`**<br>*(跨文件/重试命中峰值 `360+` [待测])* |
| **`c=1` `950K / 1M` 超长文单发** | `86.4 tok/s` *(异常慢 `+9ms`)* | `M* ≈ 10..16`<br>*(融合 Indexer + `Full-1M SAM`)* | `18.0 – 21.8 ms` | `2.85–3.45` *(通用)*<br>`5.2+` *(`1M` Agent [估])* | **`130 – 168 tok/s`** *(通用 **`+50%+`**)*<br>**`220+ tok/s`** *(`1M` 代码 Agent [待测])* |
| **Agent 并行子请求 (`Fork 2–4`)** | *(不支持)* | `B = 2..4` *(仅计真实并行交付)* | `30.5 – 37.5 ms` | `10.0 – 13.5` | **`310 – 385 tok/s`** *(任务语义等价)* |

---

## 三、全系统架构图

```mermaid
flowchart TD
    subgraph L0["Layer 0: 零代码 OS / 内核 / BIOS 确定性硬件底座"]
        B1["计算核禁 C2 (消除 800us 唤醒尖峰) + performance 调频 + nohz_full & IRQ 隔离"]
        B2["BIOS: APBDIS=1 + 关 DF C-states + Above-4G & Resizable BAR (解锁 64/128G BAR1)"]
    end

    subgraph L1["Layer 1: 纯 Rust 单发网关、REST 仓库索引与流式 Agent 调度器 (ds41-asm-server)"]
        R1["官方 deepseek-recipe-encoding/image + 工具参数闭合提前派发 + stdout 流式微块预填"]
        R2["主机 REST 双语料后缀索引 (用户代码库 + 历史输出, 256-512MB) + 会话 N-gram 软先验"]
        R3["1M 前缀表 (248-bit 宽哨兵) + 非 128 对齐精确快照 (含 c=2 Compressor 半组残余态)"]
    end

    subgraph L2["Layer 2: C++20 裸硅控制面、无损压缩显存池与双通道 DMA (libds41_asm.so)"]
        C1["三级退避显存池: 0-ULP 压缩稠密 FP8 (-17.4%) & DFloat11 lm_head (-34%) -> S=60..64 永久热槽"]
        C2["预填引擎: L0..19 每层单次解压 (<8ms) + 金字塔尾窗/增量块 PCIe || CPU 按 M_e 最优分流"]
        C3["3.50 GiB 锁页暖层 (M_e>=4..5 零拷贝提升) + [ReBAR 解锁后] 4xNVMe -> GPU BAR1 真第三总线直灌"]
    end

    subgraph L3["Layer 3: 五大算子汇编重写的异构双总线计算层"]
        G1["SM120a 常驻 Megakernel (<=115us/层稠密融合, <=1.6ms 步间闭环, <=+1.3ms 1M 融合 Indexer)<br/>寄存器直解压缩指数 + 热专家 L2::evict_first + gpu_wait_cpu 空窗 L2 预取<br/>82MB Full-1M SAM + 动态 DP 建树 (0.07->0.11) + L20 漏斗 + 严格 q_i 追踪 SpecInfer"]
        P1["双路 EPYC 9334 8-NUMA 微核 (<=15us/层固定开销, L3 5-6E <=90us, >=8 TFLOP/s)<br/>1 常量寄存器道内 vpshufb/256b-vpermb + vpaddw 指数直加 / VNNI 块后缩放 + 全 inter/8 无栅栏切分"]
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

## 四、未来实现期目标目录结构

```text
DS41-ASM/
├── CMakeLists.txt                       # 编译 libds41_asm.so (CUDA sm_120a + C++20 Zen 4 AVX-512/VNNI)
├── Cargo.toml                           # 编译 ds41-asm-server (直链官方 deepseek-recipe crates)
├── tools/
│   ├── m0_sys_bios_and_rebar_ab.sh      # M0 第0步零代码 A/B: 禁 C2 / performance / IRQ 隔离 / BAR1 P2P 压测
│   ├── m0_nsys_perf_op_audit.py         # M0 算子剖析: nsys 逐核带宽/步间拆解 + perf stat 每32权重 uop + 稠密块指数熵
│   ├── m0_roofline_trace_sim.py         # M0 三项式 CPU 模型 + PCIe||CPU M_e 切分 + Full-1M SAM/REST 命中模拟器
│   ├── m0_1m_step_profiler.py           # M0 1M 专项拆解: 8K/128K/512K/1M 固定 tau 测纯步时 vs 接受率衰减
│   └── calibrate_confidence_and_probe.py# ConfidenceHead 非最优分支 Isotonic 校准 + L20 Tuned-Lens 漏斗探针拟合
├── include/
│   └── ds41_asm_abi.h                   # 零拷贝 C ABI (支持 REST 外部候选注入、流式微块预填与非对齐快照)
├── csrc/
│   ├── vram_c1_1m_layout.cpp            # 三级退避显存池 (S=60..64 + Full-1M SAM) + 3.5G 锁页暖层 + cpu_dma_latency=0
│   ├── weights_codec_0ulp.cpp           # s2b + 稠密 FP8 4-bit 指数无损编解码 (-17.4%) + BF16 DFloat11 (-34%) 0-ULP 校验
│   ├── prefill_dualbus_pyramid.cpp      # 每层单次解压 + 金字塔尾窗/多轮增量 PCIe || CPU 按 M_e 最优双路分流
│   ├── engine_zen4.cpp                  # 零内存 LUT 道内解包 + 全 inter/8 无层中栅栏切分 + 高准度 L3 预门控 + EBD
│   ├── stage_dma_and_nvme_p2p.cpp       # 12-Slab / 3.5G 暖层 DMA + [ReBAR 解锁后] 4xNVMe -> GPU BAR1 P2P 直灌引擎
│   ├── optane_engram_uring.cpp          # 5.72G 内存 Scale 查表 + 双傲腾 4-Ring io_uring READ_FIXED
│   └── tiered_kvstore_uring.cpp         # ZKV1/NVMe + 含 c=2 Compressor 半组残余状态的非 128 对齐精确快照
├── kernels_sm120/
│   ├── megakernel_decode_sm120.cu       # 常驻融合大核 (<=115us/层稠密流水 + 寄存器直解 FP8/DFloat11 + L2 空窗预取)
│   ├── k1_mhc_norm_mxfp8.cu             # 批不变 mHC 20 轮 Sinkhorn + RMSNorm + A7 MXFP8 量化
│   ├── k2_fp4_mla_stream_topk.cu        # SM120a 原生 m16n8k32 MLA + m16n8k64 流式融合 Top-512 + 1M 无落盘解码核
│   ├── k3_invrope_woa_wob_post.cu       # FP64->FP32 1M InvRoPE + wo_a -> wo_b + mHC_post
│   ├── k5_moe_m16n8k32_and_ebd.cu       # m16n8k32 分组 MoE (强制 L2::evict_first + 直解 s2b) + EBD 精确整数核
│   └── k6_tridraft_funnel_specinfer.cu  # Full-1M SAM + REST 嫁接 + 会话 N-gram 偏置 + 动态 DP + 精确 q_i SpecInfer
├── rust_gateway/                        # 官方分词 + REST 代码仓后缀索引 + 工具提前派发/stdout 流式预填 + 32层 ViT
└── tests/                               # 稠密/DFloat11 0-ULP 对拍、金字塔/Compressor 快照对拍、算子微秒门禁、TVD/SHA 门禁
```

---

## 五、开源许可

本项目采用 [Apache-2.0 License](LICENSE) 开源。