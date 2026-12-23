# DS41-ASM

**DS41-ASM**（*DeepSeek-V4.1-Flash Assembly & Bare-Metal `1M` Super Single-Stream Engine*）是面向 **单卡 NVIDIA Blackwell 工作站 GPU（`SM120a`）+ 双路 Zen 4 `AVX-512` 8-NUMA 主机内存 + 双级 NVMe（Optane + PCIe 5.0 SSD）** 专器专铸的 **`c=1 · 1M` 专属汇编级混合裸硅超级单发引擎** 研发规划仓。

> **战略聚焦（All-In `c=1` Decode & `1M` Prefill / Multi-Turn Workflow）**  
> 本引擎彻底放弃通用多租户高并发妥协，**将整机 100% 的显存、双主存带宽（`GDDR7 + 24ch DDR5`）、`PCIe 5.0` 流式通道与 64 核 CPU 算力全部倾注于「单流 `c=1` 极限生成速度」与「`1M` 上下文冷预填 & 多轮增量流式响应」**。  
> 当前仓库处于 **`架构规划封板态（v5 · 物理下界严密闭合 + Full-1M SAM + PCIe∥CPU 双路分流定稿版，Planning Only）`**，不预设日历工期，待测试窗口空闲后直接转入 `M0` 实测驱动推进。

## 文档导航

- **[01 · 双态物理屋顶方程、`c=1 · 1M` 三级退避显存账本与 `3.5G` 锁页暖层内存图谱](docs/01-ROOFLINE-AND-MEMORY-MAP.md)**
- **[02 · 官方 DeepInfer `890 B/tok` FP4 KV、金字塔精确尾窗、非对齐 `Compressor` 快照与 EBD 精度规范](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md)**
- **[03 · `SM120a` 常驻 Megakernel（`evict_first` L2 保护）、`Zen 4` 单次解包微核与 `PCIe ∥ CPU` 按 `M_e` 并行预填](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md)**
- **[04 · 超级单发设计规则（两段动态 DP 准入 / `Full-1M SAM` / `L20` 漏斗）与多轮增量流式存储](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md)**
- **[05 · `M0` 七项必测与零成本日志挖掘、里程碑路线（`M0 → M5`）与物理可行 Fail-Closed 门禁](docs/05-ROADMAP-AND-VERIFICATION-GATES.md)**

---

## 一、四大核心架构支点

1. **常驻 Megakernel（受控 `L2` 预取 + 高召回 `L3` 预装）与 `1M` 解码 `+9 ms` 异常退化根治**  
   - **严守物理边界的双侧预取**：每步 `0` Launch 的 `SM120a` 常驻 Megakernel 仅在 **`gpu_wait_cpu` 真实空窗** 内将下层稠密权重预取入 `96 MB L2`，并对全部热专家流强制施加 **`L2::evict_first`** 防止冲刷稠密缓存（收益严格受 $\sum_l \min(\text{gpu\_wait\_cpu}_l, \text{Bytes}_l/B_g)$ 约束，由 `M0` 导出现役逐层遥测直接算出上限）；CPU 侧在现役 `PrestashL3`（`prestash-k=6`）基线上通过轻量学习预门控与跨步树前瞻进一步提升 `256 MiB L3` 冷命中覆盖率；
   - **直击 `1M` 单发最确定 `+25%+` 金矿**：现役引擎 `c=1` 从 `128K`（`116.6 tok/s`）到 `1M`（`86.4 tok/s`）存在 **`~9 ms/步` 非物理退化**（理论 `1M` Indexer 打分+Top-K 仅增 `~0.8–1.3 ms`）。通过单核全融合 `FP4×FP4` 分块打分 + 片上 Top-512 + 设备连续扁平页表根除中间张量落 HBM，优先兑现 `1M` 最确定的提速。

2. **100% 精确「金字塔尾窗」+ `PCIe ∥ CPU` 按 `M_e` 双路并行分流（冷预填与多轮增量通吃）**  
   - 对齐官方默认 `YOCO=off` / `yoco_swa_share_hidden=False`，`L0..L19` 算满 $N$ 行，解码器 `L20..L39` 计算与 40 层全算 **100% 逐位数学等价** 的因果金字塔尾窗 $R_l = 128 + 127(39-l)$（`2,541 → 128` 行）；
   - **按每专家 token 数 `M_e` 动态双路并行（`PCIe ∥ CPU`）**：无论是解码器金字塔尾窗还是多轮 `+256 ~ +4K` 增量预填，活跃冷专家均按 $\min(330\,\mu\text{s}_{\text{PCIe}},\; 36.6 + 12 M_e\,\mu\text{s}_{\text{CPU}})$ 排序切分——**高 `M_e` 专家走 `57.2 GB/s` PCIe 上卡、低 `M_e` 专家留 8-NUMA CPU 并行直算**，将金字塔尾窗从纯 PCIe `~2.1 s` / 纯 CPU `~0.55 s` 进一步压至 **`~0.35 – 0.45 s` `[估]`**，同时逼近多轮 `+4K` 增量的真实物理下界（`~1.5 – 1.9 s`）并配合 **工具 `stdout` 边跑边流式微块预填** 隐藏体感延迟。

3. **敬畏 CPU 算力墙与现役基线的超级单发引擎（两段动态 DP 准入 + **`Full-1M SAM`** + `3.5G` 锁页暖层）**  
   基于官方 `DFlash` 一阶马尔可夫因子图（1 次前向精确求任意树分支分布与 SpecInfer 无偏残差采样）与 **CPU `M_e >= 3` 进入 `~6 TFLOP/s`（`12 µs/冷路由`）算力墙** 的实测事实：
   - **两段动态 DP 实时准入（`0.07 → 0.15`）**：不再一刀切死卡 `0.15` 而误杀窄批节点——建树 DP 按实时边际成本自动在**带宽受限段（`M=6..10`，边际 `~0.5 ms`，准入 `P_survive >= 0.07`）**与**算力受限段（越过拐点后边际 `~1.0 ms`，准入 `P_survive >= 0.15`）**平滑过渡，散文收敛于 `M* ≈ 10..14`；
   - **`1M` 专属杀手锏 —— 全上下文 `Full-1M SAM`（仅占 `~82 MiB` 显存）**：`DFlash` 仅看最近 `128` 词，现役 `64K SAM` 漏掉 `93%+` 的百万长文历史！将设备端后缀自动机直接扩至 **全量 `1M` 上下文**，让 Coding Agent 跨几十万 token 改写/引用旧代码时实现全窗精确召回，并叠加“编辑断链重续门控嫁接 + `<0.15` 渐进截断”；
   - **`3.50 GiB` 锁页暖专家层（`~195` 个次热专家零 `130 µs` 拷贝直推 GPU）**：消除非锁页专家临时提升的 `~130 µs` CPU 拷贝门槛（无锁页需 `M_e >= 11` 才回本），使次热专家在 **`M_e >= 4..5`** 即可零 CPU 开销异步 DMA 提升上卡，配合 `L20` 漏斗剪枝与 Zen 4 **L1 微块一次解包多路由连乘** 三路降本。

4. **`c=1 · 1M` 三级退避显存账本与含 `c=2 Compressor` 半组状态的精确非对齐快照**  
   100% 对齐 DeepInfer `890 B/tok` FP4 KV；显存池在现役 `67.9 GiB` 已验证包络内提供三级安全退避；多轮会话结束点额外保存 **`~2.80 MiB` 非 `128` 对齐精确快照（含残余尾页 + 43 层 SWA + `L2/8/14` `c=2 Compressor` 半组残余状态）**，实现下一轮真正 **0 历史 token 重算**。

---

## 二、物理终审定稿性能目标表（严格区分实测基数与 `[估]` / `[M0 待测]`）

### 2.1 `1M` 冷 Prefill 与多轮增量响应目标（默认 100% 精确金字塔尾窗）

| 评测场景 | 现役 `v0.6.0` 实测 | 物理理论屋顶 / 下界 | **`DS41-ASM` 务实目标** | 物理依据与 `[M0]` 核验项 |
|---|---:|---:|---:|---|
| **`64K` 冷预填** | `11,219 – 11,911` *(128行近似)* | `~16,800 tok/s` | **`13,500 – 15,500 tok/s`**<br>*(冲刺 `16K+` [待测])* | `L0..19` (`3.26s`) + 金字塔尾窗 `PCIe ∥ CPU` 按 `M_e` 并行 (`~0.35–0.45s` [估]) |
| **`128K` 冷预填** | `11,859 – 12,015` *(128行近似)* | `~18,000 tok/s` | **`14,800 – 16,200 tok/s`** | `128K` 单块编码器 + 双路并行金字塔尾窗（`64K` 退避档 `13.8–15.2K`） |
| **`512K` / `1M` 冷预填** | `11.4K` / `10.9K` | `~15.8K` / `~14.0K` | **`13.2–14.5K` / `12.0–13.5K`** | `m16n8k64` `FP4×FP4` 流式分块打分 + 核内融合在线 `Top-512` |
| **`1M` 多轮追加 `+256` 词** | `TTFT ~0.7–1.0 s` [估] | `~0.45 – 0.55 s` [估] | **`TTFT <= 0.55 s`** | 非对齐快照 `0` 重算 + 低 `M_e` 走 CPU / 高 `M_e` 走 PCIe 并行 |
| **`1M` 多轮追加 `+4K` 词** | `TTFT ~1.5 – 2.2 s`<br>*(已近均匀路由下界)* | **`~1.5 – 1.9 s`** [估]<br>*(323 冷专家×`M_e≈60`)* | **`TTFT <= 1.6 – 1.9 s`**<br>*(工具流式预填体感 `<0.5s`)* | `PCIe ∥ CPU` 按 `M_e` 最优切分 + 同域局部性 `[M0 待测]` + 工具 `stdout` 边产边算 |

### 2.2 `c=1` 超级单发 Decode 目标（扣除现役已有 `64K SAM` 与 `PrestashL3` 基线，$M^*$ 由 `M0` 定档）

| 单发评测场景 | 现役 `v0.6.0` 单发实测<br>*(已含 `64K SAM` + `prestash-k=6`)* | 最优宽度 $M^*$ 区间<br>*(由 `M0` 回放定档)* | 目标单步耗时 $T$ | 目标接受词数 $\tau$<br>*(tok / step)* | **`DS41-ASM` 单发目标**<br>*($\tau / T$, 相对现役净增)* |
|---|---:|---|---:|---:|---:|
| **裸线性基准步 (`8K–128K`)** | `23.70 – 24.45 ms` | `M = 6` (单链) | **`17.8 – 19.8 ms`** | — | `gpu_wait_cpu` 窗 `L2` 预取 + 高准度 `L3` + `0` Launch |
| **`c=1` 开放散文 (`zh / en`)** | `107 – 118 tok/s` ($\tau\approx 2.65$) | `M* ≈ 10..14`<br>*(动态 `0.07→0.15` + `12→6` 漏斗)* | `20.0 – 22.5 ms` | `2.80 – 3.20` | **`125 – 150 tok/s`**<br>*(稳健 **`+15% ~ +28%`**)* |
| **`c=1` 新写代码 / 数学推理** | `130 – 158 tok/s` ($\tau\approx 3.45$) | `M* ≈ 12..18`<br>*(`16→8` 漏斗 + `3.5G` 锁页暖层)* | `21.0 – 23.8 ms` | `4.10 – 4.90` | **`185 – 225 tok/s`**<br>*(**`+32% ~ +50%`**)* |
| **`c=1` 代码改写 / JSON / Agent** | `161 – 177 tok/s`<br>*($\tau\approx 4.25$, 已含 `64K SAM`)* | `M* ≈ 14..26`<br>*(`Full-1M SAM` + 编辑断链嫁接)* | `22.5 – 27.5 ms` | `5.00 – 7.50` [估]<br>*(由 `M0` 日志统计定档)* | **`210 – 310 tok/s`**<br>*(长段复读峰值 `350+` [待测])* |
| **`c=1` `950K / 1M` 超长文单发** | `86.4 tok/s`<br>*(矩阵实测，异常慢 `+9ms`)* | `M* ≈ 8..16`<br>*(融合 Indexer + `Full-1M SAM`)* | `19.0 – 22.5 ms` | `2.8–3.4` *(通用)*<br>`5.0+` *(`1M` Agent [估])* | **`125 – 160 tok/s`** *(通用 **`+45%+`**)*<br>**`210+ tok/s`** *(`1M` 代码 Agent [待测])* |
| **Agent 并行子请求 (`Fork 2–4`)** | *(不支持)* | `B = 2..4` *(仅计真实并行交付)* | `32.0 – 39.0 ms` | `10.0 – 13.5` | **`300 – 370 tok/s`** *(任务语义等价)* |

---

## 三、全系统架构图

```mermaid
flowchart TD
    subgraph L1["Layer 1: 纯 Rust 单发网关与流式增量会话调度器 (ds41-asm-server)"]
        R1["Tokio TCP_NODELAY 零缓冲 SSE + 工具 stdout 边产边算微块流式预填 + 有效交付 Fork 2-4"]
        R2["直链官方 Rust Crate: deepseek-recipe-encoding & deepseek-recipe-image (对拍 Python test_encoding)"]
        R3["1M 多轮前缀表 (248-bit 宽哨兵) + 非 128 对齐精确结束点快照 (含 c=2 Compressor 半组尾状态)"]
    end

    subgraph L2["Layer 2: C++20 裸硅控制面、三级显存池与 3.5G 锁页暖层 (libds41_asm.so)"]
        C1["cuMemGetInfo 三级退避显存池 (S=58..62 频次热槽 + 1.11M FP4 KV + 82MB Full-1M SAM)"]
        C2["双路分流预填引擎: L0..19 流式 DMA + 金字塔尾窗/多轮增量 PCIe || CPU 按 M_e 最优并行切分"]
        C3["3.50 GiB 锁页暖专家池 (~195 个次热专家 0 拷贝直推 GPU, M_e>=4..5 即回本; 非锁页 M_e>=11)"]
    end

    subgraph L3["Layer 3: 算力/带宽双态感知的异构双总线计算层"]
        G1["SM120a 常驻 Megakernel (1.20 TB/s GDDR7, 96MB L2)<br/>热专家强制 L2::evict_first + 趁 gpu_wait_cpu 空窗预取下层稠密权重<br/>Full-1M SAM 全窗召回 + 动态 DP 两段准入 (0.07->0.15) + L20 漏斗剪枝"]
        P1["双路 EPYC 9334 8-NUMA 微核 (514 GB/s DDR5, 256 MiB L3)<br/>高于现役 prestash-k=6 的学习预门控 + L1 微块一次解包多路由连乘 + EBD [可选]"]
    end

    subgraph L4["Layer 4: 5.72G 内存 Scale 常驻与双 NVMe io_uring 直通层"]
        S1["5.72 GiB Engram Scale 常驻 THP + 2x Optane P5800X 4-Ring READ_FIXED (IOPS -50%)"]
        S2["16 GiB DDR5 ZKV1 (~0.16s 换入 1M KV) + 4x PCIe 5.0 NVMe 100 GiB O_DIRECT 持久化池"]
    end

    R1 --> R2 --> R3 --> C2
    R3 --> C3
    C1 --> C2
    C1 --> C3
    C2 --> G1
    C3 --> G1
    G1 <-->|"ld.acquire.sys / MONITORX 双向协同"| P1
    C2 --> S1
    C3 --> S1
    C1 <--> S2
```

---

## 四、未来实现期目标目录结构

```text
DS41-ASM/
├── CMakeLists.txt                       # 编译 libds41_asm.so (CUDA sm_120a + C++20 Zen 4 AVX-512/VNNI)
├── Cargo.toml                           # 编译 ds41-asm-server (直链官方 deepseek-recipe crates)
├── tools/
│   ├── m0_offline_telemetry_audit.py    # M0 零上卡现役挖掘: TP1 gpu_wait_cpu 上界 + SAM 编辑断链占比 + 种子路由回放
│   ├── m0_roofline_trace_sim.py         # M0 双态模拟器: max(带宽, 算力) + PCIe||CPU M_e 切分 + 1M SAM 命中评估
│   ├── m0_1m_step_profiler.py           # M0 1M 专项拆解: 8K/128K/512K/1M 固定 tau 测纯步时 vs 接受率衰减
│   └── calibrate_confidence_and_probe.py# ConfidenceHead 非最优分支 Isotonic 校准 + L20 Tuned-Lens 漏斗探针拟合
├── include/
│   └── ds41_asm_abi.h                   # 极简零拷贝 C ABI (支持工具输出流式微块预填与非对齐快照)
├── csrc/
│   ├── vram_c1_1m_layout.cpp            # cuMemGetInfo 三级退避 (含 82MB Full-1M SAM) + 3.5G 锁页暖专家层管理
│   ├── weights_loader.cpp               # safetensors mmap + w13(80+80)/w2(72) s2b + embed & 5.72G Scale 驻内存
│   ├── prefill_dualbus_pyramid.cpp      # L0..19 流式 DMA + 金字塔尾窗/多轮增量 PCIe || CPU 按 M_e 并行切分执行器
│   ├── engine_zen4.cpp                  # 8-NUMA 高准度预门控 L3 + L1 微块一次解包多路由内核 + EBD
│   ├── stage_dma_12slab.cpp             # 12-Slab (6.73G) 连续流式 DMA + 3.5G 锁页暖层零拷贝突发提升
│   ├── optane_engram_uring.cpp          # 内存 Scale 查表 + 双傲腾 4-Ring io_uring READ_FIXED
│   └── tiered_kvstore_uring.cpp         # ZKV1/NVMe + 含 c=2 Compressor 半组状态的非 128 对齐精确快照引擎
├── kernels_sm120/
│   ├── megakernel_decode_sm120.cu       # 常驻解码大核 (热专家 L2::evict_first + gpu_wait_cpu 空窗稠密预取)
│   ├── k1_mhc_norm_mxfp8.cu             # 批不变 mHC 20 轮 Sinkhorn + RMSNorm + A7 MXFP8 量化
│   ├── k2_fp4_mla_stream_topk.cu        # A2/A3 写核 + m16n8k64 流式融合 Top-512 + 1M 无落盘 Decode Indexer
│   ├── k3_invrope_woa_wob_post.cu       # FP64->FP32 1M InvRoPE + wo_a -> wo_b + mHC_post
│   ├── k5_moe_m16n8k32_and_ebd.cu       # m16n8k32 分组 MoE (L2::evict_first + 直解 s2b) + EBD 精确整数核
│   └── k6_full1m_sam_funnel_tree.cu     # 设备端 Full-1M SAM + 两段动态 DP 建树 (0.07->0.15) + L20 漏斗 + SpecInfer
├── rust_gateway/                        # Tokio 零缓冲网关 + 工具流式微块预填 + 并行交付 Fork + 32层 ViT
└── tests/                               # 金字塔尾窗对拍、非对齐 Compressor 快照对拍、1M 步耗门禁、EBD SHA 门禁
```

---

## 五、开源许可

本项目采用 [Apache-2.0 License](LICENSE) 开源。