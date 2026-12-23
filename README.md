# DS41-ASM

**DS41-ASM**（*DeepSeek-V4.1-Flash Assembly & Bare-Metal `1M` Super Single-Stream Engine*）是面向 **单卡 NVIDIA Blackwell 工作站 GPU（`SM120a`）+ 双路 Zen 4 `AVX-512` 8-NUMA 主机内存 + 双级 NVMe（Optane + PCIe 5.0 SSD）** 专器专铸的 **`c=1 · 1M` 专属汇编级混合裸硅超级单发引擎** 研发规划仓。

> **战略聚焦（All-In `c=1` Decode & `1M` Prefill / Multi-Turn Hit）**  
> 本引擎彻底放弃通用多租户高并发妥协，**将整机 100% 的显存、双主存带宽（`GDDR7 + 24ch DDR5`）、`PCIe 5.0` 流式通道与 64 核 CPU 算力全部倾注于「单流 `c=1` 极限生成速度」与「`1M` 上下文冷预填 & 多轮增量秒回速度」**。  
> 当前仓库处于 **`架构规划阶段（v4 · CPU 算力/带宽双态屋顶 + 金字塔精确尾窗 + 1M 专项终审校准版，Planning Only）`**，不预设日历工期，按 `M0` 实测驱动逐步推进。

## 文档导航

- **[01 · 双态物理屋顶方程（含 CPU 算力墙）、`c=1 · 1M` 三级退避显存账本与 8-NUMA 内存图谱](docs/01-ROOFLINE-AND-MEMORY-MAP.md)**
- **[02 · 官方 DeepInfer `890 B/tok` FP4 KV、金字塔精确尾窗与 EBD/双档精度规范](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md)**
- **[03 · `SM120a` 常驻 Megakernel、`Zen 4` 算力/带宽双态微核与解码器尾窗 CPU 直算预填](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md)**
- **[04 · 超级单发设计规则（`P_survive >= 0.15` 准入 / `L20` 漏斗 / 门控 `SAM` 嫁接）与 `1M` 多轮增量存储](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md)**
- **[05 · `M0` 五项必测清单、里程碑路线（`M0 → M5`）与 Fail-Closed 验收门禁](docs/05-ROADMAP-AND-VERIFICATION-GATES.md)**

---

## 一、四大核心架构支点

1. **双总线全时满载常驻 Megakernel + `1M` 长文解码退化根治**  
   - **破除 `18.8 ms` 串行互等墙**：利用 `SM120a` 纯 Warp 级 `mma.sync` 构建 **每步 `0` Launch 的单一常驻 Megakernel**——GPU 在等/跑 MoE 期间用预取 Warp 将下层稠密权重预装入 **`96 MB L2`**，CPU 在注意力期间用预门控将冷专家提前读入 **`256 MiB L3`**，向全时满载理论下界 $T^* = (D+E)/(B_g+B_c) \approx \mathbf{15.7\text{ ms}}$ 逼近（且满载最优命中率仅需 $h^* \approx 56\%–63\%$，无需弹性热槽！）；
   - **直击 `1M` 单发最确定 `+25%` 金矿**：现役引擎 `c=1` 从 `128K`（`116.6 tok/s`）到 `1M`（`86.4 tok/s`）存在 **`~9 ms/步` 异常衰减**（而物理上 `1M` Indexer 打分+Top-K 每步仅应增加 `~0.8–1.3 ms`）。通过全融合流式 Indexer + 设备端紧凑页表消除非物理软件损耗，优先拿下 `1M` 长文解码最确定的 **`+25%+`** 回归收益。

2. **100% 数学精确的「编码器全量 + 解码器金字塔尾窗 + CPU 接管尾窗冷专家」极速预填**  
   官方 `DeepInfer` 默认 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=off` 且 `yoco_swa_share_hidden=False`（仅算末尾 `128` 行属于有损截断近似）。要与官方 40 层全量计算 **100% 逐位数学等价**，`L0..L19` 算满 $N$ 行，解码器 `L20..L39` 只需计算精确因果金字塔尾窗：
   $$R_l = 128 + 127 \times (39 - l) \quad (L_{20}: 2,541\text{ 行} \to L_{39}: 128\text{ 行，合计仅 } 2.67\text{ 万 token}\cdot\text{层})$$
   进入解码器尾窗后**立即关闭 PCIe 流式搬运**（免去搬运 20 层 `~119 GB` 冷专家的 `~2.1 s` 潜在耗时），改走 **GPU 热专家 + 8-NUMA CPU 内存直读冷专家**（仅 `~0.45–0.65 s`），配合 `L0..L19` 流式 `m16n8k64` `FP4×FP4` 融合 `Top-512` 冲刺预填算力屋顶。

3. **敬畏 CPU 算力墙的超级单发引擎（`max(带宽, 算力)` 约束下的漏斗宽树与门控嫁接）**  
   基于官方 `DFlash` 一阶马尔可夫因子图（`[golden, noise×(B-1)]` 一次前向即得全块一元分数，零草稿层重跑即可精确计算任意树节点分布与 SpecInfer 残差采样），同时严格纳入 **CPU 冷专家 `M_e >= 3` 时由带宽受限（`36.6 µs/专家`）转为算力受限（`~6 TFLOP/s` ≈ `12 µs/冷路由`，每新增候选词边际成本 `~0.9–1.2 ms`）** 的硬件铁律：
   - **硬准入与紧凑树宽**：经离线 Isotonic 校准 `ConfidenceHead` 后，**凡累计存活概率 $P_{\text{survive}} < 0.15$ 的节点一律禁入**；开放散文最优树宽收敛在 **`M* ≈ 10..16`**（由 `M0` 真实回放锁定），拒绝盲目扩至 `M=24..28` 被 CPU 算力反噬；
   - **三大降本杠杆**：① **`L20` 漏斗剪枝**（`L0..19` 宽树 → `L20` Tuned-Lens 剪枝 → `L21..39` 精简树，被拒节点省掉后 20 层冷路由与 `L20/Reindex` Indexer 打分）；② **路由频次热槽 + 高 `M_e` 热点冷专家优先提升至 GPU**（把高算力密度专家交给 516 TFLOPS GPU，把 `M_e=1` 稀疏专家留给 514 GB/s CPU）；③ **高分门控 + 逐词概率截断的 `SAM` 编辑叶嫁接**（杜绝低置信 16 词长链全拒白烧 `10–15 ms`）。

4. **`c=1 · 1M` 三级退避显存账本与多轮增量秒回体系**  
   100% 对齐 DeepInfer `890 B/tok` 混合 FP4 KV（`V41_FP4_FORMAT` `288 B` + `FP4_INDEX_KV_FORMAT` `68 B` + SWA `528 B`）。显存池专注单发 `1.11M` tokens（仅 `0.95 GiB`），预留充裕驱动余量并提供 `67.9 GiB` 已验证包络下的平滑退避档位；同时将 **`16 GiB DDR5 ZKV1` + `100 GiB` 4×NVMe 多轮增量预填与前缀秒级恢复** 列入主线核心门禁（解决 `1M` 冷预填 ~80s 首字体验痛点）。

---

## 二、物理终审校准性能目标表（严格闭合并包含 CPU 算力墙与 `1M` Indexer 成本）

### 2.1 `1M` 单会话真冷 Prefill 与多轮增量预填目标（默认 100% 精确金字塔尾窗）

| 评测场景 | 现役 `v0.6.0` 实测<br>*(128 行截断近似)* | 物理理论屋顶 | **`DS41-ASM` 务实目标**<br>*(精确金字塔尾窗)* | 物理依据与 `[M0]` 核验项 |
|---|---:|---:|---:|---|
| **`64K` 冷预填** | `11,219 – 11,911` | `~16,500 tok/s` | **`13,200 – 15,200 tok/s`**<br>*(冲刺 `16K+` [待测])* | `L0..19` (`3.26s`) + 解码器金字塔尾窗改走 CPU 冷专家 (`~0.55s` vs PCIe `2.1s`) |
| **`128K` 冷预填** | `11,859 – 12,015` | `~18,000 tok/s` | **`14,500 – 16,000 tok/s`** | `128K` 单块编码器仅过 1 次 PCIe（或 `64K` 退避档 `13.5–15K`） |
| **`512K` / `1M` 冷预填** | `11.4K` / `10.9K` | `~15.8K` / `~14.0K` | **`13.2–14.5K` / `12.0–13.5K`** | `m16n8k64` `FP4×FP4` 流式分块打分 + 核内融合在线 `Top-512` |
| **`1M` 多轮增量 (`+4K` 新输入)** | `TTFT ~1.5–2.2 s` | `< 0.25 s` | **`TTFT < 0.35 – 0.45 s`** | 前缀 `100%` 命中（或 `ZKV1` 换入）+ 增量金字塔尾窗极速续接 |

### 2.2 `c=1` 超级单发 Decode 目标（按 `T_cpu = max(带宽, 算力)` 严格核算，$M^*$ 由 `M0` 回放锁定）

| 单发评测场景 | 现役 `v0.6.0` 单发实测 | **最优宽度 $M^*$ 区间**<br>*(由 `M0` 回放最终定档)* | **目标单步耗时 $T$**<br>*(含 CPU 算力与 Indexer)* | **目标接受词数 $\tau$**<br>*(tok / step)* | **`DS41-ASM` 单发目标**<br>*($\tau / T$, 相对现役增幅)* |
|---|---:|---:|---:|---:|---:|
| **裸线性基准步 (`8K–128K`)** | `23.70 – 24.45 ms` | `M = 6` (单链) | **`17.5 – 19.5 ms`** | — | *(满载理论极限 `15.7 ms`)* |
| **`c=1` 开放散文 (`zh / en`)** | `107 – 118 tok/s`<br>*($\tau \approx 2.65$)* | `M* ≈ 10..14`<br>*(漏斗 `12→6`, $P \ge 0.15$)* | `20.0 – 22.5 ms` | `2.80 – 3.20` | **`125 – 150 tok/s`**<br>*(保守稳健 **`+15% ~ +28%`**)* |
| **`c=1` 新写代码 / 数学推理** | `130 – 158 tok/s`<br>*($\tau \approx 3.45$)* | `M* ≈ 12..18`<br>*(漏斗 `16→8` + 频次热槽)* | `21.0 – 23.8 ms` | `4.10 – 4.90` | **`185 – 225 tok/s`**<br>*(**`+32% ~ +50%`**)* |
| **`c=1` 代码改写 / JSON / Agent** | `161 – 177 tok/s`<br>*($\tau \approx 4.25$)* | `M* ≈ 16..28`<br>*(高分门控 `SAM` 渐进截断)* | `23.5 – 28.5 ms` | `6.50 – 9.80` | **`260 – 365 tok/s`**<br>*(复读密集段逼近现役 `c=4`)* |
| **`c=1` `950K / 1M` 超长文单发** | `86.4 tok/s`<br>*(矩阵实测，异常慢 `+9ms`)* | `M* ≈ 8..14`<br>*(漏斗削减 `L20` Indexer)* | `19.0 – 22.5 ms`<br>*(含 `~0.8ms` Indexer)* | `2.80 – 3.40` | **`125 – 160 tok/s`**<br>*(根治 `+9ms` 退化直赚 **`+45%+`**)* |
| **Agent 并行子请求 (`Fork 2–4`)**<br>*(仅计并行工具参数 / 多段交付)* | *(不支持)* | `B = 2..4` 共享前缀<br>*(不含 `Best-of-N` 废链)* | `32.0 – 39.0 ms` | `10.0 – 13.5`<br>*(有效交付合计)* | **`300 – 370 tok/s`**<br>*(任务语义等价)* |

---

## 三、全系统架构图

```mermaid
flowchart TD
    subgraph L1["Layer 1: 纯 Rust 单发极速网关与多轮 1M 会话管理器 (ds41-asm-server)"]
        R1["Tokio TCP_NODELAY 零缓冲 SSE & Agent 独立子任务 Shared-Prefix Fork (仅计真实并行交付)"]
        R2["直链官方 Rust Crate: deepseek-recipe-encoding & deepseek-recipe-image (对拍 Python test_encoding)"]
        R3["1M 多轮增量 Radix 页表 (248-bit 多模态宽哨兵) & ZKV1/NVMe 秒级前缀恢复调度"]
    end

    subgraph L2["Layer 2: C++20 裸硅控制面与三级退避显存池 (libds41_asm.so)"]
        C1["cuMemGetInfo 自适应三级退避显存池 (严守 3.5+ GiB 驱动硬护栏, S=58..62 永久槽 + 1.11M FP4 KV)"]
        C2["Prefill 引擎: L0..19 64K/128K Layer-Major 流式 DMA -> L20..39 精确金字塔尾窗 (2541->128 行, CPU 算冷专家)"]
        C3["Decode 引擎: 单一常驻 Warp-Specialized Megakernel (0 Launch, L2 稠密预取 + 校准 ConfidenceHead 建树)"]
    end

    subgraph L3["Layer 3: 算力/带宽双态感知的异构双总线计算层"]
        G1["SM120a 核心微核 (1.20 TB/s 有效 GDDR7, 96MB L2)<br/>校准马尔可夫树 (P>=0.15 准入) + 高分门控渐进截断 SAM 嫁接<br/>L0..19 宽树 -> L20 Tuned-Lens 漏斗剪枝 (兼削 1M Indexer 计算量) -> L21..39 精简树<br/>路由频次热槽 + 高 M_e 冷专家动态提升至 GPU"]
        P1["双路 EPYC 9334 8-NUMA 微核 (514 GB/s DDR5, ~6->9 TFLOP/s AVX-512)<br/>注意力期预门控 L3 预装 + L1 块一次解包多路由连乘 (降低 12us/路由算力墙) + EBD [可选]"]
    end

    subgraph L4["Layer 4: 5.72G 内存 Scale 常驻与双 NVMe io_uring 直通层"]
        S1["5.72 GiB Engram Scale 常驻 THP 内存 + 2x Optane P5800X 4-Ring READ_FIXED (单扇区 4K 读, IOPS -50%)"]
        S2["16 GiB DDR5 ZKV1 多轮/多会话秒回池 + 4x PCIe 5.0 NVMe 100 GiB O_DIRECT CLOCK 持久化池"]
    end

    R1 --> R2 --> R3 --> C2
    R3 --> C3
    C1 --> C2
    C1 --> C3
    C2 --> G1
    C3 --> G1
    G1 <-->|"ld.acquire.sys / MONITORX 全时满载流水"| P1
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
│   ├── m0_roofline_trace_sim.py         # M0 必测模拟器: max(带宽, 算力) CPU 模型 + U_tree/R_cold/M_e + 1M 成本
│   ├── m0_1m_step_profiler.py           # M0 1M 专项拆解: 8K/128K/512K/1M 固定 tau 测纯步时 vs 接受率衰减
│   └── calibrate_confidence_and_probe.py# ConfidenceHead 非最优分支 Isotonic 校准 + L20 Tuned-Lens 漏斗探针拟合
├── include/
│   └── ds41_asm_abi.h                   # 极简零拷贝 C ABI
├── csrc/
│   ├── vram_c1_1m_layout.cpp            # cuMemGetInfo 实测定容与三级平滑退避 (128K/S58 <-> 64K/S62)
│   ├── weights_loader.cpp               # safetensors mmap + w13(80)/w2(72) s2b + embed & 5.72G Engram-Scale 驻内存
│   ├── prefill_pyramid_runner.cpp       # L0..19 Layer-Major + L20..39 金字塔尾窗 (2541->128 行 CPU 冷专家直算)
│   ├── engine_zen4.cpp                  # 8-NUMA 预门控 L3 + L1 一次解包多路由加速 (攻克 12us/路由墙) + EBD
│   ├── stage_dma_12slab.cpp             # 64 物理核 vmovntdq 预装 + 12-Slab (6.73G) 锁页 57.2 GB/s 流式 DMA
│   ├── optane_engram_uring.cpp          # 内存 Scale 查表 + 双傲腾 4-Ring io_uring READ_FIXED
│   └── tiered_kvstore_uring.cpp         # 16G ZKV1 + 100G 4xNVMe 多轮增量预填与秒级前缀恢复主线引擎
├── kernels_sm120/
│   ├── megakernel_decode_sm120.cu       # 常驻 Warp-Specialized 解码大核 (L2 稠密预取 + 核内分支 + 高 M_e 提升)
│   ├── k1_mhc_norm_mxfp8.cu             # 批不变 mHC 20 轮 Sinkhorn + RMSNorm + A7 MXFP8 量化
│   ├── k2_fp4_mla_stream_topk.cu        # A2/A3 写核 + m16n8k64 FP4 流式融合 Top-512 + 1M 快速 Decode Top-K
│   ├── k3_invrope_woa_wob_post.cu       # FP64->FP32 1M InvRoPE + wo_a -> wo_b + mHC_post
│   ├── k5_moe_m16n8k32_and_ebd.cu       # m16n8k32 分组 MoE (直解 s2b) + 精确整数块点积 EBD 核
│   └── k6_funnel_tree_specinfer.cu      # 设备端 SAM (高分门控渐进截断) + 校准建树 (P>=0.15) + L20 漏斗 + SpecInfer
├── rust_gateway/                        # Tokio 零缓冲网关 + 官方分词/DSML + 并行工具 Fork + 32层 ViT
└── tests/                               # 金字塔尾窗逐位对拍、1M 多轮增量恢复门禁、EBD/批不变 SHA 门禁
```

---

## 五、开源许可

本项目采用 [Apache-2.0 License](LICENSE) 开源。
