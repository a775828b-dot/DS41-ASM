# DS41-ASM

**DS41-ASM**（*DeepSeek-V4.1-Flash Assembly & Bare-Metal `1M` Super Single-Stream Engine*）是面向 **单卡 NVIDIA Blackwell 工作站 GPU（`SM120a`）+ 双路 Zen 4 `AVX-512` 8-NUMA 主机内存 + 双级 NVMe（Optane + PCIe 5.0 SSD）** 专器专铸的 **`c=1 · 1M` 专属汇编级混合裸硅超级单发引擎** 研发规划仓。

> **战略聚焦（All-In `c=1` Decode & `1M` Prefill）**  
> 本引擎彻底放弃通用多租户高并发妥协，**将整机 100% 的显存、三级总线带宽（`GDDR7 + 24ch DDR5 + PCIe 5.0`）与 64 核 CPU 算力全部倾注于「单会话 `1M` 满窗冷预填速度」与「单流 `c=1` 极限生成速度」**。  
> 当前仓库处于 **`架构规划阶段（v3 · 三总线全时满载 + 金字塔精确尾窗 + 漏斗超级单发版，Planning Only）`**，不预设日历工期，按里程碑实测闭环逐步推进。

## 文档导航

- **[01 · 三总线全时满载方程、`c=1 · 1M` 专属显存账本与 8-NUMA 内存图谱](docs/01-ROOFLINE-AND-MEMORY-MAP.md)**
- **[02 · 官方 DeepInfer `890 B/tok` FP4 KV、金字塔精确尾窗与 EBD/双档精度规范](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md)**
- **[03 · `SM120a` 常驻 Megakernel、`Zen 4` 微内核与解码器尾窗 CPU 直算预填](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md)**
- **[04 · 超级单发七大杠杆（漏斗树验证 / 专家感知选枝 / SAM 深度超块）与双 `io_uring` 存储](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md)**
- **[05 · 测量先行里程碑路线（`M0 → M5`）与 Fail-Closed 验收门禁](docs/05-ROADMAP-AND-VERIFICATION-GATES.md)**

---

## 一、四大核心架构支点

1. **三总线全时满载常驻 Megakernel（打破 `18.8 ms` 串行墙 → 逼近 `15.7 ms` 物理极限）**  
   传统混合引擎每层按“GPU 算稠密 (`D`) → GPU 热专家与 CPU 冷专家并行算 MoE (`E`)”串行推进，下界锁在 $D/B_g + \max(hE/B_g, (1-h)E/B_c) \approx 18.8\text{ ms}$。`DS41-ASM` 利用 `SM120a` 纯 Warp 级 `mma.sync` 特性构建 **每步零 Launch 的单一常驻 Megakernel**：在 CPU 跑第 $l$ 层冷专家期间用预取 Warp 将第 $l+1$ 层稠密权重预装入 **`96 MB L2`**，同时 CPU 在 GPU 跑注意力期间用预门控将冷专家提前读入 **`256 MiB` L3**，使 `1.20 TB/s GDDR7 + 0.50 TB/s DDR5 = 1.70 TB/s` 全程不空转（理论满载下界 $T^* = (D+E)/(B_g+B_c) \approx \mathbf{15.7\text{ ms}}$，且最优热命中率仅需 $h^* \approx 56\%–65\%$，无需堆砌弹性热槽！）。

2. **100% 数学精确的「编码器全量 + 解码器金字塔尾窗 + CPU 接管尾窗冷专家」极速预填**  
   官方 `DeepInfer` 默认 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=off` 且 `yoco_swa_share_hidden=False`（现役 128 行截断实为有损近似）。由于全局 KV 仅由 `L2/8/14/20` 写入（`L20` 源 KV 取自 `L20` 输入），**要与官方 40 层全量计算逐位数学等价，`L0..L19` 算满 $N$ 行，而 `L20..L39` 只需计算精确因果金字塔尾窗**：
   $$R_l = 128 + 127 \times (39 - l) \quad (L_{20}: 2,541\text{ 行} \to L_{39}: 128\text{ 行，合计仅 } 2.67\text{ 万 token}\cdot\text{层})$$
   **关键提速突破**：解码器金字塔尾窗每专家仅分到 `20~40` 个 token，**彻底取消尾窗 `20` 层 `~119 GB` 冷专家的 PCIe 流式搬运（省去 `~2.1 s` 潜在瓶颈）**，直接复用 GPU 热专家 + 8-NUMA CPU 内存直读冷专家路径（仅需 `~0.45–0.65 s`），配合 `L0..L19` `128K` 单块 Layer-Major 与 `m16n8k64` `FP4×FP4` 流式融合 `Top-512`，将冷预填推向算力屋顶。

3. **超级单发（Super Single-Stream）：漏斗树验证 + 专家感知选枝 + `SAM` 深度超块**  
   把 `c=4` 闲置批宽度合理转化为 `c=1` 单流吞吐（$\text{Speed} = \tau(M) / T(M)$）：
   - **同源树相关性 + 专家并集感知选枝**：利用 `DFlash` 一次前向的 $u_1 \dots u_B$、`ConfidenceHead` 与 `MarkovHead` 零层建树，结合离线 `token → 专家先验` 优先纳入不增加新冷专家字节的候选枝（同专家多分支在 Zen 4 `ZMM` 寄存器一次读权连乘）；
   - **`L20` 漏斗形分层剪枝（Funnel Verification）**：仅在编码器 `L0..L19` 承担宽树（`M = 12..20`），在天然边界 `L20` 用低秩 Tuned-Lens 探针剪除低望子树，解码器 `L21..L39` 仅验证存活的 `~6` 个节点（`T=0` 严格逐位一致，`T>0` 仅凭父节点熵剪枝保分布无偏），**树宽额外 MoE 成本直接减半**；
   - **纵深超块 + 异步草稿流水 + 任务级 `Fork 2–4`**：设备端 `SAM` 命中直给 `M = 16..32` 线性超块及跨块续写双假设；验证第 $k$ 步时异步预起草第 $k+1$ 步隐藏 `~1.5 ms` 草稿耗时；网关支持 Agent 独立子请求共享前缀 `Fork 2–4` 吃满物理多流吞吐。

4. **`c=1 · 1M` 专属零碎片显存分配 & 官方 DeepInfer `890 B/tok` FP4 KV**  
   100% 对齐 DeepInfer `V41_FP4_FORMAT`（`288 B`，`A2` 量化后 `E4M3` 精确倒数乘法）+ `FP4_INDEX_KV_FORMAT`（`68 B`）+ SWA `V41_FORMAT`（`528 B`）。因专注单发 `1M`，**纯显存仅需分配 `1.11M` tokens（`0.95 GiB`）**（多会话由 `16 GiB DDR5 ZKV1` + `100 GiB` 4×NVMe 秒级换入），省下的显存全部让渡给 **常驻 `128K` Layer-Major 工作区（`8.57 GiB`）+ 完整无损 `DFlash`（`7.39 GiB`）+ 永久常驻 `S_base = 62` 热槽（`43.42 GiB`，零弹性切换与 `185 ms` 回填代价）**。

---

## 二、物理校准后的性能目标表（严格满足 $\text{tok/s} = \tau / T$ 自洽）

- **目标硬件**：1 × RTX PRO 5000 Blackwell `72 GB`（`SM120a`, `110 SM`, `96 MB L2`, `1.344 TB/s` GDDR7, `71.69 GiB` 可用, `300W`）+ 2 × EPYC 9334（`64C/128T`, `8-NUMA NPS4`, `24ch 377 GiB DDR5`, `514 GB/s`）+ `PCIe 5.0 x16`（`57.2 GB/s`）+ 2 × Optane P5800X + 4 × PCIe 5.0 NVMe SSD。

### 2.1 `1M` 单会话真冷 Prefill 目标（默认 100% 精确金字塔尾窗）

| 上下文长度 | 现役 `v0.6.0` 实测<br>*(128 行截断近似)* | 物理理论屋顶<br>*(330T FP8 / 650T FP4)* | **`DS41-ASM` 务实目标**<br>*(精确金字塔尾窗)* | 关键提速来源与待测核验点 |
|---|---:|---:|---:|---|
| **`64K` 冷预填** | `11,219 – 11,911` | `~16,500 tok/s` | **`13,500 – 15,500 tok/s`**<br>*(冲刺 `16K+` [待测])* | `L0..19` 全量 (`3.26s`) + **解码器金字塔尾窗改走 CPU 冷专家 (`~0.55s` vs PCIe `2.1s`)** |
| **`128K` 冷预填** | `11,859 – 12,015` | `~18,000 tok/s` | **`14,800 – 16,200 tok/s`** | **`128K` 单块 Layer-Major** 编码器冷专家仅过 1 次 PCIe + 金字塔尾窗固定 `~0.55s` |
| **`512K` 冷预填** | `11,420 – 11,464` | `~15,800 tok/s` | **`13,500 – 14,800 tok/s`** | 4×`128K` 编码器块（非末块 0 解码器开销）+ 末块 1 次金字塔尾窗 |
| **`1M` 冷预填** | `10,717 – 10,942` | `~14,000 tok/s` | **`12,200 – 13,500 tok/s`** | `K2` `m16n8k64` `FP4×FP4` 流式分块打分 + 核内融合在线 `Top-512`（零巨型分数表落盘） |

### 2.2 `c=1` 超级单发 Decode 目标（显式列出单步耗时 $T$ 与期望接受词数 $\tau$）

| 单发评测场景 | 现役 `v0.6.0` 单发实测<br>*($T \approx 24.0\text{ ms}$)* | **目标单步耗时 $T$**<br>*(Megakernel + 漏斗)* | **目标接受长度 $\tau$**<br>*(tok / step)* | **`DS41-ASM` 单发目标**<br>*($\tau / T$, 相对现役增幅)* | 转化杠杆说明 |
|---|---:|---:|---:|---:|---|
| **裸单步延迟 (`M=6` 线性基准)** | `23.70 – 24.45 ms` | **`17.2 – 19.2 ms`** | — | *(物理满载屋顶 `15.7 ms`)* | 常驻 Megakernel `L2` 稠密预取 + CPU 预门控 `L3` 预装 |
| **`c=1` 开放散文 (`zh / en`)** | `107 – 118 tok/s`<br>*($\tau \approx 2.65$)* | `18.5 – 20.5 ms`<br>*(漏斗 `M=12→6`)* | `2.85 – 3.15` | **`140 – 162 tok/s`**<br>*(**`+18% ~ +35%`**)* | 受语言内在熵约束；靠底座降 $T$ + 专家感知漏斗树温和提 $\tau$ |
| **`c=1` 新写代码 / 数学推理** | `130 – 158 tok/s`<br>*($\tau \approx 3.45$)* | `19.0 – 21.0 ms`<br>*(漏斗 `M=16→8`)* | `4.20 – 4.85` | **`205 – 245 tok/s`**<br>*(**`+40% ~ +58%`**)* | `ConfidenceHead` 树 + 异步草稿流水隐藏 `1.5ms` + `G16` 词表头 |
| **`c=1` 代码改写 / JSON / 复读 Agent** | `161 – 177 tok/s`<br>*($\tau \approx 4.25$)* | `20.0 – 22.5 ms`<br>*(超块 `M=16..28`)* | `6.50 – 9.20` | **`295 – 420 tok/s`**<br>*(**逼近/追平现役 `c=4`**)* | 设备端 `SAM` `16..32` 深度超块 + 跨块双假设续写 + 编辑叶嫁接 |
| **`c=1` `950K / 1M` 超长文单发** | `86.4 – 115 tok/s` | `19.5 – 21.8 ms` | `3.10 – 3.70` | **`145 – 178 tok/s`** | `L20` `0.14ms` 轻量候选块将后 19 层与 `1M` 长度解耦 + `FP32-mid` |
| **单任务 `Fork 2–4` 并行 Agent**<br>*(任务语义等价，非串行逐位)* | *(不支持)* | `29.0 – 35.0 ms`<br>*(`B=2..4` 共享前缀)* | `10.5 – 14.5`<br>*(多子流合计)* | **`330 – 425 tok/s`** | 网关将并行工具调用参数 / 多文件改写拆为共享 Radix 前缀并发子流 |

---

## 三、全系统架构图（常驻 Megakernel + 金字塔预填 + 漏斗超级单发）

```mermaid
flowchart TD
    subgraph L1["Layer 1: 纯 Rust 单发极速网关与任务级分叉器 (ds41-asm-server)"]
        R1["Tokio TCP_NODELAY 零缓冲 SSE & Agent 并行工具/子任务 Shared-Prefix Fork (B=1..4)"]
        R2["直链官方 Rust Crate: deepseek-recipe-encoding & deepseek-recipe-image (对拍 Python test_encoding)"]
        R3["248-bit 宽哨兵多模态前缀 Radix 页表 & 语法约束位图生成器"]
    end

    subgraph L2["Layer 2: C++20 裸硅控制面与双模执行调度 (libds41_asm.so)"]
        C1["c=1 · 1M 专属静态显存池 (S=62 永久槽 + 1.11M 纯显存 FP4 KV + 常驻 128K Layer-Major 工作区)"]
        C2["Prefill 引擎: L0..19 128K 单块流式 Stage-DMA -> L20..39 精确金字塔尾窗 (2541->128 行, CPU 算冷专家)"]
        C3["Decode 引擎: 单一常驻 Warp-Specialized Megakernel (0 Launch, L2 稠密预取 + 异步草稿流水)"]
    end

    subgraph L3["Layer 3: 1.70 TB/s 三总线全时满载异构计算层"]
        G1["SM120a 核心微核 (1.20 TB/s 有效 GDDR7, 96MB L2)<br/>设备端 64K SAM | L0..19 宽树 -> L20 Tuned-Lens 漏斗剪枝 -> L21..39 精简树<br/>m16n8k64 FP4 流式 Top-512 | m16n8k32 Grouped MoE / EBD 精确整数点积 [待测] | G16 + SpecInfer"]
        P1["双路 EPYC 9334 8-NUMA 微核 (0.50 TB/s 24ch DDR5, 256MB L3)<br/>注意力期预门控 L3 冷专家预装 + 64<->112 动态核 + 同专家多树枝 ZMM 一次读权复用"]
    end

    subgraph L4["Layer 4: 内存 Scale 常驻与双 NVMe io_uring 持久化层"]
        S1["5.72 GiB Engram Scale 常驻 THP 内存 + 2x Optane P5800X 4-Ring READ_FIXED (单扇区 4K 读, IOPS -50%)"]
        S2["16 GiB DDR5 ZKV1 会话秒切池 + 4x PCIe 5.0 NVMe 100 GiB O_DIRECT CLOCK 历史仓库"]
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
│   ├── m0_roofline_trace_sim.py         # M0 离线测量: U_tree(M) vs U_c4(M)、hit(S)、预门控命中率与 h* 求解器
│   └── train_l20_funnel_probe.py        # 离线拟合 L20 Rank-256 Tuned-Lens 漏斗剪枝探针与 Token->专家先验表
├── include/
│   └── ds41_asm_abi.h                   # 极简零拷贝 C ABI
├── csrc/
│   ├── vram_c1_1m_layout.cpp            # cuMemGetInfo 实测定容 (S=62 永久槽 + 1.11M FP4 KV + 128K 工作区)
│   ├── weights_loader.cpp               # safetensors mmap + w13(80)/w2(72) s2b + embed & 5.72G Engram-Scale 驻内存
│   ├── prefill_pyramid_runner.cpp       # L0..19 128K Layer-Major + L20..39 金字塔尾窗 (2541->128 行混合路径)
│   ├── engine_zen4.cpp                  # 8-NUMA 预门控 L3 预装 + 64<->112 动态核 + VNNI EBD [可选] / BF16 微核
│   ├── stage_dma_12slab.cpp             # 64 物理核 vmovntdq 预装 + 12-Slab (6.73G) 锁页 57.2 GB/s 流式 DMA
│   ├── optane_engram_uring.cpp          # 内存 Scale 查表 + 双傲腾 4-Ring io_uring READ_FIXED
│   └── tiered_kvstore_uring.cpp         # 16G ZKV1 + 100G 4xNVMe io_uring 多 1M 会话秒级切换池
├── kernels_sm120/
│   ├── megakernel_decode_sm120.cu       # 常驻 Warp-Specialized 解码大核 (L2 稠密预取 + 核内分支 + 异步草稿)
│   ├── k1_mhc_norm_mxfp8.cu             # 批不变 mHC 20 轮 Sinkhorn + RMSNorm + A7 MXFP8 量化
│   ├── k2_fp4_mla_stream_topk.cu        # A2/A3 写核 + m16n8k64 FP4 流式融合 Top-512 + FP32-mid Split-K 读核
│   ├── k3_invrope_woa_wob_post.cu       # FP64->FP32 1M InvRoPE + wo_a -> wo_b + mHC_post
│   ├── k5_moe_m16n8k32_and_ebd.cu       # m16n8k32 分组 MoE (直解 s2b) + 精确整数块点积 EBD 核
│   └── k6_funnel_tree_specinfer.cu      # 设备端 SAM + 专家感知建树 + L20 漏斗剪枝 + G16 + SpecInfer 残差采样
├── rust_gateway/                        # Tokio 零缓冲网关 + 官方分词/DSML + Agent Fork 2-4 + 32层 ViT
└── tests/                               # 金字塔尾窗 vs 40层全算对拍、EBD/批不变 SHA 门禁、Python encoding 对拍
```

---

## 五、开源许可

本项目采用 [Apache-2.0 License](LICENSE) 开源。
