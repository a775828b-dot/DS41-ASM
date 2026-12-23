# 03 · `SM120a` 常驻 Megakernel（`evict_first` L2 保护）、`Zen 4` 单次解包微核与 `PCIe ∥ CPU` 按 `M_e` 并行预填

本文档定义 **`DS41-ASM`** 围绕 **`c=1` 单发极限解码**、**`1M` 长文步耗根治** 以及 **`PCIe ∥ CPU` 按 `M_e` 双路并行精确预填** 构建的核心算子架构。

---

## 一、`SM120a` 常驻 Warp-Specialized Megakernel（受控 `L2` 预取 + `3.5G` 锁页暖层提升）

### 1.1 `SM120a` 纯 Warp 级常驻单一大核优势
RTX PRO 5000（`110 SM`、`96 MB L2`）采用 **`sm_120a`**：块缩放矩阵乘均为纯净的 Warp 级同步指令（`mma.sync.aligned.kind::mxf8f6f4...m16n8k32` 与 `kind::mxf4...m16n8k64`），无 `sm_100a` `TMEM` 跨簇生命周期束缚，可将整步 40 层主干 + 3 层草稿 + 设备端 `Full-1M SAM` 与动态建树熔铸进 **唯一常驻 Megakernel（每步 `0` Launch）**。

### 1.2 严守物理边界的 `L2 / L3` 协同与 `3.50 GiB` 锁页暖层动态提升

```mermaid
flowchart LR
    subgraph GPU["SM120a 常驻 Megakernel (110 SM, 96 MB L2, 516 TFLOPS)"]
        W_SCHED["调度 Warp: Full-1M SAM + 两段动态 DP 建树 (0.07->0.15) + L20 漏斗原生分支"]
        W_COMP["计算 Warp 组: 稠密(l) [命中 L2] -> 路由 -> 热专家 & 暖层提升专家 (强制 L2::evict_first!)"]
        W_PREF["L2 预取 Warp: 仅在 gpu_wait_cpu 空窗期内 cp.async.bulk.prefetch.L2<br/>预装第 l+1 层稠密权重 (evict_last, 不与热专家抢 HBM)"]
        W_SYNC["同步 Warp: ld.acquire.sys 轮询信箱 & 合并 CPU 低 M_e 冷专家部分和"]
    end
    subgraph CPU["8-NUMA Zen 4 (514 GB/s DDR5, 256 MiB L3, 3.5G 锁页暖层)"]
        C_WARM["3.50 GiB 锁页暖专家层 (~195 个次热专家): M_e>=4..5 零拷贝异步 DMA 上卡"]
        C_PRED["趁注意力窗口 (~150-200us [估]): 高准度学习预门控提升 L3 命中 (超越现役 prestash-k=6)"]
        C_MOE["真实路由到达后: 专攻 M_e=1..3 稀疏冷专家 + L1 单次解包处理剩余多路由专家"]
    end

    W_COMP --> W_PREF --> W_SYNC
    C_WARM -.->|"57.2 GB/s 零 CPU 拷贝"| W_COMP
    W_SYNC <--> C_MOE
    C_PRED --> C_MOE
```

1. **仅限 `gpu_wait_cpu` 空窗的 `L2` 稠密预取 + 热专家强制 `L2::evict_first`（严禁互抢与冲刷！）**：
   - **时序纪律**：在 GPU 计算本层热专家期间预取下层稠密权重只会与热专家争抢同一条 `1.20 TB/s` GDDR7 总线。因此 `W_PREF` **仅在计算 Warp 完成本层热专家、进入等待 CPU 信箱的 `gpu_wait_cpu_l` 空窗期内** 才发起下层稠密权重的 `cp.async.bulk.prefetch.L2`（净收益上限为 $\sum_l \min(T_{\text{gpu\_wait\_cpu}}^{(l)}, \text{Bytes}_l / B_g)$，`M0` 直接导出现役 TP1 逐层 `gpu_wait_cpu` 遥测即可精确算出！）；
   - **L2 防冲刷硬约束**：每层热专家读取量约 `~300 MB`，若默认驻留 L2 会把刚预取进来的 `70–120 MB` 稠密权重冲刷殆尽！因此 `K5` MoE 内核对所有热专家与提升专家指针**强制使用 PTX `ld.global.L2::evict_first`（或 `cudaAccessPolicyWindow` 流式旁路策略）**，而稠密权重绑定 `evict_last`。
2. **基于现役 `PrestashL3` 基线之上的高召回学习预门控**：
   - 明确现役 `24 ms` 基线已含 `PrestashL3`（`prestash-k = 6`）。`DS41-ASM` 在注意力窗口（`~150–200 µs` `[估]`）内利用低秩线性预门控 + 跨步树拓扑前瞻，重点提升**宽树多分支冷专家未命中集合的预测召回率**，只计实测超越 `prestash-k=6` 的净增量。
3. **两级阈值的拥挤冷专家动态提升（`3.50 GiB` 锁页暖层 `M_e >= 4..5` vs 非锁页长尾 `M_e >= 11`）**：
   - 非锁页专家走 PCIe 前需耗费全机 **`127–131 µs`** CPU 拷贝（抵消约 10 条冷路由算力），唯有 **`M_e >= 11`**（如深 `SAM` 长链反复命中同一冷专家）才值得临时拷贝提升；
   - 为攻克日常宽树 `M_e = 4..10` 的高频算力痛点，利用充裕的 `VmLck` 余量常驻 **`3.50 GiB` 锁页暖专家层**（收纳热槽之外最常用的 **`~195` 个次热专家**，每层约 5 个，预排为 `gpu_wire_format`）：命中暖层且预测 **`M_e >= 4..5`** 时，**零 CPU 拷贝、零额外 DDR5 写流量**直接由异步 DMA 引擎推上 GPU Tensor Core 执行！
4. **严格受限的反向溢流**：仅在带宽受限且 GPU 慢于 CPU 时将 **`M_e == 1` 单路由热专家** 改派给 CPU；严禁溢流 `M_e >= 3` 多路由专家。

---

## 二、核心计算子核规范（含 `1M` 解码 `+9 ms` 异常退化根治核）

1. **`K1`（批不变 `mHC` + `RMSNorm` + `A7 MXFP8`）**：单 Warp `20` 轮 `__shfl_xor_sync` Sinkhorn + 固定归约树 `RMSNorm` + `1.75 × 2^8` `UE8M0` 量化。
2. **`K2`（`890 B/tok` FP4 MLA + 流式 `m16n8k64` 融合 `Top-512` + `1M` 无落盘解码核）**：
   - **长文 Prefill**：`sm_120a` `mma.sync...kind::mxf4...m16n8k64`（`1,032 TFLOPS`）按 `Tile_K = 1024` 流式打分并在片上寄存器/SMEM 内直接完成 Radix `Top-512` 归并，零分数矩阵落 HBM；
   - **`1M` Decode `+9 ms` 退化根治**：针对现役 `128K`（`116.6 tok/s`）→ `1M`（`86.4 tok/s`）异常多出的 `~9 ms/步` 非物理损耗，将 **`FP4×FP4` 分块打分 + 片上 Warp `Top-512` + 设备常驻连续扁平页表直取 + `FP32-mid` Split-K 主注意力** 彻底融合，将 `1M` 相对 `128K` 的步耗增量压回理论物理值（**`<= +0.8 ~ 1.3 ms`**），锁定 **`+25%+`** 确定性 `1M` 收益。
3. **`K3a / K3b`（`InvRoPE + wo_a` → `wo_b + mHC_post`）** 与 **`K5`（带 `L2::evict_first` 的 `m16n8k32` 直解 `s2b` MoE + 可选 `EBD` 精确整数核）**。

---

## 三、`PCIe ∥ CPU` 按 `M_e` 双路并行分流预填（同时加速金字塔尾窗与多轮 `+256 ~ +8K` 增量！）

### 3.1 统一双路分流法则（Per-Layer `M_e`-Sorted Dual-Bus Partitioning）
在任何“活跃 token 数不足以靠纯计算完全掩盖整层 `5.9 GB` 冷专家 PCIe 搬运”的预填阶段——包括 **解码器 `L20..L39` 精确金字塔尾窗（`2,541 → 128` 行）** 与 **多轮对话 `+256 ~ +8K` 增量预填的前 20 层**——现役“要么全走 PCIe 搬运、要么全留 CPU 硬算”的单路策略都不是物理最优！

`prefill_dualbus_pyramid.cpp` 在每层路由完成后立即统计各冷专家分到的 token 数 $M_e$ 并降序排列，切成首尾两段**同时并行执行**：
- **高 $M_e$ 头部段 → 走 `57.2 GB/s` PCIe `12-Slab` 流式上 GPU**（每专家固定耗费 PCIe 时间 **`~330 µs`**，上卡后 `516 TFLOPS` 计算仅需几微秒）；
- **低 $M_e$ 长尾段 → 留 8-NUMA CPU 本地 DDR5 原地计算**（每专家耗费 **`36.6 µs + 12 µs × M_e`**，当 $M_e < 25$ 时比搬上 PCIe 更快，且完全不占 PCIe 通道！）；
- **动态均衡切分点 $k^*$**：取满足 $\sum_{i=1}^{k^*} 330\,\mu\text{s} \approx \sum_{i=k^*+1}^{U_{\text{cold}}} (36.6 + 12 M_{e,i})\,\mu\text{s}$ 的唯一分界点，让 PCIe 5.0 总线与 8-NUMA CPU 同一时刻收工！

### 3.2 在两大场景下的直接收益
1. **`64K / 128K` 冷预填**：`L0..L19` 全量块计算（`3.26 s / 6.5 s`）完全掩盖 `2.01 s` 连续流式 PCIe；一进入 `L20..L39` 金字塔尾窗立即切入 **`PCIe ∥ CPU` 按 `M_e` 双路分流**——上层宽窗（`L20..29`, `2541→1398` 行）高 `M_e` 专家走 PCIe 与低 `M_e` CPU 并行，下层窄窗（`L30..39`, `1271→128` 行）主要由 CPU 瞬时扫完，将整个 100% 精确金字塔尾窗从纯 PCIe 的 `~2.1 s`（或纯 CPU 的 `~0.55 s`）压至 **`~0.35 – 0.45 s` `[估]`**！
2. **`1M` 多轮 `+256 ~ +4K` 增量预填**：在 `+4K`（`~323` 冷专家，均值 $M_e \approx 60$）下，`PCIe ∥ CPU` 双路并行直接贴紧 **`~1.5 – 1.9 s`** 物理理论下界（`+256` 压入 **`<= 0.55 s`**）。

---

## 四、`Zen 4` 8-NUMA 双态汇编微核（L1 微块一次解包攻克 `12 µs/路由` 算力墙）

1. **根因诊断**：真机微基准在 `M_e >= 3..4` 时掉入 `~6.0 TFLOP/s`（`12 µs/路由`，仅为 Zen 4 理论峰值一半），主因是 `MXFP4` 的 `vpermb` 查表解包与 `s2b` 指数展开占据了约一半发射槽位。
2. **L1 `[K_blk=64, N_blk=32]` 微块一次解包多路由连乘**：当 `M_e >= 3` 时，将 `1 KiB` 原始权重微块在 `32 KiB` L1D / `ZMM` 内**仅解包 1 次为 `2 KiB` `BF16`**，随即用纯 `vdpbf16ps` 连续乘完该专家名下全部 `M_e` 个路由 token，把解包开销摊薄 `M_e` 倍（目标推至 **`8.5 – 9.5 TFLOP/s` ≈ `7.5 – 8.5 µs/路由` `[M0 M_e=1..16 微基准实测]`**），并配合 `64C`（带宽态）↔ `112T`（算力态）零 `futex` 动态切换。