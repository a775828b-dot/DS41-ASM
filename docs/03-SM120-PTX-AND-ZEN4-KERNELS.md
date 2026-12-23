# 03 · `SM120a` 常驻 Megakernel、`Zen 4` 微内核与解码器尾窗 CPU 直算预填

本文档定义 **`DS41-ASM`** 围绕 **`c=1` 单发极限解码** 与 **`1M` 极速预填** 构建的核心算子架构。

---

## 一、`SM120a` 常驻 Warp-Specialized Megakernel（实现 Decode 三总线全时满载）

### 1.1 为什么 `SM120a` 比 `SM100` 更适合常驻单一大核？
RTX PRO 5000（`110 SM`、`96 MB L2`）采用 **`sm_120a`** 架构：没有 `sm_100a` 的 `tcgen05` 跨 CTA 簇与独立 `TMEM` 生命周期束缚，所有块缩放矩阵乘均是干净利落的 **Warp 级同步指令**（`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` 与 `kind::mxf4...m16n8k64`）。这使我们可以将整步 40 层主干 + 3 层草稿 + 采样回滚熔铸进 **唯一一个常驻 GPU 的持久化大核（Persistent Megakernel，每步 `0` 次 Kernel Launch）**。

### 1.2 Megakernel 内部四类专精 Warp 流水与 `L2 / L3` 双向错位预取

```mermaid
flowchart LR
    subgraph GPU["SM120a 常驻 Megakernel (110 SM, 96 MB L2)"]
        W_SCHED["调度 Warp: 设备端任务表 + SAM/漏斗树/G16/逐行温度原生分支"]
        W_PREF["L2 预取 Warp: 趁等待/执行 MoE 窗口 cp.async.bulk.prefetch.L2<br/>预装第 l+1 层稠密权重 (~70 MB 核心块, evict_last)"]
        W_COMP["计算 Warp 组: 稠密(l) [命中 L2] -> 路由 -> 热专家 MoE(l)"]
        W_SYNC["同步 Warp: ld.acquire.sys 轮询信箱 & 合并 CPU 冷专家部分和"]
    end
    subgraph CPU["8-NUMA Zen 4 (24ch DDR5, 256 MiB L3)"]
        C_PRED["趁 GPU 跑注意力(l): 预门控 (Pre-Gating) 预测第 l 层冷专家<br/>提前从 DDR5 读入各节点 32 MiB CCD L3"]
        C_MOE["真实路由门铃到达后: 冷专家 MoE (高比例直接从 886 GB/s L3 命中)"]
    end

    W_COMP --> W_SYNC
    W_SYNC <--> C_MOE
    W_PREF -.->|"消除下层 HBM 读等待"| W_COMP
    C_PRED --> C_MOE
```

1. **GPU 侧确定性 `L2` 稠密预取（零预测风险，直削 `~1.8 ms`）**：
   - 每层主干非路由权重仅约 `165 MiB`（其中 `wq_a/b, wo_a/b, shared` 核心热块约 `70–120 MB`）；
   - 在每层 CPU 计算冷专家的窗口期，专用预取 Warp 调用 `cp.async.bulk.prefetch.L2`（带 `evict_last` 驻留提示）将第 $l+1$ 层稠密权重提前拉入 `96 MB L2`，使下一层注意力与投影直接跑在片上 L2 高带宽上（`[M2 实测校准]` 最佳预取字节比例与 SM 配比）。
2. **CPU 侧预门控 `L3` 冷专家预装（向 `15.7 ms` 全时满载逼近）**：
   - 在 GPU 执行第 $l$ 层注意力与 `wo_a/b` 的 `~150–200 µs` 期间，CPU 8-NUMA 节点不再空等门铃，而是利用第 $l$ 层注意力前隐状态快速跑一次轻量线性预门控（Pre-Gating），将预测出的高概率未命中冷专家提前从本地 DDR5（`514 GB/s`）流式读入 `8 × 32 MiB = 256 MiB` CCD L3（实测 L3 读带宽 **`886 GB/s`**）。
3. **满载态下的双向动态配平（K4 反向溢流的正确触发条件）**：
   - 仅当 `L2 + L3` 双向预取进入满载态、或遇到特定高热命中层使 $T_{\text{GPU}}(l) > T_{\text{CPU}}(l) + \tau_{\text{guard}}$ 时，调度 Warp 才将 `1~3` 个轻载热专家原地改派进 Mapped Mailbox 交由 CPU 代算。
4. **零条件图限制的核内原生控制流**：
   - 设备端 `64K SAM` 跳草稿、`L20` 漏斗树剪枝、`LMHEAD_G16` 未认证行回退、异步草稿流水全部是 Megakernel 内部的普通设备端分支，天然规避 CUDA Graph 条件体内禁放 Host 节点与多流汇合的驱动限制。

---

## 二、核心计算子核规范（Prefill 独立高速核 + Megakernel 设备函数库）

1. **`K1`（批不变 `mHC` + `RMSNorm` + `A7 MXFP8`）**：寄存器内 `20` 轮单 Warp `__shfl_xor_sync` Sinkhorn + 固定归约树 `RMSNorm` + `1.75 × 2^8` `UE8M0` 量化。
2. **`K2`（`890 B/tok` FP4 MLA + `m16n8k64` 流式分块打分融合在线 `Top-512`）**：
   - **长文 Prefill 核心**：彻底放弃对 RMSNorm Indexer `K` 无效的范数上界剪枝，改用 `sm_120a` 原生 `mma.sync...kind::mxf4...m16n8k64`（`1,032 TFLOPS` 峰值）沿历史序列以 `Tile_K = 1024` 流式计算 $\sum_h \operatorname{ReLU}(q_h \cdot k) w_h$，**直接在片上 Shared Memory / Warp 寄存器内完成流式 Radix `Top-512` 归并**，零百 GB 分数矩阵落盘；
   - **两级候选解耦**：`L20` 仅对尾窗 Query 生成 `2048 × 8 = 16,384` 候选位置供 `L24/28/32/36` 重排；主注意力读核全程保持 **`FP32-mid` Split-K**。
3. **`K3a / K3b`（`InvRoPE + wo_a` → `wo_b + mHC_post`）**：按 `8192` 维全规约边界自然拆为两步紧邻工序，解码 `M <= 48` 走 FP8 分组 Einsum 零反量化快道。
4. **`K5`（`m16n8k32` 分组 MoE 直解 `s2b` + 可选 `EBD` 精确整数核）**：
   - Prefill 走 `m16n8k32` Tensor Core 并在寄存器内 3 指令直解 `w13(80)/w2(72)` `s2b` Scale（每块 `L0..19` 省 `~5.1 GB` PCIe 流量）；
   - Decode 提供标准 `m16n8k32` 快道与 **精确整数块点积 `EBD` 模式**（GPU `IMMA s8` 3-limb ↔ CPU `AVX-512 VNNI vpdpwssd` 逐位一致）。

---

## 三、极速精确 Prefill：编码器 `128K` 单块流式 DMA + 解码器金字塔尾窗 CPU 直算

### 3.1 攻克 `64K / 128K` 预填的隐藏 2 秒瓶颈
剖析现役 `64K` 冷预填（约 `5.5 s`，`11.9K tok/s`）的物理组成：
- **前半场（编码器 `L0..L19` 全量 `N` 行 + `L20` 全量源 KV 投影）**：
  - `64K` 计算约 `3.26 s`（`128K` 约 `6.5 s`）；`20` 层冷专家约 `115 GB` 经 `12-Slab`（`6.73 GiB` 7-NUMA 锁页池，由空闲的 `64` 个物理 CPU 核以 `vmovntdq` 并发预装）按 `57.2 GB/s` 连续流式 H2D 传输仅需 `~2.01 s`，**可被 `3.26 s / 6.5 s` 的编码器计算完全掩盖**！
- **后半场（解码器 `L20..L39` 精确金字塔尾窗：$R_l = 128 + 127(39-l)$，`2,541 → 128` 行）**：
  - 若后 20 层沿用编码器的 PCIe 流式搬运模式，为了区区 `2.67 万` token·层（每专家仅分到 `20~40` 个 token！）又要经 PCIe 搬运 `20` 层 `~119 GB` 冷专家，**凭空烧掉 `~2.1 s` 未被掩盖的 PCIe 时间**！
  - **`DS41-ASM` 决胜设计**：一进入 `L20` 金字塔尾窗，**立即关闭 PCIe Stage-DMA，无缝切入「GPU 常驻 `S=62` 热专家 + 8-NUMA CPU 内存直读冷专家」混合执行路径**！
    - 8-NUMA CPU 从 `500 GB/s` 本地 DDR5 扫一遍后 20 层活跃冷专家（约 `101 GB`）仅需 `~0.20 s` 带宽时间，加上约 `3.9 TFLOP` 的 `AVX-512` 矩阵乘（112 线程下 `~0.25 s`），**整个 100% 精确金字塔尾窗仅耗时 `~0.45 – 0.65 s`（较 PCIe 搬运立省 `~1.5 s+`）**！
    - 这使 `64K` 精确冷预填总耗时有望从 `5.5 s` 压向 **`~3.9 – 4.5 s`（`14.5K – 16.5K tok/s` `[M0 首测时间线确认]`）**，`128K` 单块压向 **`~7.8 – 8.6 s`（`15.0K – 16.5K tok/s`）**！

---

## 四、`Zen 4` 8-NUMA 汇编微内核（`64 ↔ 112` 动态核 + 同专家多树枝 `ZMM` 复用）

1. **带宽态 vs 算力态动态切换**：
   - `M_e <= 2` 低复用度时运行 **64 物理核（`lanes = 8`）** 锁住 **`514 GB/s`** 峰值 DDR5 带宽；
   - 宽树验证（多树枝命中同一冷专家 `M_e >= 3`）或金字塔尾窗（`M_e ≈ 20..40`）时，零 `futex` 唤醒至 **112 线程（`lanes = 14`）**（恒留 16 个隔离逻辑核给双傲腾/NVMe `io_uring` 与网关），吃满 `vdpbf16ps` / `vpdpwssd` 双发射算力管道。
2. **同冷专家多树枝一次读权复用**：对同一冷专家收集到的 `M_e` 个候选树 token，按 `M_tile = 4` 分块在 L1 局部栈累加，**18.8 MB 专家权重从 DDR5 读入 `ZMM` 一次即可连乘全部树分支**，严守不调用软件 `_mm_prefetch`、不超 `R=4` 展开的 Zen 4 微架构铁律。
