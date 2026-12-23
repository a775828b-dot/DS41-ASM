# 03 · `SM120a` CuTe/PTX 融合核、`Zen 4` 微内核、错峰 DMA 与双总线反向溢流

本文档定义 **`DS41-ASM`** 算子层（`kernels_sm120/` 与 `csrc/engine_zen4.cpp`）的底层指令规范与跨总线协同机制。

---

## 一、`SM120a`（Blackwell 工作站核心）ISA 约束与六大融合内核

> **硬件指令集红线（`sm_120a` vs `sm_100a`）**  
> RTX PRO 5000 / 6000 系列采用 **`sm_120a`** 架构，**不包含** 数据中心 B200（`sm_100a`）专属的 `tcgen05`、Tensor Memory (`TMEM`) 或 2-CTA Pair Cluster 指令。  
> 全部块缩放张量计算统一编译为 `-arch=sm_120a`，直接调用原生 `mma.sync.aligned.m16n8k64.row.col.kind::mxf8f6f4.block_scale` PTX 指令、`cp.async.bulk.tensor` TMA 异步搬运以及 `cvt.rn.satfinite.e2m1x2.f32` 硬件量化指令，将单步 Decode 内核启动次数从传统框架的 `~720` 次压降至 **`~160` 次（单步净省 `~1.8 ms` 调度与 HBM 读写往返）**。

### 1.1 `K1`：`k1_mhc_norm_mxfp8.cu`（四流超连接 + RMSNorm + MXFP8 一步融合）
- **职责**：将 `mHC` 前混合、`20` 轮 Sinkhorn 双随机矩阵归一化、`RMSNorm (eps=1e-20)` 以及 `128×4` Swizzled `MXFP8 (E4M3 + UE8M0)` 量化合并为单次 HBM 读写。
- **寄存器级流水**：
  1. 每个 CTA 加载单 token 的 `HcState [4, 5120]` BF16 至寄存器组，在 `FP32` 补偿精度下完成 `4×4` 投影系数点积；
  2. 在 **单个 Warp 内仅凭 `__shfl_xor_sync`** 完成 `20` 轮 Sinkhorn 行列交替归一化（`0` Shared/Global Memory 落盘）；
  3. 原地写回更新后的 `HcState`，同时在寄存器内合成主干输入 `x [5120]`、求平方和完成 `RMSNorm`，并按每 `32` 通道执行 `A7` 精确 `1.75 × 2^8` `UE8M0` 量化，直出供 `wq_a` / `Shared` / `MoE` 消费的 `MXFP8` 张量。

### 1.2 `K2`：`k2_fp4_flash_mla_csa2.cu`（`890 B/tok` 混合 FP4 MLA + Higham `CSA2` + `FP32-mid`）
- **写路径（源层 `L2, L8, L14, L20` + SWA 环）**：
  - 源层压缩潜向量经 Inverse-RoPE 后，同核并行写出 `288 B` `V41_FP4_FORMAT` 主 KV（遵循 `A2` 先量化 `E4M3` Scale 再乘 `FP32` 精确倒数）与 `68 B` `FP4_INDEX_KV_FORMAT` 索引器 `K`（`A3` `cvt.rn.satfinite.e2m1x2.f32`），局部窗口同步更新 `StateBlock` 中的 `528 B` `V41_FORMAT` SWA 环；
  - 每封口一个 `64-token` 索引物理块，顺带在寄存器内归约写出 32 个索引头的块范数上界 `page_upper_norm [64 B]`。
- **读路径（Higham 认证剪枝 + `FP32-mid` Split-K）**：
  - 在 `L2/L8/L14`（长文预填）及 `L20`（解码候选生成，`L24/28/32/36` 在 `L20` 产出的 `2048×8 = 16,384` 候选集内重排）扫描前，先用当前 Query 与 `page_upper_norm` 计算带 Higham 浮点舍入裕度的严格上界 $U_p$；凡 $U_p < \theta_{\text{top-512}}$ 的历史块整块跳过 HBM 读取（`512K–1M` 实效剪除率 `> 95%`，数学保证 `Top-512` 集合 **`0 / 512` 误差**）；
  - Split-K 主注意力核直接在寄存器解包 `288 B` FP4 主 KV（较 FP8 KV 减少 **`45.5%`** HBM 读带宽），Stage-1 中间部分和 `O_partial` / `LSE_partial` 全程维持 **`FP32`**，Stage-2 归约后再转 `BF16`。

### 1.3 `K3`：`k3_invrope_woa_wob_post.cu`（注意力后处理与四流残差融合）
- 读取启动期 `FP64 → FP32` 预计算的 `1M` `cos_sin_table`，在单核内串接 Inverse-RoPE → `FP8` 分组 `wo_a` Einsum（解码小批量 `M <= 48` 零反量化直算）→ `wo_b` 块缩放 GEMM → `mHC_post` 四流残差写回。

### 1.4 `K4`：`k4_router_spill_shared.cu`（路由评分 + `1.66 TB/s` 双总线反向溢流分派）
- **痛点根源**：在 `75 槽/层` 高常驻热槽下，解码步经常出现某层 `24` 个活跃专家中 `19` 个命中 GPU 热槽、仅 `5` 个落入 CPU 冷专家——此时 GPU 需算 `~315 µs`，而 8-NUMA CPU `~195 µs` 算完后空转等待 GPU **`120 µs`**（40 层累计浪费 `> 2.3 ms` 的 `480 GB/s` DDR5 带宽）。
- **逐层 `< 3 µs` 热专家反向溢流负载均衡算法**：
  1. 单 Warp 完成 `384` 专家 `sqrtsoftplus` + `noaux_tc` `Top-6` 选路与 `1.5×` 归一化后，位图统计命中 GPU `75` 热槽的专家集合 $\mathcal{H}$（大小 $k_{\text{hot}}$）、其中仅被 `1` 个 token 命中的**轻载热专家子集** $\mathcal{H}_1$（大小 $k_1$），以及未命中冷专家数 $k_{\text{cold}}$；
  2. 代入离线标定的双端耗时线性模型 $T_{\text{GPU}}(k) = t_{g0} + \alpha_g k$（`~15.8 µs/E`）与 $T_{\text{CPU}}(k) = t_{c0} + \alpha_c k$（`~37.5 µs/E`）：
     $$\Delta = \min\!\left(k_1,\; \max\!\left(0,\; \left\lfloor \frac{T_{\text{GPU}}(k_{\text{hot}}) - T_{\text{CPU}}(k_{\text{cold}}) - \tau_{\text{guard}}}{\alpha_g + \alpha_c} \right\rfloor \right)\right)$$
  3. 当 $\Delta > 0$ 时，核内原地将 $\mathcal{H}_1$ 中前 $\Delta$ 个轻载热专家改标为 `ROUTE_CPU_SPILL`，随冷专家一并经 `st.release.sys.global` 写入 Zero-Copy 信箱交由 8-NUMA CPU 并行代算！
  4. **零拷贝与严格确定性**：主机 8-NUMA DDR5 本就完整持有全部 `384` 专家的 `s2b` 权重，**溢流 `0` 字节权重搬运**；双端均按精确 `MXFP4 × UE8M0` 反量化并在统一 `FP32` 归约序下按固定专家槽序累加，`T=0` 输出 `SHA-256` 100% 恒等。

### 1.5 `K5`：`k5_grouped_moe_s2b.cu`（GPU 寄存器直解 `s2b` 的分组专家 GEMM）
- **解码模式**：直接消费常驻 `75` 热槽中的预展开 `MXFP4 + UE8M0` 权重，核尾融合 `SwiGLU (swiglu_limit = 10.0)` 与门控加权；
- **预填 `Layer-Major` 模式**：主机 DMA 仅向 GPU 双缓冲 Staging 传输紧凑 `MXFP4` 权重 + **`2-bit s2b` 压缩 Scale 流（附带该层静态 `0xFF` 逃逸侧表切片，整趟 `L0..L19` 少传 `~9.5 GB` PCIe 流量）**；TMA 载入 Shared Memory 后，Warp 在执行 `mma.sync...block_scale` 前仅用 `3` 条整数位操作指令（`prmt.b32` + `shr/and` + `add`，`tag == 0xFF` 分支查侧表）在寄存器内无损还原 `UE8M0` Scale。

### 1.6 `K6`：`k6_spec_ytree_g16_epilogue.cu`
- 负责条件单图尾部的树注意力掩码 `<= 12×12` Online-Softmax 合并、`T=0` `LMHEAD_G16` 上下界认证粗筛、残差耦合接受采样、被拒分支 KV 页指针原地回滚与 `CommitKvProj` 草稿 KV 提交（详见 `04` 号文档）。

---

## 二、双路 EPYC 9334（Zen 4）8-NUMA 汇编微内核与物理绑核拓扑

### 2.1 `112 + 16` 硬件物理核隔离图谱
双路 EPYC 9334 在 `NPS4` 模式下暴露 `NUMA 0..7` 共 8 个节点（每节点 `8` 物理核 / `16` 逻辑核，独享 `3` 通道 DDR5 控制器）：
- **计算线程池（每节点前 `7` 物理核 = `14` 逻辑核，整机 `8 × 14 = 112` 常驻线程）**：
  - 固定 `pthread_setaffinity_np` 绑死本节点，**禁用动态弹性休眠/唤醒 `futex`**，消除跨步唤醒尾延迟并喂满 24 通道内存并发队列；
  - `PrestashL3` 步长收紧至 `8 KiB` 且限定仅由每节点 **物理主核（前 7 核）** 发起 L3 预热，严禁调用软件 `_mm_prefetch` 挤占饱和的 Load-AGU；启用 `L3-Hot-First` 任务排序优先消费 `32 MiB` CCD L3 热块。
- **I/O 与控制隔离核（每节点最后 `1` 物理核的 `2` 个 SMT 逻辑核，整机 `16` 逻辑核）**：
  - 专职承载：① 双傲腾 `4-Ring io_uring` Engram 工作线程；② 4×NVMe / `ZKV1` 二级 KV 异步卸载线程；③ 主机 `embed_tokens` 并行查表与 `Stage-DMA` 预打包线程；④ `ds41-asm-server` Rust Tokio HTTP/SSE 协程池。**计算与 I/O 零核争用。**

### 2.2 Zen 4 `AVX-512 VBMI + BF16` 核心内循环（`DECODE_M = 24`）
1. **`s2b` 4 指令无损解压**：对 `80` 块半行，当 `tag != 0xFF` 时，通过 `vpmovzxwq` + `vpmultishiftqb` + `vpandd (0x03)` + `vpaddb (base)` 在单个 `ZMM` 寄存器内一次还原 `64` 个 `UE8M0` Scale；当 `tag == 0xFF` 时直接 `vmovdqu8` 加载本节点分片尾只读侧表（`0-ULP`）；
2. **单源通道内 `vpermb` 解包 + `vdpbf16ps` 点积**：利用 `AVX-512 VBMI` `vpermb` 在单个 `ZMM` 内查表展开 `E2M1` nibble 并合成带 `UE8M0` 指数偏移的 `BF16` 向量，直接喂入 `vdpbf16ps` 对 `M = 1..24` 行激活寄存器组做分组累加（规避 `M >= 5` 时的 `ZMM` 寄存器溢出，采用 `M <= 4` 分块 + `L1` 栈局部累加器）；
3. **`MONITORX / MWAITX` 零系统调用跨层门铃**：信箱使用 `64 B` Cacheline 隔离的单原子 `pack_job(seq_no, lanes, kind)` 门铃；CPU 主控线程使用 AMD 硬件 `MONITORX / MWAITX`（短超时自旋）监测 cacheline 状态变更，单层往返握手延迟 **`< 1.2 µs`**，全程 `0` 内核态上下文切换。

---

## 三、错峰窗口门控 PCIe 5.0 双缓冲 DMA（攻克 `300W` 功耗与显存转向墙）

### 3.1 现有长预填的性能瓶颈诊断
在 `300W` 单卡上，若 `57 GB/s` PCIe 5.0 H2D DMA 与满载 `Grouped MoE GEMM` 同时并发访问 GDDR7，会同时引爆两项硬件惩罚：
1. GDDR7 控制器高强度**读写方向切换开销（Read/Write Turnaround Penalty）**；
2. PCIe + HBM 写功耗叠满 `300W` 墙，迫使 SM120 核心频率下掉 **`12% – 18%`**。

### 3.2 `128K` Layer-Major 两阶段错峰门控状态机（Phase-Gated Staggered DMA）
在 `L0..L19` 的 `128K` 单块 Layer-Major 预填中（每层切为 `32 × 4096` 子块执行前序算子，随后一次性执行全层 `128K` Grouped MoE）：

```mermaid
gantt
    title 单层 128K Layer-Major 预填错峰门控时序 (单层总耗时 ~248 ms -> 折合 ~16,500 tok/s)
    dateFormat X
    axisFormat %L ms

    section Compute Stream (SM120)
    L(i) 阶段 I: 32x4096 Attention + Indexer + mHC + Dense (~195W 低功耗窗) :a1, 0, 105
    L(i) 阶段 II: 全层 128K K5 Grouped MoE GEMM (独占 300W + 100% GDDR7 带宽) :a2, 105, 248

    section Copy Stream (PCIe 5.0 x16)
    全速 57 GB/s 预拉下一层 L(i+1) ~323 个冷专家 MXFP4+s2b (~5.80 GB) :c1, 0, 102
    DMA 完全静默 (零功耗抢占 / 零 GDDR7 写干扰) :crit, c2, 102, 248
```

- **时序完美折叠**：每层约 `323` 个冷专家在 `s2b` 压缩后仅需传输 **`~5.80 GB`**，在 `57.0 GB/s` PCIe 5.0 线速下耗时 **`~101.8 ms`**——恰好 100% 塞进本层阶段 I（`~105 ms` 低功耗 Attention/mHC/Dense 窗口）！
- 进入阶段 II 跑重算力 `K5 Grouped MoE` 时，`copy_stream` 已静默停火，SM120 独占全部 `300W` 功耗与纯净 GDDR7 读带宽；同时对于 `> 128K` 多块分片预填，非末尾分块在写完唯一解码器源层 **`L20`（`ca_cache + ica_cache`）** 后直接短路跳过 `L21..L39` 全部计算与冷专家搬运，实现预填吞吐向 `15.2K – 16.8K tok/s` 跃升。
