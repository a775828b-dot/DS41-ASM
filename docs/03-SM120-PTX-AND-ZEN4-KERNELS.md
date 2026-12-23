# 03 · `SM120a` CuTe/PTX 内核、`Zen 4` 动态物理核/SMT 微核与流式 `Stage-DMA`

本文档定义 **`DS41-ASM`** 算子层（`kernels_sm120/` 与 `csrc/engine_zen4.cpp`）的精确指令规格、微架构禁区护栏与 `57.2 GB/s` 连续流式 `Stage-DMA` 管线。

---

## 一、`SM120a`（Blackwell 工作站核心）ISA 约束与核心算子族

> **硬件指令集精确映射（`sm_120a`，`110 SM`，`96 MB L2`）**  
> RTX PRO 5000 / 6000 系列属于 **`sm_120a`** 工作站核心，**不支持** 数据中心 `sm_100a` 专属的 `tcgen05`、Tensor Memory (`TMEM`) 或 2-CTA Pair Cluster 指令。块缩放矩阵乘必须按操作数位宽严格选用对应 Warp 指令形状：
> - **`MXFP8 × MXFP4`（主干/专家/线性层，`scale_vec::1X`）**：  
>   `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0`（**`K = 32`**）；
> - **`MXFP4 × MXFP4`（稀疏索引器 `Q × K` 打分，`scale_vec::2X`）**：  
>   `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0`（**`K = 64`**，翻倍吞吐 `~1,032 TFLOPS` 峰值）。

### 1.1 `K1`：`k1_mhc_norm_mxfp8.cu`（四流超连接 + RMSNorm + MXFP8 批不变融合核）
- 单 CTA 持有一行 `[4, 5120]` BF16 残差流，在寄存器内完成 `4×4` 系数点积与单 Warp `__shfl_xor_sync` `20` 轮 Sinkhorn 迭代（零全局中间落盘）；
- 原地更新 `HcState` 后直接完成固定归约树 `RMSNorm (eps=1e-20)` 与每 `32` 通道 `A7` `1.75 × 2^8` `MXFP8` 量化，单行归约顺序严格与总行数 `M` 无关（批不变）。

### 1.2 `K2`：`k2_fp4_mla_stream_topk.cu`（长上下文流式 `FP4×FP4` Indexer + `FP32-mid` MLA）
针对 `DeepSeek-V4.1-Flash` Indexer 的真实算式 $s(q, k) = \sum_{h=1}^{32} \operatorname{ReLU}(q_h \cdot k) \cdot w_h$（其中 $k = \text{RMSNorm}(W_k c)$ 范数近似恒定，$w_h$ 含正负号；`1M` Decode 阶段扫描 4 个源层 `68 B` Indexer `K` 仅 `~172 MB` 耗时 `~0.14 ms`，无需过度剪枝），**真正的性能决胜点在于长上下文 Prefill（`128K – 1M`）避免百 GB 级分数矩阵落盘**：
1. **`m16n8k64` `FP4×FP4` 流式分块打分 + 核内融合在线 `Top-512`（Prefill 核心设计）**：
   - 将当前子块 Query `[S_q, 32, 128]` 量化为 `FP4 + UE8M0` 常驻寄存器/Shared Memory，沿历史 Key 序列以 `Tile_K = 1024` 流式扫过 `ica_cache`；
   - 利用 `sm_120a` `mma.sync...kind::mxf4...m16n8k64` 高速算出 `[Tile_Q, Tile_K]` 局部 `ReLU` 加权和，**不写回 HBM**，直接在 CTA Shared Memory / Warp 寄存器内维护容量为 `512` 的 **流式 Radix / Bitonic Top-K 归并堆**（每扫完一个 `1024` Key Tile 即地淘汰低分项），将 `128K × 512K` 预填的百 GB 显存读写彻底化零！
2. **两级层次候选（`L20 → 2048×8`）**：
   - 解码器首源层 `L20` 一步产出 `Top-512` 精确索引及 `2048` 个块（块长 `8`，共 `16,384` 个候选位置）；后续 `L24, L28, L32, L36` `Reindex` 层仅在这 `16,384` 个候选子集上执行 `FP4×FP4` 重排，开销与上下文长度 `1M` 完全解耦。
3. **同源宽树共享前缀读核（`FP32-mid` Split-K）**：
   - 在 `c=1` 超级单发宽树（`M = 16..28`）下，所有树节点共享同一历史前缀；读核将 `Top-512` 历史页的 `288 B` `V41_FP4_FORMAT` 记录载入片上一次同时与 `M` 个树节点点积（片上再叠加 `M × M` 寄存器树因果掩码），Split-K Stage-1 中间部分和全程保持 **`FP32`**。

### 1.3 `K3a / K3b`：`k3_invrope_woa_wob_post.cu`（两段紧邻注意力后处理核）
- 由于 `wo_b` 依赖完整的 `8192` 维 `wo_a` 分组输出（存在跨通道全规约依赖），不强行做低占空比全网格屏障单核，而是拆为两个紧邻高占空比融合核：
  - **`K3a`**：读取 `FP64 → FP32` `1M` `cos_sin_table`，融合 `Inverse-RoPE` + `FP8` 分组 `wo_a` Einsum + `MXFP8` 激活量化；
  - **`K3b`**：`m16n8k32` `wo_b` GEMM + 核尾融合 `mHC_post` 四流残差写回。

### 1.4 `K4`：`k4_router_dispatch.cu`（路由选路 + 高命中层可选反向溢流开关）
- 单核完成 `384` 专家 `sqrtsoftplus` + `noaux_tc` `Top-6` 选路、热槽位图查表与 `Node-0` Zero-Copy 信箱门铃投递；
- **关于 GPU→CPU 热专家反向溢流的客观边界**：在平均热槽命中率 `~67.5%` 下，约 `65%–70%` 的层仍以 CPU 冷专家为慢腿（此时向 CPU 溢流只会变慢）；反向溢流**仅在 `cpu_early` 显著发生的高命中热点层（约占 25%–30% 层，满足 $T_{\text{GPU}}(k_{\text{hot}}) > T_{\text{CPU}}(k_{\text{cold}}) + \tau_{\text{guard}}$）** 才具备局部削峰收益（单步实效预期 `~0.3 – 0.6 ms`），因此作为带运行时开关（`--enable-high-hit-spill`，默认由 `M2` 实机 A/B 决断开关）的受控优化项，不计入保底屋顶。

### 1.5 `K5`：`k5_grouped_moe_m16n8k32_s2b.cu`（支持寄存器直解 `s2b` 的分组专家 GEMM）
- 基于 `sm_120a` `m16n8k32` `kind::mxf8f6f4` 实现分组块缩放 GEMM，核尾融合 `SwiGLU (limit = 10.0)`；
- **预填 `s2b` 寄存器直解**：Stage-DMA 缓冲可直接传入紧凑 `s2b` Scale 头（`w1/w3` `88 B`、`w2` `24 B` + 该 Tile 静态 `0xFF` 逃逸区），Warp 在喂给 `mma.sync` 前用 3 条位指令还原 `UE8M0`，每趟 `L0..L19` 减少约 **`5.1 GB`（`~4.3%`）** PCIe H2D 流量并省去主机端 Scale 展开写带宽。

---

## 二、双路 EPYC 9334（Zen 4）动态 `64 ↔ 112` 微内核与多分支寄存器复用

### 2.1 动态物理核 / SMT 切换与微架构四大禁区护栏
吸取同平台实测微架构拐点教训，**严禁无条件死锁 112 线程**：
1. **双态自适应线程调度**：
   - **低复用带宽态（`routes < 16` 且单专家命中 `M_e <= 2`）**：仅激活每 NUMA 节点 **8 个物理主核（整机 `64` 物理核）**，消除同核 SMT 预取流竞争，吃满 **`514 GB/s`** 冷 DDR5 峰值带宽；
   - **高复用算力态（超级单发宽树 `M = 16..28` / `c=4` 并发，`routes >= 16` 或 `M_e >= 3`）**：通过 `15 ms` 时间泊车窗（跨越 `~1.7 ms` DFlash 步间空隙免 `futex` 唤醒尖峰）无损唤醒每节点前 7 核的 SMT 兄弟线程至 **`112` 线程**（每节点恒留 **2 个隔离逻辑核 = 整机 16 核** 给双傲腾 `io_uring`、NVMe KVStore、`embed_tokens` 查表与 Rust 网关），掩盖 `vdpbf16ps` 5 周期指令延迟！
2. **严格遵守 Zen 4 四大微架构红线**：
   - 严禁调用软件 `_mm_prefetch`（挤占饱和 Load-AGU 反慢 `+35 µs/层`）；`PrestashL3` 步长固定 `8 KiB` 且仅限物理主核在 GPU 注意力闲窗预热 `prestash-k = 6` 个高概率冷专家；
   - 严禁 `M >= 5` 时强行单轮展开撑爆 `32` 个 `ZMM` 寄存器：对命中同一冷专家的 `M_e = 1..16` 个树分支 token，采用 **`M_tile <= 4` 分块 + L1 栈局部累加器**，**权重从 DDR5 读入 `ZMM` 一次即可在寄存器内连乘全部 `M_e` 个树分支激活行（使宽树多分支命中同一冷专家的边际带宽成本趋近于 0！）**。

---

## 三、`128K` Layer-Major 连续流式 `Stage-DMA` 管线（取代错误的“阶段静默”假设）

- **真实并行流水机制**：
  - 在 `128K` Layer-Major 预填中，每层 `L0..L19` 先以 `2048` 子块跑完 `Attention / Indexer / mHC / Router / Shared Expert`（将激活峰值压在 `< 1.2 GiB`），再对全层 `128K` token 一次性执行 `K5` Grouped MoE；
  - 冷专家按 **`32` 专家/Tile（`574 MiB/Slab`）** 组织：CPU 的 **64 个物理核**在 GPU 执行期间全程以 `vmovntdq` 向 `6.73 GiB`（`12` Slabs）7-NUMA 交织锁页池持续预装后续 Tile（含跨层提前预装 `L_{i+1}` 的前 4~5 个 Tile），GPU Copy Engine 在独立非阻塞 `dma_stream` 上通过 `ring2`（`1.12 GiB`）设备双缓冲与 `compute_stream` **全程连续重叠流式传输**（实测持续线速 `57.2 GB/s`）；
  - *(注：是否在稠密 GEMM 高功耗段对 Copy Engine 做微秒级节流，留待 `M3` 用 `nvidia-smi dmon` 实测核心频率曲线做单因子 A/B 验证，不做主观预设。)*
- **混跑在线 Decode 的抢占保护**：
  - 当场上仅单路冷预填时跑满 `128K` Layer-Major 块；一旦存在并发在途 Decode 会话，网关/调度器自动切回 `4096 / 8192` 细粒度块穿插（`Decode Protect`），避免单次 `8–10 s` 大块冻结其他在线流。
