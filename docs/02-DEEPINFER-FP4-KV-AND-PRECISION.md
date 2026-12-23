# 02 · 官方 DeepInfer `890 B/tok` FP4 KV 布局与批不变双档精度规范

本文档确立 **`DS41-ASM`** 的算术精度契约：所有 KV Cache 物理字节布局、缩放因子舍入顺序与位置编码 100% 对齐官方 **DeepInfer** 源码，同时引入 **批不变（Batch-Invariant）固定归约核** 与科学严谨的 **纯 GPU / 异构混合双档验证门禁**。

---

## 一、官方 DeepInfer 混合 FP4 KV 架构与 `890 B/tok` 逐字节推导

在 `DeepSeek-V4.1-Flash-1214` 的 **CED（20 层编码器 + 20 层解码器）+ CSA2** 架构下，官方 DeepInfer（`use_fp4_sparse_kv = True`）采用 **“主层 FP4 + 稀疏索引器 FP4 + 局部滑窗环 MXFP8”** 三级混合精度设计。

### 1.1 三类 KV 存储描述符（逐字段对齐 DeepInfer `cache_common.py`）

| 缓存类别 | DeepInfer 标准格式名 | 数据精度与维度 | 缩放因子（Scale）格式 | 内存排布 | 单条记录字节数 |
|---|---|---|---|---|---:|
| **主压缩 KV** (`ca_cache`) | **`V41_FP4_FORMAT`** | `512` 维 `E2M1` (`256 B`)<br>*(`bf16_elements = 0` 强制约束)* | **`E4M3`** (`float8_e4m3fn`)<br>每 **`16` 通道** 1 个 Scale (`32 B`) | `token_interleaved = True`<br>`[256 B data \| 32 B scale]` | **`288 B`** |
| **稀疏索引器 `K`** (`ica_cache`) | **`FP4_INDEX_KV_FORMAT`** | `128` 维 `E2M1` (`64 B`) | **`UE8M0`** (`uint8` 2 的幂)<br>每 **`32` 通道** 1 个 Scale (`4 B`) | 块内分离排布<br>`[B×64 B data \| B×4 B scale]` | **`68 B`** |
| **局部滑窗环** (`swa_cache`) | **`V41_FORMAT`** | `512` 维 `E4M3` (`512 B`) | **`UE8M0`** (`uint8` 2 的幂)<br>每 **`32` 通道** 1 个 Scale (`16 B`) | `token_interleaved = True`<br>`[512 B data \| 16 B scale]` | **`528 B`**<br>*(仅驻 `StateBlock`)* |

> **工程价值准确定位**：Decode 阶段每 token 仅读取 `Top-512` 条主 KV（4 源层约 `0.6–6 MB/步`，FP4 与 FP8 的带宽耗时差仅微秒级）；**`V41_FP4_FORMAT` 的核心价值是显存容量翻倍（`890 B/tok` vs FP8 `1,490+ B/tok`）**，使单张 72 GB 显卡在常驻 `S=64` 热槽的同时仍能纯显存容纳 **`2.85M` tokens** 多会话热前缀树。

### 1.2 全模型 40 层单页 `113,920 B`（`890 B/tok`）恒等式

经 `DeepSeek-V4.1-Flash-1214/config.json` 与 48 个权重分片张量清单交叉印证：
1. **`L0, L1` 与 `DFlash L40..L42`（`compress_ratio = 0`）**：纯 `128-token` 局部 SWA 层，占全局分页池 **`0 B`**；
2. **编码器 `L2..L19`（`compress_ratio = 2`）**：仅 **`L2, L8, L14`** 共 3 个 `Full` 源层拥有 `compressor` 与全局 `ca_cache + ica_cache`（`L3..7 / L9..13 / L15..19` 无 `compressor`，按段复用）；因 2 倍时序压缩，每 `128-token` 逻辑页（`KVSTORE_GRAIN = 128`）每源层产出 `64` 条记录，3 层合计 **`192` 条记录**；
3. **解码器 `L20..L39`（`compress_ratio = 1`）**：
   - **`L20`（唯一解码器 `Full` 源层）**：持有全速率 `ca_cache + ica_cache`（每页 **`128` 条记录**），并生成 `candidate_topk_blocks = 2048`（块大小 `8`，共 `16,384` 候选位置）；
   - **`L24, L28, L32, L36`（`Reindex` 层）**：权重分片仅含 `indexer.wq_b + weights_proj`（无 `wk`），直接共享 `L20` 的 `ica_cache` 与候选块重选 `Top-512`，不增全局 KV 占用；
   - **其余 `15` 个 `Reuse` 层**：直接复用 `L20` 的 `ca_cache` 及前驱源层 `Top-512` 索引；
4. **精确字节换算**：
   $$\text{Bytes}_{\text{page}(128)} = (64 \times 3 + 128) \times (288\text{ B} + 68\text{ B}) = 320 \times 356 = \mathbf{113,920\text{ Bytes}} \implies \mathbf{890\text{ Bytes / Token}}$$
   - 按十进制 $10^6$ tokens 计为 **`0.8289 GiB`**；按二进制满窗 $2^{20} = 1,048,576$ tokens 计为 **`933,232,640 B = 0.8691 GiB`**（每 `1 GiB` 显存容纳 **`1,206,331` tokens**）。
5. **前缀快照的 SWA 恢复策略（40 层完整 SWA 或 Bounded Replay）**：
   - 每层（含 `L20..L39` 及 `DFlash`）均持有各自的局部 `128-token` SWA KV；当会话从二级/三级 KV 池恢复 `128` 整数倍前缀时：
     - **内存 `ZKV1` 快照**：直接一并保存/恢复 `StateBlock`（或仅存编码器 `L0..L19` SWA `~1.3 MiB/会话`）；
     - **解码器 `L20..L39` + `DFlash` SWA 重建**：采用 **Bounded SWA Replay**——直接基于已落盘的 `L20` 全局 `ca_cache` 对命中前缀末尾最后 `128` 个 token 重放一次轻量尾段，100% 精确重建 `L20..L39` 与 `DFlash` 局部窗口状态，无需在 NVMe 上冗余存储消费层 SWA。

---

## 二、`A1 – A8` 官方算术对齐与 TileLang Codegen 黄金提取

> **M0 前置动作**：由于 DeepInfer 的 `store_kv_cache.py` 基于 TileLang JIT 生成底层 CUDA/PTX，在 `M0` 阶段必须将 DeepInfer 在 `SM120` 上实际 JIT 产出的 CUDA/PTX 源码导出存档为黄金参考，确认其 `float4_e2m1fn` / `float8_e4m3fn` 转换指令与下述内联 PTX 100% 逐位吻合。

### 2.1 `A2`：`V41_FP4_FORMAT` 主 KV 精确倒数乘法编码
严格复刻 `cuda/store_kv_cache.py` 的两步顺序（注意源码使用乘以常量 `1.0f / 6.0f` 而非除法，且先落 `E4M3` 再求 `FP32` 倒数）：

```cpp
// 输入: x_bf16[16] (16 个连续通道，偶数下标落低 4-bit nibble)
constexpr float FLOAT4_E2M1_MAX     = 6.0f;
constexpr float FLOAT8E4M3_MAX      = 448.0f;
constexpr float FLOAT8E4M3_MIN_POS  = 0.001953125f; // 2^-9
constexpr float FP4_E4M3_AMAX_FLOOR = FLOAT8E4M3_MIN_POS * FLOAT4_E2M1_MAX;

float amax = warp_group16_absmax_fp32(x_bf16);
float raw_sf = fminf(fmaxf(amax, FP4_E4M3_AMAX_FLOOR) * (1.0f / FLOAT4_E2M1_MAX), FLOAT8E4M3_MAX);
__nv_fp8_e4m3 sf_e4m3 = __nv_fp8_e4m3(raw_sf);

// 关键 A2 对齐：用已量化的 sf_e4m3 转回 FP32 取倒数，确保与读端反量化尺度 0 偏差
float scale_inv_fp32 = 1.0f / float(sf_e4m3);
uint8_t packed_pair = ptx_cvt_rn_satfinite_e2m1x2_f32(
    float(x_bf16[2 * k])     * scale_inv_fp32,
    float(x_bf16[2 * k + 1]) * scale_inv_fp32
);
```

### 2.2 `A1 / A3 / A7` 与 `FP32-mid` Split-K 读核
- **`A1 / A7`（MXFP8 激活与 SWA 环）**：`scale = max(amax, 1e-4f) / 448.0f`，采用精确 2 的幂上取整 `ue8m0_exp_scale`（尾数非零时指数 `+1`），消除 `[1.75 × 2^k, 2.0 × 2^k)` 区间尺度偏小 1 档的跳变；
- **`A3`（稀疏索引器 `FP4_INDEX_KV_FORMAT`）**：`amax = max(amax, 6.0f * 2^-126)`，`scale = amax / 6.0f`，单次 `RNE` `E2M1` 量化；
- **`FP32-mid` Split-K 读核**：Split-K Stage-1 的局部输出 `O_partial` 与对数配分和 `LSE_partial` **全程保留 `FP32`**（严禁 Stage-1 提前截断为 `BF16`），且仅按实际有效序列分块数发射线程块；
- **`1M` `FP64 → FP32` 位置编码表**：启动期对 `t = 0 .. 1,049,087` 用 `double` 计算 `t * inv_freq` 与 `cos/sin` 后降为 `FP32` 常驻表；
- **`s2b` 双几何无损 Scale 压缩（覆盖 `w1/w3` 与 `w2`）**：通用按 `m = min(rem, 80)` 切块（`1 B tag + max(ceil(m/4), 4) B payload`，行头 8B 对齐）：
  - **`w1 / w3`（输入维 `5120 → 160` 块）**：`80 + 80` 两块，每行 `sg_s2b + su_s2b` 定长 **`88 → 88 B`**（单向量 `44 B`）；
  - **`w2`（输入维 `2304 → 72` 块）**：单块 `m = 72`（`1 + 18 = 19 B` → 8B 对齐为 **`24 B`**；解码时前 `64` 块走 4 条 AVX-512 指令，尾 `8` 块走快速位提取）；
  - 凡含 `0x00 / 0xFF` 或跨度 `> 3` 一律置 `tag = 0xFF` 走静态只读侧表，**全模型 `15,360` 专家 `w1/w3/w2` 往返严格 `0-ULP`**。

---

## 三、批不变（Batch-Invariant）内核约束与科学双档门禁

### 3.1 为什么跨异构设备与跨 Batch 形状不能盲目要求 `SHA-256` 逐位相等？
1. **异构算术差异**：GPU `mma.sync` 块缩放 Tensor Core 的内部尾数对齐/累加树与 Zen 4 `vdpbf16ps`（硬件强制 subnormal `FTZ/DAZ` 且按通道分片归约）在 IEEE-754 末位上必然存在 `1~2 ULP` 级差异；
2. **Batch 形状分裂**：无投机验证（`M = 1`）与宽树投机验证（`M = 6..28`）若采用随 `M` 变化的 GEMM Tile / Split-K 切分，归约结合序改变会导致长序列贪婪生成在极近 argmax 边界处翻转；
3. **`DRAFT_PROB_PENALTY` 理论偏差上界**：官方 DeepInfer `common.py` 采用 `DRAFT_PROB_PENALTY = 5e-5`（$\alpha = e^{-5\times 10^{-5}}$）防止拒绝采样残差全零下溢，其自身数学证明已给出输出分布满足 $q_j - \frac{\varepsilon}{1+\varepsilon} \le A_j \le (1+\varepsilon) q_j$（其中 $\varepsilon = 1 - e^{-5\times 10^{-5}} \approx 5 \times 10^{-5}$）。

### 3.2 一级设计约束：批不变（Batch-Invariant）GPU 归约核与两档门禁

1. **批不变（Batch-Invariant）内核模式（对标 `DEEPINFER_BATCH_INVARIANT`）**：
   - `K1`（RMSNorm/mHC）、`K2`（Split-K 固定分块跨度，不随 query 行数 `M` 改变 KV 切分树）、`K3`（`wo_a/wo_b`）及 **`LMHEAD_G16` 存活行重算核**（强制使用与全词表 `lm_head` 完全一致的 `K=5120` 线程束固定归约树！）在单行粒度上严格与 Batch 大小 `M` 无关。
2. **双档精度验收标准**：
   - **档位 A（纯 GPU 批不变验证模式，关闭 CPU 混算）**：
     - `M = 1` 无投机、`M = 6` 线性投机与 `M = 28` 宽树投机在 `T = 0` 下的单步输出 logits 及 `1,024` tok 贪婪生成结果 **100% 逐位一致（`SHA-256` 相等）**；`LMHEAD_G16` 与全词表 `BF16 lm_head` argmax **100% 零差异**。
   - **档位 B（GPU + 8-NUMA CPU 生产混合模式）**：
     - 不强求跨设备 `SHA-256` 逐位锁死，采用严格统计与任务门禁：`> 50K` tok 多域语料相对官方基线 **`|ΔNLL| <= 0.003`（PPL 偏差 `<= ±0.15%`）**、单步 logits 相对 L2 误差 `< 1e-3`、首 Token Top-1 一致率 `>= 99.5%`、原样照抄 `copy_test` `0/28`、`1M` NIAH `100% PASS`；
     - `T > 0` 随机采样（含 `Y-Tree` 多草稿 **SpecInfer 顺序残差耦合拒绝采样**）：对齐官方 `DRAFT_PROB_PENALTY = 5e-5` 时严格满足理论界 **`TVD <= 5e-5`**（同时提供 `penalty = 0` + 零残差安全回退的纯数学无偏选项，蒙特卡洛双样本卡方检验 `p > 0.05`）。
