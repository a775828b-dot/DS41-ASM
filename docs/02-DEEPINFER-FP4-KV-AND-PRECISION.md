# 02 · 官方 DeepInfer `890 B/tok` FP4 KV 布局与 `0-ULP` 精度对齐规范

本文档确立 **`DS41-ASM`** 的第一铁律：**不以任何伪量化或有损近似换取跑分**，所有 KV Cache 物理字节布局、缩放因子舍入边界、位置编码与投机接受分布 100% 逐项对齐官方 **DeepInfer**（及 `FlashMLA` / `TileKernels`）算术语义。

---

## 一、官方 DeepInfer 混合 FP4 KV 架构与 `890 B/tok` 逐字节推导

在 `DeepSeek-V4.1-Flash`（`1017` / `1214`）的 **CED（20 层因果编码器 + 20 层因果解码器）+ CSA2（Compressed Sparse Attention 2）** 架构下，官方 DeepInfer（`use_fp4_sparse_kv = True`）采用 **“主层 FP4 + 稀疏索引器 FP4 + 局部滑窗环 MXFP8”** 三级混合精度设计，与 `XFlare` 原生 FP4 KV 精度体系完全同构。

### 1.1 三类 KV 存储描述符（对标 DeepInfer `cache_common.py`）

| 缓存类别 | DeepInfer 标准格式名 | 数据精度与维度 | 缩放因子（Scale）格式 | 内存排布 | 单条记录字节数 |
|---|---|---|---|---|---:|
| **主压缩 KV** (`ca_cache`) | **`V41_FP4_FORMAT`** | `512` 维 `E2M1` (`256 B`)<br>*(`bf16_elements = 0`，Inverse-RoPE 内折)* | **`E4M3`** (`float8_e4m3fn`)<br>每 **`16` 通道** 1 个 Scale (`32 B`) | `token_interleaved = True`<br>`[256 B data \| 32 B scale]` | **`288 B`** |
| **稀疏索引器 `K`** (`ica_cache`) | **`FP4_INDEX_KV_FORMAT`** | `128` 维 `E2M1` (`64 B`) | **`UE8M0`** (`uint8` 2 的幂)<br>每 **`32` 通道** 1 个 Scale (`4 B`) | 块内分离排布<br>`[B×64 B data \| B×4 B scale]` | **`68 B`** |
| **局部滑窗环** (`swa_cache`) | **`V41_FORMAT`** | `512` 维 `E4M3` (`512 B`) | **`UE8M0`** (`uint8` 2 的幂)<br>每 **`32` 通道** 1 个 Scale (`16 B`) | `token_interleaved = True`<br>`[512 B data \| 16 B scale]` | **`528 B`**<br>*(仅驻 `StateBlock`)* |

> **编译期/启动期可选回退开关**：引擎同时在 `K2` 内核保留 `--kv-main-format fp8`（将 `ca_cache` 切为 `V41_FORMAT` `528 B/record`，对应 `1,490 B/tok`）供跨格式消融对比，默认生产主线锁定官方 **`V41_FP4_FORMAT`（`890 B/tok`）**。

### 1.2 为什么全模型 40 层全局显存 KV 仅占 `890 Bytes / Token`？

根据 `DeepSeek-V4.1-Flash-1214` 的 `config.json` 与 DeepInfer `SharedLayerTopology`（`index-topk ⊆ index-K ⊆ KV` 分段细化链）：
1. **`L0, L1` 与 `DSpark L40..L42`（`compress_ratio = 0`）**：纯 `128-token` 局部 SWA 层，**占全局分页 KV `0 B`**；
2. **编码器 `L2..L19`（`18` 层，`compress_ratio = 2`）**：仅 **`L2, L8, L14`** 共 **3 个 `Full` 源层** 写入并持有全局 `ca_cache` 与 `ica_cache`（后续消费层按段零拷贝复用）；因 2 倍时序压缩，每 `128` 个输入 token（1 个标准逻辑页 `KVSTORE_GRAIN = 128`）每源层仅产出 **`64` 条记录**，3 层合计 `3 × 64 = 192` 条记录；
3. **解码器 `L20..L39`（`20` 层，`compress_ratio = 1`）**：
   - **`L20`（唯一解码器 `Full` 源层）**：持有全速率 `ca_cache` 与 `ica_cache`（每 `128-token` 逻辑页产出 **`128` 条记录**），并生成 `candidate_topk_blocks = 2048`（块大小 `8`，共 `16,384` 候选位置）；
   - **`L24, L28, L32, L36`（`Reindex` 层）**：重投影各自的 `Indexer Q` 与头权重，在 `L20` 的候选集与共享 `ica_cache`（`layer_index_k_map -> 20`）上动态重选 `Top-512` 稀疏注意力索引，不重复分配 `ca_cache` / `ica_cache`；
   - **其余 `15` 个 `Reuse` 层**：直接复用 `L20` 的 `ca_cache` 及最近前驱源层的 `Top-512` 索引；
4. **单页与单 Token 精确字节恒等式**：
   $$\text{Bytes}_{\text{page}(128)} = \underbrace{(64 \times 3 + 128)}_{320\text{ records/page}} \times \big(\underbrace{288\text{ B}}_{\text{V41\_FP4 Main}} + \underbrace{68\text{ B}}_{\text{FP4\_INDEX}}\big) = 320 \times 356 = \mathbf{113,920\text{ Bytes}}$$
   $$\text{Bytes / Token} = \frac{113,920\text{ B}}{128\text{ tok}} = \mathbf{890\text{ Bytes / Token}} \quad \big(1\text{M tokens} = \mathbf{0.8289\text{ GiB}},\; 1\text{ GiB} \approx \mathbf{1.2063\text{M tokens}}\big)$$
   *(注：`kv_topology_manager.cpp` 在启动期直接解析模型 `config.json` 与权重张量清单动态推导 `layer_kv_map` 与 `layer_index_k_map`；若未来变体检查点在 `Reindex` 层携带独立 `wk` 投影，页布局自动按实际拥有者精确分配，零硬编码风险。)*

5. **固定大小 `StateBlock`（不随上下文长度增长）**：
   - 每个活跃并发槽（`max_active <= 16`）独立持有一块固定大小的 `StateBlock`：包含 `swa_cache`（`128 + max_backtracking_tokens` 滚动环 × `528 B` `V41_FORMAT` MXFP8）以及 `compress_ratio = 2` 源层的短环 `FP32` 压缩状态（`ca_state` / `ica_state`）；
   - `16` 路并发槽总计仅占 **`~53.8 MiB`**，落盘/卸载仅在 `128-token` 整页边界截取需持久化的编码器 SWA 窗口。

---

## 二、`A1 – A8` 官方算术对齐铁律与 PTX 实现规范

### 2.1 `A2`：`V41_FP4_FORMAT` 主 KV 精确倒数乘法编码（零中点漂移）
在官方 DeepInfer `store_kv_cache.py` 中，`V41_FP4_FORMAT` 写入时**绝不能**直接用未量化的 `amax / 6.0f` 去除输入通道值，而必须严格执行以下两步顺序（确保编码端使用的除数与解码端读出的 `E4M3` Scale 100% 一致）：

```cpp
// DS41-ASM K2 写核：严格对齐 DeepInfer store_kv_cache.py (V41_FP4_FORMAT)
// 输入: x_bf16[16] (16 个连续通道，偶数下标落低 4-bit nibble)
constexpr float FLOAT4_E2M1_MAX        = 6.0f;
constexpr float FLOAT8E4M3_MAX         = 448.0f;
constexpr float FLOAT8E4M3_MIN_POS     = 0.001953125f; // 2^-9
constexpr float FP4_E4M3_AMAX_FLOOR    = FLOAT8E4M3_MIN_POS * FLOAT4_E2M1_MAX; // 6.0 * 2^-9

// Step 1: BF16 -> FP32 求 16 通道绝对值最大值，并先量化落入 E4M3 Scale 寄存器
float amax = warp_group16_absmax_fp32(x_bf16);
float raw_sf = fminf(fmaxf(amax, FP4_E4M3_AMAX_FLOOR) * (1.0f / FLOAT4_E2M1_MAX), FLOAT8E4M3_MAX);
__nv_fp8_e4m3 sf_e4m3 = __nv_fp8_e4m3(raw_sf); // PTX cvt.rn.satfinite.e4m3x2.f32

// Step 2 (关键 A2 对齐): 将已量化的 sf_e4m3 转回 FP32 求精确倒数，再乘输入并做 RNE E2M1 舍入！
float scale_inv_fp32 = 1.0f / float(sf_e4m3);
// PTX: cvt.rn.satfinite.e2m1x2.f32 (Round-to-Nearest-Even，严禁非对称阈值截断)
uint8_t packed_pair = ptx_cvt_rn_satfinite_e2m1x2_f32(
    float(x_bf16[2 * k])     * scale_inv_fp32,   // low nibble (even index)
    float(x_bf16[2 * k + 1]) * scale_inv_fp32    // high nibble (odd index)
);
```

### 2.2 `A1 / A7`：`MXFP8`（激活量化与 SWA 环 `V41_FORMAT`）精确 `1.75 × 2^8` 上取整
- `E4M3` 最大有限值为 **`448.0 = 1.75 × 2^8`**（而非 `512 = 2^9`），最小保护下限为 `FP8_AMAX_MARGIN = 1e-4f`（`A1`）；
- 计算每 32 通道 `UE8M0` 指数时，必须对 `max(amax, 1e-4f) / 448.0f` 做精确 2 的幂上取整 `ue8m0_exp_scale`（`A7`）：当尾数非零时指数严格 `+1`，彻底消除 `[1.75 × 2^k, 2.0 × 2^k)` 区间尺度偏小 1 档引发的饱和截断与双倍尺度跳变。

### 2.3 `A3`：稀疏索引器 `FP4_INDEX_KV_FORMAT` 单次 `RNE` 量化
- 每 32 通道求 `amax = max(amax, 6.0f * 2^-126)`，`scale = amax / 6.0f`，取 `UE8M0` 上取整指数 `exp_scale`；
- 统一使用 `SM120a` 原生 PTX `cvt.rn.satfinite.e2m1x2.f32` 单次转换（禁止先转中间格式或使用非偶数舍入 LUT）。

### 2.4 `FP32-mid` Split-K 注意力读核（根除中间 `BF16` 二次舍入）
在长上下文 Decode Split-K 读取 `V41_FP4_FORMAT` 主 KV 时：
- 每个活跃 Split CTA 在寄存器内将 `E2M1` 解包为 `FP32` 并乘以 `float(sf_e4m3)`（或与官方 `load_paged_kv_cache` 对齐的精确路径），在 `FP32` 累加器中执行在线 Safe-Softmax；
- **关键规范**：Stage-1 写回全局临时缓冲的 `O_partial` 与 `LSE_partial` **全程保持 `FP32`**（严禁在 Stage-1 末尾提前 `cast` 为 `BF16`），仅按实际序列长度发射有效 Split 分块，待 Stage-2 跨 Split 精确归约合并后再做唯一一次 `FP32 → BF16` 输出转换。

### 2.5 `1M` 上下文 `FP64 → FP32` 位置编码与无损 `s2b` 权重契约
1. **`1M` YaRN / Inverse RoPE 预计算表**：在引擎初始化期，对 `t = 0 .. 1,049,087` 全程使用 **`double` (`FP64`)** 计算相位角 `t * inv_freq_fp64` 及三角函数 `cos/sin`，最后一次性降为 `FP32` 常驻查找表，根除百万位置大角度 `FP32` 模 $2\pi$ 有效尾数耗尽问题。
2. **MoE `UE8M0` Scale `s2b` 无损压缩护栏**：
   - 每 `80` 个块（半行 `2560` 输入元素）编码为定长 `22 B`（`1 B base + 1 B tag + 20 B 2-bit deltas`）；
   - **零溢出死律**：凡半行内含 `0x00 / 0xFF` 特殊指数或 `max_exp - min_exp > 3`，一律置 `tag = 0xFF` 并将原始 `80 B` 存入分片尾静态只读侧表，确保 CPU 与 GPU 解压后与原始 `safetensors` 逐位 **`0-ULP` 完全相等**。
3. **全温度无偏投机接受（`TVD = 0.000000`）**：
   - `T = 0`：开启 `LMHEAD_G16` 区间上下界认证粗筛，margin 不足行在同一条件图内自动回退全词表 `BF16 lm_head`，与无投机贪婪解码 `SHA-256` 100% 一致；
   - `T > 0`：强制走全词表 `BF16 lm_head` 保证配分函数 $Z$ 精确，采用残差耦合拒绝采样（兼容 DeepInfer `DRAFT_PROB_PENALTY = 5e-5` 数值保护语义）。
