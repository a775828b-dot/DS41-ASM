# 02 · 官方 DeepInfer `890 B/tok` FP4 KV、金字塔精确尾窗与 EBD/双档精度规范

本文档定义 **`DS41-ASM`** 的三大精度基石：① 官方 DeepInfer `890 B/tok` 混合 FP4 KV 逐字节对齐；② **与官方全量计算 100% 数学等价的「解码器金字塔尾窗」预填与多轮快照恢复规范**；③ **精确整数块点积（EBD）** 与双档精度门禁。

---

## 一、官方 DeepInfer `890 B/tok` 混合 FP4 KV 规范

### 1.1 三类 KV 格式描述符（对齐 DeepInfer `cache_common.py`）

| 缓存类别 | DeepInfer 格式名 | 数据与维度 | 缩放因子（Scale） | 排布方式 | 单条字节 |
|---|---|---|---|---|---:|
| **主压缩 KV** (`ca_cache`) | **`V41_FP4_FORMAT`** | `512` 维 `E2M1` (`256 B`)<br>*(`bf16_elements = 0`)* | **`E4M3`** (`float8_e4m3fn`)<br>每 **`16` 通道** 1 个 (`32 B`) | `token_interleaved = True`<br>`[256 B data \| 32 B scale]` | **`288 B`** |
| **稀疏索引器 `K`** (`ica_cache`) | **`FP4_INDEX_KV_FORMAT`** | `128` 维 `E2M1` (`64 B`) | **`UE8M0`** (`uint8` 2 的幂)<br>每 **`32` 通道** 1 个 (`4 B`) | 块内分节排布<br>`[B×64 B data \| B×4 B scale]` | **`68 B`** |
| **局部滑窗环** (`swa_cache`) | **`V41_FORMAT`** | `512` 维 `E4M3` (`512 B`) | **`UE8M0`** (`uint8` 2 的幂)<br>每 **`32` 通道** 1 个 (`16 B`) | `token_interleaved = True`<br>`[512 B data \| 16 B scale]` | **`528 B`** |

- **全局分页恒等式**：仅 `L2, L8, L14`（`compress_ratio = 2`，每 `128-tok` 页各产 `64` 条）与 `L20`（`compress_ratio = 1`，产 `128` 条）共 4 个源层占用全局页池（`L24/28/32/36` 无 `wk` 共享 `L20` `ica_cache`）：
  $$\text{Bytes}_{\text{page}(128)} = (64 \times 3 + 128) \times (288 + 68) = \mathbf{113,920\text{ B}} \implies \mathbf{890\text{ B/tok}} \quad (2^{20}\text{ tok} = \mathbf{0.8691\text{ GiB}})$$
- **宽树主 KV 读取特征澄清**：`Top-512` 稀疏索引按每个候选树节点独立选取，兄弟分支的 `Top-512` 集合在 `96 MB L2` 中部分重叠（并非完全同一集合）；但由于每节点 4 源层主 KV 读取总量极小（全树合计 `<= 0.10 – 0.15 ms`），主 KV 读取不构成宽树瓶颈，`V41_FP4_FORMAT` 的核心价值在于显存容量翻倍。

### 1.2 `A1 / A2 / A3 / A7` 编码顺序与 `FP32-mid` 读核
- **`A2`（`V41_FP4_FORMAT` 主 KV）**：严格对齐 `cuda/store_kv_cache.py`，先计算 `sf_e4m3 = float8_e4m3fn(min(max(amax, 6.0 * 2^-9) * (1.0 / 6.0), 448.0))`，再将量化后的 `sf_e4m3` 转回 `FP32` 求倒数 `scale_inv = 1.0f / float(sf_e4m3)` 乘输入后执行 `RNE` `E2M1` 转换（`M0` 导出 TileLang JIT 实际 PTX 存档对拍）；
- **`A1 / A7`（MXFP8）**：`max(amax, 1e-4f) / 448.0f` 精确 2 的幂上取整 `ue8m0_exp_scale`；**`A3`（Indexer）**：`max(amax, 6.0f * 2^-126) / 6.0f` 单次 `RNE`；
- **`FP32-mid` Split-K 读核**：Stage-1 中间部分和 `O_partial` 与 `LSE_partial` 全程保留 `FP32`，杜绝中间 `BF16` 二次截断；
- **`1M` `FP64 → FP32` RoPE 表** 与 **`w13(80+80)/w2(72)` `s2b` `0-ULP` Scale 压缩**（含 `0x00/0xFF` 静态侧表）；
- **术语严谨性**：凡涉及草稿模型或快筛头的低比特近似（如草稿专家剪枝、草稿头 `NVFP4` 化），统一严格表述为 **“有损草稿近似，经目标模型拒绝采样后对最终输出无影响（仅影响接受率 $\tau$）”**，绝不称为“无损压缩”。

---

## 二、预填与前缀恢复精确性：为什么必须用「金字塔尾窗」取代 128 行截断？

### 2.1 128 行截断（`YoCo compact` / `Bounded Replay 128`）的有损本质
核查官方 `DeepInfer` 源码确认：
1. 官方默认 **`DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = "off"`**（默认后 20 层全算；`llm_engine.py` 明文指出开启 YoCo 截断允许结果变化）；
2. 本模型 **`yoco_swa_share_hidden = False`**——解码器 `L20..L39` 每层的 `128` 滑窗 KV 均取自该层自身的隐状态；若只算最后 `128` 行（或前缀恢复时只重放 `128` 行），前面的解码器层在滑窗左端会少看到上文，**不属于 100% 精确等价**。

### 2.2 100% 逐位数学等价的「解码器因果金字塔尾窗（Pyramid Tail Window）」
- **预填阶段**：`L0..L19` 算满 $N$ 行（并写出 `L20` 输入端的全量 `ca_cache + ica_cache`）；解码器 `L20..L39` 计算精确因果依赖锥：
  $$R_l = 128 + 127 \times (39 - l) \quad (L_{20}: 2,541\text{ 行} \to L_{39}: 128\text{ 行，合计 } 26,690\text{ token}\cdot\text{层})$$
  `L20` 的 Indexer 打分与候选块选择也仅对这 `2,541` 行尾窗执行。该结果在最后 `128` 个位置的全部隐状态与 SWA 环（含 `DFlash` 依赖的 `L37..L39` 窗口）上与官方 40 层全量计算 **100% 逐位等价**！
- **多轮前缀缓存快照与恢复（同样保持 100% 精确！）**：
  - 在 `ZKV1` / NVMe 持久化 `128` 整数倍前缀节点时：**直接一并保存全部 `43` 层（`L0..L39` + `DFlash L40..42`）的 `128` 行 SWA `StateBlock` 快照**（每份完整快照仅 `43 × 128 × 528 B ≈ 2.77 MiB`，1,000 个历史检查点也仅占 `2.7 GiB`！），**或**在未存消费层 SWA 时按 `2,541 → 128` 金字塔尾窗从 `L20` 全局 KV 精确重放（耗时 `< 0.5 s`）；
  - 保留 `--prefill-tail-mode compact128` 作为可选快速近似档，在 `M0` 用 `ΔNLL` 与 `Top-1` 一致率量化备案。

---

## 三、精确块点积（EBD）与双档精度门禁

1. **精确整数块点积（`EBD`，`[M3 实测]`）**：在 32 元素微块内将 `E4M3` 定点化（$<2^{18}$）与 `2 × E2M1`（4-bit）做 `int32` 精确整数乘加（绝对值 $< 2^{27}$，满足结合律，GPU `IMMA s8` 3-limb ↔ CPU `AVX-512 VNNI vpdpwssd` 逐位恒等），块和单次 `RNE` 转 `FP32` 乘 $2^{s_a+s_b-10}$ 并按固定块序累加，为跨 CPU/GPU、跨批宽 `M` 的 **`SHA-256` 逐位一致门禁** 提供严格数学基础。
2. **双档门禁**：
   - **`EBD` / 纯 GPU 批不变模式**：`T=0` 下不同树宽 `M`、溢流开关生成的 `1,024` tok `SHA-256` 100% 一致；
   - **标准浮点混合快速模式**：`50K+` 语料 `|ΔNLL| <= 0.003`、单步 logits 相对 L2 `< 1e-3`、Top-1 一致率 `>= 99.5%`、`copy_test` `0/28`、`1M` NIAH `100% PASS`；`T > 0` SpecInfer 树形残差拒绝采样满足官方界 **`TVD <= 5e-5`**。
