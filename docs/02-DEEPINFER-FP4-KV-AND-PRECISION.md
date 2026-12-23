# 02 · 官方 DeepInfer `890 B/tok` FP4 KV、金字塔精确尾窗、非对齐 `Compressor` 快照与 EBD 精度规范

本文档定义 **`DS41-ASM`** 的三大精度基石：① 官方 DeepInfer `890 B/tok` 混合 FP4 KV 逐字节对齐；② **100% 数学精确的「解码器金字塔尾窗」与「含 `c=2 Compressor` 半组尾状态的非 `128` 对齐多轮快照」**；③ **精确整数块点积（EBD）** 与双档精度门禁。

---

## 一、官方 DeepInfer `890 B/tok` 混合 FP4 KV 规范

### 1.1 三类 KV 格式描述符（对齐 DeepInfer `cache_common.py`）

| 缓存类别 | DeepInfer 格式名 | 数据与维度 | 缩放因子（Scale） | 排布方式 | 单条字节 |
|---|---|---|---|---|---:|
| **主压缩 KV** (`ca_cache`) | **`V41_FP4_FORMAT`** | `512` 维 `E2M1` (`256 B`)<br>*(`bf16_elements = 0`)* | **`E4M3`** (`float8_e4m3fn`)<br>每 **`16` 通道** 1 个 (`32 B`) | `token_interleaved = True`<br>`[256 B data \| 32 B scale]` | **`288 B`** |
| **稀疏索引器 `K`** (`ica_cache`) | **`FP4_INDEX_KV_FORMAT`** | `128` 维 `E2M1` (`64 B`) | **`UE8M0`** (`uint8` 2 的幂)<br>每 **`32` 通道** 1 个 (`4 B`) | 块内分节排布<br>`[B×64 B data \| B×4 B scale]` | **`68 B`** |
| **局部滑窗环** (`swa_cache`) | **`V41_FORMAT`** | `512` 维 `E4M3` (`512 B`) | **`UE8M0`** (`uint8` 2 的幂)<br>每 **`32` 通道** 1 个 (`16 B`) | `token_interleaved = True`<br>`[512 B data \| 16 B scale]` | **`528 B`** |

- **全局分页恒等式**：仅 `L2, L8, L14`（`compress_ratio = 2`，每 `128-tok` 页各产 `64` 条）与 `L20`（`compress_ratio = 1`，产 `128` 条）共 4 个源层占全局页池（`L24/28/32/36` 无 `wk` 共享 `L20` `ica_cache`）：
  $$\text{Bytes}_{\text{page}(128)} = (64 \times 3 + 128) \times (288 + 68) = \mathbf{113,920\text{ B}} \implies \mathbf{890\text{ B/tok}} \quad (2^{20}\text{ tok} = \mathbf{0.8691\text{ GiB}})$$
- **宽树主 KV 读取特征**：`Top-512` 按每个候选树节点独立选取，兄弟分支的 `Top-512` 集合在 `96 MB L2` 中部分重叠；因每节点 4 源层主 KV 读取总量极小（全树合计 `<= 0.10–0.15 ms`），主 KV 读取不构成宽树瓶颈。

### 1.2 `A1 / A2 / A3 / A7` 编码顺序与 `FP32-mid` 读核
- **`A2`（`V41_FP4_FORMAT` 主 KV）**：严格对齐 `cuda/store_kv_cache.py`，先算 `sf_e4m3 = float8_e4m3fn(min(max(amax, 6.0 * 2^-9) * (1.0 / 6.0), 448.0))`，再求 `scale_inv = 1.0f / float(sf_e4m3)` 乘输入后执行 `RNE` `E2M1` 量化（`M0` 导出 TileLang JIT 实际 PTX 对拍）；
- **`A1 / A7`（MXFP8）**：`max(amax, 1e-4f) / 448.0f` 精确 2 的幂上取整 `ue8m0_exp_scale`；**`A3`（Indexer）**：`max(amax, 6.0f * 2^-126) / 6.0f` 单次 `RNE`；
- **`FP32-mid` Split-K 读核**、**`1M` `FP64 → FP32` RoPE 表** 与 **`w13(80+80)/w2(72)` `s2b` `0-ULP` Scale 压缩**；
- **草稿近似术语纪律**：任何针对草稿层或快筛头的量化/剪枝近似，一律表述为 **“有损草稿近似，经目标模型拒绝采样后对最终输出无影响（仅影响接受率 $\tau$）”**。

---

## 二、金字塔精确尾窗与「含 `c=2 Compressor` 半组尾状态」的双粒度多轮快照

### 2.1 100% 逐位数学等价的「解码器因果金字塔尾窗（Pyramid Tail Window）」
官方默认 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = "off"` 且本模型 `yoco_swa_share_hidden = False`（仅算末尾 `128` 行属于有损近似）。要与官方 40 层全量计算 **100% 逐位数学等价**，`L0..L19` 算满 $N$ 行，解码器 `L20..L39` 只需计算精确因果依赖锥：
$$R_l = 128 + 127 \times (39 - l) \quad (L_{20}: 2,541\text{ 行} \to L_{39}: 128\text{ 行，合计 } 26,690\text{ token}\cdot\text{层})$$
`L20` 的 Indexer 打分与候选选择亦仅对该 `2,541` 行尾窗执行（另保留 `--prefill-tail-mode compact128` 可选快速近似档在 `M0` 量化 `ΔNLL` 备案）。

### 2.2 多轮会话精确续接的两项关键补完：非 `128` 对齐结束点与 `c=2 Compressor` 半组残余态
真实多轮对话或 Agent 工具调用的**轮次结束位置 $L_{\text{end}}$ 几乎从不恰好落在 `128` 的整数倍上**，且 `L2, L8, L14` 三个 `compress_ratio = 2` 源层的官方 `Compressor` 在奇数位置（$L_{\text{end}} \bmod 2 == 1$）存在 **未凑满一组（2 tokens）的跨步携带残余状态**（官方源码注释：*"tail of an incomplete group, carried across decode steps"*）。为此，`DS41-ASM` 采用**双粒度精确快照机制**：

1. **会话/轮次精确结束点快照（Turn-End Exact Snapshot，任意非 `128` 对齐位置 $L_{\text{end}}$，真正 `0` 历史重算！）**：
   每轮生成停止时，随该会话一并保存一份 **`~2.85 MiB` 精确结束点快照**，包含四项完整状态：
   - 未满 `128` 页的残余尾页 KV（`L_end mod 128` 个位置的 4 源层 `ca_cache + ica_cache`，`<= 114 KiB`）；
   - 全部 `43` 层（`L0..L39` + `DFlash L40..42`）在 $L_{\text{end}}$ 时刻的 `128` 行 `swa_cache` `StateBlock`（**`2.77 MiB`**）；
   - **`L2, L8, L14` 三个 `c = 2` 源层 `Compressor` 未凑满一组的半组残余缓冲（Incomplete-Group Tail Buffer，`< 32 KiB`）**；
   - `Full-1M SAM` 自动机活动状态游标（`< 1 KiB`）。
   **效果**：下一轮沿着 $L_{\text{end}}$ 继续追加新输入时，**连 1 个历史尾 token 都不需要重算**，与从未中断的连续状态 **100% 逐位一致**！
2. **内部 `128` 整数倍 Radix 共享检查点快照（`128 × k` 边界，用于跨分支公共前缀回退）**：
   - 在 `128 × k` 整数倍边界上，由于 `128` 天然是 `compress_ratio = 2` 的偶数倍，**`c = 2` `Compressor` 的半组残余状态天然为空（已完整封包）**，仅需存 `2.77 MiB` 43 层 SWA 快照；
   - 当某分支在非结束点的公共前缀 $L_{\text{hit}} = 128k + r$（$r \in [1, 127]$）处分叉命中时，加载 `128k` 快照并将余下的 **`r <= 127` 个未对齐前缀 token 并入本轮新输入一并预填重算**（仅多算 `<= 127` 词，增量开销 `< 0.10 – 0.15 s`）。

---

## 三、精确块点积（EBD）与双档精度门禁

1. **精确整数块点积（`EBD`，`[M3 实测]`）**：32 元素微块内将 `E4M3` 定点化与 `2 × E2M1` 做 `int32` 精确整数乘加（绝对值 $< 2^{27}$，GPU `IMMA s8` 3-limb ↔ CPU `AVX-512 VNNI vpdpwssd` 逐位恒等），单次 `RNE` 转 `FP32` 按固定块序累加。
2. **双档门禁**：
   - **`EBD` / 纯 GPU 批不变模式**：`T = 0` 下不同树宽 `M`、溢流开关及非对齐快照恢复前后的 `1,024` tok `SHA-256` **100% 逐位一致**；
   - **标准浮点混合快速模式**：`50K+` 语料 `|ΔNLL| <= 0.003`、单步 logits 相对 L2 `< 1e-3`、Top-1 一致率 `>= 99.5%`、`copy_test` `0/28`、`1M` NIAH `100% PASS`；`T > 0` SpecInfer 树形残差采样满足 **`TVD <= 5e-5`**。