# 04 · 超级单发引擎（`c=4 → c=1` 宽树转化）、条件单图闭环与双 `io_uring` 存储

本文档详细阐述 **`DS41-ASM`** 最具辨识度的核心创新：**如何把单卡在 `c=4` 并发下才吃满的 `M = 24..32` 批处理张量吞吐，无损转化为 `c=1` 单一请求的用户侧极速输出（Super Single-Stream Engine）**，并给出条件单图闭环与双 `io_uring` 存储规范。

---

## 一、超级单发引擎：把 `c=4` 闲置批吞吐转化为 `c=1` 单流速度的三大机制

### 1.1 为什么 `c=1` 常规投机浪费了 `c=4` 的大半算力，且同源树比 `c=4` 更省带宽？
1. **非路由权重与词表头完全带宽受限**：每步读取 `7.93 GiB` 非路由权重与 `lm_head` 耗时约 `6 ms`，无论验证批大小是 `M = 6`（常规 `c=1`）还是 `M = 28`（等效 `c=4`），耗时几乎完全不变（`> 75%` Tensor Core 算力在 `c=1` 空转）。
2. **同源候选树比 4 路独立请求（`c=4`）具备三大物理优势**：
   - **前缀 KV 只读 `1` 次（而非 `4` 次）**：同一请求的 `24..28` 个候选树节点共享 100% 相同的历史上下文，`K2` 读核只需加载 **1 份** `Top-512` FP4 主 KV 页即可在寄存器内同时服务全部 28 个节点；
   - **路由专家高度重合（Sub-linear Expert Growth）**：4 路无关请求会激活 4 个不同领域的专家（唯一专家数激增 ~3 倍）；而同一句子接下来几个位置的 `24` 个同源语法/语义分支，其 `Top-6` 路由专家重合度高达 `60%–75%`（每层唯一冷专家仅从 `~6.8` 温和增至 `~10.1`）；
   - **Zen 4 `ZMM` 寄存器多分支免费复用**：当同树 `2~4` 个分支 token 命中同一个 `18.8 MB` CPU 冷专家时，CPU 只需从 DDR5 读 **1 次** 权重进 `ZMM` 寄存器，即可在核内对多个分支激活连续执行 `vdpbf16ps`——使 `M = 6 → 24` 的整步耗时仅微增 **`~16%`（`21.2 ms → ~24.8 ms`）**！

---

### 1.2 机制一：`DFlash` 原生 `ConfidenceHead + MarkovHead` 零层动态规划宽树（`100%` 分布内无损）

深入拆解官方 `DeepInfer` `mtp/dflash.py` 源码可见，`DeepSeek-V4.1-Flash` 的草稿模块 `DFlash` **天然就是一个一阶非齐次马尔可夫因子图 + 置信度预测器**：
1. 3 层 `DFlash` Transformer 在 `[golden_token, NOISE × (B-1)]` 上**只需运行 1 次（`~1.50 ms`）**，即一次性产出未来全部 $B$ 个位置的一元基分数 $u_i(v) = \langle \text{norm}(h_i), W_{\text{vocab}}[v] \rangle$——**注意 $h_1 \dots h_B$ 完全不依赖草稿采样出的具体 token，任何树分支扩展都 100% 处于原模型训练分布内（零 OOD 风险），且无需重跑任何一层草稿 Transformer！**
2. 位置间转移仅由极轻量的低秩双线性头给出：
   $$S_i(v \mid d_{i-1}) = u_i(v) + \underbrace{\big(W_1[d_{i-1}] \cdot W_2\big)[v]}_{\text{Rank-256 MarkovHead } (< 30\;\mu\text{s})}, \qquad \hat{\alpha}_i(d_{i-1}) = \sigma\!\left(\frac{[h_i,\; W_1[d_{i-1}]] \cdot W_{\text{conf}}}{\tau_i}\right)$$
   其中官方自带的 **`ConfidenceHead`** 直接输出该分支被主模型接受的预测概率 $\hat{\alpha}_i \in (0, 1)$！
3. **`< 0.18 ms` 设备端最优期望长度建树核（Optimal Expected-Length Tree Builder）**：
   - 在 `1` 个 CUDA 核内，先对每步 $u_i$ 取 `Top-32` 候选词，利用 `ConfidenceHead` 与归一化草稿概率构建树节点累计存活权重 $P_{\text{survive}}(u) = \prod_{e \in \text{path}(u)} \hat{\alpha}(e)$；
   - 按 **Dinkelbach 边际吞吐增益准则** $\max_{M \in \{6, 12, 20, 28\}} \frac{1 + \sum_{u \in \mathcal{T}_M} P_{\text{survive}}(u)}{\hat{T}_{\text{step}}(M)}$ 动态裁出最优树宽 $M^*$：
     - **高确定性直道**（全链 $\hat{\alpha}_i > 0.95$ 且无 SAM 续接）：自动收缩回 `M = 6..8`（`20.8 ms` 极速通过，零冗余冷专家）；
     - **高熵散文 / 复杂推理分叉点**（第 1、2 位出现 `2~4` 个高概率近义词/逻辑转折词）：自动在不确定关节横向展开 `3~4` 分支并向下延伸 `5~7` 层（`M = 20..24`），将单步期望接受长度从单链的 `~2.7` 拉升至 **`~4.0 – 4.5` tok/step**，推动开放散文 `c=1` 突破 **`145 – 175 tok/s`**！

---

### 1.3 机制二：`DFlash` 编辑前缀 ⊕ 设备端 `64K SAM` 链式嫁接（单步冲破 `8 tok` 天花板）

常规投机要么全信草稿模型（上限锁死在 `6~8 tok/step`），要么只在当前词完全匹配 `>= 6-gram` 时才切后缀自动机（一旦代码改了一个变量名就断链失效）。

在 `M = 24..28` 超级单发预算下，`DS41-ASM` 将 **设备端驻留 `64K SAM`**（解决宿主/设备架构割裂，GPU 核直接 `< 2 µs` 查表写条件句柄！）与 `DFlash` 树**同批融合**：
- **双锚点并发嫁接**：
  1. **根节点直连嫁接**：若当前已提交后缀在设备端 `64K SAM`（8 路组相联上下文哈希 + 16-tok LCS 打分）中命中高分历史片段，直接拨出 `12~16` 个槽位挂入一条超长召回链；
  2. **草稿叶节点前瞻嫁接（Edit-then-Recall）**：在代码重构/Agent 修改文件时，`DFlash` 预测出前 `2~3` 个**新改写 token**（如 `new_var_name`），建树核立即拿 `(d_1, d_2, d_3)` 反查设备端 `SAM`，一旦命中原文件后续未改动代码行，**直接把后续 `12~16` 个原代码 token 嫁接在 `d_3` 叶节点下方**！
- **惊人单发爆发力**：一次 `~24.8 ms` 的主模型前向即可同时验证 **“3 个新编辑词 + 16 个原文件召回词 = 19 个 token”**（瞬时单发速度达 **`500 – 750+ tok/s`**）；即便召回段未命中，同批前 `12` 个槽位里的 `DFlash` 马尔可夫树依然稳稳保底 `4~6` 个 token，**零赌空惩罚**！

---

### 1.4 机制三：单请求共享前缀内部分叉（`Shared-Prefix Fork-4`：应用层原生吃满 `c=4`）

针对信息论熵极高、单链树无法跨越 $2^H$ 组合爆炸的纯发散任务，在 `ds41-asm-server` 与 C ABI 层原生提供 **单请求内部 `Fork-4` 并行引擎**（4 条子流共享同一份 `890 B/tok` 前缀页表，仅各自维护 `3.3 MiB` 独立 `StateBlock`，单步 `~36 ms` 吐出 `14~18` 个有效 token，达 **`395 – 445 tok/s`**）：
1. **多工具并发参数流（Parallel `<｜DSML｜>` Tool Decoding）**：当 Agent 单轮需要并发调用多个文件读取/搜索工具，或按大纲分段生成（Skeleton-of-Thought）时，自动分叉并行生成各段内容；
2. **`Best-of-4` 零等待并行推理（Parallel `<think>` Consensus）**：数学/代码难题单次请求内部并发跑 4 条独立温度思考链，首条验证通过或投票收敛即刻流式返回，耗时仅相当于串行跑 1.2 条链。

---

## 二、`CUgraphConditionalHandle` 单图闭环与多请求逐行条件掩码

使用 CUDA Driver API 条件图句柄 **`CUgraphConditionalHandle`**（自 CUDA 12.4+ / CUDA 13 成熟支持；严格遵守 **“条件体内零 Host 节点”** 约束，CPU 信箱同步统一通过设备端 `MONITORX` 门铃 + `%globaltimer` 带超时自旋核实现）：

```mermaid
flowchart LR
    A["Step 入口设备核: 更新设备端 64K SAM<br/>判定 IF_PURE_SAM (超强 >=8-gram 精确复现?)"] --> B{"条件节点 IF_RUN_DFLASH<br/>!pure_sam_hit ?"}
    B -->|"True (常规步)"| C["3 层 DFlash 前向 (1.5ms) + ConfidenceHead 马尔可夫宽树 DP<br/>+ 叶节点/根节点双锚点 SAM 嫁接 -> 动态组装 M = 6..28 树"]
    B -->|"False (纯复现快道)"| D["0 us 跳过 DFlash! 直接由设备端 SAM 铺满 M = 16..24 超长链"]
    C --> E["40 层 Target 验证主干 (K1..K5 + S=64 永久槽 + 64<->112 动态核 Zen 4)"]
    D --> E
    E --> F["K6a: <= 28x28 树因果掩码 Online-Softmax 合并核"]
    F --> G["K6b 按行温度分流: 对 T_row == 0 的行跑 LMHEAD_G16 认证粗筛<br/>对未过认证行或 T_row > 0 的行精确合并入 BF16 全词表 GEMM"]
    G --> H["K6c SpecInfer 多草稿树形顺序残差耦合接受 (TVD <= 5e-5)<br/>+ 原地回滚落选侧枝页槽 + update_main_cache 一次性写齐接受链 DFlash KV"]
```

- **解决 `c > 1` 混合温度难题**：放弃单一全局标量 `IF_LMHEAD`，在 `K6b` 采用 **按行掩码（Per-Row Mask）**：仅当全批所有活跃行均为 `T == 0` 且全部通过 `LMHEAD_G16` 上界认证时，通过 `IF_SKIP_FULL_LMHEAD` 整核跳过 `1.23 GiB` 全词表读取（省 `~0.80 ms`）；一旦任一行 `T > 0` 或认证 margin 不足，自动为需精算的紧凑行集执行批不变固定归约树全词表 `BF16 lm_head`，确保 `T=0` `0-ULP` 与 `T>0` 分布严格准确。
- **SpecInfer 树形无偏残差采样（`T > 0`）**：在任意分叉节点对有序兄弟候选 $c_1, \dots, c_K$，依次以草稿条件分布 $p_k$ 对当前残差目标分布 $q_k$ 执行拒绝采样，若 $c_k$ 被拒则更新残差 $q_{k+1} = \operatorname{norm}(\max(q_k - \alpha p_k, 0))$ 继续检验下一兄弟分支，数学严格保证任意树拓扑下的目标分布一致性。

---

## 三、内存 Scale 驻留 + 双 `io_uring` 直通存储与纯 Rust 官方网关

1. **`5.72 GiB` Engram Scale 常驻内存 + 双傲腾 `4-Ring READ_FIXED`（`optane_engram_uring.cpp`）**：
   - 启动期将 `L1` 与 `L14` 两张 `[384M, 8]` `UE8M0` Scale 表（共 `5.72 GiB`）全量读入 7-NUMA THP 内存；
   - 运行期每次 `4-gram` 查找直接在内存命中 `8 B` Scale，双盘 Optane P5800X 仅需对 `256 B` `F8_E4M3` 权重执行 **单扇区 1 次 `IORING_OP_READ_FIXED` 4K 读取（IOPS 减半 `-50%`）**，绑定于隔离 SMT 核并在前序层完全异步预取隐藏。
2. **`16 GiB DDR5 ZKV1` + `4×NVMe 100 GiB` 三级 FP4 KV 池（`tiered_kvstore_uring.cpp`）**：
   - 依托 `890 B/tok` 布局，纯显存常驻 **`2.85M` tokens** + `16 GiB` 内存 `ZKV1`（`> 20M` tokens）+ 4 盘条带 `100 GiB` `O_DIRECT` 环形 `Region` `CLOCK` 池（`~120M` tokens，预留双空 `Region` 无锁续命，同步落盘确认后发布索引）；恢复时对末尾 `128` token 执行 Bounded SWA Replay 精确衔接 40 层滑窗。
3. **纯 Rust 官方协议网关（`ds41-asm-server`）**：
   - 直接静态链接官方 `deepseek-recipe-encoding` 与 `deepseek-recipe-image` Rust Crates（并在 CI 门禁中与模型目录自带 Python `encoding/test_encoding.py` 全用例逐字节对拍），原生支持 OpenAI / Anthropic 多协议零缓冲 SSE、`<think>` / `<｜DSML｜>` 工具流以及 `248-bit` 宽哨兵多模态插图共享前缀缓存（`>99%` 命中）。
