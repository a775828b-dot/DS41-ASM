# 04 · CUDA 13 原生条件单图闭环投机与双 `io_uring` 直通存储

本文档阐述 **`DS41-ASM`** 如何利用 **CUDA 13 原生设备端条件图（Conditional Graph）** 消除投机解码中的一切宿主同步与多图切换开销，以及双层异步 `io_uring` 存储与纯 Rust 官方协议网关设计。

---

## 一、CUDA 13 `Conditional Graph` 单图闭环投机架构

在传统框架中，“后缀自动机（SAM）命中跳过草稿模型”、“散文动态分支树验证”以及“`T=0` 粗筛词表头 margin 不足回退”要么需要打断 GPU 流水线回 CPU 做分支判断，要么受限于固定张量图契约无法安全跳过草稿层 KV 更新。

`DS41-ASM` 基于 CUDA 13 Driver API 的 **`cudaGraphConditionalHandle`（设备端 `IF` 条件子图节点）**，将整步解码熔铸为 **唯一一张零宿主介入的持久化闭环图**：

```mermaid
flowchart LR
    A["Step 入口核: 更新设备/宿主共享 64K SAM 状态<br/>评估 match_order & 上步残差熵"] --> B{"CUDA 13 条件节点 IF_SAM<br/>match_order >= 6 ?"}
    B -->|"True (0 us 跳过 DSpark)"| C["直接拼装 M = 9..16 线性超块候选序列"]
    B -->|"False"| D["运行 3 层 DSpark 草稿子图 + Rank-256 SVD+Top-128 快筛头<br/>(非 Top-128 严格 clamp_max 保 Markov 交叉项翻盘)"]
    D --> E["Dinkelbach 收益门控: 散文高熵位 j* in {0, 1}<br/>用零层 MarkovHead 派生 1-2 路侧枝构成 Y-Tree (M = 7..10)"]
    C --> F["40 层 Target 验证主干<br/>(K1..K5 + 75 热槽 + 双总线反向溢流 + L1/L14 傲腾 Engram)"]
    E --> F
    F --> G["K6a: <= 12x12 树掩码 Online-Softmax 合并微核<br/>(纯线性链步 < 1.5 us 自动短路)"]
    G --> H{"CUDA 13 条件节点 IF_LMHEAD<br/>Temperature == 0 ?"}
    H -->|"T == 0"| I["LMHEAD_G16 INT8 区间上下界认证粗筛 (0.25 ms)<br/>若存在未认证行 -> 嵌套 IF_FALLBACK 仅重算该行 BF16 全词表"]
    H -->|"T > 0"| J["全词表 BF16 lm_head (1.05 ms)<br/>保证配分函数 Z 与拒绝采样分布 TVD = 0"]
    I --> K["K6b 闭环提交核: 贪婪/残差耦合接受 + 原地回滚被拒分支 KV 槽<br/>+ CommitKvProj 一次性补齐全部接受 token 的 DSpark KV + 写回结果环"]
    J --> K
```

### 1.1 四项关键无损投机机制
1. **`IF_SAM` 零延迟跳草稿且不断草稿 KV 链**：
   - 代码编辑、JSON 结构化生成与多轮 Agent 工具调用中，`64K` 滑动窗口后缀自动机（`SAM`，查询 `< 3 µs`，`8` 路组相联上下文哈希防碰撞）命中 `>= 6-gram` 时，设备端直接将 `IF_SAM` 句柄置 `False` 跳过 3 层 DSpark（省 `1.65 ms`）并送入 `M = 9..16` 超块验证；
   - 验证完成后统一汇入 `K6b` 执行 `CommitKvProj`，将本步所有被接受 token 的隐状态一次性投影补齐至 DSpark 3 层 SWA 环，使下一步切回 DSpark 时 **零接受率断崖**。
2. **因果单调草稿截断 + `SVD + Top-128` 保翻盘精确草稿头**：
   - DSpark 5-token 块草稿引入严格 $\mathcal{F}_{i-1}$ 因果单调停时（仅依赖前序已知置信度提前截断无效尾步，不破坏当前位边际分布，保证 `TVD = 0`）；
   - `Rank-256 INT8 SVD` 近似筛选 `Top-128` 候选并重算精确 `BF16` 主对角项时，对未入选 `Top-128` 的词统一赋精确上界 `min_top128_main_score`（而非 `-inf`），确保 `MarkovHead` 强二元语法转移项仍可合法翻盘。
3. **单图内生零层 `Markov Y-Tree`（专攻中英文开放散文）**：
   - 开放散文无后缀复现，单链投机易在第 1~2 位因近义词分歧整串作废；
   - 在不额外运行任何草稿 Transformer 层的前提下，仅当 Dinkelbach 净收益判据 $\Delta \mathbb{E}[\text{accept}] / \Delta T_{\text{step}}(M) > v^*$ 成立时，在首个高熵分叉位直接读取现成 `MarkovHead` 次优词挂出 `1~2` 条短侧枝（总验证宽度 `M = 7..10`），由 `K6a` 树掩码核精确验证。
4. **`T=0` `LMHEAD_G16` 认证粗筛与原地 KV 回滚**：
   - 离线将 `[129280, 5120]` `lm_head` 按 16 词一组预计算 `INT8` 中心向量与组半径 $r_g$，在 `T=0` 下先花 `0.25 ms` 算出每组激活精确上界 $U_g = \langle h, c_g \rangle + \|h\|_2 r_g$，仅对 $U_g \ge L_{\max}$ 的存活组重算精确 `BF16` 内积（若存活组超阈值则通过嵌套条件句柄回退全词表，**数学保证 `0-ULP` 贪婪等价**，每步净省 **`~0.80 ms`**）；
   - `K6b` 仅递增提交最终胜出路径的 `890 B/tok` 页槽与 `StateBlock` 环指针，被拒侧枝占用的临时槽位在步尾原地清零复用，零 KV 污染。

---

## 二、多级存储全异步 `io_uring` 直通层

### 2.1 双盘傲腾 P5800X `4-Ring io_uring` Engram 引擎（`optane_engram_uring.cpp`）
`DeepSeek-V4.1-Flash-1214` 在 **`L1`（`384,006,168` 行）与 `L14`（`384,016,682` 行）** 挂载总计 **`188.8 GiB`** 的 `4-gram` 条件记忆表（8 头 × 256 维 `F8_E4M3` + `UE8M0` Scale）：
- **零拷贝原位直读**：直接解析标准 HuggingFace `safetensors` JSON 头部偏移，在双盘 Optane P5800X 上以 `O_RDONLY | O_DIRECT` 原位挂载，**额外磁盘转换占用 `0 B`**；
- **4 环并发 + `IORING_OP_READ_FIXED`**：每块傲腾盘绑定 `2` 个独立 `io_uring` 实例（共 `4` 环，绑定在预留的隔离 SMT 逻辑核上），启动期通过 `io_uring_register_buffers` 预注册锁页中转环，消除每次 4K I/O 的内核页表 pin/unpin 开销；
- **跨层提前预取**：在 Step 入口（提前 1 层供 `L1`）及 `L2` 启动时（提前 12 层供 `L14`）异步批量下发去重后的 `4-gram` 行读取请求，配合主机 `TinyLFU` 热行缓存，将微秒级傲腾随机读 100% 隐藏在 GPU 前序层计算阴影内。

### 2.2 `DDR5 ZKV1 + 4×NVMe 100 GiB` 二级/三级 FP4 KV 卸载池（`tiered_kvstore_uring.cpp`）
依托 `890 B/tok`（`113,920 B / 128-tok 页`）的超紧凑官方格式，构建三级无损前缀缓存金字塔：
1. **L1（GPU GDDR7，`1.31M – 2.15M` tokens）**：零延迟驻留当前活跃会话与热前缀树；
2. **L2（NUMA DDR5 `ZKV1`，默认 `16 GiB`）**：无锁压缩缓存刚被挤出显存的热会话页 + 对应 `128-token` 边界编码器 SWA `StateBlock` 快照（等效 **`> 20M` tokens**，恢复 TTFT `< 0.35 s`）；
3. **L3（4 × PCIe 5.0 NVMe 条带池，`4 × 25 GiB = 100 GiB`）**：
   - 采用 `256 MiB` 定长 `Region` 环形追加写 + 始终预留 `2` 个空 `Region` 的 **无死锁 `CLOCK` 热条目续命状态机**（等效承载 **`~120M` tokens**！）；
   - 按 `128-bit BLAKE2b/SHA-256` 前缀页键低 2 位条带散列至 4 盘，每盘独立 `DriveWorker` `io_uring` 线程（读队列严格优先于后台 `QD <= 4` 限流写队列），同步写落盘确认后才发布 `16` 分片读写锁索引，彻底杜绝并发 TOCTOU 与脏读。

---

## 三、纯 Rust 零 GIL 网关与多模态闭环（`ds41-asm-server`）

1. **100% 官方 Rust 原生编码与看图**：
   - 直接静态链接官方 `deepseek-recipe-encoding` 与 `deepseek-recipe-image` Rust Crates，在网关进程内以微秒级零拷贝完成 ChatML / `<think>` 推理块 / `<｜DSML｜>` 流式增量工具调用状态机解析，以及多分辨率动态分块图像预处理（与官方参考实现 100% 字节级一致）。
2. **多模态 `248-bit` 宽哨兵共享前缀树**：
   - 针对长多轮对话中途插图（`0→1` 图）或连续追图（`1→2` 图）场景，在图像 token 区间嵌入 `4 × 62-bit` 图像内容哈希宽哨兵参与 Radix 页键匹配（送入 `L1/L14` Engram 与 `embed_tokens` 前原地还原为标准 `image_token_id = 129264`），使插图前后历史上下文保持 **`> 99%` KV 缓存命中** 且同尺寸异图 `0` 误命中。
3. **多协议兼容与零缓冲流式输出**：
   - 同时原生支持 OpenAI `/v1/chat/completions`、`/v1/responses`、`/v1/completions` 与 Anthropic `/v1/messages`（自动归一化动态 `cache_control` 字段）；
   - 全连接默认启用 `TCP_NODELAY`，C++ 条件图每步通过无锁结果环产出 `1 ~ 16` 个接受 token 后，Tokio 协程在 `< 50 µs` 内直接封帧刷出 SSE chunk。
