# 15 · 跨机型迁移与硬件重标定指南（Porting & Hardware Recalibration Guide）

`DS41-ASM` 是面向单卡工作站级混合裸硅架构专器专铸的 **`c=1 · 1M` 汇编级超级单发引擎**。为实现 **零启动期硬件探测开销** 与 **纳秒级确定性图调度**，引擎在编译期与启动配置中将双总线分流交点、CUDA Graph 网格几何、`CE0` 步间 DMA 着陆窗、三源草稿保序生存率表以及 NUMA 非对称分片权重直接固化在参考硬件的实测物理甜点上。

当将本引擎迁移至不同规格的 GPU（如 `96 GB` 工作站卡或 `SM100a` 数据中心卡）、不同 PCIe 代际（PCIe 5.0 vs 4.0）、不同通道数/核数的 `AVX-512` 处理器或普通 TLC NVMe 存储阵列时，**切勿直接沿用参考机常数**。请按本文档的 **8 个物理维度** 依次完成重标定与闭环门禁核验；完整 `libds41_rt_backend.so` 编译、`0-ULP s2b` 专家池打包与 51 图 / 46 图统一核心导出流程详见 **[`host_integration/README.md`](../host_integration/README.md)**。

---

## 一、参考硬件基线与 8 项重标定参数总览

| 维度 | 耦合常数 / 核配置 | 参考机固化值（`SM120a 72 GB` + 双路 `Zen 4 64C 8-NUMA`） | 跨机失配典型症状（`M0–M4b` 真机实证） |
| :--- | :--- | :--- | :--- |
| **1. 双总线分流交点** | `DS41_ME_STAR_CROSSOVER_DEFAULT` + 在线 `cold_counts` Top-K | $M_e^* = 48.46$（PCIe 5.0 `350.6 µs`，冷 DDR5 `31.83 µs + 6.58 µs/route`） | `1K–4K` 增量/短预填出现吞吐凹坑，或 PCIe / CPU 单侧空转 |
| **2. GPU 架构与持久 L2** | `CMAKE_CUDA_ARCHITECTURES` + `persistingL2CacheMaxSize` | `sm_120a`（原生 `mxf4` PTX）+ `60.0 MiB` 持久 L2 上限 | 编译期 PTX 指令拒识，或持久 L2 超额触发驱动静默失败 |
| **3. 副流 `K3` SMEM 共驻** | `k3_shared_w13` 流水级数与 `gridDim.x` | `144 CTA` × **2-Stage `16 KiB` XOR-Swizzled SMEM**（单 SM 余 `67–83 KiB`） | 4-Stage `32 KiB` 在双 CTA SM 上占 `64/99 KiB`，阻塞主流 MoE 共驻（步耗退化 `+350 µs`） |
| **4. 归约与词表采样核** | 全 43 层 `W4A16TopKSumKernel` + Multi-CTA `Op-2A/2B/2C` | 全 `43L`（`40L + 3L DSpark`）确定性顺序归约 + `110–128 CTA` 采样 | 单 CTA 采样在 `151,936` 大词表上退化 `+850 µs`；原子累加破坏奇数快照跨进程 `0.0` logprob 一致性且慢 `+258 µs` |
| **5. 显存热槽与 `1M SAM`** | 每层常驻热槽 $S$ + `Full-1M GPU SAM`（`81.01 MiB`） | 均匀 **`S = 63`** + `4-Ring` Stage-DMA（`2.241 GiB`）+ `>= 1.11M` 显存 KV | `S` 过大挤压显存 KV 触发 VMM 驱逐；`96 GB` 卡不扩 `S` 则浪费 `~24 GiB` 显存与命中率红利 |
| **6. `CE0` 步间换槽着陆窗** | `dyn_swaps` + `proj_ce0_end_us`（`post_l39` 窗口） | `dyn_swaps = 3`，`proj_ce0_end_us <= 1,180 µs`（`host_inter_graph_gap ~23 µs`） | 换槽 H2D 溢出 `post_l39`（`~1.35 ms`），阻塞下一步 `Engram` H2D，步间空隙暴涨 `+700..1,080 µs` |
| **7. 三源草稿与树宽门控** | `T8` 10-bin PAVA 生存率表 + 动态宽度 $M^* \in [4..6] / [8..10]$ | 无 `>=6-gram` 唯一命中锁 `[4..6]`，高置信长链命中放行 `[8..10]` | 热槽命中率或 CPU/GPU 边际步耗斜率变化后，过宽投机吞噬接受长度收益 |
| **8. NUMA / OS / 存储阶梯** | `19:10` 独享/SMT 权重、`MPOL_INTERLEAVE`、OS 方案 `B`、`VmLck`、`io_uring` | `8-NUMA`、`14 lanes/node`（`19:10`）、`34..38` Stage Slabs（`VmLck <= 22 GiB`）、`4-Ring QD=256` | `1:1` 均分导致 SMT 核尾延迟 `+20%`；未清页缓存冷启触发 Swap；TLC SSD 高 `QD` 放大随机读尾延迟 |

---

## 二、逐项重标定方法、公式与真机避坑细则

### 1. 双总线预填冷专家分流交点 $M_e^*$ 与在线 `Top-K` 门控

预填阶段（`< 16K` 短冷预填与 `1M` 会话增量预填 `+256..+8192`）每层激活约 `220–320` 个冷专家（总路由数 $R_{\text{cold}} \approx 8 \Delta N (1 - h_{\text{hot}})$）。引擎同时利用 **PCIe H2D Stage-DMA → GPU TensorCore** 与 **主机 8-NUMA DDR5 → Zen 4 `AVX-512 BF16`** 两条独立物理总线协同消化冷专家。

#### （1）物理交点公式
设单个冷专家（`18.89 MiB` `XFW2-s2b`）经锁页内存 H2D DMA 传输耗时为 $t_{\text{PCIe}}$，主机内存单次顺序读取该专家耗时为 $t_{\text{mem}}$，CPU 微核每增加 1 条 token 路由的边际计算耗时为 $c_{\text{route}}$，则单专家送往 GPU 与留在 CPU 的盈亏平衡路由数为：

$$M_e^* = \frac{t_{\text{PCIe}} - t_{\text{mem}}}{c_{\text{route}}}$$

> [!IMPORTANT]
> **必须使用冷 DDR5 实测的 $c_{\text{route}}$，严禁误代 L3 热缓存微基准值**：在参考双路 `Zen 4 8-NUMA` 上，L3 热驻留峰值虽为 `8.52 TFLOP/s`（`8.31 µs/route`），但真实冷 DDR5 流式读取时访存与 `vdpbf16ps` 流水线重叠后的边际斜率为 **`c_route = 6.58 µs/route`**（配合 `t_mem = 31.83 µs`、`t_PCIe = 350.6 µs` @ `56.5–57.6 GB/s`），由此定出 `DS41_ME_STAR_CROSSOVER_DEFAULT = 48.46`。

典型机型的 $M_e^*$ 漂移参考：
- **PCIe 5.0 x16（`~56.5 GB/s`）+ 8 通道 DDR5 单路工作站**（`t_mem ≈ 58 µs`, `c_route ≈ 11 µs`）：$M_e^* \approx 26.6$（CPU 带宽减半，更多专家应走 PCIe 送入 GPU）。
- **PCIe 4.0 x16（`~26 GB/s`，`t_PCIe ≈ 760 µs`）+ 双路 16/24 通道 DDR5 强 CPU**（`t_mem ≈ 18 µs`, `c_route ≈ 4.5 µs`）：$M_e^* \approx 164.9$（PCIe 变慢而 CPU 极强，仅高重用度头部冷专家才值得过 PCIe）。

#### （2）两项硬性实现红线（`M3.2 / M4b` 实证）
1. **所有 `k_gpu >= 1` 的 Stage-DMA Tile 必须按当轮真实 `cold_counts` 在线选 `Top-K`**：严禁回退到离线静态 `zipf_top_tile` 列表（离线表在真实特定领域 Prompt 上重用度失配，会在 `1K–4K` 区间制造明显的吞吐凹坑）。
2. **小块增量（如 `1M + 256`）启用细粒度首层切分（如 `256:(8,7)`）**：避免全量压给单侧总线造成首块空等。

#### （3）重标定步骤
1. 运行 `test_m2_zen4_engine` 与 `Stage-DMA` 带宽探针，读取新机型的实测 $t_{\text{PCIe}}$、$t_{\text{mem}}$ 与冷 DDR5 $c_{\text{route}}$。
2. 更新 `include/ds41_asm_abi.h` 中的 `DS41_ME_STAR_CROSSOVER_DEFAULT`（或通过 `ds41_dualbus_plan_layer_split_bounded(..., me_star_override)` 注入）。
3. 跑满 `256 → 512 → 768 → 1024 → 1536 → 2048 → 3072 → 4096 → 6144 → 8192` 全 10 桶冷预填与 `1M` 增量预填，必须同时满足 **`TTFT` 单调递增（`10/10`）且有效吞吐 `ΔN / TTFT` 单调递增（`10/10`）**。

---

### 2. GPU 编译目标架构、持久 L2 与副流 `K3` SMEM 共驻几何

#### （1）PTX 架构后缀（`sm_120a` vs `sm_100a`）
- `CMakeLists.txt` 默认使用 `-gencode=arch=compute_120a,code=sm_120a`（带架构专属 `a` 后缀），以解锁原生块缩放矩阵乘指令 `mma.sync.aligned.kind::mxf4.block_scale...m16n8k64` 与硬件双元素窄化指令 `cvt.rn.satfinite.e2m1x2.f32`。
- 若迁移至数据中心 Blackwell（`B100 / B200`），需将编译目标切换为 `sm_100a` 并核验 `tcgen05` / `mxf4` 指令路径与 ELF `e_flags`；切勿去掉 `a` 后缀退回虚拟架构兼容模式。
- 迁移后首先运行 `ctest -R "test_m1_vram_layout|test_m1_k2_indexer"`，确认驱动上报的 `persistingL2CacheMaxSize`（参考卡为 `60.0 MiB`）被正确钳位，且 `k2` 流式 FP4 索引器的 `A2/A3` 3,380 万元素 `memcmp == 0`、`Top-512` 召回率 `100.0%`、单CTA 融合基数选择核 `k_k2_paged_fused_select_single_cta_kernel` 达到 `0-ULP`（`3072/3072` 精确一致）。

#### （2）副流 `K3` 共享专家核的 SMEM 共驻预算（`M4b` 关键踩坑结论）
在捕获的解码 CUDA Graph 中，副流共享专家核 `k3_shared_w13_tc_swiglu_bf16_kernel` 与主流路由专家核并发重叠：
- 参考卡拥有 $N_{\text{SM}} = 112$ 个 SM，每个 SM 最大可配置共享内存 $C_{\text{SMEM}} = 99\text{ KiB}$，捕获图固定网格为 `gridDim.x = 144`（即有 `32` 个 SM 同时驻留 `2` 个 `K3` CTA）。
- **踩坑警示**：若 `k3_shared_w13` 采用 4-Stage `32 KiB` SMEM/CTA，则驻留 2 个 CTA 的 SM 会占用 `64 KiB` SMEM，仅剩 `35 KiB`，直接把主流高 SMEM 需求的 MoE TensorCore 核挤出并发波次，实测每步退化 **`+350 µs`**。
- **标定准则**：在 `SM120a`（`99 KiB`/SM）上必须保持 **2-Stage `16 KiB` XOR-Swizzled SMEM**（`ld_c16 ^ (ld_r & 7)` 消除 8-way Bank 冲突），使双 CTA SM 仅占 `32 KiB`、预留 `67–83 KiB` 供主流核零等待共驻。迁移至其他 GPU 时，须满足：

$$\left\lceil \frac{\text{gridDim.x}}{N_{\text{SM}}} \right\rceil \times \text{SMEM}_{K3} + \text{SMEM}_{\text{MainMoE}} \le C_{\text{SMEM}}$$

且全仓所有 `.cu` 内核经 `ptxas -v` 审计必须保持 **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**。

---

### 3. 全 43 层确定性归约与 Multi-CTA 大词表融合采样核

1. **全 43 层（`40L` 主干 `E=384` + `3L DSpark` 草稿 `E=128`）统一默认启用 `W4A16TopKSumKernel` 确定性顺序归约**：
   - 真机实测表明，在 `T <= 10` 的单流投机解码区间，无原子争用的 `W4A16TopKSumKernel` 不仅比 `atomicAdd`（`MoETinyDecode`）**快 `258–310 µs/步`**，而且是保障 **`M=1 / M=4 / M=6 / Tri-Draft` 奇数位非页对齐快照跨进程恢复 `max_logprob_abs_diff == 0.0`（逐位一致）** 的必要条件。迁移时切勿为 `3L DSpark` 打开非确定性 `atomicAdd` 路径。
2. **`151,936` 大词表采样（`Op-2A / Op-2B / Op-2C`）必须按 SM 数量铺满 Multi-CTA**：
   - `BF16 lm_head` 输出维度高达 `151,936`。`M4a` 实测单 CTA 词表规约会因 GDDR7 带宽利用率坍塌导致 **`+850 µs/步`** 严重倒退；必须采用 **`110–128 CTA` Multi-CTA 两级/三趟 `2048-bin` IEEE-754 符号+指数基数规约**（`Op-2A/2B/2C`），并在新卡上将 CTA 数对齐至 `[N_SM, 128]`。

---

### 4. 物理显存容量、常驻热槽 $S$ 与 `Full-1M GPU SAM` 规划

引擎在裸 `CUcontext` 下除固定主干权重、46 张捕获图工作区、`4-Ring` Stage-DMA 缓冲（`2.241 GiB`）及 **`Full-1M` 设备端后缀自动机 `SAM`（固定 `81.01 MiB <= 82.0 MiB`，含 `1.00 MiB` 4-way 6-gram 并行跳表）** 外，其余显存严格在 **每层常驻专家热槽 $S$**（每槽/40 层合计约 `0.971 GiB`）与 **`890 B/tok` `1M` 分层 KV 缓存** 之间分配：

| 物理显存规格 | 推荐每层常驻热槽 $S$ | 预期稳态 GPU 专家命中率 | 推荐显存 KV 容量 | 无检索命中默认宽度区间 | 驱动安全留白红线 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`< 72 GB`（如 `48/64 GB`）** | 不支持完整 `1M + S>=58` | — | 需按显存线性下调 `max_ctx` 至 `256K–512K` | `[4..5]` | `>= 1.25 GiB` |
| **`72 GB`（参考工作站卡）** | **均匀 `S = 63`** | `~70%–73%` | **`1.19M–1.25M` tokens**（`>= 1.11M`） | **`[4..6]`** | `>= 1.25–1.35 GiB` |
| **`96 GB`（同代大显存工作站卡）** | **均匀 `S = 92..95`** | `~81%–84%` | `1.50M–2.00M` tokens | `[5..7]` | `>= 1.50 GiB` |
| **`141–192 GB`（数据中心卡）** | `S = 155..220` | `> 92%` | 全量显存常驻 + 多槽快照 | `[6..8]` | `>= 2.00 GiB` |

> [!WARNING]
> 每次调整 $S$ 或捕获图数量后，必须在满载 `1M` 上下文与 `5,000+` 步长稳压测中核验 **`hot_slot_vmm_evictions == 0`** 且首尾显存漂移为 `0.0 MiB`。

---

### 5. PCIe `CE0` 步间 `post_l39` 着陆窗与 `W-TinyLFU` 动态换槽上限

这是 `M4a/M4b` 通过 `nsys` + `CUPTI_ACTIVITY_KIND_MEMCPY` 纳秒级时间线定位的关键物理边界：
- 解码图在 `Layer 39` 结束到下一步 `Layer 0` 启动之间，`post_l39`（`BF16 lm_head` + `Op-2A/2B/2C` 采样）仅持续约 **`1,350 µs`**，紧接着下一步图首即在硬件拷贝引擎 **`CE0`** 上发起 `L1/L14 Engram` H2D 上传。
- 若后台 `W-TinyLFU` 专家动态换槽（每专家 `18.89 MiB`）在 `CE0` 上的排队结束时刻溢出 `post_l39` 安全窗口（参考机设为 **`proj_ce0_end_us <= 1,180 µs`**），就会直接造成 `CE0` 队头阻塞，把 `host_inter_graph_gap` 从 **`21–25 µs`** 推高至 **`730–1,080 µs/步`**，同时冲刷 `60 MiB` 持久 L2。

**跨机重标定规则**：
1. 测量新机单专家异步 H2D 耗时 $t_{\text{PCIe}}$ 与 `post_l39` 实测时长 $T_{\text{post39}}$。
2. 令安全着陆窗 $T_{\text{wire}} = T_{\text{post39}} - 170\ \mu\text{s}$，并将单步最大换槽数设为：

$$\text{dyn\_swaps}_{\max} = \max\left(1,\ \left\lfloor \frac{T_{\text{wire}}}{t_{\text{PCIe}}} \right\rfloor\right)$$

   - **PCIe 5.0 x16（`t_PCIe ≈ 350 µs`）**：`dyn_swaps = 3`（优先发射 `already_packed` 槽位，并用 `cuStreamWriteValue32_v2` 合并 4B 元数据写，消除零散小 H2D 描述符开销）。
   - **PCIe 4.0 x16（`t_PCIe ≈ 760 µs`）**：必须收紧至 **`dyn_swaps = 1`**！否则第 2 个专家必溢出 `post_l39` 造成每步 `+400 µs` 以上倒退。
3. 用 `nsys` 实测确认稳态解码 **`host_inter_graph_gap_p50 <= 35.0 µs`**。

---

### 6. 三源无损草稿（`SAM + REST + Session N-gram`）与 `T8` 动态树宽重标定

`M4b` 在 `3L DSpark` 之上融合了三路零信息泄漏草稿源：
1. **源 1 — 设备端 `Full-1M GPU SAM`（`81.01 MiB` 显存）**：全 `1M` 会话历史零丢块摄入（`< 25 µs / 64K` 图内并行摄入核）+ 4-way `6-gram` 跳表检索（`~7.9 µs`）。
2. **源 2 — 主机可分页 `REST` 双语料库（`274 MiB` `mmap` 可分页内存）**：**`VmLck` 增量为 `0 B`**，平均查询 `< 1 µs`，跨请求复用代码/文档常见续写片段。
3. **源 3 — 图内无条件 `Session Bigram/Trigram` 软先验（`k6_apply_session_ngram_prior_kernel`）**：在新鲜候选 logits/bias 上原地施加会话局部转移先验。

**何时需要重跑 `T8` 宽度门控标定**：
- 当目标机的 **边际步耗斜率** $\frac{\Delta t_{\text{step}}}{\Delta M}$（取决于 GDDR7 带宽与 CPU 冷专家延迟之比）或 **常驻热槽数 $S$** 发生显著改变时，原先“`M=4` `19.43 ms` vs `M=6` `22.30 ms`”的盈亏平衡接受率阈值会移动。
- 执行 `python3 tools/calibrate_confidence_and_probe.py`（采集 `>= 5,000` 步真实分布拟合 10-bin PAVA 保序回归生存率表），将新生成的 `top1 / non_top1` 10-bin LUT 同步至 `k6_tridraft_funnel_specinfer.cu` 与宿主配置，并在 `T=0`（`2,500` 步对比 `M=1` `0` 偏差）及 `T=0.6 / 1.0`（`1.2B` 次 Philox SpecInfer 采样 `TVD <= 5e-5`）下复核无损性。

---

### 7. CPU ISA、NUMA 非对称分片、OS 方案 `B` 与 `VmLck` 阶梯预算

#### （1）CPU 指令集与零 ZMM 溢出核验
- 宿主机处理器需具备 **`AVX-512F + AVX-512BW + AVX-512VBMI + AVX-512_BF16`**（AMD `Zen 4 / Zen 5` 或同等服务器处理器），以及低功耗用户态等待指令 `MONITORX / MWAITX`（Intel 平台需将 `csrc/vram_c1_1m_layout.cpp` 中的等待原语对应切换为 `UMONITOR / UMWAIT` C0.2 或 TSC 自旋退避）。
- 编译 `libds41_asm.so` 后，用 `objdump -d build/libds41_asm.so | grep vdpbf16ps` 确认 `R_ROWS=1..4` 微核全 `%zmm` 寄存器驻留、无栈上 ZMM Spill。

#### （2）NUMA 分片与 `19 : 10` 独享物理核 / SMT 双线程非对称权重（`M4b` 新增）
- 按 `numactl -H` 实际 NUMA 节点数重新切分 `XFW2-s2b` 专家池，使各节点本地内存通道均衡满载；跨节点共享的 `4 KiB` 激活草稿缓冲（`x_bf16 / mid_bf16`）必须绑定 **`MPOL_INTERLEAVE`（全节点交错）**，消除远端 Socket 集中打穿 Node 0 XGMI 链路。
- **非对称绑核权重**：当每个 CCD / NUMA 节点留出 2 颗物理核（其 SMT 兄弟核分别隔离承载主控 `MWAITX`、Stage-DMA 与 `SAM` 异步线程）时，剩余计算车道由 **“独享物理核”** 与 **“SMT 双线程核”** 混合组成（参考机每节点 `2` 个独享车道 + `12` 个 SMT 车道 = `14` 车道/节点）。**切勿按 `1:1` 均分专家任务**：须将独享物理核与单条 SMT 车道的静态分区权重设为 **`19 : 10`**（使每颗 SMT 物理核总负载 `20` 约为独享核 `19` 的 `1.053×`），消除 SMT 车道 `+20%` 的木桶尾延迟。

#### （3）OS 方案 `B`、`Stage-DMA` `VmLck` 红线与冷启页缓存清理
1. **OS 方案 `B`（局部调频）**：仅对计算核设置 `cpufreq = performance` 与 per-CPU `pm_qos_resume_latency_us = 2..10`，将控制/I/O 核留在独立空闲核；**严禁打开全局 `/dev/cpu_dma_latency = 0`**（实测全核强制 C0 会抢占计算核睿频功耗预算并劣化预填吞吐），且服务停止时必须 `100%` 恢复全核 `schedutil + n/a`。
2. **`VmLck` 锁页预算与 Stage-DMA Slab 数**：参考机 `384 GiB` RAM 下严格遵守 **`HugePages_Total == 0`** 与 **`Peak VmLck <= 22.0 GiB`**（`34..36` 个 Stage-DMA Slabs 对应 `20.59–21.71 GiB` `VmLck`；注意 `274 MiB` `REST` 语料库走普通可分页内存，占 `0 B VmLck`）。若目标机物理内存 `<= 192 GiB`，应按比例下调 `stage_slabs` 与二级 `host-kv-gib`。
3. **启动前定向清理模型池 VFS PageCache**：冷启动前对只读模型分片文件执行 `posix_fadvise(..., POSIX_FADV_DONTNEED)`，防止历史百 GiB 级脏页缓存挤压 Node 0 空闲内存引发一次性 Swap（门禁要求全程 **`SwapDelta == 0 B`**）。

---

### 8. 双级 NVMe 存储（Engram 随机读 `io_uring` 与 `4× NVMe` `ZKV1` 条带池）

1. **`L1 + L14` Engram 表随机读适配**：
   - 参考机采用 `2× Optane P5800X`（`4-Ring QD=256 io_uring READ_FIXED`，实测 `1.125M IOPS`、`memcmp == 0`），`5.72 GiB` 缩放表常驻主机内存。
   - 若迁移至普通 PCIe 4.0/5.0 TLC NVMe SSD（4KB 高队列随机读尾延迟显著高于傲腾）：请将单环 `QD` 下调至 `32..64`，并利用空闲可分页主机内存放大热点 Engram 行缓存（`16–32 GiB`），同时保持 `--prestash-k 5`（实测 `--prestash-k 3` 中止率过低会拖慢推测 L3 预取，需在新机实测对比 `k=3 vs 5`）。
2. **`1M` `ZKV1` 分层 KV 池与 `/` 根分区拒写护栏**：
   - `4× PCIe 5.0 NVMe` 条带目录必须在非根挂载点上显式挂载；`test_m3_tiered_kv_and_snapshot` 内置 `/` 根分区拒写硬护栏（未挂载独立高速盘时直接 Fail-Closed 报错退出，绝不回退写满系统盘）。

---

## 三、扩展并发度（`c = 1 → c > 1`）与扩展三级 KV 容量操作指南

`DS41-ASM` 默认出厂配置针对 **`c = 1 · 1M` 超级单发低延迟** 固化了捕获图与显存切分；但其底层 C++/CUDA 算子（`Op-2A/2B/2C` 的 `[B, K, V]` 批签名、`k1/k3/k5` 任意拼批行数 $M_{\text{tot}}$、`k6` 多槽位 `d_row_slots_i32[B]`）、三级分层 KV 存储（`VRAM ↔ DDR5 ZKV1 ↔ 4×NVMe io_uring`）以及 `ds41-asm-server` 异步网关均原生支持多并发与超大 KV 池扩展。按以下操作步骤即可安全扩容。

### 1. 扩展三级 KV 缓存容量（Tier-0 显存 ↔ Tier-1 DDR5 `ZKV1` ↔ Tier-2 `4×NVMe`）

#### （1）物理字节账本与热槽置换算术
`DeepSeek-V4.1-Flash` 在本引擎中采用 `DeepInfer FP4` + `L2/L8/L14` `c=2 Compressor` + `L20` 全长联合分页布局：
- **单 token 分页 KV 占用**：严格固定为 **`DS41_KV_BYTES_PER_TOK = 890 B/tok`**（每 `128`-token 逻辑页 `DS41_KV_PAGE_BYTES = 113,920 B`，NVMe `O_DIRECT` 4K 对齐槽 `DS41_KV_NVME_SLOT_BYTES = 114,688 B`）；即 **每 `+1.00M` tokens 分页 KV 仅需 `848.8 MiB`（`0.829 GiB`）存储空间**。
- **每活跃会话固定状态**：`43L × 128 × 528 B = 2.775 MiB` SWA 滑窗环；非 128 奇数位精确续写快照约 `2.902 MiB`/快照（`ds41_exact_snapshot_t`）。
- **显存热槽 $S$ 与显存 KV 置换比**：40 层每增减 `1` 个常驻专家热槽（$\Delta S = 1$）对应 `40 × 18,796,544 B = 717.03 MiB`（`0.7002 GiB`）VRAM，即 **每下调 $\Delta S = 1$ 可直接置换出约 `+880K` tokens 的纯显存 Tier-0 KV 容量**。

#### （2）三级扩容实操步骤

| 扩容层级 | 适用场景 | 核心参数 / 接口 | 容量增益与硬性红线 |
| :--- | :--- | :--- | :--- |
| **操作 A：扩容 Tier-1 主机 DDR5 `ZKV1`（免重导，首选）** | 多轮 Agent 分支回溯、多会话高频切换、`1M` 长前缀热复用 | `ds41-asm-server --host-kv-gib <GiB>`（C ABI：`ds41_rt_config_t::host_kv_gib` / `ram_tier_bytes`） | `16 GiB ≈ 19.3M tok` → **`64 GiB ≈ 77.2M tok`**（`384G` 主机推荐）→ **`128 GiB ≈ 154.5M tok`**（`512G+` 主机推荐）。采用 `MPOL_INTERLEAVE + MADV_HUGEPAGE` 可分页内存，**`VmLck` 增量 `= 0 B`**（不占 `22 GiB` 锁页上限），须保留 `>= 48 GiB` 系统空闲内存确保 `SwapDelta == 0 B`。 |
| **操作 B：扩容 Tier-0 纯显存活跃 KV（热槽置换 / 大显存卡）** | 单卡驻留 `2M–6M+` 纯显存活跃上下文，或多并发长上下文同时解码 | `ds41-asm-server --hot-slots <S>` + `ds41_m4a_plan_unified_vram(...)`（若改图上限则重导 `--core`） | **`72 GB` 卡**：将 `S` 从 `61..63` 下调至 `55..57`（或纯文本场景加 `--disable-vision` 释放常驻 `32L ViT`），即可将纯显存活跃 KV 扩至 **`3.5M–5.0M` tokens**；**`96 GB` 卡**：设 `S = 88` 可同时拥有 `~82%` 专家命中率与 **`4.0M+` tokens** 纯显存 KV（保底 `>= 1.50 GiB` 驱动余量，`hot_slot_vmm_evictions == 0`）。 |
| **操作 C：扩容 Tier-2 `4×NVMe` 条带持久化池** | 跨天/跨百会话超大规模项目前缀库与奇数位快照持久化（百亿 token 级） | `ds41_tiered_kv_config_t::nvme_tier_bytes` + `nvme_dirs[0..3]`（`uring_qd = 256`） | 默认 `100 GiB`（`~120M` tokens）可线性扩至 **`500 GiB – 2 TiB`**（`~0.6B–2.4B` tokens），4 盘 `O_DIRECT` 聚合读取 `17.06 GB/s`；挂载路径**严禁位于根分区 `'/'`**（`root_fs_guard_passed == 1` 硬护栏）。 |

```bash
# 示例 1：384 GiB 主机免重导将 DDR5 二级 KV 池从 16 GiB 扩至 64 GiB（约 +77.2M 缓存 tokens，0 VmLck 增量）
./rust_gateway/target/release/ds41-asm-server \
  --bind 127.0.0.1:29528 \
  --model-dir /path/to/DeepSeek-V4.1-Flash \
  --core /path/to/compiled_core \
  --pool /path/to/s2b_pool/manifest.json \
  --hot-slots 61 --host-kv-gib 64 --dyn-swaps 3

# 示例 2：扩容 4xNVMe 三级条带池后运行 '/' 拒写护栏、memcmp==0 与奇数位快照校验
./build/test_m3_tiered_kv_and_snapshot \
  --nvme-dir /mnt/nvme0/kv --nvme-dir /mnt/nvme1/kv \
  --nvme-dir /mnt/nvme2/kv --nvme-dir /mnt/nvme3/kv
```

---

### 2. 扩展并发度操作指南（`c = 1 → c = 2..8` 多并发连续批处理）

将引擎从单流 `c = 1` 扩展到多并发 `c = B`（双路工作站单卡推荐甜点 **`B = 2..4`**，`96 GB+` 大显存卡推荐 **`B = 4..8`**）时，需协调 **CUDA Graph 批维度、总投机宽度 $M_{\text{tot}}$、多槽显存/SAM 预算与网关缓存槽数** 四个环节：

#### 第 1 步：扩展捕获 CUDA Graph 批尺寸并收紧单流树宽（控制 $M_{\text{tot}} = B \times M$）
- **重导多批核心（`--core`）**：默认核心仅捕获 `B = 1`（`1×2 .. 1×10`）投机图以压榨单流延迟。开启 `c = B` 并发时，需在核心导图矩阵中加入目标 `batch_capacity` 档位：
  - **`B = 1`**：保持 `1×4 .. 1×10` 动态三源投机（$M_{\text{tot}} \le 10$）；
  - **`B = 2`**：捕获 `2×4` 与 `2×6`（$M_{\text{tot}} \in [8, 12]$）；
  - **`B = 4`**：捕获 `4×2` 与 `4×3`（$M_{\text{tot}} \in [8, 12]$）；
  - **`B = 8`**：捕获标准 `B = 8, M = 1` 解码图或 `8×2` 轻量投机图（$M_{\text{tot}} \in [8, 16]$）。
- **物理约束准则**：在 `S = 61..63`（`~70%` 热槽命中率）下，双路 Zen 4 `8-NUMA` 每步冷专家计算耗时随总验证行数 $M_{\text{tot}} = \sum_{b=1}^{B} M_b$ 近似线性增长。**将并发总验证行数控制在 $M_{\text{tot}} \le 12..16$**，可在保持单步延迟 `~22–30 ms` 的同时让总有效吞吐随并发度显著提升；若在 `B = 8` 下强开宽投机（$M_{\text{tot}} \ge 48$），CPU 冷路由将撞上内存带宽墙并拉高全批 TTFT/TPOT。

#### 第 2 步：核算多并发活跃 KV、SWA 环与 `GPU SAM` 槽位预算
1. **显存活跃 KV 总量约束**：须保证 Tier-0 纯显存 KV 容量覆盖所有并发活跃流的当前上下文之和（$N_{\text{VRAM\_KV}} \ge \sum_{b=1}^{B} L_{\text{active}, b}$），避免解码期发生跨层换页抖动：
   - 例如 `B = 4` 路并发、每路平均 `256K` 上下文（合计 `1.0M` tokens），现有 `S = 61..63`（`1.19M–2.33M` 显存 KV）可直接承载；
   - 若需 `B = 4` 路并发**同时跑满 `1M` 上下文**（合计 `4.0M` 活跃 tokens $\approx 3.32\text{ GiB}$ VRAM），在 `72 GB` 卡上将 `--hot-slots` 下调至 **`57`**（置换出 `2.80 GiB` VRAM）即可零驱逐装下。
2. **多槽位 `SWA` 与三源草稿隔离**：
   - 每个并发请求槽 `slot_id` 独立占用 `2.775 MiB` SWA 环与 `DeviceRequestState` 行；
   - `ds41_m4b_gpu_sam_*` 与 `ds41_m4b_apply_session_ngram_prior_*` 均通过 `d_row_slots_i32[B]` 按槽寻址：高并发下可将 `81.01 MiB` 设备端 `SAM` 按槽分区（如 `4 × 256K`）或按并发槽数线性扩至 `B × 81.01 MiB`（`B = 4` 仅占 `324 MiB` VRAM），而主机侧 `274 MiB` `REST` 仓库语料库天然支持多线程只读零拷贝共享（`0 B VmLck`）。

#### 第 3 步：多并发下的 `M_e^*` 拼批预填与 `W-TinyLFU` `dyn_swaps` 防抖
- **拼批预填交点不变**：双总线交点 $M_e^* = (t_{\text{PCIe}} - t_{\text{mem}}) / c_{\text{route}}$ 定义在 **单冷专家当步累计命中 token 数** 上，多请求 Chunked Prefill 拼批时 `expert_token_counts[e]` 自动聚合全批流量，无需修改 $M_e^*$ 常数。
- **收紧 `dyn_swaps` 防跨流热槽颠簸**：当 `B >= 4` 且并发请求属于不同领域（如一路写代码、一路做长文问答）时，专家工作集发散会加剧热槽替换竞争。建议将 `--dyn-swaps` 从单流最优的 `3` 调至 **`1..2`**，确保后台换槽绝不溢出 `post_l39` `CE0` 着陆窗（`<= 1,180 µs`）且不反复冲刷对手流的热专家。

#### 第 4 步：网关工作线程与增量分词/Radix 前缀槽位同步放大
- **网关缓存槽位（`rust_gateway/src/`）**：`c = 1` 默认配置下 `IncrementalTokenizer`（`inc_tokenizer.rs` `max_cache_entries = 16`）与 `RadixTreeCore::new(16)` 保存最近 16 条会话链。当并发会话数扩至 `B`（或连接池轮询 `N` 个活跃 Agent 会话）时，应将二者容量同步调至 **`>= max(64, 4 * N)`**（并将 `VisionSentinelCache::new(128)` 扩至 `256..512`），防止并发会话互相挤出 Tier-1 `RawBlake3FastPath` 前缀哈希槽。
- **Tokio I/O 核隔离红线**：`rust_gateway/src/main.rs` 默认使用 `worker_threads(4)`；在 `B >= 8` 高并发流式 SSE + 多图解码下可调至 `worker_threads(8)`，但网关线程必须通过 `taskset` / `sched_setaffinity` **严格限制在 16 个非计算 I/O SMT 核**（参考双路机为 `[70,71,78,79,86,87,94,95,102,103,110,111,118,119,126,127]`）内，**严禁抢占 112 个 `ds41_hybrid` `AVX-512` 计算核**，否则单个计算车道被抢占就会拖慢全批 40 层同步栅栏。

---

## 四、跨机迁移与扩容一键闭环验收清单（Fail-Closed Checklist）

完成上述参数标定或并发/KV 扩容后，按顺序执行以下 7 步验收，全部 `PASS` 方可投入生产服务：

1. **工具链与零溢出审计**：编译 `Release` 目标，核验所有 `.cu` / `.sm_120a.cubin`（或 `sm_100a`）均为 **`0` stack frame / `0` register spill**，且 `objdump -d libds41_asm.so` 中 `AVX-512 BF16` 微核零 ZMM 栈溢出。
2. **算子与存储单测全绿**：
   ```bash
   ctest --test-dir build --output-on-failure
   ```
   确认 `test_m1_vram_layout`、`test_m1_k2_indexer`、`test_m1_optane_engram`、`test_m1_pyramid_prefill`、`test_m2_sm120_megakernel`、`test_m2_zen4_engine`、`test_m3_tiered_kv_and_snapshot`、`test_m3_dualbus_and_ebd`、`test_m4a_bare_runtime`、`test_m4b_tridraft_specinfer` 及 `ds41-asm-server --self-check` 全绿通过。
3. **`nsys` 图内节点与步间空隙硬核验**：
   - `DSAFusedIndexerKernel == 0`（全预填 + 全解码均走流式 `k2`）；
   - `Op-2A / Op-2B / Op-2C > 0`、`W4A16TopKSumKernel > 0`、`MoETinyDecode == 0`；
   - 三源草稿核 `k6_tridraft > 0`、`k6_gpu_sam > 0`、`k6_session_ngram_prior > 0`；
   - 稳态步间 **`host_inter_graph_gap_p50 <= 35.0 µs`**，`hot_slot_vmm_evictions == 0`。
4. **预填双单调与独立 PID 冷预填核验**：
   - 全新独立进程（`cached == 0`）跑通 `64K / 128K / 512K / 1M` 冷预填；
   - `256..8192` 全 10 桶短冷预填与 `1M` 增量预填同时满足 `TTFT` `10/10` 单调递增与 `ΔN / TTFT` `10/10` 单调递增（零 `1K–4K` 凹坑）。
5. **智力无损与奇数位跨进程逐位确定性核验**：
   - 官方 `copy_test (c=1, T=0, 8 chunks)` 实测 **`0/8` 错误块**；
   - `M=1 / M=4 / M=6 / Tri-Draft` 在非 128 对齐奇数位（`505 / 1,027 / 2,053`）跨进程快照恢复续写 **`max_logprob_abs_diff == 0.0`** 且投机接受长度 $\tau$ 零坍塌。
6. **并发槽位隔离、断连回收与三级 KV 命中核验（扩容必测）**：
   - 在满目标并发 `c = B` 混合长短上下文请求下，验证多会话 `RawBlake3FastPath` / `prompt_cache_hit_tokens` 零串槽、中途客户端断连（`sse_tx.is_closed()`）单槽毫秒级干净释放且其余活跃流零报错，Tier-1 `ZKV1` / Tier-2 `4×NVMe` 换入换出 `0` 损坏。
7. **长稳与宿主机零污染恢复核验**：
   - 连续 `>= 5,000`（生产封板 `>= 50,000`）验证步 `0` 崩溃、`0` 超时、`HugePages_Total == 0`、`VmLck <= 22.0 GiB`、`SwapDelta == 0 B`、首尾显存零漂移；服务停止后 GPU 回到空闲且 CPU 100% 恢复 `schedutil + n/a`。
