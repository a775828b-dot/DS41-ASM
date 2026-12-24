# 08 · `M1 → M5` 执行 Agent 施工交接与审核门禁规范（`Execution Handoff & Reviewer Gates`）

本文档为 **`DS41-ASM` 从 `M0 + M0-3` 实测标定正式转入 `M1 → M5` 工程落地阶段的唯一交接契约与代码/性能审核标准**。  
所有执行 Agent 在编写任何一行 `M1..M5` 代码前，必须完整通读本规范与 [`07-M0-3-FULL-TEST-REPORT.md`](07-M0-3-FULL-TEST-REPORT.md)（原始脱敏总表见 [`bench/m0_3_empirical_results.json`](../bench/m0_3_empirical_results.json)）。**凡本规范与早期 `01..05` 规划稿存在参数差异之处，一律以 `M0-3` 真机实测校准后的本规范为准。**

---

## 一、双角色协作与 Fail-Closed 审核机制

1. **执行 Agent（Implementation Agent）职责**：
   - 严格按 **`M1 → M2 → M3 → M4 → M5`** 顺序逐里程碑单因子推进，严禁跨里程碑堆叠未经单测与微基准验证的大改；
   - 每个里程碑必须在独立特性分支或隔离构建目录完成编译、全量 `0-ULP` / 数学等价对拍、真机 `p50 / p95 / p99` 单因子 A/B 实测，以及测试后的**机器状态 100% 恢复**；
   - 完成当前里程碑全部 **Fail-Closed 门禁** 自测、机器 100% 恢复空闲基线并通过全仓脱敏正则 `0` 命中扫描后，允许直接推送 `main` 提审并停机等待；**未获审核 Agent 放行前，严禁提前开启下一里程碑**。
2. **审核 Agent（Reviewer Agent）职责**：
   - 对照本规范第四节的 **6 项必交提审证据包（Review Evidence Bundle）**，逐项独立复核：① 代码实现是否踩入第二节的六大物理/精度禁区；② `0-ULP` / `|ΔNLL|` / `TVD` 精度门禁是否真机零误差；③ `nsys / ncu / perf / turbostat` 算子耗时与端到端吞吐是否落入 `M0-3` 标定区间且无作弊/合成混入（`"synthetic": false`）；④ 生产环境只读隔离、零 Swap / 零静态大页、CPU 调频与空闲显存恢复以及公开仓 100% 脱敏是否全部达标。

---

## 二、`M0-3` 真机实测锁定的六大避坑禁令与硬件必知常数

> [!CAUTION]
> 以下 6 条禁令均由 `M0-3` 真机流血实测得出，执行 Agent **绝对禁止**在 `M1..M5` 中违背或回退！

1. **❌ 禁令 1：严禁将 `Huff16` / `DFloat11` 变长指数解码融进解码关键路径 GEMV 寄存器内（`T6` 裁决）**
   - `T6` `ncu` 实测证明变长位流解码使 Warp Occupancy 跌至 `40%–43%`，耗时反比未压缩 `FP8 / BF16` 慢 **`1.50× – 2.61×`**；
   - **唯一合法方案**：解码关键路径保持 **未压缩 `FP8` 稠密权重 + 未压缩 `BF16 lm_head`**（吃满 `1.02–1.222 TB/s` 硬件带宽），靠 **`Op-1` 单核融合 + `60 MiB` 持久 L2 在 `gpu_wait_cpu` 空窗异步预取** 省下 `-3.95 ms/步`。裸 `CUcontext`（`70.50 GiB` 可分配上限）无需在线压缩即可直接容纳 `S=61..63` 热槽。
2. **❌ 禁令 2：Zen 4 CPU 微核严禁回退 `32-ZMM` 栈溢出核或 `ds41_ymm / ds41_zmm` 块内极值分支核，必须采用定型版 `ds41_hybrid`（`M0-2` & `T4` 裁决）**
   - **唯一合法方案**：`5` 指令无分支 `512-bit` L1D 查表（`8 KiB` 表常驻 `32 KiB` L1D）+ `<= 16` 个 ZMM 累加器零栈溢出 `MT = 1..8` 单次解包全 `M_e` 复用 + 按专家原子计数 `E-outer` 本地栈累加（`Down(e) ∥ Gate/Up(e+1)` 无层中跨路栅栏）+ 注意力前 `mHC` 预门控 L3 预装（`T3` 40 层实测 `recall@8..12 = 36.0%–48.5%`，中深层 `58%–63.5%`）。实测已达 **`8.50 TFLOP/s`（`c_route = 6.578 µs/路由`，`0-ULP`）**。
3. **❌ 禁令 3：严禁在任何预填或增量路径使用 `128` 行截断有界回放（`compact128`）（`T13` 裁决）**
   - `T13` 实测 `compact128` 在 `20 / 20` 样本上贪婪输出 100% 发散（`64K/128K` 100% 在第 `1` 词即分叉，`128K` 首 128 词 `ΔNLL = +0.3156`、最大 logit 差 `144.125`）；
   - **唯一合法方案**：`L0..19` 全序列计算 + **`L20..39` 精确 `2,541 → 128` 因果金字塔尾窗**（第 $l$ 层 SWA 合法历史起点严格取 $\max(\text{prev\_row\_start}_{l-1},\,\text{row}-127)$）+ **`L24/28/32/36` `Reindex` 候选键完整填充**，确保与 40 层全量计算 **`memcmp == 0`（`|ΔNLL| == 0`）**。
4. **❌ 禁令 4：严禁在无 `Full-1M SAM / REST` 高分长链命中时盲目张开 `M > 8` 宽树（`T3 + T4 + T8` 裁决）**
   - `T3` `c=1` `W-TinyLFU (ds=4)` 真实动态命中率为 `69.51% @ S=63`（非 `82.8%` 种子自测），每多 1 个候选词边际成本约 **`1.95 ms`**；
   - **唯一合法方案**：纯 `DSpark` / 普通会话默认锁定紧凑树宽 **`M* = 4..6`**（存活概率边际门限 `>= 0.14..0.18`）；仅当 `Full-1M SAM` 或 `REST` 命中 `>= 6-gram` 高分唯一后缀（`T9` 实测 `83.9%–99.5%` 步命中）时动态放宽至 **`M* = 8..10`**。
5. **❌ 禁令 5：严禁在生产运行时打开全局 `/dev/cpu_dma_latency = 0`（`T14` 裁决）**
   - `T14` `turbostat` 查明全局 `cpu_dma_latency=0` 迫使未绑定或空闲的 SMT 兄弟核陷入 **`96.6% cpuidle POLL` 自旋**，抢占物理核前端致主线程 `IPC` 从 `0.75` 跌至 `0.67`；
   - **唯一合法方案**：采用 **OS 方案 `B`**——仅对 **`112` 个计算逻辑核** 设置 `scaling_governor = performance` 与每核 `pm_qos_resume_latency_us = 2..10`（保留 `16` 个 I/O 核 `schedutil` 与正常 `C1` 休眠），并在进程退出/测试结束时 100% 自动恢复 `schedutil + n/a`。
6. **❌ 禁令 6：严禁多轮增量/短预填一刀切全局 Batch 阈值、`256` 信箱拆块重读 DDR5 与运行期弹性 `cuMemUnmap` 踢常驻热槽（`T12` 裁决）**
   - 必须启动期一次性在 `70.50 GiB` 裸 `CUcontext` 内静态划定工作区（运行期 `hot_slot_vmm_evictions == 0`），严禁保留 `256` token 拆块循环读冷权重或 `2048` 一刀切全局 `Stage-DMA` 硬阈值；
   - `L0..19` 与 `L20..39` 全 40 层在 `< 16K` 区间（**含多轮增量预填与短输入首次冷预填**）必须统一采用整层单次 `BulkMoeForward (u16, MT=1..8)` + 按目标机真机标定的单冷专家跨总线平衡点 **$M_e^* = 48.46\text{ tokens}$**（可配 `46..50`，跨机型迁移标定说明写入 `README.md`）执行逐冷专家 `PCIe ∥ CPU` 连续负载均衡，并补齐 `512 / 768 / 1024 / 1536 / 2048 / 3072 / 4096 / 6144 / 8192` 细粒度桶，彻底根除 `1K–4K` 速度凹坑。

### 附：`SM120a` 与目标双路主机四个必知硬件常数
1. **CUDA 13 编译靶向铁律**：`CMakeLists.txt` / `nvcc` 必须显式传 **`-gencode arch=compute_120a,code=sm_120a`**（若仅写 `-arch=sm_120a`，前端生成 `.target sm_120` 会导致 `ptxas` 拒绝 `cvt.rn.satfinite.e2m1x2.f32` 与 `mma...kind::mxf4` 指令！）。
2. **持久 L2 硬上限铁律**：物理 L2 为 `96.0 MiB`，但驱动 `persistingL2CacheMaxSize` 硬上限为 **`60.0 MiB`**，调用 `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes)` 时必须 `std::min(bytes, prop.persistingL2CacheMaxSize)`（即 `60 MiB`），严禁硬编码 `80 MiB`！
3. **跨 Socket PCIe / NVMe 物理拓扑**：GPU 位于 `NUMA 0 (Socket 0)`，而 `4× PCIe 5.0 NVMe` 位于 `NUMA 7 (Socket 1)`、`2× Optane` 位于 `NUMA 5 (Socket 1)`；`T15` 实测 `Socket 0` 与 `Socket 1` 锁页内存空闲 H2D 均为 `57.62 GB/s`，且在 64 核 DDR5 满载并发时 `Socket 1` H2D（`43.18 GB/s`）甚至略优于 `Socket 0`（`42.34 GB/s`），`12-Slab` 锁页池可跨 8-NUMA 均衡分布而无需挤占 `NUMA 0`。
4. **冷预填 `300 W` 功耗墙**：大块预填期 `87.8%` 时间触发 `300 W` 功耗墙（SM 频率自动压至 `2,047–2,085 MHz`），算子调度应聚焦于 **12-Slab 连续环形 DMA 消除块间暴露等待** 与 **流式融合预填 Indexer**，而非无效强锁超功耗高频。

---

## 三、`M1 → M5` 逐里程碑施工任务包与 Fail-Closed 数字化门禁（经 `M0-3` 校准）

| 里程碑 | 必交源码模块 | 核心功能契约 | **Fail-Closed 精度门禁** | **Fail-Closed 性能门禁（`M0-3` 标定）** |
|:---:|---|---|---|---|
| **`M1`**<br>精确金字塔预填、`PCIe ∥ CPU` 分流与流式 `MXFP4` Indexer | `csrc/vram_c1_1m_layout.cpp`<br>`csrc/prefill_dualbus_pyramid.cpp`<br>`csrc/optane_engram_uring.cpp`<br>`kernels_sm120/k2_fp4_mla_stream_topk.cu` | 1. 裸 `CUcontext` `70.50 GiB` 静态显存池（未压缩稠密 + `S=61..63` 热槽，`0` 踢槽）；<br>2. 12-Slab 连续环形 DMA + **`L20..39` 精确 `2,541→128` 因果金字塔尾窗 + `Reindex`**；<br>3. 32 头 `weights_proj + ReLU + mxf4` 流式精确 `Top-512`（解码 + 预填 + Reindex）；<br>4. 双傲腾 `4-Ring io_uring` 异步预取。 | - `T7` 精确 `Top-512` 集合一致率 **`100.0%`（`0/512` 误差）**；<br>- `T13` 20 样本 × 2K 续写相对官方全量尾窗 **`|ΔNLL| <= 1e-4`**（金字塔单测 `memcmp == 0`）；<br>- `890 B/tok` `A2` FP4 KV 与导出 PTX `memcmp == 0`。 | - `1M` 解码 4 层融合 Indexer 耗时 **`<= 0.50 ms`**（`M=6..8`）；<br>- 含精确尾窗冷预填：`64K >= 10,010 tok/s`（点估 `10.56K`）、`128K >= 12,030 tok/s`（点估 `12.70K`）、`512K >= 11,690 tok/s`、`1M >= 11,410 tok/s`（点估 `12.04K`）。 |
| **`M2`**<br>`SM120a` 持久 L2 融合大核 + Zen 4 `ds41_hybrid` 闭环 | `kernels_sm120/megakernel_decode_sm120.cu`<br>`kernels_sm120/k1_mhc_norm_mxfp8.cu`<br>`kernels_sm120/k3_invrope_woa_wob_post.cu`<br>`kernels_sm120/k5_moe_m16n8k32_and_ebd.cu`<br>`csrc/engine_zen4.cpp` | 1. **`Op-1`**：层内稠密微核融合 + `60 MiB` 持久 L2 在 `gpu_wait_cpu` 空窗异步预取未压缩 `FP8`（热专家强制 `L2::evict_first`）；<br>2. **`Op-2`**：3 层草稿 + 采样 + KV 提交全设备端条件图闭环；<br>3. **`Op-3/4`**：移植 `ds41_hybrid`（`lanes=14`）+ 注意力前 `mHC` 预门控 L3 预装 + OS 方案 `B`（112 核 `pm_qos=10`）。 | - `ds41_hybrid` vs 参考 **`0-ULP`（`rel_l2 == 0`）**；<br>- `copy_test c=1 (T=0)` **`0/8` 零误差**；<br>- `ASan / UBSan` 零告警，连续 `50,000` 步零挂死。 | - `Op-1` 40 层稠密+路由 **`<= 5.85 ms/步`**（点估 `5.36 ms = 134 µs/层`）；<br>- `Op-2` 步间 **`<= 1.58 ms`**（点估 `1.38 ms`）；<br>- `Op-3` `ds41_hybrid` $c_{\text{route}} \le 6.9\,\mu\text{s}$、L3 `M_e>=8 >= 8.0 TFLOP/s`；<br>- **固定线性步 `M=6 @ 128K <= 23.29 ms`（点估 `21.56 ms`）、`M=4 <= 19.45 ms`（点估 `18.04 ms`）**。 |
| **`M3`**<br>非对齐 `Compressor` 快照与 $M_e^*=48.5$ 无凹坑增量/短预填 | `csrc/tiered_kvstore_uring.cpp`<br>`csrc/stage_dma_and_nvme_p2p.cpp` | 1. `16G DDR5 ZKV1` + `100G 4×NVMe` 分层 KV 池；<br>2. **含 `L2/8/14` `c=2 Compressor` 半组残余态的非 `128` 对齐轮次结束点精确快照（`~2.85 MiB`）**；<br>3. **`L0..19` + `L20..39` 全 40 层 `< 16K`（增量 + 短冷预填）统一整层单次 `BulkMoeForward` + 按 $M_e^* = 48.5$ 逐冷专家 `PCIe ∥ CPU` 连续分流 + `512..8192` 细粒度桶** + `W-TinyLFU (ds=4)` 后台零阻塞换槽。 | - 任意奇数/非 `128` 对齐位置快照恢复后继续生成 `1,024` 词，与不中断连续生成 **100% 逐 token / 逐 logit 一致**；<br>- `hot_slot_vmm_evictions == 0`；<br>- `EBD` 确定性档跨运行 `SHA-256` 100% 一致。 | - **`1M` 多轮增量 TTFT 硬门禁**：`+256 <= 340 ms`（点估 `307 ms`）、`+1K <= 775 ms`（点估 `702 ms`）、**`+1.5K <= 930 ms`（点估 `830 ms`）、`+2K <= 1,080 ms`（点估 `950 ms`）**、`+4K <= 1,400 ms`（点估 `1,273 ms`）、`+8K <= 1,765 ms`（点估 `1,601 ms`）；<br>- **双单调反凹坑门禁**：增量与短冷预填扫描 `256/512/768/1024/1536/2048/3072/4096/8192`，**`TTFT` 与有效吞吐率 `tok/s = ΔN / TTFT` 均严格单调递增（`1K–4K` 零速度凹坑）**。 |
| **`M4`**<br>三源无损草稿（`Full-1M SAM + REST + N-gram`）与校准 DP 建树 | `kernels_sm120/k6_tridraft_funnel_specinfer.cu`<br>`tools/calibrate_confidence_and_probe.py` | 1. 显存 `82 MiB` `Full-1M SAM` + 主机 `256–512 MiB` `REST` 双语料后缀索引 + 会话 N-gram 先验；<br>2. 基于 `T8` 十分位保序校准 `ConfidenceHead` 与 `~1.95 ms/词` 边际成本的动态树宽门控（默认 `M*=4..6`，高分检索命中扩 `M*=8..10`）+ 精确 $q_i$ SpecInfer。 | - `T=0` 与贪婪 `M=1` **100% 逐位一致**；<br>- `T=0.6 / 1.0` 含 N-gram 与检索分支的经验分布 **`TVD <= 5e-5`**；<br>- `20,000` 步树分叉回滚 **`0` KV 脏写**。 | - **`c=1` 各域稳态解码吞吐硬门禁**：<br>  · 散文（含会话 SAM）**`>= 109.7 tok/s`**（点估 `118.5`）；<br>  · 新写代码（`128K`）**`>= 173.7 tok/s`**（点估 `188.0`）；<br>  · `256K` Agent（`Full-SAM+REST`）**`>= 266.6 tok/s`**（点估 `288.2`）；<br>  · `1M` 通用长文 **`>= 152.4 tok/s`**（点估 `164.3`）；<br>  · **`1M` 代码 Agent `>= 243.2 tok/s`（点估 `262.5`）**。 |
| **`M5`**<br>纯 Rust AOT `O(ΔN)` 增量网关、DSML 即时刷帧、32L ViT 与总封板 | `rust_gateway/` (`ds41-asm-server`)<br>`include/ds41_asm_abi.h`<br>`tests/` | 1. 100% AOT 单二进制直链官方分词、SIMD 图像预处理与 `RadixTreeCore`（零 `cargo/python` 运行时依赖）；<br>2. **`blake3` 会话消息前缀 `O(ΔN)` 增量分词** + `248-bit`（`0xFE`）图像哈希宽哨兵；<br>3. `<｜DSML｜>` 工具参数闭合即时零缓冲刷出 SSE；<br>4. 常驻 32 层 ViT + `8K–1M` 全矩阵终验。 | - 清空 `PATH`（无 `cargo/rustc/python3`）冷起自检 **`100% PASS`**；<br>- 100 轮多模态/工具对话增量分词与全量 `encode_chat` **100% 逐 token 恒等**；<br>- 60+ 轮带图会话 `0` 误触发前缀重算；`50K+` 语料 `|ΔNLL| <= 0.001`，`copy_test` 全绿。 | - **`1M` 历史追加 `+256` 词网关前置总 CPU `<= 3.0 ms`**；<br>- `8K–1M` 全矩阵 + 连续长程 Agent 压测 **`0 OOM`、`HugePages_Total == 0`、`VmLck <= 22 GiB`、`Swap 增量 == 0 B`**。 |

---

## 四、每个里程碑提审必交的 6 项标准证据包（`Review Evidence Bundle`）

执行 Agent 每完成一个里程碑（`M1`..`M5`），向审核 Agent 发起评审时必须一次性提交以下 **6 项可复核证据**（缺一直接退回）：

1. **Git Commit 与干净 Diff 清单**：独立提交哈希、`git diff --stat`、零无关文件污染、零硬编码私有路径/IP/主机名/用户名（附脱敏正则扫描 `0` 命中输出）。
2. **编译与二进制工具链审计日志**：完整 `cmake / nvcc / cargo` 构建输出（证明启用了 `-gencode arch=compute_120a,code=sm_120a`、无静默回退宏、`ldd` 依赖干净）。
3. **`0-ULP` / 数学等价精度门禁 JSON**：包含样本规模、最大绝对误差、最大 ULP、`memcmp` 字节对比、`ΔNLL` 或 `TVD` 实测值（必须满足 `"synthetic": false`）。
4. **单因子性能 A/B 实测 JSON（含 `p50 / p95 / p99` 与 `meta`）**：在同一台目标机器独占空载条件下，开启 vs 关闭本里程碑特性的 `p50 / p95 / p99`、样本量、GPU 频率/功耗、CPU governor/`pm_qos` 状态及 `nsys` / `ncu` / `perf` 关键剖面摘要。
5. **红线资源水位快照**：压测峰值期与结束后的 `/proc/meminfo`（`HugePages_Total == 0`、`Mlocked <= 22 GiB`、`SwapFree` 前后差值 `== 0 B`）及 `hot_slot_vmm_evictions == 0` 计数器。
6. **机器 100% 恢复出厂空闲基线证明**：测试收尾后 `nvidia-smi`（空闲显存 `~2 MiB`、无残留进程）、全 128 核 `scaling_governor == schedutil`、`pm_qos_resume_latency_us == n/a` 及临时数 GB 裸 trace 清理完毕的终端核验输出。
