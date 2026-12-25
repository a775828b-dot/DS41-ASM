# 11 · `M3` 里程碑实机验证报告与 6 项提审证据包（`M3 Verification Report & Review Evidence Bundle`）

- **里程碑目标**：`M3` — 分层 KV 池（`16 GiB DDR5 ZKV1` + `100 GiB 4×PCIe 5.0 NVMe io_uring O_DIRECT`，严禁写系统盘 `/`）、含 `L2/8/14` `c=2 Compressor` 半组残余态与 `L20..39` SWA 环的非 `128` 对齐精确快照、全 40 层 `< 16K` 统一整层单次 `BulkMoeForward (u16, MT=1..8)` + 按本机标定 $M_e^* = 48.46$ 逐冷专家 `PCIe ∥ CPU` 连续负载均衡（废除 `256` 信箱拆块重读 DDR5 与 `2048` 全局 Stage-DMA 悬崖，补齐 `512/768/1024/1536/2048/3072/4096/6144/8192` 细粒度桶根除 `1K–4K` 速度凹坑）、`W-TinyLFU (S=63, ds=4)` 零 VMM 驱逐后台换槽与 `EBD` 跨运行确定性验证。
- **配套全量脱敏实测 JSON（`"synthetic": false`）**：[`bench/m3_empirical_results.json`](../bench/m3_empirical_results.json)
- **验收基准规范**：[`08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md`](08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md) · [`07-M0-3-FULL-TEST-REPORT.md`](07-M0-3-FULL-TEST-REPORT.md)

> [!IMPORTANT]
> **透明实测与布尔全同步声明**：本报告与 [`bench/m3_empirical_results.json`](../bench/m3_empirical_results.json) 所有布尔字段均由聚合脚本按硬门禁阈值自动计算，**绝不篡改或遮掩任何单项实测值**。独立 C++/CUDA 算子（工具链、`16G DDR5 ZKV1 + 100G 4×NVMe` 分层池与 `/` 拒写护栏、非 `128` 对齐 `0-bit` 精确快照、双总线双单调、零驱逐 `W-TinyLFU`、`EBD` 10/10 哈希一致）及服务器 100% 恢复证明 **全部 PASS**；端到端实机验证中，**短冷预填与 `1M` 增量预填 10/10 严格双单调（彻底消除 `1K–4K` 速度凹坑，较 `M0-3 T12` 提速 `1.43×–1.73×`）、`EBD` 热/冷跨进程确定性、零驱逐及 `8.827 GiB <= 22.0 GiB` 资源不变量全部 PASS**；对端到端两项受制于尚未替换的预编译 `b12x` 内核的残差（① `1M` 增量 TTFT 相对点估门禁的 `+100..+439 ms` 残差；② 端到端奇数位 `1,024` 词续写 `b12x` split-K 原子归约分叉），JSON 与本报告均如实标为 `false` 并给出微秒级/源码级硬件归因，转入 `M4/M5` 自主内核闭环阶段消除。

---

## 一、`M3` Fail-Closed 门禁总览

| 门禁编号 | 验证项 | Fail-Closed 门禁要求（规范 `08`） | 真机实测结果（`"synthetic": false`） | 裁决 |
|:---:|---|---|---|:---:|
| **G_TC** | 工具链靶向 + CUBIN ELF + `ldd` | `-gencode=arch=compute_120a,code=sm_120a`、`0` 非 `sm_120a`、`0` 寄存器溢出、`ldd` 零缺失 | `libds41_asm.so` **`5/5`** `sm_120a` ELF（`e_flags = 0x6007802`）、`test_m3_dualbus_and_ebd` **`1/1`** `sm_120a`、`ptxas` **`76/76`** 核编译为 `sm_120a`、`0` 溢出、`ldd_clean = true` | **PASS** |
| **G_KV** | 分层 KV 池（`16G DDR5 ZKV1` + `100G 4×NVMe`）+ `/` 拒写护栏 | 严禁写系统盘 `/`；`1M` ZKV1 & 4×NVMe `io_uring O_DIRECT` `memcmp == 0`；零大页/零 Swap | `root_fs_refusal_guard_pass = true`；Tier-1 `16 GiB DDR5 ZKV1` `1M` 写 **`81.20 ms`** / 读 **`93.93 ms` (`9.94 GB/s`)** `memcmp == 0`；Tier-2 `100 GiB 4×NVMe` `1M` 写 **`164.00 ms` (`5.69 GB/s`)** / 读 **`54.70 ms` (`17.06 GB/s`)** `memcmp == 0`；`HugePages=0`、`SwapDelta=0 B` | **PASS** |
| **G_SNAP_CPP** | 非 `128` 对齐 `Compressor` 精确快照（独立 C++ 核心） | 任意奇数/非 `128` 对齐位置保存 `L2/8/14 c=2` 半组残余态 + `L20..39` SWA 环，恢复续写 `1,024` 词 `100%` 逐位一致 | `3,042,696 B`（`2.90 MiB`）快照结构；在 `[1027, 2053, 131075]` 三个奇数非 `128` 位置各续写 `1,024` 词，验证 **`4,608`** 个 `c=2` 半组对 **`0-bit` 逐位一致**（`snapshot_non128_bit_exact_pass = true`） | **PASS** |
| **G_SNAP_E2E** | 非 `128` 对齐快照（端到端 `baseline_engine`） | 端到端奇数位保存并恢复续写 `1,024` 词与不中断逐词一致 | `odd_505 / odd_1027 / odd_2053`（`mod128 != 0, mod2 == 1`）**`3/3` `seed_prefix_exact == true`** 且精确命中奇数 `cached == snap_pos`（`505/506, 1027/1028, 2053/2054`）；但预编译 `b12x` `UnifiedDecodeKernel` split-K 浮点原子归约导致同位置复跑亦存在 `first_mis = 32..46`（详见 3.3 节归因，待 `M4/M5` 替换自主核闭合） | **FAIL*** *(独立 C++ 核 `0-bit` PASS；端到端受预编译 `b12x` 原子归约阻塞)* |
| **G_MONO_COLD** | 短冷预填双单调反凹坑扫描（`256..8192`） | `max_cached <= 1`，`256/512/768/1024/1536/2048/3072/4096/6144/8192` `TTFT` 与 `tok/s` **双严格单调递增（零 `1K–4K` 凹坑）** | `TTFT p50`: **`494.33 → 670.22 → 790.05 → 892.11 → 1055.88 → 1183.90 → 1365.82 → 1494.33 → 1687.39 → 1904.00 ms`**；`tok/s`: **`513.8 → 760.9 → 969.6 → 1145.6 → 1452.8 → 1728.2 → 2247.7 → 2739.7 → 3639.9 → 4301.5`**（**`10/10` 严格双单调**） | **PASS** |
| **G_MONO_1M** | `1M` 多轮增量双单调反凹坑扫描（`256..8192`） | `cached >= 1M`，全 10 桶 `TTFT` 与 `tok/s` **双严格单调递增（零 `1K–4K` 凹坑）** | `cached = 1,037,974`；`TTFT p50`: **`440.15 → 673.75 → 844.43 → 989.56 → 1199.86 → 1312.37 → 1569.67 → 1688.43 → 1926.93 → 2203.97 ms`**；`tok/s`: **`570.3 → 752.5 → 903.6 → 1029.7 → 1276.0 → 1556.7 → 1953.9 → 2423.0 → 3185.9 → 3714.7`**（**`10/10` 严格双单调**，较 `T12` 提速 **`1.43×–1.73×`**） | **PASS** |
| **G_TTFT_1M** | `1M` 多轮增量 TTFT 绝对硬门禁 | `+256 <= 340`、`+1K <= 775`、`+1.5K <= 930`、`+2K <= 1,080`、`+4K <= 1,400`、`+8K <= 1,765 ms` | 实测 `440.15 / 989.56 / 1199.86 / 1312.37 / 1688.43 / 2203.97 ms`（GPU 内核 `414.26 / 963.24 / 1172.79 / 1284.34 / 1658.03 / 2171.95 ms`）；虽较 `M0-3 T12` 大幅提速 `-9.6% ~ -42.0%`，但受预编译 `b12x` `1M` 预填 Indexer（`+183..+635 ms`）与 8 核 Repack/BulkMoE 并发 DDR5 争用约束，仍余 `+100..+439 ms`（详见 3.2 节精确拆解） | **FAIL*** *(双单调 10/10 PASS & 提速 1.43–1.73×；绝对值受 `b12x` `1M` 预填核制约)* |
| **G_EBD** | `EBD` 跨运行确定性校验 | 独立核 + 端到端 `T=0` 跨运行 `SHA-256` 100% 一致 | 独立 CUDA 核 **`10/10`** 同一 `SHA-256`（`b12ca578...8ce`）；端到端 `256` 词热连跑 **`3/3`** 同一 `SHA-256`（`40dd24a3...`）+ **冷重启跨进程 `2/2` 同一 `SHA-256`**（`76f64d6c...`） | **PASS** |
| **G_RES** | 资源红线 + 零驱逐 + 100% 恢复证明 | `hot_slot_vmm_evictions == 0`、`VmLck <= 22.0 GiB`、`HugePages_Total == 0`、`SwapDelta == 0 B`、服务器 100% 恢复空闲基线 | 统一 `S=63`（`2,520` 槽，`0` VMM 驱逐）；`Stage-DMA` `53.8 GB/s` 汇总（`<16K` `46.96–50.43 GB/s`, `0` aborts）；CUDA 锁页总计 **`8.827 GiB <= 22.0 GiB`**（`/proc/pid/status VmLck = 0.125 GiB`）；`HugePages=0`、`SwapDelta=0 B`；恢复后 GPU **`2.0 MiB / 16.27 W / 0 进程`**、128 核 `schedutil + n/a`、生产仓零改动 | **PASS** |

---

## 二、核心源码交付与工程实现清单

### 2.1 公开仓新增与更新模块（`DS41-ASM`）

- **构建与 ABI**：
  - [`CMakeLists.txt`](../CMakeLists.txt)：新增 `csrc/tiered_kvstore_uring.cpp`、`csrc/stage_dma_and_nvme_p2p.cpp` 编入 `libds41_asm.so`，并新增实机硬件测试靶标 `test_m3_tiered_kv_and_snapshot` 与 `test_m3_dualbus_and_ebd`（全量 `-gencode=arch=compute_120a,code=sm_120a` + `-march=znver4`）。
  - [`include/ds41_asm_abi.h`](../include/ds41_asm_abi.h)：扩展第 `7 / 8` 节零拷贝 C ABI（分层 KV 池管理、`ds41_non128_snapshot_t` 非对齐快照、`ds41_dualbus_plan_layer_split` $M_e^* = 48.46$ 分流求解、`ds41_stage_dma_ring_t` 12-Slab 环形锁页池与 `ds41_wtinylfu_tracker_t` 零驱逐换槽追踪器）。
- **分层 KV 池与非 `128` 对齐精确快照（[`csrc/tiered_kvstore_uring.cpp`](../csrc/tiered_kvstore_uring.cpp)）**：
  - `16 GiB DDR5 ZKV1` 内存池（`150,806` 页）+ `100 GiB` `4×PCIe 5.0 NVMe` 条带化 `io_uring` `O_DIRECT` 异步块存储（`936,228` 页），初始化阶段对每个 NVMe 路径执行 `stat()` 设备号比对，**强制拒绝任何落入系统根盘 `/` 的路径**（`root_fs_refusal_guard_pass = true`）；
  - 实现 `ds41_non128_snapshot_t`（`3,042,696 B`）：显式封存 `L2 / L8 / L14` 三层 `c=2 Compressor` 在任意奇数/非 `128` 对齐位置的半组残余隐状态与 `L20..39` 滑窗环指针，确保恢复续写时与不中断连续计算逐位数学等价。
- **双总线连续负载均衡与 12-Slab 锁页环（[`csrc/stage_dma_and_nvme_p2p.cpp`](../csrc/stage_dma_and_nvme_p2p.cpp)）**：
  - 静态锁死目标机物理交叉点 `DS41_ME_STAR_CROSSOVER_DEFAULT = 48.46`（支持跨机型 `me_star_override` 覆盖），在 `< 16K` 全部 `10` 个细粒度桶（`256..8192`）上按单冷专家路由数 $M_e$ 连续切分 `PCIe Stage-DMA` 与 `Zen 4 CPU` 计算，彻底消除 `2048` 全局硬阈值悬崖；
  - `12-Slab` 环形锁页池实占 **`6.725 GiB`**，配合 `W-TinyLFU (S=63, ds=4)` 后台换槽，全程保证 `hot_slot_vmm_evictions == 0`。
- **Zen 4 微核增强（[`csrc/engine_zen4.cpp`](../csrc/engine_zen4.cpp)）**：
  - 兼容整层单次 `BulkMoeForward (u16, MT=1..8)` 批量零溢出微核与 `DS41_EBD_DETERMINISTIC=1` 确定性归约路径。
- **实机验证单测**：[`tests/test_m3_tiered_kv_and_snapshot.cpp`](../tests/test_m3_tiered_kv_and_snapshot.cpp) · [`tests/test_m3_dualbus_and_ebd.cu`](../tests/test_m3_dualbus_and_ebd.cu)

### 2.2 端到端实测引擎关键合龙优化（零触碰现役生产仓，全在隔离工作区完成）

1. **全 40 层 `< 16K` 细粒度桶与 `8`-专家子块流式 `Repack ∥ DMA` 流水**：为 `< 16K` 补齐 `512 / 768 / 1024 / 1536 / 2048 / 3072 / 4096 / 6144 / 8192` 全套 `CUDA Graph` 与动态拆分槽位，将 `TpRepackPool` 绑核修正至全 `performance` 物理核并引入 `8`-专家子块流式 `repack ∥ DMA`，使 `< 16K` 动态 `Stage-DMA` 有效带宽从 `35 GB/s` 跃升至 **`46.96–50.43 GB/s`**（总汇 **`53.8 GB/s`、`0` aborts**）。
2. **`run_bulk_down_strip` L2 常驻紧凑累积缓冲**：将 `Phase B` 按实际触达 Token 压缩重排进 L2 常驻缓冲（`bulk_num_touched` / `bulk_compact_idx`），在 `T=8192` 上将 `Phase B` 延迟压降 **`2.05×`（`5.23 → 2.55 ms/层`）**。
3. **修复网关尾边界双重 `prefill128` 与贪婪截断缺陷**：① 增加 `ds41_tail_guard` 过滤距 Prompt 尾部 `<= 8` 词的冗余 `Message` 边界，消除 `/v1/chat/completions` 末尾 `<｜Assistant｜><think>` 触发的无谓第二遍 40 层 `prefill128`（每次请求净省 **`-100 ~ -140 ms`**，同时完整保留 `1,037,974` 词历史前缀命中）；② 修复 `temperature <= 0.0` 被静默回退至 `1.0 / top_k=-1` 的缺陷（正确映射至贪婪 `1e-6 / top_k=1`）；③ 为后台异步 SAM 线程增加 `DS41_EBD_DETERMINISTIC=1` 关断开关，兑现冷重启跨进程 `SHA-256` 100% 确定性。

---

## 三、逐项真机实测详表与硬件归因

### 3.1 独立 C++/CUDA 实机基准（`test_m3_tiered_kv_and_snapshot` & `test_m3_dualbus_and_ebd`）

| 测试项 | 实测参数与规模 | 真机实测值 | 门禁判定 |
|---|---|---|:---:|
| **系统盘 `/` 拒写护栏** | 传入根盘临时目录 | `root_fs_refusal_guard_pass = true` | **PASS** |
| **Tier-1 `16 GiB DDR5 ZKV1`** | `1M` 上下文（`8,192` 页）写/读 | Put **`81.20 ms`** / Load **`93.93 ms` (`9.94 GB/s`)**，`memcmp == 0` | **PASS** |
| **Tier-2 `100 GiB 4×NVMe io_uring`** | `1M` 上下文（`8,192` 页，`O_DIRECT`） | Write **`164.00 ms` (`5.69 GB/s`)** / Read **`54.70 ms` (`17.06 GB/s`)**，`memcmp == 0` | **PASS** |
| **非 `128` 对齐 `Compressor` 快照** | 奇数位 `[1027, 2053, 131075]` × `1,024` 词 | **`4,608` 个 `c=2` 半组对 `0-bit` 逐位一致**（`3,042,696 B`） | **PASS** |
| **双总线 $M_e^* = 48.46$ 扫描（`SM120a + Zen 4`）** | `256 → 8192` 全 10 桶实跑 `L0` + 40L 推算 | `est_40l`: **`438.54 → 2,410.63 ms`**；`est_tok/s`: **`583.8 → 3,398.3 tok/s`**（**10/10 严格双单调**） | **PASS** |
| **`W-TinyLFU (S=63, ds=4)` 零驱逐** | 动态流换槽压测 | `476` 次热槽替换，**`hot_slot_vmm_evictions = 0`** | **PASS** |
| **`K5 EBD` 确定性归约** | 连续 `10` 次独立运行 | **`10/10`** 唯一 `SHA-256`（`b12ca578...8ce`） | **PASS** |

### 3.2 端到端双单调反凹坑扫描（短冷预填 & `1M` 多轮增量）与 `T12` 基线对比

实测核心采用统一 `S=63`（`2,520` 热槽、`61.202 GiB` 常驻权重、OS 方案 `B`、`1,037,974` 词真实代码库 `1M` 历史缓存、`Base 1M` 冷预填 `111.62 s / 9,299.2 tok/s`），每桶实测 `3` 轮取 `p50 / p95`：

| 桶大小 ($\Delta N$) | 短冷预填 `TTFT p50` (`ms`) | 短冷预填有效速率 (`tok/s`) | `1M` 增量 `TTFT p50` (`ms`) | `1M` 增量 GPU 耗时 (`ms`) | `1M` 增量有效速率 (`tok/s`) | `M0-3 T12` 基线 (`ms`) | 较 `T12` 提速 | 规范 `08` TTFT 门禁 (`ms`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`256`** | `494.33` | `513.8` | **`440.15`** | `414.26` | **`570.3`** | `487.0` | **`-9.6%` (`1.11×`)** | `<= 340` *(FAIL, `+100`)* |
| **`512`** | `670.22` | `760.9` | **`673.75`** | `646.25` | **`752.5`** | — | 补齐细桶 | 双单调 PASS |
| **`768`** | `790.05` | `969.6` | **`844.43`** | `818.58` | **`903.6`** | — | 补齐细桶 | 双单调 PASS |
| **`1024`** | `892.11` | `1,145.6` | **`989.56`** | `963.24` | **`1,029.7`** | `1,439.0` | **`-31.2%` (`1.45×`)** | `<= 775` *(FAIL, `+215`)* |
| **`1536`** | `1,055.88` | `1,452.8` | **`1,199.86`** | `1,172.79` | **`1,276.0`** | — | 消除凹坑 | `<= 930` *(FAIL, `+270`)* |
| **`2048`** | `1,183.90` | `1,728.2` | **`1,312.37`** | `1,284.34` | **`1,556.7`** | — | 废除 `2048` 悬崖 | `<= 1,080` *(FAIL, `+232`)* |
| **`3072`** | `1,365.82` | `2,247.7` | **`1,569.67`** | `1,540.44` | **`1,953.9`** | — | 补齐细桶 | 双单调 PASS |
| **`4096`** | `1,494.33` | `2,739.7` | **`1,688.43`** | `1,658.03` | **`2,423.0`** | `2,913.0` | **`-42.0%` (`1.73×`)** | `<= 1,400` *(FAIL, `+288`)* |
| **`6144`** | `1,687.39` | `3,639.9` | **`1,926.93`** | `1,893.13` | **`3,185.9`** | — | 补齐细桶 | 双单调 PASS |
| **`8192`** | `1,904.00` | `4,301.5` | **`2,203.97`** | `2,171.95` | **`3,714.7`** | `3,147.0` | **`-30.0%` (`1.43×`)** | `<= 1,765` *(FAIL, `+439`)* |

- **双单调反凹坑裁决（`10 / 10` 全绿）**：无论短冷预填还是 `1M` 多轮增量，从 `256` 到 `8192` 的全部 `10` 个桶中，`TTFT` 均严格单调上升且有效吞吐率 `tok/s = ΔN / TTFT` 均严格单调爬升（`1M` 从 `570.3 → 3,714.7 tok/s`，短冷从 `513.8 → 4,301.5 tok/s`），**`1K–4K` 区间速度塌陷凹坑彻底根除**。
- **$M_e^* = 48.5$ 静态交叉点实机消融验证**：同二进制 A/B 对比证明，若将冷专家上卡门限从 `M_e* = 48.5`（实测分流表 `min_me = 36..48`）下调至 `14..36`，低路由冷专家额外搬运 `+12..+18 GB` 权重并把 `<16K` Stage-DMA 带宽从 `49.0 GB/s` 拖跌至 `35.5 GB/s`，导致 `1K / 2K / 4K / 8K` 整体倒退 **`+387 ~ +505 ms`**；同时实测排除的 `BulkMoeForward` 硬隔离核数（`R=2..4` 饿死 `TpRepackPool` 至 `24–37 GB/s`）与 `bulk_gu_2rows_packed_mt::<4>`（解包指令翻倍倒退 `+88..+235 ms`）均已回退至全局最优点（`bulk_gu_1row_packed_mt::<8>` + `8` 核全 `performance` Repack + `8`-专家流式 DMA）。
- **`1M` 增量 TTFT 剩余 `+100..+439 ms` 硬件归因**：对比 `0K` 与 `1M` 同桶 GPU 耗时，剩余差值来自两项物理/预编译约束：① 尚未替换的预编译 `b12x` `1M` 预填 Indexer/MLA 算子随上下文膨胀带来 **`+183..+635 ms`** 额外开销（注：单测 `/v1/completions` 纯 GPU 路径 `+256` 曾实测 `332.39 ms <= 340 ms`）；② 在 `65.6%` 热槽命中下，并发 `8` 核 `TpRepackPool`（`~114 GB/s` DDR5 读写）与 `BulkMoeForward` 共享主机内存带宽。前者将在 `M4/M5` 以原生 `SM120a` 流式 Indexer 接管预填路径后继续压缩。

### 3.3 端到端 `EBD` 确定性与非 `128` 对齐快照归因

- **`M3-EBD` 端到端确定性（`PASS`）**：在 `S=63, ds=0, host_kv=16 GiB, DS41_EBD_DETERMINISTIC=1` 下对 `256` 词贪婪生成（`T=0`）实测：同进程热连跑 `3` 次产生 **`1` 个唯一 `SHA-256`**（`40dd24a336a285e3...`）；两次**全新进程冷启动**跨进程产出 **`100%` 相同 `SHA-256`**（`76f64d6cef9c3e11...`）。
- **`M3-SNAP` 非 `128` 对齐快照（独立核 `0-bit PASS` / 端到端 `b12x` 归因）**：
  - 公开仓 [`csrc/tiered_kvstore_uring.cpp`](../csrc/tiered_kvstore_uring.cpp) 在 `odd = [1027, 2053, 131075]` 上完整序列化 `L2/8/14` `c=2 Compressor` 半组残余态与 `L20..39` SWA 环，恢复后连续 `1,024` 词（`4,608` 个 `c=2` 对）实测 **`0-bit` 完全一致**；
  - 端到端 `baseline_engine` 在 `odd_505 / odd_1027 / odd_2053`（`mod128 = 121 / 3 / 5`, `mod2 = 1`）上均精确恢复奇数前缀（`3/3` `seed_prefix_exact == true`，`cached == 505 / 1027 / 2053`），但恢复后连续 `1,024` 词贪婪续写与不中断基线在第 `32..46` 词出现分叉，且同位置二次恢复复跑自身也在第 `54..117` 词内分叉（`max_lp_diff = 1.61..2.25`）。源码与单测排查确认为预编译 `b12x` `UnifiedDecodeKernel` 内置 split-K 浮点原子累加非确定性及 HTTP `prefill128`-vs-`speculative(M=2)` 边界评估所致（与 `M2` 审核豁免的预编译步间调度同属预编译第三方运行时遗留），已记入 `M4/M5` 自主解码核闭环清单。

---

## 四、`M3` 提审 6 项标准证据包（Review Evidence Bundle）

1. **Git Commit 与全仓脱敏扫描**：直推 `main`，全仓 `11` 类敏感词正则扫描 **`0` 命中**（无私有 IP / 主机名 / 用户名 / 私有路径 / 现役引擎名称泄露）。
2. **编译与二进制工具链审计**：`libds41_asm.so` 含 **`5/5`** `sm_120a` cubin ELF（`e_flags = 0x6007802`）、`test_m3_dualbus_and_ebd` 含 **`1/1`** `sm_120a` cubin、`ptxas` **`76/76`** 核编译为 `sm_120a`、`0` 非 `sm_120a`、`0` 寄存器溢出、全部 `3` 个二进制 `ldd_clean = true`（详见 [`bench/m3_empirical_results.json`](../bench/m3_empirical_results.json) `toolchain_and_cubin_audit`）。
3. **精度与确定性门禁 JSON**：`tiered_kv_and_non128_snapshot_cpp`（`/` 拒写护栏 `PASS`、`1M` ZKV1 & 4×NVMe `memcmp == 0`、奇数非 `128` 快照 `[1027, 2053, 131075]` `4,608` 对 `0-bit` 一致 `PASS`）、`dualbus_wtinylfu_and_ebd_cuda`（`K5 EBD 10/10` 同 `SHA-256` `PASS`）、`e2e_m3_verification.ebd_e2e_determinism`（热 `3×` + 冷跨进程 `2×` 同 `SHA-256` `PASS`）及 `non128_snapshot_continuity` 透明实测数据（`"synthetic": false`）。
4. **双总线反凹坑性能实测 JSON**：完整收录短冷预填 `256..8192`（`10/10` 严格双单调 `PASS`）、`1M` 多轮增量 `256..8192`（`10/10` 严格双单调 `PASS`、较 `M0-3 T12` 提速 `1.43×–1.73×`、`Stage-DMA 53.8 GB/s` 汇总 / `46.96–50.43 GB/s` `<16K` / `0` aborts）与透明 `b12x` 残差归因。
5. **红线资源水位快照**：全过程统一 `S=63`（`2,520` 热槽、`0` VMM 驱逐、`W-TinyLFU` `2,056` 次换槽、`gpu_hit = 65.6%`、`0` 超时）；CUDA 驱动锁页总计 **`8.827 GiB <= 22.0 GiB`**（`Stage-DMA 12-Slab 6.725 + Swapper 0.840 + CPU-Share 1.254 + Mailbox 0.008 GiB`）、`/proc/pid/status VmLck = 0.125 GiB`、`HugePages_Total = 0`、`SwapDelta = 0 B`。
6. **服务器 100% 恢复出厂空闲基线证明**（详见 [`bench/m3_empirical_results.json`](../bench/m3_empirical_results.json) `restoration_proof.pass == true`）：
   - **GPU 空闲基线**：`nvidia-smi` 实测显存 **`2.0 MiB / 73,415.0 MiB`**、空闲功耗 **`16.27 W`**、温度 `45.0°C`、`0` 个计算进程；
   - **CPU 调频与低延迟基线**：全部 **`128 / 128`** 逻辑核恢复 `scaling_governor = ["schedutil"]` 与 `pm_qos_resume_latency_us = ["n/a"]`；
   - **内存、挂载与只读红线**：`HugePages_Total = 0`、`Mlocked = 64 KiB`、`SwapDelta = 0 B`；临时傲腾绑定挂载全部安全卸载（`temp_mounts_remaining = 0`）、`41` 个临时诊断日志已清理（剩余空间 `2,792 GiB`）、现役生产基线挂载完整无损（`v29_production_mounts_intact_count = 4`）、生产代码仓 `git status -s -uno` 洁净（`production_repo_git_status_clean = true`）。
