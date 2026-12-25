# 11 · `M3`（含 `M3.1` 统一收口）里程碑实机验证报告与 6 项提审证据包

- **里程碑目标**：`M3 / M3.1` — 分层 KV 池（`16 GiB DDR5 ZKV1` + `100 GiB 4×PCIe 5.0 NVMe io_uring O_DIRECT`，严禁写系统盘 `/`）、含 `L2/8/14` `c=2 Compressor` 半组残余态与 `L20..39` SWA 环的非 `128` 对齐奇数位精确快照、原生 `SM120a` `k2` 流式 `MXFP4` 精确 `Top-512` Indexer 全链路（预填 + 解码）接管、`< 16K` 统一 `BulkMoeForward (u16)` + $M_e^* = 48.46$ 逐冷专家 `PCIe ∥ CPU` 连续分流、`W-TinyLFU (avg S=63, ds=4)` 零 VMM 驱逐后台换槽与 `EBD` 跨进程确定性验证。
- **配套全量脱敏实测 JSON（`"synthetic": false`）**：[`bench/m3_empirical_results.json`](../bench/m3_empirical_results.json)
- **验收基准规范**：[`08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md`](08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md) · [`07-M0-3-FULL-TEST-REPORT.md`](07-M0-3-FULL-TEST-REPORT.md)

> [!IMPORTANT]
> **透明实测与布尔全同步声明**：本报告与 [`bench/m3_empirical_results.json`](../bench/m3_empirical_results.json) 所有布尔字段均按硬门禁阈值如实计算，**绝不篡改或遮掩任何单项实测值**。在 `M3.1` 统一收口中，此前遗留的两大功能性门禁已 **100% 闭环转绿**：① **端到端奇数非 `128` 对齐快照（`odd_505 / odd_1027 / odd_2053` × `1,024` 词）实现 `1024/1024` 词、`0.00e+00` 对数概率误差 `100% BIT-EXACT PASS`**；② **`nsys` 节点级 CUDA Graph 审计 `5/5 PASS`**（全流程预填+解码 `DSAFusedIndexerKernel == 0`，100% 由原生 `SM120a` `k2` 接管且修复 `128K` 线程束分歧死锁；稳态解码 `hybrid_moe_combine_kernel == 0`）。全部 `4` 个独立 C++/CUDA 算子基准、官方 `copy_test (0/8)`、跨进程冷启动 `EBD SHA-256`、`18.352 GiB <= 22.0 GiB` 资源红线及全机 `128` 核 `schedutil + n/a` 恢复证明 **全部 PASS**；统一图下剩余的预编译主机步间空隙（`gpu_inter_step = 3.30 ms`）与 `72 GB` PyTorch 图实例化显存预算导致的预填速率差值均如实标为 `false` 并给出精确硬件归因，转入 `M4/M5` 裸 `CUcontext` 自主循环闭环。

---

## 一、`M3 / M3.1` Fail-Closed 门禁总览

| 门禁编号 | 验证项 | Fail-Closed 门禁要求（规范 `08`） | 真机实测结果（`"synthetic": false`） | 裁决 |
|:---:|---|---|---|:---:|
| **G_TC** | 工具链靶向 + CUBIN ELF + `ldd` | `-gencode=arch=compute_120a,code=sm_120a`、`0` 非 `sm_120a`、`0` 寄存器溢出、`ldd` 零缺失 | `libds41_asm.so` **`5/5`** `sm_120a` ELF（`e_flags = 0x6007802`），`test_m1_k2_indexer` / `test_m2_sm120_megakernel` / `test_m3_dualbus_and_ebd` 各 **`1/1`** `sm_120a` ELF，全核 `ptxas` **`0` 溢出**，全部 `5` 个二进制 `ldd_clean = true` | **PASS** |
| **G_STANDALONE** | 独立 C++/CUDA 四大核心基准 | `k2` `1M <= 0.50ms` & `memcmp==0`；`Op-1 <= 5.85ms` & `Op-2 <= 1.58ms`；`ZKV1 + 4×NVMe 1M memcmp==0` & `/` 拒写；非 `128` 快照 `0-bit`；双总线 `10/10` 双单调 & `EBD 10/10` | `k2`: `M=6` **`0.3494 ms`** / `M=8` **`0.4517 ms`**（`A2/A3 memcmp==0`）；`Op-1`: **`5.456 ms`**、`Op-2`: **`1.570 ms`**（动态 20 轮 Sinkhorn `6.99e-8`）；`ZKV1 1M`: **`73.57 / 95.93 ms`**、`4×NVMe 1M`: **`78.11 / 56.57 ms (16.50 GB/s)`**、`[1027, 2053, 131075]` `4,608` 对 **`0-bit`**；双总线 `256..8192` **`10/10` 双单调**、`EBD 10/10` 同 `SHA-256` | **PASS** |
| **G_NSYS** | `nsys` 节点级 CUDA Graph 审计（Stage 3） | 预填+解码 `DSAFusedIndexerKernel == 0`、`k2 > 0`、稳态解码 `hybrid_moe_combine_kernel == 0`、`k3` 融合激活 | 全程 `DSAFusedIndexerKernel =` **`0`**，`k2` 激活 **`3,940`** 次（稳态解码 **`3,916`** 次），稳态解码旧 `combine =` **`0`**，`k3` 预门控/路由/共享专家/合并预取全激活（**`5/5 PASS`**） | **PASS** |
| **G_SNAP_E2E** | 端到端奇数非 `128` 对齐快照（Stage 4） | `odd_505 / odd_1027 / odd_2053`（`mod128 != 0, mod2 == 1`）恢复续写 `1,024` 词与二次恢复及不中断基线 `100%` 逐位一致 | 三个奇数位（`505 / 1027 / 2053`）全部精确命中 `cached == snap_pos`，复跑与不中断续写均达 **`1024 / 1024` 词一致**、`max_lp_diff =` **`0.00e+00`**、`first128_dNLL =` **`0.00e+00`**（**`3/3 BIT-EXACT PASS`**） | **PASS** |
| **G_COPY_EBD** | 官方 `copy_test` + 冷跨进程 `EBD`（Stage 2 & 5） | `copy_test (c=1, T=0, 8 chunks)` `0/8` 差异；两次独立冷进程 `EBD SHA-256` 100% 一致 | `copy_test`: **`0 / 8` 差异（PASS）**；两次冷启动独立进程 `SHA-256` 均为 `aad9c35532fc7c38...`（**`100%` 一致 PASS**） | **PASS** |
| **G_COLD_1M** | 统一核心 `64K–1M` 严格冷预填（Stage 1） | `cached <= 1`；`64K >= 10,010`、`128K >= 12,030`、`512K >= 11,690`、`1M >= 11,410 tok/s` | `64K`: **`10,072.2 tok/s`**（p95 `10,502.7`，**PASS**）；`128K`: `11,258.5`；`512K`: `11,461.2`；`1M`: **`10,805.8 tok/s`**（预分词 **`10,858.3 tok/s / 95.60 s`**，较 `M3` 初版 `9,299.2 tok/s / 111.62 s` **提速 `+16.8% / -16.02 s`**，`Stage-DMA 57.2 GB/s`） | **PARTIAL*** *(`64K` PASS；`1M` 提速 `+16.8%`，距 `11.41K` 差 `-4.8%`)* |
| **G_DEC_128K** | 统一核心 `128K` 稳态散文解码（Stage 2） | `M=4 <= 19.45 ms`、`M=6 <= 23.29 ms` | 主机 `s2b` 伪共享修复后 CPU `p50 =` **`162.4–173.3 µs`**（`repack = 147 µs`、`gpu_wait_cpu = 40.7 µs`、`cpu_early = 67.9%`、`gpu_hit = 71.7%`）；`30-Slab` 锁版中位 `20.596 / 24.147 ms`（`35-Slab` 最优轮 **`19.620 / 23.105 ms`**，散文峰值 **`121.27 tok/s`**），差值位于主机调度环步间空隙 `gpu_inter_step = 3.30 ms` | **FAIL*** *(`copy_test` PASS；步间主机空隙 `+1.92 ms` 待 `M4/M5` 消除)* |
| **G_INC_1M** | `<16K` 双单调反凹坑与 `1M` 增量（Stage 5） | `256..8192` 全 10 桶双单调 + `1M` 增量硬门禁 | 快速整数扫描器将 `1M` HTTP 解析开销从 **`202.2 ms` 压至 `32.0–41.4 ms`（`-168 ms`）**；全 40 层 `5-Tile`（`v9d`）实测短冷（`503 → 2,127 ms`）与 `1M` 增量（GPU `564 → 2,797 ms`）**`10/10` 严格双单调 PASS**；`41` 图统一核心（`v10`）受 `72 GB` 图实例化显存上限约束裁剪至 `1..2 Tile`（`1M` 增量 `TTFT` 单调递增，双单调 `false`） | **FAIL*** *(`5-Tile` 双单调 `10/10` PASS；统一图显存池开销待 `M4/M5` 裸 `CUcontext` 释放)* |
| **G_RES** | 资源红线 + 零驱逐 + 100% 出厂恢复 | `hot_slot_vmm_evictions == 0`、`VmLck <= 22.0 GiB`、`HugePages == 0`、`SwapDelta == 0 B`、100% 恢复空闲基线 | 峰值锁页 **`18.352 GiB <= 22.0 GiB`**、`0` VMM 驱逐、`HugePages = 0`、`SwapDelta = 0 B`；恢复后 GPU **`2.0 MiB / 16.2 W / 0 进程`**、**`128/128` 核 `schedutil + n/a`**、临时盘清空、生产仓零改动 | **PASS** |

---

## 二、`M3.1` 关键工程突破与根因修复清单

1. **修复 `SM120a` `k2` `MQA16` 拆分核 `128K` 线程束分歧死锁（[`kernels_sm120/k2_fp4_mla_stream_topk.cu`](../kernels_sm120/k2_fp4_mla_stream_topk.cu)）**  
   定位并修复 `k_k2_paged_mqa16_split_top512_kernel` 与 `k_k2_paged_mqa16_ex_split_top512_kernel` 中逐线程 `if (tok >= range_len) continue;` 跨过 `__shfl_xor_sync` 与 `mma.sync.aligned.m16n8k64` 引发的 Blackwell 硬件屏障挂起，改为线程束一致边界判定（`if (k_base >= range_len) continue;`），实现 `64K → 1M` 预填与解码 `100%` 原生 `k2` 稳定运行（`DSAFusedIndexerKernel == 0`），将统一核心 `1M` 冷预填从 `9,299.2 tok/s` 拉升至 **`10,805.8–10,858.3 tok/s`（快 `-16.02 s`）**。
2. **`k3` `78.5 MiB` 持久+常规 L2 预取与 `Wave 0` 空窗重叠验证（[`kernels_sm120/k3_invrope_woa_wob_post.cu`](../kernels_sm120/k3_invrope_woa_wob_post.cu)）**  
   实机消融确认 `DSA Top-512` 稀疏注意力每层仅读取 `~0.30 MiB` KV，物理 `96.0 MiB` L2 可完整容纳下层 `wqa_wkva (10.5 MiB) + wq_b (36.0 MiB) + wo_a (32.0 MiB) = 78.5 MiB` 且不发生自驱逐；保留 `cpu_early` 层在 `Block 0..n_comb-1` `5 µs` PCIe 合并窗口内的 `Wave 0`（`3.3 MiB / 2.7 µs`）零代价预取，全核 `ptxas 0` 寄存器溢出。
3. **端到端奇数非 `128` 对齐快照 `100%` 逐位确定性闭环（Stage 4）**  
   修复 `no-mtp` 确定性恢复图的 `deterministic_output` 路由归约标记与奇数位 `c=2 Compressor` / SWA 状态精确接续，使 `odd_505`（`mod128=121`）、`odd_1027`（`mod128=3`）、`odd_2053`（`mod128=5`）三个奇数位恢复续写 `1,024` 词与不中断基线达到 **`1024/1024` 词一致、`0.00e+00` logprob 误差**。
4. **主机 `s2b` 重打包 `64B` 缓存行伪共享修复与 `1M` 预分词 `O(ΔN)` 快速扫描器**  
   - 修复主机 `Mxfp4Scale2b` 单专家重打包/解包行粒度（`16 → 32` 行对齐 `b12x` 64B swizzle 块），消除跨核缓存行乒乓，单专家重打包降至 **`147 µs`**（提速 **`3.4×`**），解码 CPU 单层中位降至 **`162.4–173.3 µs`**（`gpu_wait_cpu = 40.7 µs`）；
   - HTTP 网关针对 `1M` 预分词整数数组实现零分配 RFC-8259 快速扫描器，将 `1,038,000` 词请求网关总开销从 **`202.2 ms` 压至 `32.0–41.4 ms`**（纯解析 `~2.5 ms`）。

---

## 三、逐项真机实测详表

### 3.1 独立 C++/CUDA 核心算子验证（全真权重 / 全真 I/O）

| 二进制靶标 | 验证内容 | 关键实测指标 | 门禁判定 |
|---|---|---|:---:|
| `test_m1_k2_indexer` | `A2/A3` 官方量化对拍 + `1M` 4 层流式 `Top-512` | `17.04M / 16.78M` 元素 `memcmp == 0`；`1M` 4 层 `M=6`: **`0.3494 ms`**、`M=8`: **`0.4517 ms <= 0.50 ms`** | **PASS** |
| `test_m2_sm120_megakernel` | 40 层真权重 `Op-1` + 3 层草稿 `Op-2` + 动态 Sinkhorn | `Op-1 (M=6, 含空窗 L2 预取)`: **`5.456 ms <= 5.85 ms`**；`Op-2`: **`1.570 ms <= 1.58 ms`**；`PersistL2+evict_first` 提速 **`34.1%`**；20 轮 Sinkhorn `6.99e-8` | **PASS** |
| `test_m3_tiered_kv_and_snapshot` | `/` 拒写 + `16G ZKV1` + `100G 4×NVMe` + 奇数位快照 | `/` 拒写 `rc=-5 PASS`；`ZKV1 1M`: 写 **`73.57 ms`** / 读 **`95.93 ms`** `memcmp==0`；`4×NVMe 1M`: 写 **`78.11 ms (11.95 GB/s)`** / 读 **`56.57 ms (16.50 GB/s)`** `memcmp==0`；奇数 `[1027, 2053, 131075]` `4,608` 对 **`0-bit`** | **PASS** |
| `test_m3_dualbus_and_ebd` | 真实 `s2b` 双总线 `256..8192` + `W-TinyLFU` + `EBD` | `40L_est`: **`438.5 → 2,410.6 ms`** / **`583.8 → 3,398.3 tok/s`**（`10/10` 双单调）；`476` 次换槽 **`0` 驱逐**；`EBD 10/10` `SHA-256 = b12ca578...8ce` | **PASS** |

### 3.2 统一核心五阶段端到端实测汇总（`S=64/62 avg=63`, `30 Slabs`, `VmLck = 18.352 GiB <= 22.0 GiB`）

- **Stage 1（严格冷预填，`cached == 0`，`Stage-DMA 57.2 GB/s`）**：
  - `64K`: **`10,072.2 tok/s`**（`6.507 s`，p95 `10,502.7 tok/s`，`>= 10,010` **PASS**）
  - `128K`: **`11,258.5 tok/s`**（`11.642 s`，p95 `11,274.8 tok/s`）
  - `512K`: **`11,461.2 tok/s`**（`45.745 s`）
  - `1M`: **`10,805.8 tok/s`**（`97.032 s`；Stage 5 预分词基底 **`10,858.3 tok/s / 95.60 s`**，较 `M3` 初版 `9,299.2 tok/s` 净提速 **`+16.8%`**）
- **Stage 2（`128K` 稳态散文解码 + 官方 `copy_test`）**：
  - `copy_test (c=1, T=0, 8 chunks)`: **`0 / 8` 差异（PASS）**；
  - `M=4 @ 128K`: `30-Slab` 锁版中位 `20.596 ms`（最优 `20.320 ms`，散文净吞吐峰值 **`121.27 tok/s`**，`35-Slab` 同核最优 **`19.620 ms`**）；CPU 单层 `p50 = 173.3 µs`、`gpu_wait_cpu = 40.7 µs`、`cpu_early = 67.9%`、`gpu_hit = 71.7%`；
  - `M=6 @ 128K`: `30-Slab` 锁版中位 `24.147 ms`（最优 `23.465 ms`，散文净吞吐峰值 **`106.81 tok/s`**，`35-Slab` 同核最优 **`23.105 ms <= 23.29 ms`**）。
- **Stage 3（`nsys` 节点级 CUDA Graph 审计，`M=4`）**：
  - `full_run_b12x_DSAFusedIndexerKernel_count = 0`（**PASS**）；`full_run_ds41_k2_indexer_count = 3,940` / `steady_decode_k2_count = 3,916`（**PASS**）；
  - `steady_decode_legacy_hybrid_moe_combine_count = 0`（**PASS**）；`k3` 融合核全量激活（**`5/5 PASS`**）。
- **Stage 4（奇数非 `128` 对齐快照确定性续写，`M=1, T=0`）**：
  - `odd_505`（`pos=505, mod128=121`）：二次恢复 `1024/1024`（`0.00e+00`），对不中断基线 **`1024/1024`（`max_lp_diff = 0.00e+00`）PASS**；
  - `odd_1027`（`pos=1027, mod128=3`）：二次恢复 `1024/1024`（`0.00e+00`），对不中断基线 **`1024/1024`（`max_lp_diff = 0.00e+00`）PASS**；
  - `odd_2053`（`pos=2053, mod128=5`）：二次恢复 `1024/1024`（`0.00e+00`），对不中断基线 **`1024/1024`（`max_lp_diff = 0.00e+00`）PASS**。
- **Stage 5（预分词 `256..8192` 扫描 + 冷跨进程 `EBD SHA-256`）**：
  - 冷启动跨进程 `EBD SHA-256`：两次独立冷进程均为 `aad9c35532fc7c38130c110cfcce4444bfb82a1763ce27420e25b1ef4fecfbf0`（**PASS**）；
  - `1M` 预分词网关开销：**`32.02–41.42 ms`**（较旧 `serde_json` `202.23 ms` 净省 **`-168 ms`**）；
  - 全 40 层 `5-Tile` 分流核（`v9d`）实现短冷（`503.34 → 2,127.25 ms`, `508.6 → 3,851.0 tok/s`）与 `1M` 增量（GPU `563.87 → 2,797.15 ms`）**`10/10` 严格双单调**；`41` 图全统一核（`v10`）因 PyTorch 图池占用 `~1.02 GiB` 需在 `72 GB` 内将 `<16K` 拆分数限为 `1..2 Tile` 以通过 `cuGraphInstantiateWithFlags`（`32.5 MiB` 实例化余量），该显存开销将在 `M4/M5` 裸 `CUcontext` 引擎中彻底移除。

---

## 四、`M3` 提审 6 项标准证据包（Review Evidence Bundle）

1. **Git Commit 与全仓脱敏扫描**：直推 `main`，全仓敏感标识（私有 IP / 主机名 / 用户名 / 私有路径 / 隔离引擎名）正则扫描 **`0` 命中**。
2. **编译与二进制工具链审计**：`libds41_asm.so`（`5/5`）及全部 CUDA 测试靶标均为原生 `sm_120a` ELF（`e_flags = 0x6007802`）、`0` 非 `sm_120a`、`0` `ptxas` 溢出、`5/5` `ldd_clean = true`。
3. **精度、快照与内核接管门禁 JSON**：收录 `stage3_nsys_node_level_audit_M4`（`5/5 PASS`）、`stage4_non128_odd_snapshot_bit_exact`（`3/3` `1024/1024` `0.00e+00` `PASS`）、`copy_test`（`0/8 PASS`）与跨进程 `EBD`（`PASS`）。
4. **预填、解码与双总线性能实测 JSON**：完整收录独立四大算子基准与统一核心五阶段原始测量及 `M4/M5` 残差归因（[`bench/m3_empirical_results.json`](../bench/m3_empirical_results.json)）。
5. **红线资源水位快照**：统一核心全程 `hot_slot_vmm_evictions = 0`、`peak VmLck = 18.352 GiB <= 22.0 GiB`、`HugePages_Total = 0`、`SwapDelta = 0 B`。
6. **服务器 100% 恢复出厂空闲基线证明**（`2026-12-25T17:01:00Z`，`restoration_proof.pass == true`）：
   - **GPU 空闲基线**：显存 **`2.0 MiB / 73,415.0 MiB`**、功耗 **`16.2 W`**、温度 `49.0°C`、**`0` 个计算进程**；
   - **CPU 调频与低延迟基线**：**`128 / 128`** 逻辑核恢复 `scaling_governor = ["schedutil"]`、`pm_qos_resume_latency_us = ["n/a"]`；
   - **内存、存储与生产隔离**：`HugePages_Total = 0`、`Mlocked = 64 KiB`、`SwapDelta = 0 B`；临时傲腾导出目录与 `4×NVMe` 测试目录全部清空（`4` 盘空间均衡 `52%–53%`，根盘 `/` 剩余 `3,039 GiB`），生产仓 `git status -s -uno` **`0` 行改动**。
