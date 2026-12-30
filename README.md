# DS41-ASM ⚡

**简体中文** | [English](README_EN.md)

**DS41-ASM**（*DeepSeek-V4.1-Flash Assembly & Bare-Metal `1M` Super Single-Stream Engine*）是面向 **单卡 NVIDIA Blackwell 工作站 GPU（`SM120a`，`72 GB GDDR7`）+ 双路 Zen 4 `AVX-512` 8-NUMA 主机内存 + 双级 NVMe（2× Optane + 4× PCIe 5.0 SSD）** 专器专铸的 **`c=1 · 1M` 专属汇编级混合裸硅超级单发引擎**。

稳态推理关键计算路径由自定义 `SM120a` PTX 融合大核与双路 Zen 4 `AVX-512` `8-NUMA` 微核引擎（`libds41_asm.so`）跨 GPU GDDR7、主机 DDR5、傲腾 `io_uring` 与 `4× PCIe 5.0 NVMe` 协同驱动 [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)（`0-ULP` 权重无损还原 + 精确因果金字塔尾窗），并由纯 Rust AOT 零工具链依赖增量网关 **`ds41-asm-server`**（`rust_gateway/`，`env -i PATH=""` 独立冷起）统一对外提供 OpenAI `/v1/chat/completions` 与 `/v1/responses` 接口。

当前版本与里程碑：**`v0.2.0` · `M0–M6` 全里程碑完结封板 ✅（`M6` 确定性 `0-ULP` 单发 `1M` 无损提速 + 跨拓扑泛化：`384-CTA w_buf[5]` 融合预门控 + 原创单遍 `N=16` 共享专家核 40L 省 `1.26 ms/步` + `4-stage w13` + 精确 2 的幂乘法量化 + Zen 4 动态 `24 KiB` L1D 栈/`FAST_SYNC` + 零 RFO `_mm512_stream_si512` Stage-DMA `55.7 GB/s` · `171` 核 `0` spill · `50.9K |ΔNLL|=7e-6` · `1K +20.8%` / `128K 11,682 tok/s (+6.25%)` / `1M 10,750 tok/s` · `128K M=10 26.77 ms` · `VmSwap=0`）** · [M6 实测 JSON](bench/m6_empirical_results.json) · [M5 终版验证报告](docs/14-M5-FINAL-VERIFICATION-REPORT.md) · [256→1M 曲线 JSON](bench/m5_context_prefill_decode_curves.json) · [M5 实测 JSON](bench/m5_empirical_results.json) · [M4b 验证报告](docs/13-M4B-VERIFICATION-REPORT.md) · [系统架构](#️-系统架构与五大核心支点) · [编译与验证](#-编译与验证) · [仓库架构](#-仓库目录架构) · [跨机型迁移指南](#-跨机型迁移与硬件重标定指南) · [文档导航](#-文档导航)

---

## ✨ 核心特性

- **`M6` 确定性 `0-ULP` `SM120a` + Zen 4 + 零 RFO Stage-DMA 提速与跨拓扑泛化：** 全 171 核 `sm_120a`（`0x6007802`）保持 **`0` stack / `0` spill**；`k3_mhc_pregate_fused_top8_kernel` 升级至 `384-CTA`（1 专家/CTA + `w_buf[5]` 5 路预载 + GPU-scoped acquire/release 免 `__threadfence()`）；原创**单遍 `N=16` 共享专家核**（`9 <= M <= 16` 覆盖 `c=1` `--draft-tokens 9` 宽投机步，40 层 `M=10` 耗时 `36.32 vs 67.77 µs/L`，省 **`1.26 ms/步`**）；`w13` 升级 `4-stage cp.async.cg`（`32 KiB` SMEM，`1079 GB/s`）与精确 2 的幂乘法量化；Zen 4 引擎同步扩展动态 `24 KiB` L1D 栈判定（`n_tok <= 256 && n_tok * width <= 6144`）、Phase A 整专家免原子 `FAST_SYNC`、`DS41_ZEN4_MAX_LANES=48`、动态 SM 预取网格、`DS41_PERSISTING_L2_MIB`、动态在线核 SAM 绑核及 **`_mm512_stream_si512` 零 RFO 128-row Stage-DMA 重排**（实测 **`55.7 GB/s` DMA / `95.9 GB/s` 重排**）。`m6_vl_core` 51 图端到端实测 `50.9K |ΔNLL| = 0.000007`（`0.995946` vs 同 Core `xflare-serve` `0.995939`，优于 M5 `1.015940`）、`copy_test 0/8`、`<｜DSML｜> 9/9 (p99=36 µs)`、常驻 `32L ViT 6/6`、`1K` 冷预填 **`+20.83%`**、`128K` **`11,682 tok/s (+6.25%)`**、`1M` **`10,750 tok/s (+0.93%)`**、`128K M=10` **`26.77 ms`**、`VmSwap=0 kB`。

- **纯 Rust AOT 零工具链依赖增量网关（`ds41-asm-server`）、`<｜DSML｜>` `<40 µs` 零缓冲工具流与 `248-bit` 多模态哨兵：** `rust_gateway/` 在 `env -i PATH=""`（无 `python3/cargo/rustc`）下独立冷起自检与流式推理 `100% PASS`（`0` 子进程、`0` Python/Torch 映射库、多模型别名直连）；双层 `blake3` 会话前缀增量分词在 100 轮混合对话实现 `0` token 差异，**`1M + 256` 网关前置总 CPU `p50 = 0.949 ms`**（HTTP E2E 网关前端 `2.221 ms`、客户端总 TTFT **`413.70 ms <= 568.2 ms`**）；`<｜DSML｜>` 流式状态机参数闭合到 `TCP_NODELAY` SSE 刷帧 **`p99 = 30.0 µs / max = 37 µs`**（智力与工具 `9/9 PASS`）；`248-bit`（`0xFE`）图像语义哈希宽哨兵免疫 PNG 重编码且 `65` 轮多图会话 **`0` 伪前缀失效**，常驻 `32L ViT` 视觉理解 **`6/6 PASS`**；`50,868` 唯一真实语料 token 相对官方全路径 **`|ΔNLL| = 0.000066 <= 0.001`**（`470/471` 首词逐位一致）。
- **100% 智力无损与全 43 层确定性 `W4A16TopKSum` 转正（`0-ULP` + `TVD <= 5e-5` + `20K` 零脏写回滚）：** `s2b` 路由专家按位无损还原（`0-ULP`）；`L20..39` 强制执行 `2,541 → 128` 精确因果金字塔尾窗（`|ΔNLL| = 4.41e-5`）；全 43 层（40L 主干 + 3L DSpark）已将更快的固定顺序归约核 **`W4A16TopKSumKernel`** 转正为生产默认（`nsys` 核实稳态 `4,975` 次、`MoETinyDecode = 0`）。开启完整三源草稿时：官方 `copy_test (c=1, T=0)` **`0/8` 错误块（$\tau = 9.22$）**；`T=0.6 / 1.0` 12 亿次 Philox 蒙特卡洛 **`TVD = 3.86e-5 / 2.12e-5 <= 5e-5`**；连续 **`20,000` 步树分叉回滚 `0` 字节脏写**；`M=1 / M=4 / M=6` 及 `Tri-Draft` 奇数快照（`505/1027/2053`）全部跨进程 **`0.00e+00` 逐位一致且零 $\tau$ 坍塌**。
- **三源无损草稿引擎（`Full-1M GPU SAM + Pageable REST + Session N-gram`）与 `22.4 µs` 零轮询步间同步：** 设备端 `81.01 MiB` `Full-1M SAM`（内含原位 `32 MiB` `8.39M`-槽位并行 `ht6` 与 `atomicCAS` Turn-1 早期锚点保留）+ 主机侧 `274 MiB` 普通可分页 DDR5 `REST` 双语料后缀索引（`0 B VmLck`，隔离于 16 个非计算 SMT 核）+ 图内 `k6_apply_session_ngram_prior_kernel`（稳态 `336 > 0`）；`Op-2A (684) + 128-CTA Op-2B (336) + Op-2C (672)` 全部入图，叠加 `MONITORX/MWAITX` 零锁同步将宿主图间空隙压至 **`22.4 µs`**（`nsys 12/12 PASS`），将固定宽度单步实测压入 **`M=4 = 19.431 / 19.375 ms <= 19.45 ms`** 与 **`M=6 = 22.296 / 22.363 ms <= 23.29 ms`（双双 `PASS`）**！
- **单因子 4 臂严格单调、`1M` 代码 Agent `268 tok/s`（`2.35× v0.6.0`）与 `5,649` 步三源零 Swap 长稳：** 同一冻结 `46` 图核心上 4 臂消融呈现严格单调阶梯 **`202.01 → 228.01 → 230.68 → 234.40 tok/s`**（$\tau: 5.020 → 7.367 → 7.539 → 7.699$，纯散文 `101.30 → 101.81` 零回退，同配置双胜 `v0.6.0` `103.05 vs 101.44` / `130.12 vs 111.59`）；**`1M` 代码 Agent 实测 `256.99 / 268.37 tok/s`（峰值 `282.78 tok/s`，$\tau = 8.65$，`PASS`）**；**`1M +256` 增量客户端 `499.19 ms` / 纯 GPU `483.38 ms <= 568.2 ms`（`PASS`）** 且保持双 `10/10` 双单调；单 PID 三源全开 **`5,649` 步浸泡 `12/12 PASS`**（`118.98 tok/s`，步耗漂移 `1.58%`，`VRAM` 漂移 `0.0 MiB`，`VmLck = 20.593 GiB`，**`Swap = 0 kB`**，`--prestash-k 2` 中止率降至 `0.13%`）。
- **双总线异构 MoE（`PCIe 5.0 ∥ 8-NUMA Zen 4`）与裸硅静态显存池：** `72 GB` 单卡常驻未压缩 FP8 稠密、BF16 `lm_head`、`1.19M–1.24M` FP4 KV、`81.01 MiB` GPU SAM、全 40 层 `S=63` 热槽并保留 `1.284–1.288 GiB` 余量（`0` VMM 驱逐）；冷路由运行于 L3 常驻 **`8.52 TFLOP/s`**（`8.31 µs/route`，冷 DDR5 回归斜率 **`c_route = 6.58 µs/route`**）`AVX-512 BF16` 微核，`<16K` 预填按 **$M_e^* = 48.46\text{ tokens}$** 在线 Top-K 连续分流。

---

## 📊 实测性能与终局目标

测试平台为参考单卡工作站（`1× RTX PRO 5000 Blackwell 72 GB SM120a` @ `300 W`、`2× 32 核 Zen 4 8-NUMA DDR5-4800`、`2× Optane P5800X`、`4× PCIe 5.0 NVMe`、CUDA 13.2 `sm_120a`、OS 方案 B）。全部数据均为真机实测（`"synthetic": false`）。

### `256 → 2K → 1M` 全 15 档连续冷 Prefill 与 Coding Agent 解码吞吐曲线（`m5_vl_core` 常驻 `32L ViT`）

![DS41-ASM 256→2K→1M 连续冷 Prefill 与 Coding Agent 解码吞吐曲线](assets/ds41_asm_prefill_decode_curves_zh.svg)

> 15 档全量原始实测数据（`256, 512, 1K, 1.5K, 2K` 小块双总线区 + `4K → 512K → 768K → 1M` 精确因果金字塔区，含续轮增量 `TTFT` 与 Rust `blake3` 前端耗时）：[bench/m5_context_prefill_decode_curves.json](bench/m5_context_prefill_decode_curves.json)。

### 全里程碑真机实测结果（`M0` → `M5`，零星号严格判定）

| 测试项 / 门禁 | 真机实测值 | 门禁 / 对照基准 | 状态 |
| :--- | ---: | ---: | :---: |
| **`M5` 纯 Rust AOT 零工具链冷起 (`PATH=""`) 与别名路由** | **冷起 `28.64 s` · `--self-check 611.7 ms` · 5 别名 `5/5`** | `0` 子进程、`0` Python/Torch、`163` 核 `sm_120a 0` spill、`38/38 SHA-256` 对齐 | PASS |
| **`M5` `blake3 O(ΔN)` 增量分词与 `1M+256` HTTP E2E** | **`100/100` `0` 差异 · `1M+256` 前端 `0.949 ms` / E2E `413.70 ms`** | 前端 `<= 3.0 ms`（HTTP `2.221 ms`）、TTFT `<= 568.2 ms`（命中 `1,004,629` tok） | PASS |
| **`M5` `<｜DSML｜>` 零缓冲工具流与智力/工具评测 (`9/9`)** | **参数闭合→SSE `p50 11 µs / p99 30 µs / max 37 µs`** | `<= 1,000 µs`（`TCP_NODELAY` 边生成边刷帧 `526 ms` 跨度），`9/9 PASS` | PASS |
| **`M5` `248-bit (0xFE)` 图像宽哨兵与常驻 `32L ViT` (`6/6`)** | **`65` 轮多图 `0` 伪失效 · PNG 重编 `100%` 命中 · 视觉 `6/6`** | `60+` 轮 `false_prefix_invalidations == 0`；常驻 `32L ViT` OCR/图表/代码 `6/6` | PASS |
| **`M5` `50.9K` `|ΔNLL|`、`8K–1M` 矩阵、Agent 浸泡与出厂恢复** | **`|ΔNLL|=0.000066` (`470/471`) · `copy_test 0/8` · Agent `233.57 tok/s`** | `<= 0.001`；`30` 轮 `0` 错/`Swap=0`/`HugePages=0`；停机 `2 MiB` + `128/128 schedutil` | PASS |
| **`M4b` `1M` 代码 Agent（`c=1`, `999K` 上下文, 8 唯一段）** | **`256.99` 聚合 / `268.37 tok/s` 段中位** *(峰 `282.78`, $\tau=8.65$)* | `>= 243.2 tok/s`（较 `v0.6.0` `113.9 tok/s` 达 **`2.35×`**，零泄漏/零 Swap） | PASS |
| **`M4b` 4 臂单因子消融与同配置 `v0.6.0` A/B (`7/7`)** | **代码 `202.01 → 228.01 → 230.68 → 234.40 tok/s`** · 同配置 **`103.05 / 130.12`** | 4 臂严格单调递增；散文 `101.30 → 101.81` 零回退；同配置胜 `v0.6.0` (`101.44/111.59`) 且 $\tau$ 全额找回 | PASS |
| **`M4b` `128K` 固定宽度单步 (`43L W4A16TopKSum` 默认)** | **`M=4`: `19.431 / 19.375 ms`** · **`M=6`: `22.296 / 22.363 ms`** | `M=4 <= 19.45 ms` & `M=6 <= 23.29 ms`（`2,369 / 2,785` 步，清账 `M4a` `M=4` 遗留） | PASS |
| **`M4b` `nsys` 节点级审计 (`12/12`) 与 `Op-2/k6` 入图** | **`gap = 22.4 µs`** · `Op2A/B/C = 684/336/672` · **`k6 = 112/118/336`** | `<= 35 µs`；`TopKSum=4975`, `DSAFusedIndexer=0`, `kv=1,237,888`, `evictions=0` | PASS |
| **`M4b` 无损精度 (`TVD` + `20K` 回滚 + `copy_test` + 奇快照)** | **`TVD 3.86e-5 / 2.12e-5`** · `20K` `0` 脏写 · **`copy_test 0/8` (`tau=9.22`)** | 单测 `5/5`；`M=1/4/6` & `Tri-Draft` 奇快照（`505/1027/2053`）**`6/6` `0.00e+00`** 且零 $\tau$ 坍塌 | PASS |
| **`M4b` 单 PID `5,649` 步三源全开零 Swap 长稳 (`12/12`)** | **`118.98 tok/s`**（$\tau=2.719$）· 漂移 **`1.58%`** · **`Swap = 0 kB`** | `>= 5,000` 步，`VRAM` 漂移 `0.0 MiB`，`VmLck = 20.593 GiB <= 22 GiB`，`0` 超时/驱逐 | PASS |
| **`M4b` 其余 4 域 `1×M*` 单链实测（零星号诚实披露）** | **散文 `110.71 / 100.95`** · 新码 `167.10` · `256K` `248.25` · `1M` 长文 `138.18` | `1×M*` 单链 vs `M0-3` 多分支 DP 树理论门禁存在 `3.8%–9.3%` 物理残差；资源/防作弊 `6/6 PASS` | 资源 `6/6` PASS / 3 域残差披露 |
| **`M4b` `46` 图统一核心冷预填与 `1M` 增量 (`34` Slabs)** | **`1M+256: 499.19 / 483.38 ms`** · `64K/512K: 11,580/11,731` · 双 `10/10` | **`+256` / `+8K` / `64K` / `512K` / 双 `10/10` PASS**；`128K (11,995)` / 新 PID `1M (11,240)` / `+1K/+4K` `0.3%–3.5%` 折衷 | `+256` & 双 `10/10` PASS / 4 子项折衷 |
| **工具链、`SM120a` `Op-1/k2`、Zen 4、傲腾与分层 KV** | **`k6` 14 核 `0` spill** · **`Op-1 5.456 ms`** · **`k2 0.349 ms`** · **L3 `8.52 TFLOP/s` (`8.31 µs`)** | 冷 DDR5 `c_route = 6.58 µs/route`；傲腾 `1.125M IOPS`；`4×NVMe 17.06 GB/s`；`36/36 SHA-256` 对齐 | PASS |

### 终局标定目标（`M0-3` 与 `M3.2` `nsys` 物理重标定 → `M4a → M4b → M5` 收口）

| 负载场景（`c=1`，100% 精确金字塔 & `0-ULP`） | 现役基线 (`T2/T9/T11/T12`) | `DS41-ASM` 标定目标（`硬门禁`） | 核心机制与收口阶段 |
| :--- | ---: | ---: | :--- |
| **`64K` / `128K` 冷启动预填** | `9,466` / `11,533 tok/s` | **`10,562` (`>= 10.01K`)** / **`12,697` (`>= 12.03K`)** | 连续环锁页 DMA (`57.4 GB/s`) + 回收导图显存 (`M4a` 恢复 `M1` 吞吐) |
| **`512K` / `1M` 冷启动预填** | `10,956` / `10,563 tok/s` | **`12,338` (`>= 11.69K`)** / **`12,042` (`>= 11.41K`)** | 连续环 DMA + 原生 `SM120a` `k2` + 全 40 层 `5-Tile` 精确尾窗 (`M4a`) |
| **`1M` 多轮增量 `+256` / `+1K` TTFT (`M3.2` 重标定)** | `0.487 s` *(c128)* / `1.439 s` | **`0.526 s` (`<= 0.568 s`)** / **`0.944 s` (`<= 1.020 s`)** | 精确 `2,541→128` 金字塔 + 在线 `cold_counts` Top-K + `<=3 ms` Rust `O(ΔN)` (`M4a/M5`) |
| **`1M` 多轮增量 `+4K` / `+8K` TTFT (`M3.2` 重标定)** | `2.913 s` / `3.147 s` | **`1.778 s` (`<= 1.920 s`)** / **`2.644 s` (`<= 2.855 s`)** | `5-Tile` 在线 Top-K (`64.5–72.8 GB` vs 旧 `121.45 GB` 悬崖) + `O(ΔN)` 网关 (`M4a/M5`) |
| **`128K` 固定宽度单步 (`M=4` / `M=6`)** | `24.21 ms` / `28.67 ms` | **`18.04 ms` (`<= 19.45 ms`)** / **`21.56 ms` (`<= 23.29 ms`)** | `Op-1..5` 原生算子 + 图内草稿/采样压缩与零轮询步间同步 (`M4a`) |
| **`c=1` 开放散文 (`zh/en`, `128K`, $M^*=4..6$)** | `107.4–109.4 tok/s` | **`118.5 tok/s` (`>= 109.7 tok/s`)** | `51,089` 步持续实测 **`116.4 tok/s`**（峰值 `121.3 tok/s`）；图内步间收口 (`M4a/M4b`) |
| **`c=1` 新写代码 / 数学 (`128K`, $M^*=6$)** | `127.7–145.0 tok/s` | **`188.0 tok/s` (`>= 173.7 tok/s`)** | `22.69 ms` 紧致单步 + 三源草稿 $\tau = 4.27$ (`M4b`) |
| **`c=1` 仓库改写 / Agent (`256K` / `1M`, $M^*=8$)** | `149.2` / `113.9 tok/s` | **`288.2` (`>= 266.6`)** / **`262.5 tok/s` (`>= 243.2`)** | `Full-1M SAM + REST`（`T9` 实测 `1M` 命中率 `83.94%`，$\tau = 6.88–7.60$，`M4b`） |

[M5 终版验证报告](docs/14-M5-FINAL-VERIFICATION-REPORT.md) · [M4b 完整验证报告](docs/13-M4B-VERIFICATION-REPORT.md) · [M4a 验证报告](docs/12-M4A-VERIFICATION-REPORT.md) · [M3 / M3.2 验证报告](docs/11-M3-VERIFICATION-REPORT.md) · [M2 验证报告](docs/10-M2-VERIFICATION-REPORT.md) · [M1 验证报告](docs/09-M1-VERIFICATION-REPORT.md) · [M0-3 15 项真机标定总表](docs/07-M0-3-FULL-TEST-REPORT.md)

---

## 🚀 编译与验证

环境依赖：**CUDA 13.2+**（支持 `sm_120a`）、**CMake 3.24+**、支持 `-march=znver4`（`AVX-512 BF16 + VBMI`）的 **C++20** 编译器、`libnuma` 与 `liburing`。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16

# 1. SM120a K2 PTX 字节对拍 (17.04M A2 + 16.78M A3 memcmp==0) 与 1M 4 层 Top-512 延迟门禁
./build/test_m1_k2_indexer

# 2. 真实权重 40 层 SM120a Op-1 稠密融合核 + 3 层 DSpark Op-2 步间延迟审计
./build/test_m2_sm120_megakernel \
  --model-dir /path/to/DeepSeek-V4.1-Flash \
  --draft-dir /path/to/DeepSeek-V4.1-Flash-draft

# 3. 根分区 ('/') 拒写护栏、16G ZKV1 + 100G 4xNVMe 1M memcmp==0 与奇数非 128 对齐精确快照校验
./build/test_m3_tiered_kv_and_snapshot \
  --nvme-dir /mnt/nvme0/kv --nvme-dir /mnt/nvme1/kv \
  --nvme-dir /mnt/nvme2/kv --nvme-dir /mnt/nvme3/kv

# 4. 真实 8-NUMA XFW2-s2b M_e*=48.46 256..8192 双总线扫描、W-TinyLFU (0 驱逐) 与 10x EBD 确定性
./build/test_m3_dualbus_and_ebd --s2b-manifest /path/to/s2b_pool/manifest.json

# 5. M4a 单 CTA k2 基数选择 (3072/3072)、DSpark E=128 融合路由、cuStreamWriteValue32 + Zen 4 MWAITX 零锁等待与 AVX-512 O(dN) 校验
./build/test_m4a_bare_runtime

# 6. M4b 81 MiB Full-1M GPU SAM、274 MiB 可分页 REST、T=0 逐位一致、T=0.6/1.0 12 亿次 TVD <= 5e-5 与 20,000 步树回滚 0 脏写
./build/test_m4b_tridraft_specinfer

# 7. M5 纯 Rust AOT 零工具链增量网关 (ds41-asm-server): 编译、清空 PATH 自检与 1M+256 增量分词微基准
cargo build --release --manifest-path rust_gateway/Cargo.toml
env -i PATH="" LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu" \
  ./rust_gateway/target/release/ds41-asm-server --self-check --model-dir /path/to/DeepSeek-V4.1-Flash
./rust_gateway/target/release/ds41-asm-server --bench-inc-tok --model-dir /path/to/DeepSeek-V4.1-Flash

# 8. 端到端宿主桥接后端 (libds41_rt_backend.so)、0-ULP s2b 专家池打包、51 图统一核心导出与生产服务启动
#    详细说明见 host_integration/README.md（已有 hyperflare-inference/recipes 环境可跳过 setup_upstream_env.sh）
bash host_integration/scripts/setup_upstream_env.sh && source .upstream_env/env.sh
bash host_integration/scripts/build_backend.sh
DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash DS41_OUT_DIRS=/path/to/pools/s2b \
  bash host_integration/scripts/pack_s2b_experts.sh
DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash DS41_EXPORT_DIR=/path/to/cores/m5_vl_core \
  bash host_integration/scripts/export_m5_vl_core.sh
DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash DS41_CORE=/path/to/cores/m5_vl_core \
  DS41_POOL=/path/to/pools/s2b/manifest.json PORT=8000 \
  bash host_integration/scripts/run_ds41_asm_server.sh
```

---

## 🏛️ 系统架构与五大核心支点

### 五大实测校准架构支点

1. **五大原生算子重写 + `MONITORX/MWAITX` 零锁步间同步 + OS 方案 `B` 精准除抖**
   - **OS 方案 `B`（`T14` 实测最优）与严格核隔离**：仅在 `112` 个计算逻辑核（`[base+0..7, 64+base+0..5]`）开启 `performance` 调速器与 `pm_qos_resume_latency_us = 2..10 µs`（阻断 `C2` `800 µs` 深睡），将宿主 I/O 与运行时线程严格绑在 `16` 个独立 SMT 核（`[64+base+6, 64+base+7]`，`schedutil`），并采用硬件 `cuStreamWriteValue32_v2` + Zen 4 `MONITORX / MWAITX (C0)` 消除 `cuEventQuery` 互斥锁争抢，将宿主图间空隙从 **`737.0 µs` 压至 `25.8 µs`**；
   - **`Op-1` 稠密融合大核 + `60 MiB` 持久 L2 空窗预取（`5.456 ms`）与 `Op-2` 设备闭环步间（GDDR7 物理屋顶 `2.25–2.45 ms`）**：消除每层 `~29` 次微核启动，利用 `gpu_wait_cpu` 窗口将下一层未压缩 `FP8` 权重（`wqa_wkva + wq_b + wo_a = 78.5 MiB`）预取入持久+普通 L2；步间由未压缩 `BF16 lm_head`（`1.104 ms` @ `1.14 TB/s`）与 `3L DSpark` `E=128` `MoETinyDecode` + `64-CTA` 融合路由 + `NVFP4` 草稿/Markov 头闭环驱动（`M4a` `nsys` 实测校准 `3L DSpark` 激活 `7..9` 路由专家时的 GDDR7 带宽下限为 `2.25–2.45 ms`）；
   - **`Op-3 + Op-4` Zen 4 `ds41_hybrid` `BF16` `0-ULP` 微核（L3 `8.52 TFLOP/s` [`8.31 µs/route`]，冷 DDR5 回归斜率 `c_route = 6.58 µs/route`）+ 注意力前 `mHC` Pre-Gate L3 预装（`T3` 40 层平均 `recall@8..12 = 36.0%–48.5%`，深层 `60%+`）**；
   - **`Op-5` 原生 `SM120a` MLA + 流式 `MXFP4` 精确 `Top-512` 索引核（`k2`）**：`1M` 下 4 层合计仅 `0.349–0.452 ms`（`100%` 精确 `Top-512`）。
2. **裸 `CUcontext` `70.50 GiB` 三层静态显存池（常驻 `S=61..63` 热槽，`0` VMM 驱逐）**
   `72 GB` 显卡在裸 CUDA Driver 上下文下可静态规划 **`70.50 GiB`** 显存——直接装下未压缩主干非路由权重（`6.41 GiB`）、未压缩 `BF16 lm_head`（`1.23 GiB`）、3 层草稿模型权重（`7.39 GiB`）、`890 B/tok` `1M` FP4 KV 页池，以及每层 **`S=61..63` 个常驻热专家槽**，运行期零 `cuMemUnmap` 抖动。
3. **强制精确 `2,541 → 128` 因果金字塔尾窗（`T13`）+ $M_e^* = 48.46$ 按冷专家粒度 `PCIe ∥ CPU` 连续分流**
   - `T13` 在 `20/20` 真实样本上证实 `128` 行截断尾窗在第 `1` 个生成词即发散（`ΔNLL = +0.119 ~ +0.316`），因此强制启用与全量计算数学等价的 `L20..39` `2,541 → 128` 因果金字塔尾窗与 `Reindex` 候选键填充；
   - 废除 `2,048` token 全局一刀切 Stage-DMA 阈值，在 `256..8192` 全 10 个细粒度桶上按在线 `cold_counts` Top-K 与 **$M_e^* = 48.46\text{ tokens}$** 交点平滑切分 `PCIe ∥ CPU` 负载，彻底消除 `1K–4K` 吞吐凹坑。
4. **三源无损草稿引擎（`Full-1M SAM` + `REST` 仓库双语料后缀库 + 会话 N-gram）与动态树宽（$M^* = 4..10$）**
   - 在 `S=63` 动态 `W-TinyLFU` `~69.5%–71.7%` 命中率下，每增加 1 个投机候选词的边际步耗约 `1.95 ms`；无高分检索命中时锁死窄树 **`M* = 4..6`** 避开双路 CPU 算力墙，仅当 `82 MiB` 显存 `Full-1M SAM` 或 `REST` 命中高置信长链时动态扩至 **`M* = 8..10`**（`T9` 实测 `1M` 命中步占比 `83.94%`，$\tau = 6.88–7.69$）。
5. **非 `128` 奇数位 `Compressor` 精确快照 + `O(ΔN)` 纯 Rust AOT 网关 + `<｜DSML｜>` 即时工具流**
   在任意非 `128` 对齐边界精确捕获 `L2/8/14` `c=2 Compressor` 半组残差及 `L20..39` 滑窗环指针，配合 `blake3` 前缀缓存、`248-bit` 图像哈希哨兵与 RFC-8259 快速扫描（`1M` 解析 `<= 3 ms`）。

```mermaid
flowchart TD
    subgraph L0["第 0 层：OS 方案 B 精准除抖与硬件底座 (T14 实测闭环)"]
        B1["112 计算核: performance + pm_qos=2..10us 阻断 C2 (16 I/O 核保留 schedutil, 0 cpuidle POLL 争抢)"]
        B2["BIOS: APBDIS=1 + 关 DF C-states + [可选维护窗] Above-4G 与 64G Resizable BAR"]
    end

    subgraph L1["第 1 层：纯 Rust AOT 增量网关 (ds41-asm-server, M5 已交付) 与主机后缀检索层"]
        R1["100% AOT 官方分词/32L ViT + blake3 O(dN) (1M+256 p50=0.95ms) + <40us 即时 DSML tool_use SSE"]
        R2["主机 REST 双语料后缀库 (仓库代码 + 会话已生成文本, T9 1M 83.94% 命中率) + 会话 N-gram 先验"]
        R3["1M 前缀表 (248-bit 宽哨兵) + 非 128 对齐精确快照 (L2/8/14 c=2 Compressor 半组残差)"]
    end

    subgraph L2["第 2 层：C++20 裸硅控制面、70.50 GiB 显存池与双总线连续分流 (libds41_asm.so)"]
        C1["70.50 GiB 裸 CUcontext 显存池: 未压缩 FP8 稠密 + BF16 lm_head (1.05-1.22 TB/s) + S=61..63 热槽"]
        C2["强制精确因果金字塔尾窗 (2541->128 + Reindex, 0.000 dNLL) + Me*=48.46 PCIe || CPU 连续分流"]
        C3["连续环锁页 Stage-DMA (57.2-57.6 GB/s) + W-TinyLFU (ds=4) 零阻塞热槽异步换入"]
    end

    subgraph L3["第 3 层：五大算子裸硅异构计算层"]
        G1["SM120a 融合大核: gpu_wait_cpu 空窗 60 MiB 持久 L2 预取 (Op-1 5.46ms) + 25.8us MWAITX 零轮询步间 + 3L DSpark 闭环 (屋顶 2.25-2.45ms)<br/>原生 m16n8k64 MXFP4 32 头流式精确 Top-512 Indexer + 单 CTA 选择核 (1M 4L: 0.35-0.45ms, 0 旧版 Indexer)<br/>82MB Full-1M SAM + REST 门控动态树宽 (无命中 M*=4..6, 命中长链 M*=8..10) + 校准置信度头"]
        P1["双路 Zen 4 8-NUMA ds41_hybrid BF16 0-ULP 微核 (L3 8.52 TFLOP/s [8.31us], DDR5 c_route=6.58us/route)<br/>512b L1D 查表 + <=16 ZMM 零溢出解包 + 注意力前 mHC Pre-Gate L3 预装 (recall@12 48.5%->63.5%)"]
    end

    subgraph L4["第 4 层：5.72 GiB 内存缩放表与双级 NVMe 直通存储层"]
        S1["5.72 GiB Engram Scales 常驻 THP 内存 + 双傲腾 4-Ring io_uring READ_FIXED (1.125M IOPS / 0.00ms 暴露等待)"]
        S2["16 GiB DDR5 ZKV1 + 4x PCIe 5.0 NVMe (100G 条带化 O_DIRECT KV 池, 17.06 GB/s + XFW2-s2b 0-ULP 专家分片)"]
    end

    L0 --> L1 --> L2 --> L3
    R2 -.->|"高分后缀候选链"| G1
    G1 <-->|"ld.acquire.sys / 3.5us 同步"| P1
    L2 <--> L4
```

---

## 📂 仓库目录架构

```text
DS41-ASM/
├── CMakeLists.txt                       # 构建 libds41_asm.so、独立 {k2,k3,k6}.sm_120a.cubin 与测试集 (-gencode arch=compute_120a,code=sm_120a + Zen 4 AVX-512)
├── README.md                            # 项目主页说明（默认简体中文）
├── README_EN.md                         # 项目英文版说明（English README）
├── include/
│   └── ds41_asm_abi.h                   # 零拷贝 C ABI（显存表、SM120a 算子、Zen 4 线程池、ZKV1/NVMe KV、奇数快照、Me* 分流）
├── csrc/
│   ├── vram_c1_1m_layout.cpp            # 70.50 GiB 裸 CUcontext 显存规划器 (S=61..63 未压缩) + 112 核 pm_qos 除抖控制
│   ├── prefill_dualbus_pyramid.cpp      # 精确 2541->128 因果金字塔尾窗 + Me*=48.46 冷专家在线 Top-K PCIe || CPU 连续分流
│   ├── engine_zen4.cpp                  # ds41_hybrid BF16 0-ULP 零溢出微核 (8.52 TFLOP/s) + mHC Pre-Gate L3 预装引擎
│   ├── stage_dma_and_nvme_p2p.cpp       # 连续环锁页 Stage-DMA + W-TinyLFU (ds=4) 零驱逐后台热槽替换器
│   ├── optane_engram_uring.cpp          # 5.72 GiB 内存缩放表 + 双傲腾 4-Ring io_uring READ_FIXED 直通引擎
│   ├── tiered_kvstore_uring.cpp         # 16G ZKV1 + 100G 4xNVMe O_DIRECT KV 池 ('/' 拒写护栏) + 非 128 c=2 Compressor 精确快照
│   ├── rest_dual_corpus.cpp             # M4b 主机 274 MiB 可分页 DDR5 REST 双语料后缀索引 (0 B VmLck, <15 us 异步查询)
│   ├── m0_full_checkpoint_0ulp_audit.cpp# M0 全量权重 0-ULP s2b 与量化位级无损审计器
│   ├── m0_sm120_gpu_audit.cu            # M0 SM120a 硬件能力、持久 L2 与 Tensor Core 微基准
│   └── m0_zen4_bf16_bench.cpp           # M0 8-NUMA Zen 4 AVX-512 BF16 微核与内存带宽基准
├── kernels_sm120/
│   ├── megakernel_decode_sm120.cu       # Op-1 40 层稠密融合解码 + 60 MiB 持久 L2 预取 + Op-2A/2B/2C 步间融合核
│   ├── k1_mhc_norm_mxfp8.cu             # 批不变 20 步动态 Sinkhorn mHC + RMSNorm + MXFP8 量化核
│   ├── k2_fp4_mla_stream_topk.cu        # 原生 SM120a A2/A3 PTX 量化 + 32 头 m16n8k64 MXFP4 流式精确 Top-512 索引核
│   ├── k3_invrope_woa_wob_post.cu       # 融合路由/Pre-Gate + FP8 TC 共享专家 + GPU-L2 同步 78.5 MiB Combine 预取核
│   ├── k5_moe_m16n8k32_and_ebd.cu       # 热槽分组 MXFP4 MoE (L2::evict_first) + 3-limb EBD 确定性归约核
│   └── k6_tridraft_funnel_specinfer.cu  # M4b 81 MiB Full-1M GPU SAM (含 32 MiB 原位 ht6) + N-gram 先验 + T8 门控与 SpecInfer 树回滚
├── tests/
│   ├── test_m1_vram_layout.cpp          # M1 G1: 70.50 GiB 裸 CUcontext 与 60.0 MiB 持久 L2 clamp 门禁
│   ├── test_m1_k2_indexer.cu            # M1 G2/G3: A2/A3 33.8M 元素 PTX memcmp==0 与 1M 4 层 k2 <= 0.50 ms 门禁
│   ├── test_m1_optane_engram.cpp        # M1 G4: 双傲腾 4-Ring io_uring 1.125M IOPS 与 L1+L14 memcmp==0 门禁
│   ├── test_m1_pyramid_prefill.cu       # M1 G5: 精确 2541->128 因果金字塔尾窗数学等价性测试
│   ├── test_m2_sm120_megakernel.cu      # M2: 真实权重 40 层 Op-1 (<=5.85 ms)、Op-2 (<=1.58 ms)、Sinkhorn 与持久 L2 A/B
│   ├── test_m2_zen4_engine.cpp          # M2: 8-NUMA ds41_hybrid 0-ULP、8.52 TFLOP/s 与 50,000 步稳定性门禁
│   ├── test_m3_tiered_kv_and_snapshot.cpp # M3: '/' 拒写护栏、1M ZKV1/4xNVMe memcmp==0 与奇数非 128 0-bit 快照门禁
│   ├── test_m3_dualbus_and_ebd.cu       # M3: 真实 s2b 256..8192 双单调扫描、0 驱逐 W-TinyLFU 与 10x EBD SHA-256 门禁
│   ├── test_m4a_bare_runtime.cu         # M4a: 单 CTA k2 选择 (3072/3072)、DSpark E=128 路由、StreamWriteValue32+MWAITX 与 AVX-512 O(dN) 门禁
│   └── test_m4b_tridraft_specinfer.cu   # M4b: Full-1M SAM、REST、T=0 逐位一致、T=0.6/1.0 12 亿次 TVD <= 5e-5 与 20,000 步树回滚门禁
├── rust_gateway/                        # M5 纯 Rust AOT 零工具链增量网关 (ds41-asm-server)
│   ├── Cargo.toml / build.rs            # 单二进制构建配置（零 Python/Cargo 运行期依赖）
│   └── src/                             # main / server / inc_tokenizer (blake3 O(dN)) / dsml_stream / vision_sentinel (248-bit 0xFE) / radix_prefix / ffi / metrics
├── host_integration/                    # 端到端 CUDA Graph 捕获注入与 C-ABI 运行时后端 (libds41_rt_backend.so)
│   ├── crates/                          # ds41-rt-backend (C-ABI 驱动) / xflare-cpu (8-NUMA + MWAITX + s2b 打包器) / xflare-runtime
│   ├── csrc/ & python/                  # xflare_hybrid_ops.cu 与 xflare_recipes 图内融合钩子 (K2/K3/K6 + Op-2A/2B/2C + 43L TopKSum)
│   ├── patches/ & profiles/             # helios-ds41-asm.patch (零轮询等待 + cubin 热加载 + 1xM* 门控) 与 40L 热槽种子
│   └── scripts/ & tools/                # 一键上游环境初始化、全量编译、s2b 打包、m5_vl_core/m4b_unified_core 导图与 PATH="" 启动脚本
├── tools/                               # 屋顶求解器、T13 校验器、T8 校准器、256->1M 曲线测速器与 M0–M5 全套真机门禁验证脚本
├── bench/                               # 非合成 ("synthetic": false) 全量脱敏真机实测 JSON（M0-3、M1、M2、M3/M3.2、M4a、M4b 与 M5）
└── docs/                                # 15 份核心架构规范、跨机迁移指南、执行交接门禁与 M0–M5 里程碑实机验证报告
```

---

## 🔧 跨机型迁移与硬件重标定指南

`DS41-ASM` 将所有分流与图调度常数直接锁定在参考单卡工作站（`SM120a 72 GB PCIe 5.0 x16` + 双路 `Zen 4 64C 8-NUMA` + `2× Optane` + `4× PCIe 5.0 NVMe`）的物理甜点上，**零启动期探测开销**。迁移至不同 GPU / PCIe / CPU / NVMe 规格时，请按 **[15 · 跨机型迁移与硬件重标定指南](docs/15-PORTING-AND-HARDWARE-RECALIBRATION.md)** 重标定以下核心参数并跑通闭环门禁：

- **双总线预填交点 $M_e^*$ 与在线 `Top-K`**：按冷 DDR5 实测 $M_e^* = (t_{\text{PCIe}} - t_{\text{mem}}) / c_{\text{route}}$ 重算分流阈值（参考机 `48.46`），验证 `256..8192` 全 10 桶 `TTFT` 与 `tok/s` 严格 `10/10` 双单调递增。
- **GPU 架构后缀与副流 `K3` SMEM 共驻**：对齐 `sm_120a` / `sm_100a` 与持久 L2 上限，确保副流 `K3`（参考卡 `144 CTA × 16 KiB` 2-Stage XOR-Swizzled SMEM）不挤压主流 MoE 共驻，且全核 `0` stack / `0` spill、全 43 层锁定 `W4A16TopKSumKernel` 确定性归约与 Multi-CTA `Op-2A/2B/2C` 采样。
- **显存热槽 $S$、`CE0` 着陆窗与三源树宽门控**：按显存容量重设热槽 $S$（`72 GB → S=63`、`96 GB → S=92..95`，预留 `81.01 MiB` `Full-1M GPU SAM` 与 `>= 1.25 GiB` 驱动余量，`0` VMM 驱逐），按 `post_l39`（`<= 1,180 µs`）限制 `dyn_swaps`（PCIe 5.0 为 `3`、PCIe 4.0 为 `1`），并用 `calibrate_confidence_and_probe.py` 重标定 `T8` 10-bin 生存率表。
- **NUMA 非对称权重、OS 方案 `B` 与双级存储**：按节点数重切 `XFW2-s2b`、设置独享核与 SMT 车道 `19 : 10` 分区权重及 `MPOL_INTERLEAVE` 激活缓冲；仅对计算核启用 `performance + pm_qos`（严禁全局 `cpu_dma_latency=0`），冷启前清理模型池页缓存确保 `VmLck <= 22.0 GiB`、`HugePages == 0`、`SwapDelta == 0 B`，并按 SSD 随机读延迟调整 Engram `io_uring` `QD`。
- **扩展三级 KV 容量与多并发（`c = 1 → c = 2..8`）操作速查**（完整步骤与公式见 **[文档 15 第三节](docs/15-PORTING-AND-HARDWARE-RECALIBRATION.md#三扩展并发度c--1--c--1与扩展三级-kv-容量操作指南)**）：
  - **三级 KV 扩容（`890 B/tok` ≈ `0.83 GiB / 1M tok`）**：① *免重导扩 DDR5 二级池*：调大 `ds41-asm-server --host-kv-gib 64..128`（`64 GiB ≈ +77.2M tok`，`MPOL_INTERLEAVE` 可分页内存 **`0 B VmLck` 增量**）；② *扩纯显存 Tier-0 KV*：在 `72 GB` 卡每下调 `--hot-slots` `ΔS = 1` 置换 `+0.70 GiB VRAM ≈ +880K` 显存 KV（`96 GB` 卡设 `S=88` 可同时拥有 `4M+` 显存 KV），纯文本场景加 `--disable-vision` 可额外释放常驻 `32L ViT`；③ *扩 `4×NVMe` 三级池*：调大 `ds41_tiered_kv_config_t::nvme_tier_bytes`（`100 GiB → 2 TiB`，严禁挂载于根分区 `'/'`）。
  - **多并发扩容（`c = B`）**：① 重导含 `B ∈ {1,2,4,8}` 档位的 `--core` 捕获图，并按 CPU 冷专家算力墙收敛单步总验证行数 **$M_{\text{tot}} = B \times M \le 12..16$**（如 `B=2` 配 `2×4/2×6`、`B=4` 配 `4×2/4×3`、`B=8` 配 `M=1..2`）；② 确保显存 KV $\ge \sum_{b=1}^{B} L_{\text{active},b}$ 且跨领域并发时将 `--dyn-swaps` 收紧至 `1..2` 防热槽颠簸；③ 同步放大 `rust_gateway` 的 `IncrementalTokenizer` / `RadixTreeCore` 会话槽至 `>= 4B`，并将 Tokio 线程严格绑在 `16` 个非计算 I/O SMT 核内（绝不侵入 `112` 个 MoE 计算核）。

---

## 📚 文档导航

| 里程碑验证报告 | 脱敏真机实测数据 (`"synthetic": false`) | 核心架构与施工门禁规范 |
| :--- | :--- | :--- |
| [14 · M5 终版实机验证报告 (纯 Rust AOT 网关 / 1M+256 0.95ms / 32L ViT / 8/8 PASS ✅)](docs/14-M5-FINAL-VERIFICATION-REPORT.md) | [M5 实测 JSON](bench/m5_empirical_results.json) / [256→1M 连续曲线 JSON](bench/m5_context_prefill_decode_curves.json) | [host_integration · 端到端导图与后端构建指南](host_integration/README.md) / [15 · 跨机型迁移指南](docs/15-PORTING-AND-HARDWARE-RECALIBRATION.md) |
| [13 · M4b 实机验证报告 (三源无损草稿 / 1M Agent 268 tok/s / 7 项清账)](docs/13-M4B-VERIFICATION-REPORT.md) | [M4b 三源消融、`nsys`、浸泡与五大域实测 JSON](bench/m4b_empirical_results.json) | [08 · M1→M5 执行交接与审核门禁规范](docs/08-EXECUTION-HANDOFF-AND-REVIEW-GATES.md) |
| [12 · M4a 实机验证报告 (配对 A/B PASS / 步间重标定闭环)](docs/12-M4A-VERIFICATION-REPORT.md) | [M4a 统一核心、`v0.6.0` 配对 A/B 与确定性 JSON](bench/m4a_empirical_results.json) | [01 · 屋顶方程、`S=63` 显存表与 OS/BIOS](docs/01-ROOFLINE-AND-MEMORY-MAP.md) |
| [11 · M3 / M3.2 实机验证报告](docs/11-M3-VERIFICATION-REPORT.md) / [10 · M2 实机验证报告](docs/10-M2-VERIFICATION-REPORT.md) | [M3/M3.2 JSON](bench/m3_empirical_results.json) / [M2 JSON](bench/m2_empirical_results.json) | [02 · `890 B/tok` FP4 KV、`0-ULP` 与金字塔尾窗](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md) |
| [09 · M1 实机验证报告 (6/6)](docs/09-M1-VERIFICATION-REPORT.md) | [M1 真机实测 JSON](bench/m1_empirical_results.json) | [03 · `SM120a` PTX 与 Zen 4 `BF16` 算子规范](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md) |
| [07 · M0-3 全量 15 项补测报告 ✅](docs/07-M0-3-FULL-TEST-REPORT.md) / [06 · M0 裸硅实测摘要 ✅](docs/06-M0-EMPIRICAL-RESULTS.md) | [M0-3 全量标定总表 JSON](bench/m0_3_empirical_results.json) | [04 · 三源草稿 (`1M SAM+REST`) 与增量网关](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md) / [05 · M0→M5 路线与门禁](docs/05-ROADMAP-AND-VERIFICATION-GATES.md) |

---

## 📄 开源许可

本项目采用 [Apache-2.0 License](LICENSE) 开源许可；模型权重遵循其上游发布许可条款。
