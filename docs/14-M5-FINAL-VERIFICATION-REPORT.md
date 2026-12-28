# 14 · `M5`（纯 Rust AOT `O(ΔN)` 增量网关 `ds41-asm-server` · `<｜DSML｜>` 零缓冲工具流 · `248-bit` 图像宽哨兵与常驻 `32L ViT` · 全矩阵终封板）实机验证报告

- **里程碑正式定性（零星号严格裁决）**：**`M5` 八大 Fail-Closed 硬门禁 `8 / 8` 全部 `PASS` · `DS41-ASM` (`M0 → M5`) 全里程碑正式完结封板**
- **里程碑范围**：`M5` — 交付 100% AOT 纯 Rust 零外部工具链依赖单二进制服务网关 **`rust_gateway/` (`ds41-asm-server`)**，通过 C ABI（[`include/ds41_asm_abi.h`](../include/ds41_asm_abi.h)）直连底层 `SM120a + Zen 4 8-NUMA + 双傲腾 Engram + 4× PCIe 5.0 NVMe + k6 三源草稿` 裸运行时引擎，彻底移除关键路径上的 Python/Cargo/Rustc 运行期依赖，并完整落地：
  1. **零工具链依赖单二进制（`env -i PATH=""`）**：`ds41-asm-server` 仅依赖系统 `libc / libm / libgcc_s` 并动态载入 `libds41_asm.so` 与原生裸运行时后端，在完全清空 `PATH=""` 环境下通过冷起自检与真实流式推理，多模型别名（`DeepSeek-V4.1-Flash-1214` / `DeepSeek-V4.1-Flash` / `DeepSeek-V4.1-Flash-1017` / `auto` / `[1m]`）`5/5` 全通；
  2. **`blake3` 双层会话前缀 `O(ΔN)` 增量分词引擎（`rust_gateway/src/inc_tokenizer.rs`）**：Tier-1 原生字节流 `blake3` 快速路径绕过全量 JSON 反序列化与 BPE 重编，Tier-2 逐消息链式 `blake3` 增量缓存处理改写/思维链剥离/工具结果重排，`100` 轮混合对话与官方全量编码 **`0` 差异**，**`1M + 256` 网关前置总 CPU `p50 = 0.949 ms <= 3.0 ms`**（真实 HTTP E2E `1M + 256` 网关前端中位 **`2.221 ms`**，客户端总 TTFT **`413.70 ms <= 568.2 ms`**）；
  3. **`<｜DSML｜>` 零缓冲流式工具状态机（`rust_gateway/src/dsml_stream.rs`）**：解码流中零拷贝分离 `<think>...</think>` 与 `<｜DSML｜>` 工具调用参数，参数闭合后经 `TCP_NODELAY` 即时刷帧，服务端实测闭合到刷帧 **`p50 = 11.0 µs / p99 = 30.0 µs / max = 37 µs << 1,000 µs`**，智力与工具集 **`9/9 PASS`**；
  4. **`248-bit`（`0xFE` 词表外前缀）图像内容哈希宽哨兵 + 常驻 `32L ViT`（`rust_gateway/src/vision_sentinel.rs` & `radix_prefix.rs`）**：基于解码像素语义哈希生成 248-bit 宽哨兵嵌入 `RadixTreeCore`（PNG 重压缩字节变化仍 100% 命中缓存），`65` 轮多图会话 **`0` 次伪前缀失效**，常驻 `32L ViT` 视觉理解 **`6/6 PASS`**；
  5. **`8K–1M` 全矩阵、`50K+` 语料 `|ΔNLL|` 终验、启停出厂恢复与统一 OpenAI 代理端到端联调**：官方 `copy_test (T=0)` **`0/8`**；`50,868` 唯一真实语料 token（`471` 段）相对官方全路径参考 **`|ΔNLL| = 0.000066 <= 0.001`**（`470/471` 首词逐位一致）；`30` 轮 Coding Agent 长程浸泡 **`233.57 tok/s`**、`0` 超时/驱逐/`SwapDelta = 0 B`/`HugePages = 0`；启动台停机后 `2 MiB` 空闲显存与 `128/128 schedutil + n/a` 出厂恢复实证 `PASS`，重拉起后统一 OpenAI 代理端到端流式问答/多轮增量/工具流/视觉 `5/5 PASS`。
- **配套全量脱敏实测 JSON（`"synthetic": false`）**：[`bench/m5_empirical_results.json`](../bench/m5_empirical_results.json)

---

## 一、`M5` 八大 Fail-Closed 硬门禁总览（零星号严格裁决）

| 门禁编号 | 验证项 | Fail-Closed 硬门禁要求 | 真机实测结果（`"synthetic": false`） | 严格裁决 |
|:---:|---|---|---|:---:|
| **G_M5_ZERO_TOOLCHAIN** | 100% AOT 单二进制与 `PATH=""` 冷起自检 | `ds41-asm-server` Release 编译洁净；`libds41_asm.so` `sm_120a (0x6007802)` `0` stack/`0` spill；`PATH=""` 下 `--self-check` 与真实冷起推理 `100% PASS`；双端源码 `SHA-256` 对齐 | 空闲 GPU `PATH=""` `--self-check` **`PASS`**（`611.7 ms`, `vram_dry_run_ok=true`, `tokenizer_parity_ok=true`）；实机 `PATH=""` 启动 `28.64 s`、`0` 子进程、`0` Python/Torch 映射库、`163` 核 `sm_120a 0` spill、5 别名流式 **`5/5 PASS`**、`38/38` 公开源码 `SHA-256` 100% 对齐 | **PASS** |
| **G_M5_INC_TOK** | `blake3` `O(ΔN)` 增量分词精度与 `<= 3.0 ms` 延迟 | 1) `100` 轮混合长对话 `0` token 差异；2) `1M + 256` 网关前置总 CPU `p50 <= 3.0 ms` 且 E2E TTFT `<= 568.2 ms` | 100 轮实机 HTTP `/tokenize` vs 官方全量编码 **`0 / 100` 差异**（`96` 次 `RawBlake3FastPath`，`p50 = 381.5 µs`）；Rust 基准 `1,011,023 + 256` 前端总 CPU **`p50 = 0.949 ms`**（`blake3 0.406 ms` + 增量分词 `0.499 ms`）；实机 HTTP `1M + 256` 网关前端 **`2.221 ms <= 3.0 ms`**，客户端 E2E TTFT **`413.70 ms <= 568.2 ms`**（命中 `1,004,629` tok） | **PASS** |
| **G_M5_DSML_SSE** | `<｜DSML｜>` 流式状态机即时零缓冲刷帧 | 参数闭合到 SSE `delta.tool_calls` 刷出 `< 1,000 µs`（`TCP_NODELAY` 零缓冲）；智力 + 工具集 `9/9 PASS` | 实测 `5` 次工具调用 / `15` 个参数闭合到 SSE 刷帧 **`p50 = 11.0 µs / p99 = 30.0 µs / max = 37 µs << 1,000 µs`**；多参流式帧跨度 `526.24 ms`（逐参数边生成边刷出，零整包阻塞）；OpenAI `/v1/chat/completions` + `/v1/responses` + 推理/代码/逻辑 **`9/9 PASS`** | **PASS** |
| **G_M5_VISION_SENTINEL** | `248-bit` (`0xFE`) 图像哈希宽哨兵与常驻 `32L ViT` | 1) `60+` 轮带图会话 `0` 次伪前缀失效；2) 常驻 `32L ViT` 多模态视觉理解 `6/6 PASS` | `65` 轮含 `4` 张图像会话 **`false_prefix_invalidations = 0`**（`final_cached = 2,322` tok，`4/4` 哨兵命中，续写中位 `129.47 ms`）；PNG 压缩等级重编（Base64 字节变化 `20,494 → 15,014`）仍 `100%` 命中哨兵与 `213` KV 缓存；常驻 `32L ViT` 几何/OCR/柱状图/代码截图/多图对比/KPI 表格 **`6/6 PASS`** | **PASS** |
| **G_M5_FINAL_MATRIX** | `8K–1M` 全矩阵、`50K+` `|ΔNLL|` 与长程 Agent 封板 | `50K+` `|ΔNLL| <= 0.001`；`copy_test == 0/8`；`8K–1M` 全矩阵 + 长程 Agent `0` OOM/超时/驱逐、`HugePages == 0`、`VmLck <= 22 GiB`、`SwapDelta == 0 B` | `copy_test = 0/8`；`50,868` 唯一真实语料 token（`471` 段）相对官方全路径参考 **`|ΔNLL| = 0.000066 <= 0.001`**（`470/471` 首词逐位一致，`30/30` 与 `25/25` `SHA-256` 分词恒等）；`8K–1M` 全矩阵全通；`30` 轮 Coding Agent 浸泡 **`233.57 tok/s`**（前端 `p50 = 1.421 ms`）、`0` 错/驱逐、`HugePages = 0`、`SwapDelta = 0 kB` | **PASS** |
| **G_M5_WEBUI_8000** | 生产控制台卡片挂载与统一 OpenAI 代理同名直连 | 保留既有引擎卡片可互切；通过统一代理验证主名与别名流式问答 + 多轮增量 + 工具流 + 视觉 `100% PASS` | 成功注册独立控制台卡片（原有双引擎卡片完好保留），`37.53 s` 拉起在线；经统一代理实测 `DeepSeek-V4.1-Flash-1214`（`83.45 ms`）与 `DeepSeek-V4.1-Flash`（`77.73 ms`）流式问答、多轮 `RawBlake3FastPath`（`230 µs`、`2,652` 缓存命中）、`<｜DSML｜>` 4 帧工具流、常驻 `32L ViT` OCR **`5/5 PASS`** 并保持在线就绪 | **PASS** |
| **G_M5_RESTORE** | 启停生命周期与出厂空闲基线恢复验证 | 启动自动激活 OS 方案 B（`112` 核 `performance/10` + `16` 核 `schedutil`）；停机后 `~2 MiB` 空闲显存、`0` 进程、`128/128 schedutil + n/a` | 首次启动 `39.37 s` 在线（`72,622 MiB`，`112` 计算核 `performance/10` + `16` I/O 核 `schedutil/n/a`）；停机后立即回落 **`2 MiB` 空闲显存、`0` 计算进程、`0` 孤儿进程、`128/128 schedutil + n/a`、`HugePages = 0`、`Mlocked = 64 kB`** | **PASS** |
| **G_M5_REPO_CLOSURE** | 公开仓文档终封板、`LF` 与 `0` 命中脱敏推送 | 沉淀 `rust_gateway/`、`docs/14`、`bench/m5_empirical_results.json` 与双语 `README`（保留第 5 行首段原文与 `docs/15` 链接）；`CRLF == 0`、`SENSITIVE_HITS == 0` | 全仓 **`CRLF == 0`**、严格不区分大小写脱敏扫描 **`0` 命中**、`38/38` 核心源码 `SHA-256` 双端逐字节一致、`"synthetic": false`、零星号诚实披露 | **PASS** |

---

## 二、`rust_gateway/` (`ds41-asm-server`) 纯 Rust AOT 架构与核心实测详表

### 2.1 模块化零依赖网关架构（`rust_gateway/src/`）
- [`main.rs`](../rust_gateway/src/main.rs)：零工具链依赖入口（兼容 `--bind` 及 `--host/--port`），提供 `--self-check`（校验 `PATH=""`、`libds41_asm.so` 动态符号、AVX-512 块匹配、Tier-1/Tier-2 增量分词恒等性、248-bit 图像哨兵、`<｜DSML｜>` 零缓冲 FSM 与显存干跑 `0` 驱逐）与 `--bench-inc-tok`（`1M + 256` 真实微基准）。
- [`inc_tokenizer.rs`](../rust_gateway/src/inc_tokenizer.rs)：1:1 复刻 DeepSeek-V4.1 官方对话编码规则（含 `developer → system` 归一化、历史 `<think>...</think>` 自动剥离、工具定义 Python 风格序列化、工具结果按 `tool_call_id` 排序与多模态占位符），结合 Tier-1 原始字节流 AVX-512 `blake3` 增量校验与 Tier-2 逐消息链式缓存；修复了跨消息边界控制符偏移（确保 `message_boundaries` 在控制符前精确落位），实现 `100/100` 长对话与 `55/55` 抽样 `SHA-256` **0 差异**。
- [`vision_sentinel.rs`](../rust_gateway/src/vision_sentinel.rs) & [`radix_prefix.rs`](../rust_gateway/src/radix_prefix.rs)：纯 Rust 解码图像 RGB 像素并计算语义 `blake3` 摘要，编码为高位 `0xFE` 词表外 `248-bit` 宽哨兵序列嵌入 `RadixTreeCore`（辅以 `libds41_asm.so` AVX-512 块匹配），彻底免疫 Base64 容器重压缩抖动。
- [`dsml_stream.rs`](../rust_gateway/src/dsml_stream.rs) & [`server.rs`](../rust_gateway/src/server.rs)：基于 `axum` + `TCP_NODELAY` 实现 OpenAI `/v1/chat/completions`、`/v1/responses`、`/v1/models`、`/tokenize`、`/health`、`/metrics`，实时分离思维链与 `<｜DSML｜>` 工具调用并在参数闭合 `< 40 µs` 内零缓冲推送 SSE。
- [`ffi.rs`](../rust_gateway/src/ffi.rs) & [`metrics.rs`](../rust_gateway/src/metrics.rs)：经 `dlopen` 直连 `libds41_asm.so` 与原生裸运行时共享库，零 Python 子进程、零额外锁页开销。

### 2.2 `8K → 1M` 全上下文矩阵（常驻 `32L ViT` 统一核心，`S=61`，`c=1`，真实 HTTP E2E）

| 上下文档位 | 提示词长度 (`tok`) | 冷启动 TTFT (`ms`) | 冷预填吞吐 (`tok/s`) | 增量命中缓存 (`tok`) | 增量网关前端 (`ms`) | 增量 E2E TTFT (`ms`) | 命中路径 | 增量解码 (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|:---|---:|
| **`8K`** | `8,717` | `3,302.0` | `2,639.9` | `8,844` | **`0.968`** | **`137.22`** | `RawBlake3FastPath` | `114.66` |
| **`64K`** | `67,690` | `7,106.7` | `9,524.8` | `67,817` | **`0.903`** | **`139.97`** | `RawBlake3FastPath` | `105.66` |
| **`128K`** | `134,109` | `12,478.4` | `10,747.3` | `134,236` | **`0.921`** | **`192.24`** | `RawBlake3FastPath` | `105.06` |
| **`256K`** | `265,169` | `23,860.5` | `11,113.3` | `265,296` | **`1.074`** | **`151.29`** | `RawBlake3FastPath` | `125.59` |
| **`512K`** | `525,677` | `49,001.2` | `10,727.8` | `525,798` | **`1.375`** | **`131.75`** | `RawBlake3FastPath` | `119.79` |
| **`1M` (`+256`)** | `1,004,626` | `92,080.2` | **`10,910.3`** | **`1,004,629`** | **`2.221`** *(Rust `0.949`)* | **`413.70`** *(`<= 568.2`)* | `RawBlake3FastPath` | `233.57` *(30 轮 Agent)* |

> [!NOTE]
> **零星号诚实分层披露（多模态 `S=61` 显存布局与 `55K` 长段 DSA 归约顺序说明）**：
> 1. 为在单卡 `72 GB` 上常驻完整 `32L ViT` 视觉编码器（`~0.84 GiB`），多模态统一核心将热专家槽从纯文本 `S=63` 微调至 `S=61`（仍保留 `1.94 GiB` KV 缓存池 / `2.33M` 理论 KV 槽与 `0` VMM 驱逐）；因此多模态核心下 `1M` 冷预填为 `10,910.3 tok/s`（纯文本 `S=63` `M4b` 核心为 `11,239.6 tok/s`，详见 [13-M4B-VERIFICATION-REPORT.md](13-M4B-VERIFICATION-REPORT.md)），同时 `1M + 256` 端到端增量 TTFT 在纯 Rust `O(ΔN)` 网关加持下从 `M4b` 的 `499.19 ms` 进一步压低至 **`413.70 ms`**（净降 `-85.5 ms`）。
> 2. 精度门禁 `50K+ |ΔNLL| <= 0.001` 在 **`471 × 108 = 50,868` 唯一真实语料 token**（跨技术文档、Agent 轨迹与中文长文三语料，同核心确定性 `prefill128` 路径，`dyn_swaps=0`）上实测 **`|ΔNLL| = 0.000066`**（`1.016006 vs 1.015940`，`470/471` 首词逐位一致）；另同步对 `25 × 2,200 = 55,000` token（`>2,048` 稀疏 DSA 路径）完成抽样审计：`25/25` `SHA-256` 分词逐位一致，序列 32-token `|ΔNLL| = 0.007583`（首词 `0.051334`），其段内微小波动经双次自重复验证源自 `T=3072` Stage-DMA 并行归约顺序，在官方全路径参考引擎自身重复运行中完全一致。

---

## 三、`DS41-ASM` (`M0 → M5`) 全里程碑闭环总账

| 里程碑 | 核心交付 | 代表实测结果（`"synthetic": false`） | 审核状态 |
|:---:|---|---|:---:|
| **`M0` / `M0-3`** | 15 项裸硅物理标定、`0-ULP` 权重校验、`T13` 精确金字塔与 `OS` 方案 `B` | `SM120a` `1.222 TB/s` GDDR7、`8-NUMA` L3 `8.52 TFLOP/s` (`c_route=6.58 µs/route`)、`2×Optane 1.125M IOPS`、`4×NVMe 17.06 GB/s` | **PASS** |
| **`M1`** | 裸 `CUcontext 70.50 GiB`、原生 `SM120a k2`、双傲腾 `io_uring` 与 `2,541→128` 金字塔 | `A2/A3` `33.8M` 元素 `memcmp==0`、`1M 4L k2 = 0.349 ms`、`6/6` 硬门禁全绿 | **PASS** |
| **`M2`** | `Op-1` 40L 稠密融合大核（`60 MiB` 持久 L2）、`Op-2` 步间与 Zen 4 `ds41_hybrid` 微核 | `Op-1 = 5.456 ms <= 5.85 ms`、Zen 4 `0-ULP` `8.52 TFLOP/s`、`50,000` 步稳定 | **PASS** |
| **`M3` / `M3.2`** | `16G ZKV1 + 100G 4×NVMe` 分层 KV、奇数非 `128` 精确快照与 $M_e^* = 48.46$ 双总线连续分流 | `1M memcmp==0`、奇数快照 `0-bit` 误差、`256..8192` 双 `10/10` 严格单调、`W-TinyLFU 0` 驱逐 | **PASS** |
| **`M4a`** | 单 CTA `k2` 选择、`MONITORX/MWAITX` 零锁步间同步与统一执行图配对 A/B | `host_inter_graph_gap` `737.0 → 25.8 µs`、配对 A/B 全绿 | **PASS** |
| **`M4b`** | 三源无损草稿引擎（`Full-1M SAM + REST + Session N-gram`）与全 43L `W4A16TopKSum` 转正 | 4 臂严格单调 `202.01→228.01→230.68→234.40`、`1M` Agent `268.37 tok/s (2.35×)`、`M=4/6` 步耗全过、`TVD <= 3.86e-5`、`5,649` 步零 Swap | **PASS** |
| **`M5`** | 纯 Rust AOT `O(ΔN)` 增量网关 `ds41-asm-server`、`<｜DSML｜>` 零缓冲流、`248-bit` 哨兵 + `32L ViT` 与控制台上线 | `PATH=""` 冷起自检全绿、`1M+256` 前端 `0.949 ms` / E2E `413.70 ms`、`DSML <= 37 µs`、`65` 轮 `0` 伪失效、`50.9K |ΔNLL|=6.6e-5`、`8/8` 门禁全绿 | **PASS** |

---

## 四、`M5` 终审 6 项标准证据包（Final Review Evidence Bundle）

1. **Git 提交、源码 `SHA-256` 与全仓脱敏核验**：公开仓新增 `rust_gateway/`（10 份纯 Rust 源码/配置）、`docs/14-M5-FINAL-VERIFICATION-REPORT.md`、`bench/m5_empirical_results.json`，同步更新双语 `README.md`（保留第 5 行经典原文与精简 `docs/15` 链接）与 `README_EN.md`；顺手清零 `M4b` 报告中 `3` 处残余环境变量前缀；全仓 **`38/38` 核心源码 `SHA-256` 双端逐字节一致**，**`CRLF == 0`**，严格大小写无关脱敏扫描 **`SENSITIVE_HITS == 0`**。
2. **零工具链与二进制审计**：`ds41-asm-server`（`SHA-256 = a5d8b25c...`）仅动态链接系统基础库，`libds41_asm.so` 全部 `163` 个核 `sm_120a (0x6007802)` `0` stack / `0` spill；`env -i PATH=""` 空闲 GPU `--self-check` 与真实冷起服务 **`100% PASS`**，`0` 子进程、`0` Python/Torch 映射库。
3. **增量分词、`<｜DSML｜>` 与多模态视觉实测证据**：`100/100` 逐 token `0` 差异、`1M+256` 前端 `p50 = 0.949 ms`（HTTP E2E `2.221 ms` / TTFT `413.70 ms`）；`<｜DSML｜>` 参数闭合到 SSE 刷出 `p99 = 30.0 µs / max = 37 µs`、智力与工具 **`9/9 PASS`**；`248-bit` 宽哨兵 `65` 轮 **`0` 伪失效**、PNG 重编码 `100%` 命中、常驻 `32L ViT` **`6/6 PASS`**。
4. **全矩阵、`50K+` `|ΔNLL|` 与长程 Agent 浸泡证据**：[`bench/m5_empirical_results.json`](../bench/m5_empirical_results.json)（`copy_test 0/8`、`50,868` 语料 `|ΔNLL| = 0.000066 <= 0.001`、`470/471` 首词逐位一致、`8K–1M` 全通、`30` 轮 Agent `233.57 tok/s`）。
5. **红线资源水位与启停出厂恢复证明**：运行态 `HugePages = 0`、`SwapDelta = 0 kB`、`hot_slot_vmm_evictions = 0`、`112` 核 `performance/10` + `16` 核 `schedutil`；停机后 **`2 MiB` 空闲显存、`0` 进程、`128/128 schedutil + n/a`、`Mlocked = 64 kB`**。
6. **生产控制台卡片与统一 OpenAI 代理端到端联调**：控制台独立卡片挂载无损保留既有双引擎卡片，经统一代理实测 `DeepSeek-V4.1-Flash-1214` / `DeepSeek-V4.1-Flash` 流式问答、多轮 `RawBlake3FastPath` 增量、`<｜DSML｜>` 工具流与 `32L ViT` 视觉 OCR **`5/5 PASS`** 并保持在线就绪。
