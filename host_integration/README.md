# DS41-ASM Host Graph Capture & C-ABI Runtime Backend (`host_integration/`)

本目录包含将 `DS41-ASM` 底层 `SM120a` PTX/CUDA 算子库（`libds41_asm.so` 及独立 `.sm_120a.cubin`）与 Zen 4 `AVX-512` `0-ULP` 微核完整挂载进静态 CUDA Graph 导出链路（51 图 `m5_vl_core` / 46 图 `m4b_unified_core`）及进程内 C-ABI 运行时后端（`libds41_rt_backend.so`）的全套源码、补丁与脚本。

---

## 一、目录组成

| 子目录 / 文件 | 说明 |
|---|---|
| `crates/ds41-rt-backend/` | 编译生成 **`libds41_rt_backend.so`**：实现 `include/ds41_asm_abi.h` 第 10 节 `ds41_rt_*` C-ABI，将纯 Rust AOT 网关 `ds41-asm-server` 直连至静态 CUDA Graph 运行时与 8-NUMA CPU 引擎（零 HTTP 二跳、零运行期 Python/Torch） |
| `crates/xflare-cpu/` | 链接 `libds41_asm.so`（`engine_zen4.cpp` `0-ULP` 微核 + `rest_dual_corpus.cpp`）的 8-NUMA 主机引擎：含 `cuStreamWriteValue32_v2` 零 `CE0` 争抢动态换槽（`swap.rs`）、`MONITORX/MWAITX` 零轮询唤醒与双槽宽度提示（`sam.rs`）、`19:10` 独享/SMT 核权重（`lib.rs`）及 `0-ULP` `s2b` 专家池打包器（`src/bin/xflare_pack.rs`） |
| `crates/xflare-runtime/` | 独立过渡宿主二进制 `xflare-serve`（用于复现 `M4a / M4b` 对照测试） |
| `csrc/hybrid_moe/xflare_hybrid_ops.cu` | `SM120a` PyTorch 自定义算子扩展（`torch.ops.xflare.ds41_*`），在 `torch.compile` / `CUDAGraph` 捕获期将 `K2`、`K3`、`K6`、`Op-2A / 128-CTA Op-2B / Op-2C`、`1-CTA decode_validate_1row` 与 `Full-1M GPU SAM` 注入执行图 |
| `python/sitecustomize.py` & `python/xflare_recipes/` | 导图配方与图内融合钩子（`m4a_op2_hooks.py`、`deepseek41.py`、`hybrid_moe.py`、`layer_major.py`、`ops.py`、`recall.py`）：替换旧 `DSAFusedIndexerKernel`、开启全 43 层确定性 `W4A16TopKSumKernel`、步间 `Op-2A/2B/2C` 融合及 `K6` 三源草稿 |
| `tools/t06a_sm120_tp1_spike.py` | 单卡 `SM120a` 统一 CUDA Graph Core 离线导出入口 |
| `patches/helios-ds41-asm.patch` | 针对上游 `NVIDIA/hyperflare-inference`（固定提交 `e6ec8ebc0601c218cd01148a430903c5cbec4835`）`helios/` 的完整统一补丁：含 `ds41_m4a_ffi.rs`、`cuStreamWriteValue32` 步间零轮询等待、启动期自动热加载 `{k2,k3,k6}_*.sm_120a.cubin`、`rounds.rs` `1×M*` 动态宽度门控及 HF safetensors 零拷贝 Engram 直读 |
| `profiles/ds41-1214-40l-hot-seed.json` | 预标定的 40 层 `384` 专家初始热槽分布种子 |
| `scripts/` | 一键拉取上游环境、全量编译、`s2b` 专家池打包、`m5_vl_core` / `m4b_unified_core` 导图、OS 方案 B 调优与 `env -i PATH=""` 服务启动脚本 |

---

## 二、从零到跑满完整性能：4 步端到端复现流程

> 若目标机器（例如已有 `hyperflare-inference` + `hyperflare-recipes` + `b12x` 环境的节点）已配好 Python 导图虚拟环境，可跳过第 1 步，直接激活现有环境并在第 2 步指定 `HYPERFLARE_INFERENCE_DIR=/path/to/hyperflare-inference`（对应上游提交 `e6ec8ebc0601c218cd01148a430903c5cbec4835`）。

### 第 1 步：准备固定版本上游导图依赖（仅首次导图需要，运行期无需 Python）

```bash
bash host_integration/scripts/setup_upstream_env.sh
source .upstream_env/env.sh
```

### 第 2 步：一键编译 `libds41_asm.so`、`.sm_120a.cubin`、`libds41_rt_backend.so` 与 `ds41-asm-server`

```bash
bash host_integration/scripts/build_backend.sh
```

该脚本会自动完成：
1. 编译 `build/libds41_asm.so` 及 `build/{k2_fp4_mla_stream_topk,k3_invrope_woa_wob_post,k6_tridraft_funnel_specinfer}.sm_120a.cubin`；
2. 将上游 `helios/` 暂存至 `host_integration/helios/` 并自动打上 `patches/helios-ds41-asm.patch`；
3. 编译 `host_integration/target/release/{libds41_rt_backend.so,xflare_pack,xflare-serve}` 与 `rust_gateway/target/release/ds41-asm-server`。

### 第 3 步：生成 `0-ULP` `XFW2-s2b` 冷专家池并导出完整 CUDA Graph Core

```bash
# 3.1 打包 0-ULP XFW2-s2b 冷专家池（多盘 NVMe 可用逗号分隔 DS41_OUT_DIRS=/mnt/nvme0/s2b,/mnt/nvme1/s2b,...）
#     若已有旧版 XFW 专家池，也可传 DS41_FROM_XFW_POOL=/path/to/old_pool/manifest.json 秒级无损转换
DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash DS41_OUT_DIRS=/path/to/pools/DeepSeek-V4.1-Flash-s2b   bash host_integration/scripts/pack_s2b_experts.sh

# 3.2 导出 51 图全功能多模态核心 m5_vl_core（S=61 + 常驻 32L ViT + K2/K3/K6 + Op-2A/2B/2C + 43L TopKSum）
#     （若需纯文本 S=63 46 图核心，改跑 export_m4b_unified_core.sh）
DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash DS41_EXPORT_DIR=/path/to/cores/m5_vl_core   bash host_integration/scripts/export_m5_vl_core.sh
```

### 第 4 步：`env -i PATH=""` 纯原生启动 `ds41-asm-server`（`:8000`）

> **跨机型核拓扑提醒**：若目标机器并非 `2×32C (128T) 8-NUMA`，启动前请参照 [`docs/15-PORTING-AND-HARDWARE-RECALIBRATION.md`](../docs/15-PORTING-AND-HARDWARE-RECALIBRATION.md) 设置 `DS41_LANES_PER_NODE`、`DS41_ENGRAM_PIN_BASE`、`DS41_COMPUTE_CPU_LIST` 与 `DS41_IO_CPU_LIST`。

```bash
DS41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash DS41_CORE=/path/to/cores/m5_vl_core DS41_POOL=/path/to/pools/DeepSeek-V4.1-Flash-s2b/manifest.json PORT=8000   bash host_integration/scripts/run_ds41_asm_server.sh
```

启动日志中出现以下三行即确认 `K2 / K3 / K6` 独立 `SM120a` cubin 已全部热加载入图生效：
```text
[ds41-asm] Hot-loaded updated sm_120a K2 cubin from .../k2_fp4_mla_stream_topk.sm_120a.cubin
[ds41-asm] Hot-loaded updated sm_120a K3 cubin from .../k3_invrope_woa_wob_post.sm_120a.cubin
[ds41-asm] Hot-loaded updated sm_120a K6 cubin from .../k6_tridraft_funnel_specinfer.sm_120a.cubin
```
