# DS41-ASM

**DS41-ASM**（*DeepSeek-V4.1-Flash Assembly & Bare-Metal Hybrid Inference Engine*）是面向 **单卡 NVIDIA Blackwell 工作站 GPU（`SM120a`）+ 多通道 Zen 4 `AVX-512` NUMA 主机内存 + 双级 NVMe（Optane + PCIe 5.0 SSD）** 专器专铸的汇编/PTX 级混合裸硅推理引擎研发规划仓。

> **当前仓库阶段**：**`Phase 0 · 架构与汇编级研发规划定稿（Planning Only）`**  
> 本仓库当前仅发布完整系统架构、物理屋顶账本（Roofline Ledger）、官方 DeepInfer `890 B/tok` FP4 KV 精度对齐规范、`SM120a` PTX / `Zen 4` AVX-512 内核设计以及六阶段门禁路线图，暂不包含引擎实现源码。

## 文档导航

- **[01 · 物理屋顶账本与 `cuMemMap` VMM / 8-NUMA 内存图谱](docs/01-ROOFLINE-AND-MEMORY-MAP.md)**
- **[02 · 官方 DeepInfer `890 B/tok` FP4 KV 布局与 `0-ULP` 精度对齐规范](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md)**
- **[03 · `SM120a` CuTe/PTX 融合核、`Zen 4` 微内核、错峰 DMA 与双总线反向溢流](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md)**
- **[04 · CUDA 13 原生条件单图闭环投机（DSpark / SAM / Y-Tree / G16）与双 `io_uring` 直通存储](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md)**
- **[05 · 六阶段（`P0 → P5`）研发施工路线图与 Fail-Closed 验证门禁](docs/05-ROADMAP-AND-VERIFICATION-GATES.md)**

---

## 一、设计总纲（Zero-Framework · Silicon-First · 100% DeepInfer Parity）

1. **零通用框架包袱（`0` Python · `0` PyTorch/LibTorch）**  
   彻底剥离 Python 解释器、PyTorch 缓存分配器与通用推理框架调度层，仅由两大原生编译产物构成：
   - **`libds41_asm.so`**：`C++20` + `CUDA 13 Driver API (cuMemMap)` + `CuTe / PTX (sm_120a)` + `Zen 4 AVX-512 (F/BW/VL/VBMI/BF16)` 裸硅执行核心；
   - **`ds41-asm-server`**：纯 `Rust` 异步网关（`Tokio + Hyper` `TCP_NODELAY` 零缓冲 SSE），直接静态链接官方 Rust 版 `deepseek-recipe-encoding` 与 `deepseek-recipe-image`，原生实现分词、`<think>` 思考流、`<｜DSML｜>` 工具调用解析与多模态图像预处理逐字节一致。

2. **100% 对齐官方 DeepInfer 算术与 FP4 KV 语义**  
   - **主 KV 池（`V41_FP4_FORMAT`）**：`512` 维 `E2M1`（`256 B`）+ 每 `16` 通道 `1` 个 `E4M3` 缩放因子（`32 B`）= **`288 B / record`**，严格遵循 **`A2` 先量化 `E4M3` Scale 再取 `FP32` 精确倒数乘法 + `RNE` 偶数舍入**；
   - **稀疏索引器 `K` 池（`FP4_INDEX_KV_FORMAT`）**：`128` 维 `E2M1`（`64 B`）+ 每 `32` 通道 `UE8M0`（`4 B`）= **`68 B / record`**（`A3` 单次 `RNE` 量化）；
   - **局部滑窗状态环（`V41_FORMAT` SWA `StateBlock`）**：固定 `128 + 回退余量` 滚动窗口使用 `MXFP8`（`512 B E4M3 + 16 B UE8M0 = 528 B/tok`，`A1/A7` `448 = 1.75 × 2^8` 精确指数上取整），按活跃并发槽分配，不随 `1M` 上下文膨胀；
   - **全局显存 KV 压缩至 `890 B / token`**：依托 CED + CSA2 跨层共享拓扑（仅 `L2, L8, L14` [`c=2`] 与 `L20` [`c=1`] 持有全局主 KV 与 Indexer `K`），每 `128-token` 逻辑页仅 **`113,920 B`（`890 B/tok`，每 `1 GiB` 显存承载 `1.206M` tokens）**，与官方 DeepInfer 及 XFlare 原生 FP4 KV 精度完全一致；
   - **长上下文与采样无损**：`1M` YaRN / Inverse RoPE 采用 `FP64 → FP32` 预计算表；Split-K 注意力采用 **`FP32-mid`** 消除中间 `BF16` 二次截断；MoE 权重采用 `80` 块半行 `s2b` + `0xFF` 逃逸侧表 **`0-ULP` 无损压缩**；投机采样在全温度区间保持 **`TVD = 0.000000`**。

---

## 二、基准硬件平台与性能屋顶目标

### 2.1 目标单卡混合基准平台
- **GPU**：1 × NVIDIA RTX PRO 5000 Blackwell `72 GB GDDR7`（架构 `SM120a`，可用显存 `71.70 GiB`，`128 MiB` L2，可持续有效显存带宽 `1.18–1.25 TB/s`，`300W` 板级功耗上限）
- **CPU 与内存**：2 × AMD EPYC 9334（共 `64` 物理核 / `128` 线程，`8-NUMA NPS4` 拓扑，`24` 通道 `384 GiB DDR5-4800`，可持续 `AVX-512` 聚合读带宽 `480–540 GB/s`）
- **总线与双层 NVMe 存储**：`PCIe 5.0 x16`（单向持续 DMA `56.8–57.2 GB/s`）+ 2 × Intel Optane P5800X（承载 `188.8 GiB` `L1/L14` Engram 条件记忆表微秒级随机读）+ 4 × PCIe 5.0 NVMe SSD（承载条带化专家池与 `100 GiB` 二级 KV 卸载池）

### 2.2 核心性能目标对标（`DeepSeek-V4.1-Flash-1214`，`1M` 上下文，`100%` 官方精度）

| 评测维度 | 通用框架插件基线 | 静态图混合引擎现役水准 | **`DS41-ASM` 裸硅设计目标** | 核心物理突破机制 |
|---|---:|---:|---:|---|
| **`64K` 真冷 Prefill** | `6.2K – 6.8K` | `11.2K – 11.9K` | **`14,500 – 16,000 tok/s`** | 跨层错峰门控 DMA + GPU 寄存器直解 `s2b` + `S=68` 热槽 |
| **`128K – 512K` 真冷 Prefill** | `9.8K – 11.5K` | `11.4K – 12.0K` | **`15,200 – 16,800 tok/s`** | **`128K` 单块 Layer-Major (`S=61`)** 单 token PCIe 搬运税减半 |
| **`1M` 真冷 Prefill** | `8.9K – 10.8K` | `10.7K – 10.9K` | **`13,800 – 15,200 tok/s`** | `890 B/tok` FP4 主 KV + Higham 认证 `CSA2` 剪除 >95% 历史索引页 |
| **`c=1` 等效单步验证耗时 (`M=6`)** | `23.0 – 24.2 ms` | `~23.5 ms` | **`18.00 – 19.00 ms`** | `1.66 TB/s` 双总线热专家反向溢流 (`-2.3ms`) + PTX 融合核 (`-1.8ms`) |
| **`c=1` 5 域综合 Decode 均值** | `138 – 172 tok/s` | `115 – 141 tok/s` | **`198 – 222 tok/s`** | `75` 解码热槽 + CUDA 13 条件单图 `Y-Tree` / `SAM` / `G16` |
| **`c=1` 开放散文 (`zh / en`)** | `89 – 125 tok/s` | `105 – 120 tok/s` | **`125–138 / 145–160 tok/s`** | 单图内生零层 `Markov Y-Tree` 双分支树验证 |
| **`c=1` 代码 / 结构化 (`py / json`)** | `160 – 305 tok/s` | `130 – 177 tok/s` | **`225–255 / 335–390 tok/s`** | 条件节点 `IF_SAM` 零同步跳过 DSpark 直通 `M=9..16` 超块 |
| **`c=1` 真实多轮 Agent (`agent_bench`)** | `184 – 238 tok/s` | `113 – 177 tok/s` | **`255–295`（中位 `350–400`）** | `75` 热槽 + `1.31M` 显存 FP4 KV + `ZKV1/NVMe` 二级池秒级热恢复 |
| **`c=1` `950K / 1M` 超长文 Decode** | `91 – 125 tok/s` | `107 – 115 tok/s` | **`142 – 162 tok/s`** | `288 B` FP4 主 KV (`-45.5%` HBM 读流量) + `FP32-mid` Split-K + `CSA2` |
| **`c=4` 并发吞吐 (`decode / code_c4`)** | `227 – 400 tok/s` | `184 – 212 tok/s` | **`290–320 / 460–515 tok/s`** | `DECODE_M=24` + GDDR7/DDR5 双总线满载并联 |
| **冷启动 / `VmLck` / 纯显存 KV / 热槽** | `145s / ~23G / 1.05M / 54→68` | `31s / ~20G / 2.72M / 61` | **`< 28s / <= 22G / 1.31M–2.15M / 61→75`** | `cuMemMap` 2MiB 零碎片页表 + `embed_tokens` 驻主机 RAM |

---

## 三、四层裸硅系统架构拓扑

```mermaid
flowchart TD
    subgraph L1["Layer 1: 纯 Rust 零 GIL 协议与多模态分词网关 (ds41-asm-server)"]
        R1["Tokio + Hyper TCP_NODELAY 零缓冲 SSE (OpenAI Chat/Responses & Anthropic Messages)"]
        R2["直链官方 Rust Crate: deepseek-recipe-encoding & deepseek-recipe-image"]
        R3["64K 零等待后缀自动机 (SAM < 3 us) & 宽哨兵多模态前缀 Radix 页表"]
    end

    subgraph L2["Layer 2: C++20 裸硅控制面与 CUDA 13 条件单图引擎 (libds41_asm.so)"]
        C1["CUDA Driver cuMemMap 物理页表管理器 (2MiB 物理页: 预填 128K 工作区 <-> 解码 +14 弹性热槽 < 0.8ms 切换)"]
        C2["CUDA 13 Native Conditional Graph 单一闭环图 (IF_SAM 跳草稿 / IF_LMHEAD 认证粗筛)"]
        C3["W-TinyLFU + EMA Burst 异步换槽器 & 错峰门控 PCIe 5.0 双缓冲 DMA 状态机"]
    end

    subgraph L3["Layer 3: 1.66 TB/s 异构双总线动态并联算子层"]
        G1["SM120a 六大 CuTe/PTX 融合核 (1.18 TB/s GDDR7)<br/>K1: mHC+Norm+MXFP8 | K2: FP4-KV FlashMLA (FP32-mid)+CSA2 | K3: InvRoPE+wo_a/b+mHC_post<br/>K4: Router+双总线反向溢流 | K5: Grouped MXFP8xMXFP4 (寄存器直解 s2b) | K6: Y-Tree+G16+KV回滚"]
        P1["双路 EPYC 9334 8-NUMA NPS4 汇编微核 (0.48 TB/s 24ch DDR5)<br/>s2b 4指令解码 + 单源 vpermb + vdpbf16ps + DECODE_M=24 + GPU 热专家反向溢流代算"]
    end

    subgraph L4["Layer 4: 多级内存与双 NVMe 阵列全异步 io_uring 直通层"]
        S1["2x Optane P5800X: 4-Ring io_uring (READ_FIXED) + 16 空闲 SMT 核物理隔离 (L1 & L14 Engram)"]
        S2["NUMA DDR5 ZKV1 无损压缩缓存 + 4x PCIe 5.0 NVMe 100 GiB O_DIRECT CLOCK 二级 FP4 KV 池"]
    end

    R1 --> R2 --> R3 --> C2
    C1 --> C2
    C3 --> G1
    C2 --> G1
    G1 <-->|"MONITORX/MWAITX 零系统调用信箱 + 逐层 <3us 热专家反向溢流"| P1
    C2 --> S1
    C1 <--> S2
```

---

## 四、未来实现期目标仓库目录规划

完成本规划阶段评审后，工程实现期将严格按以下无 Python 运行时边界组织源码：

```text
DS41-ASM/
├── CMakeLists.txt                       # 编译 libds41_asm.so (CUDA 13 sm_120a + C++20 Zen 4 AVX-512)
├── Cargo.toml                           # 编译 ds41-asm-server (直链官方 deepseek-recipe crates)
├── include/
│   └── ds41_asm_abi.h                   # 极简零拷贝 C ABI (引擎初始化 / 请求环 / 遥测快照)
├── csrc/
│   ├── vmm_allocator.cpp                # cuMemCreate / cuMemMap 71.7G 零碎片物理页表管理
│   ├── weights_loader.cpp               # safetensors mmap + 80块半行 s2b (含 0xFF 侧表) + embed 驻主机
│   ├── kv_topology_manager.cpp          # CED + CSA2 890 B/tok FP4 分页池 + SWA FP8 StateBlock
│   ├── engine_zen4.cpp                  # 8-NUMA AVX-512 VBMI/BF16 微核 + DECODE_M=24 + 反向溢流代算
│   ├── mailbox_scheduler.cpp            # MONITORX 零系统调用信箱 + W-TinyLFU + 错峰门控 DMA
│   ├── graph_driver.cpp                 # CUDA 13 Conditional Graph 单图闭环编排
│   ├── optane_engram_uring.cpp          # 双傲腾 4-Ring io_uring READ_FIXED + 空闲 SMT 核隔离
│   └── tiered_kvstore_uring.cpp         # DDR5 ZKV1 + 4xNVMe io_uring 100 GiB 二级 FP4 KV 卸载引擎
├── kernels_sm120/
│   ├── k1_mhc_norm_mxfp8.cu             # mHC 寄存器内 20 轮 Sinkhorn + RMSNorm + A7 MXFP8 量化
│   ├── k2_fp4_flash_mla_csa2.cu         # A2 V41_FP4 / A3 Indexer 写核 + Higham CSA2 + FP32-mid Split-K 读核
│   ├── k3_invrope_woa_wob_post.cu       # FP64->FP32 1M InvRoPE + FP8 wo_a + wo_b + mHC_post
│   ├── k4_router_spill_shared.cu        # sqrtsoftplus Top-6 + GPU->CPU 反向溢流分派 + Shared Expert
│   ├── k5_grouped_moe_s2b.cu            # CuTe SM120a MXFP8xMXFP4 分组 GEMM (寄存器直解 s2b + SwiGLU)
│   └── k6_spec_ytree_g16_epilogue.cu    # SVD 草稿头 + <=12x12 Y-Tree 掩码合并 + G16 认证头 + 原地 KV 回滚
├── rust_gateway/                        # Tokio HTTP/SSE 网关 + 官方分词/DSML 工具流 + 32层 ViT 入口
└── tests/                               # P0-P5 DeepInfer 逐层对拍、1,702万中点检验、ASan/TSan 与 1M NIAH 门禁
```

---

## 五、开源许可

本项目采用 [Apache-2.0 License](LICENSE) 开源。
