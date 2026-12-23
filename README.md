# DS41-ASM

**DS41-ASM**（*DeepSeek-V4.1-Flash Assembly & Bare-Metal Hybrid Inference Engine*）是面向 **单卡 NVIDIA Blackwell 工作站 GPU（`SM120a`）+ 多通道 Zen 4 `AVX-512` NUMA 主机内存 + 双级 NVMe（Optane + PCIe 5.0 SSD）** 专器专铸的汇编/PTX 级混合裸硅推理引擎研发规划仓——核心定位为 **“把多并发闲置张量吞吐转化为极致单流速度的超级单发（`c=1`）引擎”**。

> **当前仓库阶段**：**`架构与汇编级研发规划（v2 · 物理屋顶实测校准版，Planning Only）`**  
> 本仓库当前仅发布经权重分片头、官方 DeepInfer 源码及单卡真机实测交叉校准后的系统架构、物理屋顶账本（Roofline Ledger）、`890 B/tok` FP4 KV 精度规范、`SM120a` PTX / `Zen 4` AVX-512 内核设计、**`c=4 → c=1` 超级单发宽树转化架构** 以及无日历排期的里程碑验证门禁（`M0 → M5`），暂不包含引擎实现源码。

## 文档导航

- **[01 · 物理屋顶账本、固定常驻零回填显存图谱与 8-NUMA 内存预算](docs/01-ROOFLINE-AND-MEMORY-MAP.md)**
- **[02 · 官方 DeepInfer `890 B/tok` FP4 KV 布局与批不变双档精度规范](docs/02-DEEPINFER-FP4-KV-AND-PRECISION.md)**
- **[03 · `SM120a` CuTe/PTX 内核、`Zen 4` 动态物理核/SMT 微核与流式 `Stage-DMA`](docs/03-SM120-PTX-AND-ZEN4-KERNELS.md)**
- **[04 · 超级单发引擎（`c=4 → c=1` 宽树转化）、条件单图闭环与双 `io_uring` 直通存储](docs/04-CONDITIONAL-GRAPH-AND-STORAGE.md)**
- **[05 · 里程碑推进路线（`M0 → M5`）与 Fail-Closed 双档验证门禁](docs/05-ROADMAP-AND-VERIFICATION-GATES.md)**

---

## 一、设计总纲（Zero-Framework · Super-Single-Stream · 100% DeepInfer Parity）

1. **零通用框架包袱（`0` Python · `0` PyTorch/LibTorch）**  
   彻底剥离 Python 解释器、PyTorch 缓存分配器与通用推理框架调度层，仅由两大原生编译产物构成：
   - **`libds41_asm.so`**：`C++20` + `CUDA Driver API` + `CuTe / PTX (sm_120a)` + `Zen 4 AVX-512 (F/BW/VL/VBMI/BF16)` 裸硅执行核心；
   - **`ds41-asm-server`**：纯 `Rust` 异步网关（`Tokio + Hyper` `TCP_NODELAY` 零缓冲 SSE），静态直链官方 Rust 版 `deepseek-recipe-encoding` / `deepseek-recipe-image`（并以模型随附 Python `encoding/test_encoding.py` 为强制对拍黄金集）。

2. **超级单发引擎（Super Single-Stream：把 `c=4` 闲置批吞吐转化为 `c=1` 单流极速）**  
   在单卡 `c=1` 常规线性投机（`M = 6..8`）下，主模型非路由权重（`7.93 GiB`）与 `lm_head` 完全卡在显存读带宽上，**超过 75% 的 Tensor Core 算力在空转**；而 `c=4`（`M = 32`）之所以聚合吞吐翻倍，本质是摊薄了固定权重读取。`DS41-ASM` 直接利用官方 `DFlash`（`DSpark`）内置但尚未被单流充分利用的 **`ConfidenceHead` + `Rank-256 MarkovHead` 因子图结构**，在不增加任何草稿 Transformer 层调用的前提下，将 `c=4` 的批宽度（`M = 16..28`）转化为单流速度：
   - **机制 A（零层马尔可夫动态规划宽树 `M = 8..28`）**：1 次 3 层 `DFlash` 前向一次性产出全块一元分数 $u_1 \dots u_B$，随后在 `< 0.18 ms` 内基于预训练 `ConfidenceHead` 存活率在二元转移图 $u_i(v) + M(d_{i-1}, v)$ 上动态生成期望接受长度最大的候选树；同源语义分支共享 **100% 相同前缀 KV（仅读 1 次 `Top-512` 页）** 且高度重合 MoE 路由专家（命中同一冷专家的多分支 token 在 Zen 4 `ZMM` 寄存器内零额外 DDR5 读带宽复用！）；
   - **机制 B（DFlash 编辑前缀 ⊕ 设备端 SAM 链式嫁接，冲破 `8 tok/step` 硬上限）**：同一 `M = 24..28` 验证批内，前段槽位承载 DFlash 马尔可夫树（覆盖新词/改写），后段槽位直接将设备端 `64K SAM` 匹配到的 `12~16` token 长后缀嫁接在根节点及高置信编辑叶节点之后，单步最高可一次性验证通过 **`15~22` 个 token**；
   - **机制 C（共享前缀内部分叉 `Shared-Prefix Fork`）**：面向单用户多工具并发调用（`<｜DSML｜>` 多函数参数生成）与 `Best-of-4` 并行推理，在引擎内部以 `1×` 前缀 KV 读取代价并发解码 4 条子轨迹。

3. **100% 对齐官方 DeepInfer 算术与 `890 B/tok` 混合 FP4 KV 语义**  
   - **主压缩 KV（`V41_FP4_FORMAT`）**：`512` 维 `E2M1`（`256 B`，`bf16_elements = 0`）+ 每 `16` 通道 `1` 个 `E4M3` Scale（`32 B`）= **`288 B / record`**，严格执行 **`A2` 先量化 `E4M3` Scale 再乘 `1.0f / float(sf)` 精确倒数 + `RNE` 偶数舍入**；
   - **稀疏索引器 `K`（`FP4_INDEX_KV_FORMAT`）**：`128` 维 `E2M1`（`64 B`）+ 每 `32` 通道 `UE8M0`（`4 B`）= **`68 B / record`**（`A3` 单次 `RNE`）；
   - **局部滑窗状态环（`V41_FORMAT` SWA `StateBlock`）**：固定滚动窗口采用 `MXFP8`（`528 B/tok`，`A1/A7` `448 = 1.75 × 2^8` 精确指数上取整）；
   - **全局显存 KV 仅 `890 B / token`**：仅 `L2, L8, L14`（`c=2`）与 `L20`（`c=1`）共 4 个源层占用全局页池，每 `128-token` 页恒为 **`113,920 B`（`890 B/tok`，`1,048,576` tokens = `0.869 GiB`）**，辅以 **`FP32-mid` Split-K** 读核与 **批不变（Batch-Invariant）固定归约核**。

---

## 二、基准硬件平台与物理校准性能目标

### 2.1 目标单卡混合基准平台（实测核定规格）
- **GPU**：1 × NVIDIA RTX PRO 5000 Blackwell `72 GB GDDR7`（架构 `SM120a`，`110 SM`，**`96 MB L2`**，`384-bit` @ 28 Gbps 峰值带宽 **`1.344 TB/s`** / 可持续有效带宽 `1.15–1.22 TB/s`，ECC 开启可用显存 **`71.69 GiB`**，`300W` TDP，`MXFP8×MXFP4` 稠密峰值 `~516 TFLOPS` / `FP4×FP4` 峰值 `~1,032 TFLOPS`）
- **CPU 与内存**：2 × AMD EPYC 9334（`64` 物理核 / `128` 线程，`8-NUMA NPS4` 每路 4 CCD，`24` 通道 DDR5-4800，OS 可见内存 **`377 GiB`**，64 物理核冷读实测 **`514 GB/s`**）
- **总线与双层 NVMe 存储**：`PCIe 5.0 x16`（锁页大页持续 H2D DMA **`57.2 GB/s`**）+ 2 × Intel Optane P5800X 400 GB（原位只读挂载 `L1/L14` Engram 权重，**`5.72 GiB` Scale 表常驻主机内存使傲腾 IOPS 减半**）+ 4 × PCIe 5.0 NVMe SSD 1 TB（条带化 `s2b` 权重池与 `100 GiB` 三级 KV 池）

### 2.2 核心性能目标表（经分片字节、算力屋顶与现役实测校准）

| 评测维度 | 通用框架插件水准 | 现役静态图混合引擎 (`v0.6.0`) | **`DS41-ASM` 校准后目标** | 物理依据与核心突破机制 |
|---|---:|---:|---:|---|
| **`64K` 真冷 Prefill** | `10.8K – 11.5K` | `11,219 – 11,911` | **`12,200 – 13,200 tok/s`** | YoCo 仅算 `L0..19+L20_kv` (`~17.5 GFLOP/t`) + `S=64` + 零 Python |
| **`128K – 512K` 真冷 Prefill** | `11.0K – 11.8K` | `11,420 – 12,015` | **`13,000 – 14,200 tok/s`** | **`128K` 单块 Layer-Major** 冷专家 PCIe 搬运频次减半 + `s2b` 直传 |
| **`1M` 真冷 Prefill** | `10.2K – 11.0K` | `10,717 – 10,942` | **`11,800 – 13,000 tok/s`** | `K2` `m16n8k64` `FP4×FP4` 流式分块打分 + 核内融合在线 `Top-512` |
| **`c=1` 线性步耗时 (`M=6` 基线)** | `22.95 – 24.20 ms` | `23.70 – 24.45 ms` | **`20.50 – 22.20 ms`** | 理论下限 `18.5–20.5ms`；PTX 融合 + `S=64` 永久槽 + `MONITORX` 信箱 |
| **`c=1` 超级单发宽树步 (`M=20..28`)** | *(不支持)* | *(不支持)* | **`23.80 – 25.80 ms`** | 同源树共享 `1×` 前缀 KV + 专家高重合 + Zen 4 `ZMM` 寄存器多行复用 |
| **`c=1` 开放散文 (`zh / en`)** | `100–125 tok/s` | `105 – 120 tok/s` | **`145 – 175 tok/s`** | `ConfidenceHead` 引导 `M=20..24` 零层马尔可夫树 ($\mathbb{E}[\tau]: 2.7 \to 4.1$) |
| **`c=1` 新写代码 / 数学推理** | `185–210 tok/s` | `130 – 160 tok/s` | **`225 – 285 tok/s`** | 马尔可夫主干分叉保护 + 尾端自动嫁接 `SAM` 局部片段 |
| **`c=1` 代码改写 / JSON / Agent 单流** | `215–305 tok/s` | `161 – 177 tok/s` | **`320 – 520+ tok/s`** | **DFlash 编辑前缀 ⊕ 嫁接 `16-tok` 设备端 `SAM` 链**（冲破 8 词上限） |
| **`c=1` `950K / 1M` 超长文 Decode** | `110 – 126 tok/s` | `107 – 115 tok/s` | **`125 – 148 tok/s`** | 宽树摊薄 `0.14 ms` Indexer 全扫与固定权重延迟 + `FP32-mid` Split-K |
| **`c=4` 并发 / 单请求 `Fork-4` 并行** | `240 / 395 tok/s` | `184 – 212 tok/s` | **`255–285 / 395–445 tok/s`** | 动态弹性 `64↔112` 核微核 + 共享前缀 `1×` KV 读取多轨迹并发 |
| **常驻热槽 / 纯显存 FP4 KV / `VmLck`** | `54→68 / 1.05M / 23G` | `61 / 2.72M / ~20G` | **`S=64 永久槽 / 2.85M / <=22G`** | 分区 A+B 实占仅 `14.2 GiB`，**零弹性卸载、零 185ms 回填抖动** |

---

## 三、四层裸硅系统架构拓扑

```mermaid
flowchart TD
    subgraph L1["Layer 1: 纯 Rust 零 GIL 协议与多模态分词网关 (ds41-asm-server)"]
        R1["Tokio + Hyper TCP_NODELAY 零缓冲 SSE & Shared-Prefix Fork-4 多轨迹并发控制器"]
        R2["直链官方 Rust Crate: deepseek-recipe-encoding & deepseek-recipe-image (对拍 Python test_encoding)"]
        R3["248-bit 宽哨兵多模态前缀 Radix 页表 & 语法/JSON 约束掩码生成器"]
    end

    subgraph L2["Layer 2: C++20 裸硅控制面与条件单图引擎 (libds41_asm.so)"]
        C1["71.69 GiB 静态零碎片页表 (S=64 永久热槽 + 2.85M FP4 KV + 常驻 128K Layer-Major 工作区)"]
        C2["CUgraphConditionalHandle 单一闭环图 (DFlash + ConfidenceHead 马尔可夫宽树 + 设备端 SAM 嫁接)"]
        C3["W-TinyLFU + 域切换突发换槽器 (ds=4..12) & 12-Slab 7-NUMA 锁页流式 Stage-DMA 引擎"]
    end

    subgraph L3["Layer 3: SM120a + 8-NUMA Zen 4 异构双总线协同算子层"]
        G1["SM120a 核心算子族 (1.344 TB/s GDDR7, 96MB L2)<br/>K1: mHC+Norm+MXFP8 | K2: FP4-KV FlashMLA (FP32-mid) + m16n8k64 流式 Indexer Top-512<br/>K3a/b: InvRoPE+wo_a -> wo_b+mHC_post | K4: Router+高命中层可选溢流 | K5: m16n8k32 Grouped MoE (直解 s2b) | K6: 28x28 树合并+G16+SpecInfer"]
        P1["双路 EPYC 9334 8-NUMA 汇编微核 (514 GB/s 24ch DDR5)<br/>64 物理核 <-> 112 SMT 动态切换 + w13(80)/w2(72) s2b 4指令解码 + ZMM 多分支权重复用 (M=1..32)"]
    end

    subgraph L4["Layer 4: 内存驻留加速与双 NVMe 阵列 io_uring 直通层"]
        S1["5.72 GiB Engram Scale 常驻 THP 内存 + 2x Optane P5800X 4-Ring READ_FIXED (单次 4K I/O, IOPS 减半)"]
        S2["16 GiB NUMA DDR5 ZKV1 压缩缓存 + 4x PCIe 5.0 NVMe 100 GiB O_DIRECT CLOCK 三级 FP4 KV 池"]
    end

    R1 --> R2 --> R3 --> C2
    C1 --> C2
    C3 --> G1
    C2 --> G1
    G1 <-->|"MONITORX/MWAITX <1.2us 零系统调用信箱"| P1
    C2 --> S1
    C1 <--> S2
```

---

## 四、未来实现期目标仓库目录规划

```text
DS41-ASM/
├── CMakeLists.txt                       # 编译 libds41_asm.so (CUDA sm_120a + C++20 Zen 4 AVX-512)
├── Cargo.toml                           # 编译 ds41-asm-server (直链官方 deepseek-recipe crates)
├── tools/
│   └── roofline_and_tree_sim.py         # M0 离线屋顶核算器 + 真实路由轨迹 M=1..32 专家重合度与树接受率回放器
├── include/
│   └── ds41_asm_abi.h                   # 极简零拷贝 C ABI (引擎初始化 / 单流宽树 & Fork-4 请求环 / 遥测快照)
├── csrc/
│   ├── vram_layout.cpp                  # cuMemGetInfo 实测定容 + S=64 永久热槽 / 2.85M KV / 128K 工作区静态分区
│   ├── weights_loader.cpp               # safetensors mmap + w13(80)/w2(72) s2b 编码 + embed & Engram-Scale 驻主机
│   ├── kv_topology_manager.cpp          # CED + CSA2 890 B/tok FP4 分页池 + 40层 SWA StateBlock / Bounded Replay
│   ├── engine_zen4.cpp                  # 8-NUMA 64<->112 动态核 AVX-512 微核 (M=1..32 同专家多分支寄存器复用)
│   ├── mailbox_stage_dma.cpp            # MONITORX 信箱 + W-TinyLFU 换槽 + 64 物理核预填重排 & 12-Slab 57GB/s DMA
│   ├── graph_driver.cpp                 # CUgraphConditionalHandle 单图闭环编排
│   ├── optane_engram_uring.cpp          # RAM Scale 查表 + 双傲腾 4-Ring io_uring READ_FIXED 单扇区直读
│   └── tiered_kvstore_uring.cpp         # DDR5 ZKV1 + 4xNVMe io_uring 100 GiB 三级 FP4 KV 卸载引擎
├── kernels_sm120/
│   ├── k1_mhc_norm_mxfp8.cu             # mHC 寄存器 20 轮 Sinkhorn + RMSNorm + A7 MXFP8 量化
│   ├── k2_fp4_mla_stream_topk.cu        # A2/A3 写核 + m16n8k64 FP4xFP4 流式分块打分融合 Top-512 + FP32-mid 读核
│   ├── k3_invrope_woa_wob_post.cu       # FP64->FP32 1M InvRoPE + FP8 wo_a + 独立核 wo_b + mHC_post
│   ├── k4_router_dispatch.cu            # sqrtsoftplus Top-6 + 批不变排序 + 高命中层受控溢流开关
│   ├── k5_grouped_moe_m16n8k32_s2b.cu   # CuTe SM120a m16n8k32 MXFP8xMXFP4 分组 GEMM (寄存器直解 s2b)
│   └── k6_super_single_tree_epilogue.cu # 设备端 64K SAM + ConfidenceHead 马尔可夫树 DP + 28x28 掩码合并 + SpecInfer
├── rust_gateway/                        # Tokio HTTP/SSE 网关 + 官方分词/DSML 工具流 + Shared-Prefix Fork-4 + ViT
└── tests/                               # 纯 GPU 批不变逐位对拍 + 混合模式统计门禁 + Python encoding 黄金对拍
```

---

## 五、开源许可

本项目采用 [Apache-2.0 License](LICENSE) 开源。
