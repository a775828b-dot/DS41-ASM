# 05 · 里程碑推进路线（`M0 → M5`）与 Fail-Closed 双档验证门禁

本文档规定 **`DS41-ASM`** 按能力闭环稳步推进的六大工程里程碑（**不预设硬性日历工期，坚持“过一关门禁、锁一关基线、再进下一关”**）。任何里程碑未 100% 通过本级精度与内存安全门禁前，绝不向下游推进。

---

## 一、五条全局工程与安全红线

1. **工作区物理隔离**：全程在独立目录研发测试，绝不修改同机任何现役推理仓库、虚拟环境或在线权重（原始 `safetensors` 与傲腾分片一律 `O_RDONLY` 只读访问）。
2. **内存与 Swap 硬约束**：严禁设置静态 `nr_hugepages`（维持 `HugePages_Total == 0`，全部采用 `2 MiB THP` 保证停机 `< 5 s` 内存/显存全清零）；实测锁页内存硬控 **`VmLck <= 22 GiB`**，运行期 **`Swap 增量 == 0 B`**。
3. **磁盘写入边界**：严禁向无 DRAM 缓存的系统盘写入高频日志、构建缓存或 KV 卸载池；大文件池严格跨 4 块 PCIe 5.0 NVMe 均衡条带化。
4. **可证伪屋顶与单因子消融纪律**：所有进入主线的机制（如 `ConfidenceHead` 马尔可夫宽树宽度、高命中层反向溢流、DMA 节流、动态 SMT 阈值）必须通过独立开关做配对单因子 A/B 实测；无净正向收益的子项一律默认关闭。
5. **公开仓库严格脱敏**：严禁在任何源码、脚本、配置、报告或 Git 历史中出现内网 IP、机器别名、用户名或密钥。

---

## 二、六大递进工程里程碑（`M0 → M5`）与双档 Fail-Closed 门禁

| 里程碑 | 核心工程交付物 | Fail-Closed 验收门禁（纯 GPU 批不变档 + 混合生产档） | 里程碑能力闭环标志 |
|:---:|---|---|---|
| **`M0`<br>脚本化屋顶校准、TileLang 真值提取与裸加载器** | 1. 编写 `tools/roofline_and_tree_sim.py`：在真实多域路由轨迹上离线回放 `S = 50..80` 命中率曲线、`M = 1..32` 同源树唯一专家数 $U_{\text{tree}}(M)$ 与 `DFlash` 树期望接受长度 $\mathbb{E}[\tau(M)]$；<br>2. 导出 DeepInfer `SM120` TileLang JIT 生成的 `store_kv_cache / load_paged_kv_cache` CUDA/PTX 源码与黄金张量；<br>3. 完成 `vram_layout.cpp`（`cuMemGetInfo` 实测定容：`S_base=64` 永久槽 + `2.85M` FP4 KV + `128K` 工作区）、`weights_loader.cpp`（`w13[80]`/`w2[72]` `s2b`、`embed_tokens` 锁页驻主机、`5.72 GiB` Engram Scale 常驻 THP）。 | - `15,360` 专家（含 `w1/w3` 与 `w2` `72` 块）CPU/GPU 双向解压 **`0-ULP` 逐位一致**；<br>- `1,702` 万个 `E2M1/E4M3` 舍入中点与 TileLang 导出核 **`memcmp == 0`**；<br>- 实测 `/proc/self/status` `VmLck <= 22 GiB`，冷加载全量权重速度达标且零 Swap。 | 物理屋顶曲线全部由实测参数驱动；`S=64 + 2.85M KV` 零碎片定容完成 |
| **`M1`<br>`SM120a` 批不变核心算子族与 40 层纯 C++ 裸前向** | 1. 完成批不变固定归约核 `K1`（mHC+Norm+MXFP8）、`K2`（`890 B/tok` FP4 MLA + `FP32-mid` Split-K + **`m16n8k64` `FP4×FP4` 流式分块打分融合在线 `Top-512`**）、`K3a/K3b`（InvRoPE+`wo_a` → `wo_b`+`mHC_post`）、`K5`（`m16n8k32` Grouped MoE）；<br>2. 完成 `optane_engram_uring.cpp`（内存 Scale + 双傲腾 `4-Ring READ_FIXED` 单次 4K I/O），跑通 40 层纯 C++ 前向。 | - **纯 GPU 批不变档**：同一 token 在 `M=1 / M=6 / M=28` 不同批大小下输出 logits **100% 逐位一致**；流式 `Top-512` 与全矩阵参考核 **`0 / 512` 误差**；<br>- **混合生产档**：`> 50K` tok 多域语料 **`|ΔNLL| <= 0.003`**、`copy_test c=1` `0/8`、`1M` NIAH `3/3 PASS`。 | 无 Python / 无 PyTorch 的 40 层 `1M` 上下文裸硅底座跑通 |
| **`M2`<br>`Zen 4` 动态 `64↔112` 微核、`MONITORX` 信箱与异步换槽** | 1. 完成 `engine_zen4.cpp`（`64` 物理核 ↔ `112` SMT 动态泊车切换 + 同冷专家多分支 `ZMM` 寄存器一次读权复用 `M_e = 1..16`）；<br>2. 完成 `MONITORX / MWAITX` `< 1.2 µs` 门铃信箱、`W-TinyLFU + 域切换突发换槽 (ds=4..12)`，并做高命中层反向溢流单因子 A/B。 | - `ASan + UBSan + TSan` 并发压测 **0 告警**；<br>- 信箱 `seq_no` 边界回绕与连续 `50,000` 次动态换槽 **`0` 超时 / `0` 中断**；<br>- 混合档单步 logits 相对 L2 误差 `< 1e-3`，首词 Top-1 一致率 `>= 99.5%`。 | 线性 `M=6` 单步压入 **`20.5 – 22.2 ms`**；宽树 `M=24` 步压入 **`23.8 – 25.8 ms`** |
| **`M3`<br>`128K` 单块 Layer-Major 流式 `Stage-DMA` 与三级 KV 池** | 1. 打通 `L0..L19`（`2048` 子块 + `L20` 源投影 + 末尾 `128` suffix）**`128K` 单块 Layer-Major 预填**：64 物理核 `vmovntdq` 并发预装 `12-Slab`（`6.73 GiB`）锁页池 + `ring2` `57.2 GB/s` 连续流式 H2D + `K5` 寄存器直解 `s2b`；<br>2. 接入 `tiered_kvstore_uring.cpp`（`16G ZKV1` + `100G` 4×NVMe `CLOCK` 池 + 末尾 `128` tok Bounded SWA Replay）及在线混跑 `Decode Protect` 分块降档。 | - `64K / 128K / 512K / 1M` 真冷预填 + NIAH **100% PASS**；<br>- 预填切回 Decode **零热槽回填停顿**（`S=64` 全程常驻）；<br>- `10 × 256K` 轮换驱逐落盘再经 Bounded SWA Replay 恢复续写，精度无损且零脏读。 | **`64K` 冷预填 `12.2–13.2K`**<br>**`128K–512K` `13.0–14.2K`**<br>**`1M` `11.8–13.0K tok/s`** |
| **`M4`<br>超级单发宽树引擎（`c=4 → c=1` 转化）与条件单图闭环** | 1. 在 `CUgraphConditionalHandle` 单图内集成：设备端 `64K SAM`、`DFlash` 3 层前向 + **`ConfidenceHead` 零层马尔可夫最优期望树 DP（`M = 6..28` 自适应）** + **根节点/编辑叶节点双锚点 `SAM` 长链嫁接**；<br>2. 实现 `K6` `<= 28×28` 树掩码合并、按行温度 `LMHEAD_G16` 认证粗筛（与全词表共享批不变归约树）、**SpecInfer 多草稿顺序残差拒绝采样**、落选侧枝原地回滚与 `update_main_cache`。 | - **纯 GPU 批不变档**：`T=0` 下 `M=28` 超级单发宽树与 `M=1` 逐步贪婪生成 `1,024` tok **`SHA-256` 100% 逐位一致**；<br>- **`T > 0` 分布门禁**：`10,000` 样本蒙特卡洛检验满足官方界 **`TVD <= 5e-5`**（`penalty=0` 档卡方检验 `p > 0.05`）；<br>- `20,000` 步随机树分叉与跨页回滚 **0 KV 泄漏 / 0 状态污染**。 | **`c=1` 超级单发全面成型**：<br>散文 **`145–175`** / 新代码 **`225–285`** / 代码改写&Agent **`320–520+ tok/s`** |
| **`M5`<br>纯 Rust 官方网关、`Shared-Prefix Fork-4`、ViT 视觉与封板** | 1. 完成 `ds41-asm-server`（静态直链官方 `deepseek-recipe-encoding/image`、OpenAI/Anthropic 零缓冲 SSE、`<think>` / `<｜DSML｜>` 工具流、**单请求 `Shared-Prefix Fork-4` 多工具/并行推理模式**）；<br>2. 迁入 32 层 ViT 视觉编码与 `248-bit` 宽哨兵多模态共享前缀缓存；<br>3. 跑完 `8K–1M × c=1..4` 24 格矩阵与 70 分钟真实 Coding Agent 沙箱压测。 | - Rust 分词/模板与模型目录官方 Python `encoding/test_encoding.py` **100% 逐字节一致**；<br>- `24/24` 格长上下文矩阵、`copy_test 0/28`、智力+工具 `9/9`、多模态插图缓存 `6/6` **全 PASS**；<br>- 70 分钟连续 Agent 压测 **0 OOM、0 乱码、`Swap = 0 B`**，停机 `< 5 s` 全清零。 | **生产级 v1.0 正式封板** |
