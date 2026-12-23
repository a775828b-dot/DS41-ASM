# 05 · 六阶段（`P0 → P5`）研发施工路线图与 Fail-Closed 验证门禁

本文档规定 **`DS41-ASM`** 从零建仓到生产封板的六阶段递进施工计划与硬性验收门禁。**任何阶段未 100% 通过本阶段精度、内存安全与零回归门禁前，严禁推进至下一阶段。**

---

## 一、五条全局工程与安全红线

1. **工作区物理隔离**：全程在独立目录编译与运行测试，严禁改动同机任何现役生产推理仓库、虚拟环境或在线模型权重文件（原始 `safetensors` 与傲腾 Engram 分片一律以 `O_RDONLY` 只读挂载）。
2. **内存与 Swap 硬约束**：严禁配置静态 `nr_hugepages`（保持 `HugePages_Total == 0`，统一使用 `2 MiB THP` 以便停机 5 秒内 100% 归还系统内存）；全进程锁页内存硬控 **`VmLck <= 22 GiB`**，压测全程 **`Swap 增量 == 0 B`**。
3. **磁盘写入边界**：严禁向无 DRAM 缓存的系统盘写入高频日志、编译缓存或 KV 卸载文件；所有大文件顺序池与 `100 GiB` 三级 KV 池严格 `4` 盘均衡条带化。
4. **单因子真机消融纪律**：每一项内核优化（如双总线反向溢流、错峰门控 DMA、`Markov Y-Tree`、`LMHEAD_G16`）必须独立保留运行时/编译期开关并通过配对 A/B 实测证明净正向收益；若某子项在特定并发下无净收益，立即按科学纪律默认关闭。
5. **代码与仓库公开脱敏**：严禁在任何源码、脚本、配置文件、测试报告或 Git 提交历史中写入内网 IP、主机别名、用户名或凭据。

---

## 二、六阶段（`P0 → P5`）施工里程碑与门禁总表

| 阶段 | 预计周期 | 核心工程交付物 | 硬性 Fail-Closed 验收门禁（不过即停） | 阶段性能里程碑 |
|---|:---:|---|---|---|
| **`P0`<br>官方真值锚点、VMM 页表与 `s2b` 裸加载器** | `Day 1–2` | 1. 导出官方 DeepInfer 参考中间态黄金靶（覆盖 `A2` `V41_FP4_FORMAT` `288 B`、`A3` `68 B`、`A1/A7` `528 B`、`FP64→FP32` `1M` RoPE 表）；<br>2. 实现 `vmm_allocator.cpp`（`71.35 GiB` `2 MiB` 物理页分配，`75` 热槽 ↔ `128K` 预填工作区 `< 0.8 ms` 重映射）；<br>3. 实现 `weights_loader.cpp`（`embed_tokens` 驻主机锁页 + `15,360` 专家 `80` 块 `s2b` 含 `0xFF` 侧表流式构建）与 `kv_topology_manager.cpp`（`890 B/tok` 分页池）。 | - `15,360` 专家 `s2b` CPU/GPU 双向解压 **`0-ULP` 逐位一致**；<br>- `1,702` 万个量化舍入中点与 DeepInfer **0 字节差异**；<br>- `1,000` 次 VMM 双模切换零显存泄漏、`VmLck <= 22 GiB`；<br>- 40 层全量冷加载 **`< 28 s`**。 | 冷启动提速 **`5×`**；<br>解码态零碎片映射出 **`75` 热槽/层 + `1.31M` 显存 FP4 KV** |
| **`P1`<br>`SM120a` 融合核 + 双傲腾 `io_uring` 40 层裸前向** | `Day 3–6` | 1. 完成 `K1`（mHC+Norm+MXFP8）、`K2`（`890 B/tok` FP4 FlashMLA + `FP32-mid` Split-K + Higham `CSA2`）、`K3`（InvRoPE+`wo_a/b`+`mHC_post`）、`K5`（`SM120a` Grouped MoE）；<br>2. 完成 `optane_engram_uring.cpp`（双傲腾 `4-Ring READ_FIXED` + 16 隔离核）与静态模式 `engine_zen4.cpp`，跑通 40 层纯 C++ 前向。 | - 固定多域语料（`> 50K` tok）PPL 相对官方基线偏差 **`<= ±0.08%`**；<br>- `CSA2` 认证剪枝在 `256K – 1M` 上 `Top-512` 集合 **`0 / 512` 差异**；<br>- 原样照抄 `copy_test c=1` **`0/8` 零误差**；<br>- `1M` 上下文 NIAH **`3/3 PASS`**。 | 无投机单 token 裸前向耗时压入 **`~13.0 ms`**（纯底座 `~77 tok/s`） |
| **`P2`<br>`1.66 TB/s` 双总线反向溢流与 `MONITORX` 信箱** | `Day 7–8` | 1. 完成 `K4` 路由核与 `mailbox_scheduler.cpp` / `engine_zen4.cpp` 的 **`MONITORX / MWAITX` `< 1.2 µs` 门铃**；<br>2. 打通逐层轻载热专家 **GPU → 8-NUMA CPU 反向溢流负载均衡**；<br>3. 接入 `W-TinyLFU + 域切换突发换槽 (4↔12)` 步间异步换槽线程。 | - `ASan + UBSan + TSan` 高并发压测 **0 告警**；<br>- 开关反向溢流 `T=0` `1,024` tok 输出 **`SHA-256` 100% 逐位一致**；<br>- 信箱 `seq_no` `2^32` 边界回绕压测 `0` 死锁 / `0` 错；<br>- 连续 `50,000` 次动态换槽 **`0` 超时**。 | `M=6` 40 层验证主干单步直降 **`-2.3 ms`**（进入 `~16.5 ms` 区间） |
| **`P3`<br>错峰门控 DMA + `128K` 单块预填 + 二/三级 KV 池** | `Day 9–11` | 1. 在 `K5` 加入 GPU 寄存器直解 `s2b` 预填路径；<br>2. 实现 `L0..L19` `128K` 单块 Layer-Major **两阶段错峰门控 `57 GB/s` DMA** + 非末块写完 `L20` 短路跳 `L21..L39`；<br>3. 接入 `tiered_kvstore_uring.cpp`（`16 GiB` DDR5 `ZKV1` + `100 GiB` 4×NVMe `CLOCK` 卸载池）。 | - `64K / 128K / 512K / 1M` 四档真冷预填 + NIAH **100% PASS**；<br>- 全程峰值物理显存 **`<= 71.40 / 71.70 GiB`**；<br>- `10 × 256K` 轮换驱逐至 `ZKV1` / NVMe 再读回续写与未驱逐输出 **`0` 差异**。 | **`64K` 冷预填 `14.5K–16.0K`**<br>**`128K–512K` `15.2K–16.8K`**<br>**`1M` `13.8K–15.2K tok/s`** |
| **`P4`<br>CUDA 13 条件单图闭环投机管线** | `Day 12–14` | 1. 使用 `cudaGraphConditionalHandle` 构建单图闭环：`IF_SAM`（`64K` SAM `M=9..16` 跳 DSpark）、3 层 DSpark + 因果单调停时 + `SVD+Top-128` 保翻盘头、Dinkelbach `1–2` 路 `Markov Y-Tree`、`IF_LMHEAD`（`T=0` `LMHEAD_G16` 认证 / `T>0` 全 BF16）以及 `K6b` 原地 KV 回滚 + `CommitKvProj`。 | - `T=0` 全 5 域各 `1,024` tok 与 `P2` 无投机输出 **`SHA-256` 100% 一致**；<br>- `T=0.6 / 1.0` `10,000` 次蒙特卡洛采样双样本卡方检验 **`TVD` 无显著偏差 (`p > 0.05`)**；<br>- `20,000` 步随机混合分支回滚 **0 KV 泄漏 / 0 越界**。 | **`c=1` 5 域均值 `198–222 tok/s`**<br>散文 `125–160` / JSON `335–390`<br>**`agent_bench` 中位 `350–400`**<br>**`code_c4` `460–515 tok/s`** |
| **`P5`<br>官方 Rust 网关、32 层 ViT 视觉与全矩阵封板** | `Day 15–16` | 1. 完成 `ds41-asm-server`（直链官方 `deepseek-recipe-encoding/image`、OpenAI & Anthropic 多协议零缓冲 SSE、`<think>` / `<｜DSML｜>` 工具流、结构化 JSON/语法约束解码）；<br>2. 迁入 32 层 ViT 视觉编码与 `248-bit` 宽哨兵多模态共享前缀缓存；<br>3. 执行 `8K–1M × c=1..4` 24 格全矩阵与 70 分钟真实 Coding Agent 沙箱压测。 | - `24/24` 格长上下文并发矩阵 **100% PASS，0 OOM**；<br>- `copy_test c=1..4` `0/28`、智力+3 路工具 `9/9`、多模态插图缓存 `6/6` **全绿**；<br>- 70 分钟连续 Agent 压测 **0 报错、0 乱码、`Swap = 0 B`**，停机 `< 5 s` 显存/THP 全清零。 | **生产级 v1.0 正式封板** |

---

## 三、全生命周期自动化回归套件规划（`tests/`）

1. **`test_deepinfer_bit_parity`**：离线加载 `cache_common` / `store_kv_cache` 生成的随机与极值边界向量（含 `0`、`subnormal`、`1.75 × 2^k`、`448.0`、`6.0` 及 `1,702` 万 `E2M1/E4M3` 精确舍入中点），强制要求 GPU `K1/K2` 核逐字节 `memcmp == 0`。
2. **`test_s2b_roundtrip_all_15360`**：遍历全模型 `40 × 384 = 15,360` 个路由专家，校验 `AVX-512` 4 指令路径与 `SM120a` 寄存器路径解压结果与原始 `UE8M0` 张量的 `SHA-256` 完全一致。
3. **`test_vmm_mode_switch_stress`**：在后台 `io_uring` 满载并发下连续执行 `1,000` 次 `75 热槽 ↔ 128K 工作区` `cuMemMap` 页表切换，校验切换耗时 `P99 < 1.0 ms` 且物理页句柄计数恒定。
4. **`test_spec_tvd_and_kv_rollback`**：构造刻意触发 `IF_SAM`、`Y-Tree` 侧枝胜出/落败、`LMHEAD_G16` 回退与 `128-token` 跨页边界回滚的对抗序列，校验 `StateBlock` 与全局 FP4 页池无任何一字节残留污染。
