# Strata-Qwen4-35B-GSQ-IQ3XXS-256K-RTX4070M-7745HX-7.1GVRAM-14GRAM-2036pp-80tg

> **在 8 GB 显存笔记本 GPU（RTX 4070 Laptop）+ 32 GB 内存（Ryzen 7 7745HX）上，实现 Qwen4-35B-A3B（GSQ-RCO-IQ3_XXS）全 256K 上下文、10,240 专家全驻留零磁盘回盘、单配置 0-bit 无损推理：`2,036.5 tok/s` 预填（64K `31.94s` / 128K `66.28s` / 245K `143.17s`）与 `70–93 tok/s` 实时解码。**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Engine: Strata 0.1.77](https://img.shields.io/badge/Strata-0.1.77%20(sm__89)-blue.svg)](https://github.com/Niko1221/Strata)

---

## 一、实测性能总览（单二进制 + 单 256K 万用配置，全 5/5 通过）

测试平台：**Windows 11 + NVIDIA RTX 4070 Laptop GPU（8,188 MiB VRAM, sm_89 Ada, 256 GB/s）+ AMD Ryzen 7 7745HX（8C/16T Zen4 AVX-512）+ 32 GiB DDR5**。
安全与质量护栏：完整 `10,240` 专家驻留（`1,581` VRAM 槽 + `9.54 GiB` 锁页内存，`0` 次磁盘专家读取）、抓图显存余量 `>= 700 MiB`、外部 `85.0°C` 看门狗、严格 `5/5` 工具调用与中英双语质量门。

| 档位 / 场景 | 官方 `0.1.77` GSQ 基线 | **本仓库优化版 (`v2-universal`)** | 净提速 / 变化 |
|---|---:|---:|---:|
| **64K 冷启首字 (TTFT) / 吞吐** | `38.78s` (`1,673.5 tok/s`) | **`31.94s` (`2,036.5 tok/s`)** | **`-6.84s` (`+21.7%`)** |
| **128K 冷启首字 (TTFT) / 吞吐** | `85.31s` (`1,518.6 tok/s`) | **`66.28s` (`1,955.0 tok/s`)** | **`-19.03s` (`+28.7%`)** |
| **245K 冷启首字 (TTFT) / 吞吐** | `169.39s` (`1,450.0 tok/s`) | **`143.17s` (`1,715.8 tok/s`)** | **`-26.22s` (`+18.3%`)** |
| **64K 热解码 (EN / ZH)** | `70.2 / 66.6 tok/s` | **`79.3 / 72.8 tok/s`** | **`+9.1 / +6.2 tok/s`** |
| **128K 热解码 (EN / ZH)** | `70.4 / 65.2 tok/s` | **`79.0 / 64.4 tok/s`** | **`+8.6 tok/s` (EN)** |
| **245K 热解码 (EN / ZH)** | `64.3 / 61.5 tok/s` | **`65.7 / 62.0 tok/s`** | 稳定满血 |
| **真实 20K–32K Agent 对话** | — | 预填 **`2,289–2,562 tok/s`** · 解码 **`72–93 tok/s`** | 全程零降频 |
| **同进程 `64K → 128K` 工具续聊** | 二轮 `42.17s` / `67.1 tok/s` | **二轮 `35.20s` (`1,830.4 tok/s`) / `73.5 tok/s`** | 零重复调工具 |
| **抓图显存余量 / 245K 峰温** | `796 MiB` / `78.90°C` | **`914 MiB` / `81.64°C` (`<85°C`)** | **`+118 MiB` 安全裕度** |

> 完整实测明细与 Nsight Systems 剖析数据见 [`benchmarks/SUMMARY.md`](./benchmarks/SUMMARY.md)。

---

## 二、核心优化原理（全部 0-bit 无损，经逐位 Oracle 校验）

基于官方 **Strata `0.1.77`**（`commit 84b1e8307f54`）与 `sm_89` 实机 Nsight 剖析，我们在 [`patches/`](./patches) 中提供了 3 份可独立开关的开源补丁：

1. **`01-w45-3cta-prompt-attn.patch`（`STRATA_AG_QSA_MODE3_COMPACT=1`）**：
   - 将稀疏注意力核 `prompt_attn_kernel`（`PAGE4 K8V4`）的共享内存从 `46,096 B` 压缩到 `28,432 B`（`0` local spill），使 RTX 4070 Laptop（Ada `sm_89`）每 SM 常驻 CTA 从 **`2 → 3`**（`+50%` 并发），已通过 36 组 CUDA Graph / Raw 0-bit 校验，64K 净快 `1.10s`。
2. **`02-df2-indexed-head.patch`（`STRATA_DF2_HEAD=indexed`）**：
   - 启用 `303 KiB` 的 `r91` 零拷贝草稿词表索引（`75,785` 行直接映射原始 `Q6_K` 输出头），替代默认的 `121.4 MiB` 显存拷贝，**整机实省 `+120 MiB` 显存**（抓图余量 `794 → 914 MiB`），已通过真实 GSQ 权重 × 7 宽度 0-bit 校验。
3. **`03-v2-universal-64m-w16.patch`（`STRATA_AG_V2_W16_70=1` + 动态 `S=12,288` 超块）**：
   - **层内复用 `64 MiB` 全 40 层全稠密 `W16` 缓存**：每个超块内覆盖全 40 层 `110/110` 次稠密矩阵反量化（GDN `qkv/gate/ssm_out` 三联 `64 MiB` + QSA `q/out` 双联 `48 MiB`），支持任意 prompt 长度（1.5K–256K）、任意尾宽 `1..768` 与多轮续聊（通过 8,800 项真实权重 0-bit 校验），预填结束自动释放，**解码期 `0 MiB` 常驻开销**，245K 实测复用 `32,890` 次（消除 `93.7%` 稠密反量化）。
   - **动态 `768` 步长自适应超块**：把 Indexed 草稿头省出的 `+120 MiB` 显存直接投入 `R=VRAM` 超块（`S=7,680 → S=12,288`），将 245K 专家 PCIe 搬运从 `~307 GB` 骤降至 **`195 GB`（省掉 `112 GB`）**，并在显存变化时平滑自适应退档、绝不拒单。
4. **Windows `BelowNormal` 优先级陷阱修复（启动器内置）**：
   - 实测发现部分后台代理/启动器会让 `strata.exe` 继承 `BelowNormal` CPU 优先级，导致 Ryzen 7 7745HX 在混合负载下掉频约 `28%`（解码从 `80+ tok/s` 掉到 `~62–68 tok/s`）。启动器强制以 `NORMAL_PRIORITY_CLASS` 拉起引擎，彻底消除抖动。

---

## 三、仓库结构说明

本仓库代码与文档采用 **MIT 协议**开源；大体积模型权重、CUDA DLL 与本地运行日志已通过 `.gitignore` 自动屏蔽：

- [`patches/`](./patches)：基于 Strata `0.1.77` 的 3 份独立 C++/CUDA 补丁与配套头文件
- [`configs/config-256k-universal.template.json`](./configs/config-256k-universal.template.json)：相对路径万用 256K 配置文件模板
- [`scripts/launch.py`](./scripts/launch.py) & [`Start-Qwen4-256K.cmd`](./Start-Qwen4-256K.cmd)：Windows 独立日常启动器（内置 `Normal` 优先级与 `85°C` GPU 看门狗）
- [`benchmarks/SUMMARY.md`](./benchmarks/SUMMARY.md)：完整基准对照表、资源占用与避坑实录
- [`docs/PATCHES.md`](./docs/PATCHES.md) / [`docs/BUILD.md`](./docs/BUILD.md)：逐份补丁细节与从源码重建指南
- [`NOTICE.md`](./NOTICE.md) & [`LICENSE`](./LICENSE)：开源协议与上游致谢

---

## 四、快速复现与独立运行指南

### 1. 硬件与内存/显存需求
- **GPU**：NVIDIA RTX 4070 Laptop 8GB（或同级 `sm_89` 8GB+ 显卡，运行时约占 **`7.1 GiB` 显存**，预留约 `914 MiB` 安全裕度）
- **RAM**：建议 `>= 32 GiB` 系统内存（专家锁页 `9.54 GiB` + 256K KV 锁页 `1.99 GiB` + 系统/进程约 `2.5–3 GiB`，总计约 **`14–15 GiB`**；若可用内存偏低导致报错，可先执行 `wsl --shutdown` 释放 WSL 占用）
- **环境**：Windows 11 + NVIDIA CUDA 13 Runtime（`cublas64_13.dll`, `cublasLt64_13.dll`）+ Python 3.10+（需安装 `psutil`：`pip install psutil`）

### 2. 准备模型资产（放入 `./models/`）
从各自官方 Hugging Face / 发布页下载并转换/放置以下文件到 `models/`（本仓库不包含权重）：
- `./models/gsq-pack/` 与 `./models/gsq-trunk40.gguf`（来自 `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_XXS`）
- `./models/Qwen4-35B-A3B-CHiPS-Abliterated-UD-Q8_K_XL-00002-of-00002.gguf`（外部 `Q8_0` PLE 分片，直接 `--ple-io direct` 复用，无需重复下载）
- `./models/radixark-cb9d9b2-q4-q4.pack`（DFlash2 Q4 草稿权重）
- `./models/draft-vocab-r91.bin`（`75,785` 词表压缩索引）
- `./models/r156-agent-static-hybrid-profile.bin`（静态专家热度谱）

> **`./runtime/` 目录**：需要从 Strata `0.1.77` 源码树的 `terminal/serve`、`terminal/strata_control` 与 `terminal/tools/strata_tokenizer.py` 复制过来（MIT 协议，本仓库不重复分发）。本机已就位，可直接运行。

### 3. 一键启动与客户端接入
- **环境预检**（不启动模型）：
  ```powershell
  .\Start-Qwen4-256K.cmd --check
  ```
- **双击或命令行启动**（默认监听 `http://127.0.0.1:18082/v1`）：
  ```powershell
  .\Start-Qwen4-256K.cmd
  ```
- **Agent 客户端配置**：
  - Base URL：`http://127.0.0.1:18082/v1`
  - Model：`qwen4-35b-a3b-ud-iq3_xxs`
  - API Key：`local`（本地环回不校验）
  - **避坑提示（DeepSeek Harness 等 Agent 客户端）**：请使用 **`standard`** 预设（完整声明 OpenAI `tools` 列表）；若使用只声明单一 `run_code` 工具的 `ptc` 模式，Qwen4 会直接写出原生 `<tool_call>` 导致被拒绝并退回成纯文本。
  - **避坑提示（回复为空）**：Qwen4 默认开启思考，`max_tokens` 过小（如 `16`）时思考会吃光预算、答案为空。请给足预算或设置 `reasoning_budget_tokens`。
  - 更多坑位见 [`docs/BUILD.md`](./docs/BUILD.md)。

---

## 五、致谢与参考（Standing on the Shoulders of Giants）

本项目在探索与调优过程中参考并借鉴了大量社区与上游工作，在此一并致谢：
- **[Strata](https://github.com/Niko1221/Strata)**（Niko1221 及贡献者）：提供了极致的 `q4_lite` 异构 MoE/GDN/QSA 引擎与 `0.1.77` 原生 GSQ 融合预填内核；
- **Qwen Team & Unsloth**：Qwen4-35B-A3B 模型与外部 `Q8_K_XL` PLE 权重；
- **GSQ 量化作者**：提供高质量低比特 `GSQ-RCO-IQ3_XXS` 混合量化；
- **RadixArk & DFlash2 社区贡献者**：提供高效的 `Q4_0` DFlash2 投机采样草稿模型；
- 社区前人整理的 `r91` 压缩草稿词表与 `r156` 专家路由热度基线。
