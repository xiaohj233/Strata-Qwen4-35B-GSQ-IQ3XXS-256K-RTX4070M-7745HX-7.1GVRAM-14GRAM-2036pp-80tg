# 从源码重建 / Building from Source

本仓库只发布**补丁 + 启动器 + 配置**，不发布 `strata.exe`。若你想自己从源码重建，按下面步骤走（Windows 11 + CUDA 13 + MSVC 2022）。

## 1. 环境

| 组件 | 版本（实测） |
|---|---|
| OS | Windows 11 |
| GPU / Arch | RTX 4070 Laptop (`sm_89`, Ada) |
| CUDA Toolkit | `13.3.73`（官方发行包用 `13.0`，两者均可） |
| MSVC | VS 2022 `14.44.35207` |
| CMake / Ninja | CMake ≥ 3.25，Ninja |
| Python | 3.10+（仅服务端需要，`pip install psutil`） |

## 2. 取源码并应用补丁

```bash
git clone https://github.com/Niko1221/Strata.git strata
cd strata
git checkout 84b1e8307f5447a2f4a86113b9dedf1556db9506

# 复制配套头文件（03 号补丁需要）
cp <repo>/patches/w16-headers/w16-*.hpp engine/src/prefill/

git apply <repo>/patches/01-w45-3cta-prompt-attn.patch
git apply <repo>/patches/02-df2-indexed-head.patch
git apply <repo>/patches/03-v2-universal-64m-w16.patch
```

## 3. 配置与编译（单架构 sm_89 可显著缩短编译时间）

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_CUDA_ARCHITECTURES="89-real;89-virtual" \
  -DSTRATA_BUILD_TESTS=OFF
cmake --build build -j
```

> 官方发行包是 multi-arch；只编 `89` 能让 `strata_kernels` 的编译时间从十几分钟降到几分钟，且**数值与官方一致**（同一份 CUDA 源）。
> 编译完成后把 `strata.exe` 与 `cublas64_13.dll` / `cublasLt64_13.dll`（`bin\x64`）一起放进本仓库 `bin/`。

## 4. 校验编译产物

```powershell
# CPU 侧 13 种 GSQ 专家组合自检（不占 GPU）
.\bin\strata.exe --version
.\bin\strata.exe --info .\models\gsq-trunk40.gguf --kv
```

## 5. 启动

```powershell
.\Start-Qwen4-256K.cmd --check   # 只检查文件/端口/内存，不加载模型
.\Start-Qwen4-256K.cmd           # 正式启动，监听 127.0.0.1:18082
```

## 6. 已知坑 / Known pitfalls

1. **`BelowNormal` CPU 优先级**：若你的启动器/IDE 以低优先级拉起进程，`strata.exe` 会继承它，Ryzen 7 7745HX 在混合负载下掉频约 `28%`（`80+ → 62–68 tok/s`）。本仓库 `scripts/launch.py` 已强制 `NORMAL_PRIORITY_CLASS`。
2. **`thinking` 吃光 `max_tokens`**：Qwen4 默认开启思考，若 `max_tokens` 太小（如 `16`），会出现"回复为空、只输出思考"的现象。请给足预算，或设置 `reasoning_budget_tokens`（引擎会为答案预留空间）。
3. **`ptc` 类 Agent 预设**：只声明单个 `run_code` 工具的客户端（如 DeepSeekRuntime 的 `ptc` 模式）会让模型写出原生 `<tool_call><function=write>` 而被判为"未声明工具"并退回纯文本。请改用完整声明 `tools` 的 `standard` 预设。
4. **内存门槛**：专家锁页 `9.54 GiB` + 256K KV 锁页 `1.99 GiB`。若 Windows Commit 接近 100%，先 `wsl --shutdown` 释放 `vmmemWSL`（常见占用 `5 GiB`）。
5. **`STRATA_SELECT_LONG=1`**：需要 `STRATA_EXPERIMENTAL_SM60` 编译开关，官方 `sm_89` 包会打印 `ignored` 并忽略，属正常现象。
