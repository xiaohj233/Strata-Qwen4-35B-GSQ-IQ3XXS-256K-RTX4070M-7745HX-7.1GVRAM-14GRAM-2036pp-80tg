# Patches — 详细说明 / Detailed Patch Reference

所有补丁均针对 **Strata `0.1.77`**（`commit 84b1e8307f5447a2f4a86113b9dedf1556db9506`）。
All patches target **Strata `0.1.77`** and have been verified with `git apply --check` (exit code `0`).

```bash
# 在 Strata 0.1.77 源码根目录 / from the Strata 0.1.77 source root
git apply --check patches/01-w45-3cta-prompt-attn.patch   # 校验 / verify
git apply         patches/01-w45-3cta-prompt-attn.patch   # 应用 / apply
```

三份补丁彼此**完全独立**、默认**全部关闭**，互不依赖，可单独应用、单独回滚。
All three are independent, default-OFF, and can be applied or reverted individually.

---

## `01-w45-3cta-prompt-attn.patch`

| 项 | 内容 |
|---|---|
| 开关 / Flag | `STRATA_AG_QSA_MODE3_COMPACT=1` |
| 改动文件 | `engine/src/kernels/cuda/qsa_prompt_attn.cu`、`engine/src/prefill/prefill.cpp` |
| 目标 | `qsa_prompt_attn_batch()` 的 `PAGE4 K8V4` 稀疏注意力路径（预填热核） |

**原理 / How it works**
新增 `prompt_attn_trialB<3,false>` 核与 `TrialSmemB<3>` 共享内存布局，把每块共享内存从 `46,096 B` 压到 `28,432 B`（`0` local spill、`94` registers），使 Ada `sm_89` 每 SM 常驻 CTA 从 `2` 提升到 `3`（`cudaOccupancyMaxActiveBlocksPerMultiprocessor` 在初始化时断言 `>= 3`，不满足则整体拒绝并回退到原核）。

**安全门 / Guards**：仅当 `q4_lite` 几何、`n_head=16`/`n_head_kv=2`/`head_dim=256`/`idx_block=4`/`idx_top_k=2048`/`page_size=4`/`cap=2051`、指针 16B 对齐、非 `kv_rot`、非 FP8、非 `QSA_WARP` 模拟、`n_q ∈ [1,768]` 且首次调用不在 CUDA Graph capture 内时才启用；任何一项不满足都 `refuse()` 并走原路径。

**实测 / Measured**
- `36/36` 组 raw + CUDA Graph 逐位（0-bit）一致；
- 64K 冷预填 `38.08s → 36.98s`（`-1.10s`），`T=768` 与 `T=650` 均确认命中新核。

---

## `02-df2-indexed-head.patch`

| 项 | 内容 |
|---|---|
| 开关 / Flag | `STRATA_DF2_HEAD=indexed` |
| 改动文件 | `engine/src/core/dflash2.cpp`、`engine/src/kernels/cuda/native_mmvq.cu` |
| 目标 | DFlash2 投机采样草稿头（`2048 × 248320` `Q6_K`，75,785 词表子集） |

**原理 / How it works**
默认路径会把 75,785 行 `Q6_K` 输出头**拷贝/聚合成 `121.4 MiB` 的独立权重**；本补丁改为直接借用原生目标的权重区间，只保留 **`303,140 B`** 的 `r91` 排序索引（`int32`，`1..248043` 唯一），配合 `2,121,980 B` 的紧凑 FP32 logits 做 Top-K 与全局 token ID 映射，实现**零拷贝草稿头**。

**实测 / Measured**
- 真实 GSQ 权重 × `75,785` 行 × 7 种宽度 × 2 组输入：raw FP32 / Top-K / 全局 ID 全部逐位一致；
- 整机显存净省 **`+120 MiB`**（草稿显存 `349 → 228 MiB`，抓图余量 `794 → 914 MiB`，预填前余量 `782 → 902 MiB`），草稿每窗耗时零退化（`~2.10 ms`）。

> 该补丁只省显存、不改算术；省下的显存被 `03` 补丁投入更大的预填超块。

---

## `03-v2-universal-64m-w16.patch`

| 项 | 内容 |
|---|---|
| 开关 / Flag | `STRATA_AG_V2_W16_70=1`（配合 `STRATA_AG_V2_ROUTE_READY=1`、`STRATA_AG_V2_GUARDED_RUN=1`） |
| 配套头文件 | `patches/w16-headers/w16-preflight.hpp`、`w16-runtime.hpp`、`w16-serve.hpp`（放到 `engine/src/prefill/` 旁） |
| 改动文件 | `engine/src/prefill/prefill.cpp`、`engine/src/prefill/gemm.cu` 等 |
| 目标 | 预填阶段每层重复的**稠密投影反量化**（Nsight 中 `dequant_kernel<H16>` 共 `9,240` 次 / 64K） |

**原理 / How it works（两部分）**

1. **`64 MiB` 层内复用 FP16 缓存**
   在 `lm_prepare_chain()` 的 `lb.dev` 超块内存里额外划出 `64 MiB`（256B 对齐）作为**单层复用 bump 缓冲**，覆盖全 40 层全部 `110` 个稠密投影：
   - GDN 层：`attn_qkv (32 MiB) + attn_gate (16 MiB) + ssm_out (16 MiB)`；
   - QSA 层：`attn_q (32 MiB) + attn_output (16 MiB)`。
   每换一层清空游标；预填结束随 `lm_release()` 自动释放，**解码期常驻开销为 `0 MiB`**。
   关键实现细节：缓冲与 `scratch_` / `side_scratch_` **物理完全分离**，未命中填充与命中读取都在主计算流 `stream_` 上串行（`sm_89` 默认开 `DEQUANT_SIDE`，若照抄官方 `gemm.cu` 的 `!side_scratch_` 门控会静默 0% 命中）。

2. **`768` 步长自适应超块**
   `fit(true)` 从 `STRATA_PREFILL_LM_TOKENS`（目标 `12288`）按 `T=768` 向下寻找满足
   `dev_bytes(s, R=VRAM, fused) + 64 MiB <= free_b - margin` 的最大 `s`，
   因此自动落在 `12288 / 11520 / 10752 / 9984 / 9216 / 8448 / 7680 …`，显存变化时平滑退档，**不使用 `Borrowed-Tail` 别名、不拒单、不 OOM**。

**通用性 / Generality**（这是"万用版"的关键，早期实验版是硬编码基准长度）
- 任意冷启长度 `1,536 … 262,144`；
- 任意尾宽 `T ∈ [1, 768]`；
- 支持**同进程多轮续写**（`current_s >= 0`，不再要求首轮）。

**实测 / Measured**
- `8,800` 项真实权重逐位检查（19 档宽度 + 真实续写尾宽 `363` + 两种 `DEQUANT_SIDE` 状态 + 越界金丝雀）全部 0-bit 一致；
- 64K：`990` 填 / `8,250` 命中，`37.36s → 32.63s`（`+14.4%`）；
- 245K：`2,200` 填 / `32,890` 命中（消除 `93.7%` 稠密反量化），叠加 `S=12288` 后专家 PCIe 搬运 `~307 GB → 195 GB`。

---

## 回滚 / Reverting

```bash
git apply -R patches/03-v2-universal-64m-w16.patch
git apply -R patches/02-df2-indexed-head.patch
git apply -R patches/01-w45-3cta-prompt-attn.patch
```

或直接把对应环境变量设为 `0` / 删除即可回到官方路径（补丁本身是**默认关闭**的）。
Or simply unset the environment variables — every patch is default-OFF at runtime.
