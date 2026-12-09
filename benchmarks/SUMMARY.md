# Benchmark & Profiling Summary

## 1. Hardware & Software Baseline
- **GPU**: NVIDIA GeForce RTX 4070 Laptop GPU (`8,188 MiB` VRAM, Ada `sm_89`, `36` SMs, `256 GB/s` GDDR6)
- **CPU & RAM**: AMD Ryzen 7 7745HX (`8C/16T` Zen4 AVX-512), `32 GiB` DDR5
- **Engine**: Official Strata `0.1.77` (`commit 84b1e8307f54`, CUDA 13.3, `q4_lite`) + `v2-universal` patches (`SHA256: 581905bc...`)
- **Model**: `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_XXS` + external `Q8_K_XL` PLE shard (`--ple-io direct`) + `DFlash2 Q4_0` (`radixark-cb9d9b2-q4-q4.pack`) + `r91` draft vocab (`303,140 B`)
- **Residency**: `--expert-cache 1380` (`1,581` VRAM slots + `8,659` experts in `9.54 GiB` page-locked RAM = `10,240/10,240` resident, `0` expert file reads)

## 2. End-to-End Comparison (Strict 5/5 Quality Gate)

| Benchmark Tier | Stock `0.1.77` GSQ (`S=7680`) | `v2-universal` (`S=12288 + W45 + Indexed + 64M W16`) | Speedup |
|---|---:|---:|---:|
| **64K Cold TTFT / Prefill** | `38.78s` (`1,673.5 tok/s`) | **`31.94s` (`2,036.5 tok/s`)** | **`-6.84s` (`+21.7%`)** |
| **128K Cold TTFT / Prefill** | `85.31s` (`1,518.6 tok/s`) | **`66.28s` (`1,955.0 tok/s`)** | **`-19.03s` (`+28.7%`)** |
| **245K Cold TTFT / Prefill** | `169.39s` (`1,450.0 tok/s`) | **`143.17s` (`1,715.8 tok/s`)** | **`-26.22s` (`+18.3%`)** |
| **64K Warm Decode (EN / ZH)** | `70.2 / 66.6 tok/s` | **`79.3 / 72.8 tok/s`** | **`+9.1 / +6.2 tok/s`** |
| **128K Warm Decode (EN / ZH)** | `70.4 / 65.2 tok/s` | **`79.0 / 64.4 tok/s`** | **`+8.6 tok/s` (EN)** |
| **245K Warm Decode (EN / ZH)** | `64.3 / 61.5 tok/s` | **`65.7 / 62.0 tok/s`** | **`+1.4 / +0.5 tok/s`** |
| **Same-Process `64K→128K` Turn-2** | `42.17s` / `67.1 tok/s` | **`35.20s` (`1,830.4 tok/s`) / `73.5 tok/s`** | **`-6.97s` / `+6.4 tok/s`** |
| **Graph Capture VRAM Free** | `796 MiB` | **`914 MiB`** | **`+118 MiB`** |
| **245K Peak GPU Temp** | `78.90°C` | **`81.64°C` (`<85°C` cap)** | Zero throttling |

## 3. Single-Variable Ablations & Pruned Experiments
- **Kept — `W45 3-CTA` (`STRATA_AG_QSA_MODE3_COMPACT=1`)**: `36/36` 0-bit oracle pass; `-1.10s` on 64K cold prefill (`38.08s → 36.98s`).
- **Kept — `DF2 Indexed` (`STRATA_DF2_HEAD=indexed`)**: `75,785` rows × 7 widths 0-bit pass; `-120 MiB` VRAM (`794 → 914 MiB` graph free), zero draft latency regression.
- **Kept — `64 MiB W16` (`STRATA_AG_V2_W16_70=1`)**: `8,800` real-slice checks 0-bit pass; `-4.73s` (`+14.4%`) on 64K at `S=7680` (`990` fills / `8,250` hits), `2,200` fills / `32,890` hits on 245K (`S=12288`).
- **Pruned — `cpu-down-iq3s` (wide `T=2..4` `IQ3_S` CPU down)**: Passed 90-expert 0-bit oracle, but GSQ's `1,581` VRAM slots already absorb most multi-token hot experts (CPU fallback averaged only `1.24–1.31` tok/expert), yielding no reliable E2E gain.
- **Pruned — Raising slots `1,581 → 1,681` with freed `+120 MiB`**: Consumed `114 MiB` headroom without improving bilingual decode; reinvesting that VRAM into `S=12,288` super-chunks cut 245K PCIe expert streaming by `~112 GB` instead.
