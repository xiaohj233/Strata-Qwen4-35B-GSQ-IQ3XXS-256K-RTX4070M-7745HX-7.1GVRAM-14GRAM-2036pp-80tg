# Strata-Qwen4-35B-GSQ-IQ3XXS-256K-RTX4070M-7745HX-7.1GVRAM-14GRAM-2036pp-80tg

> **Full 256K context Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS`) on an 8 GB VRAM laptop GPU (RTX 4070 Laptop) + Ryzen 7 7745HX + 32 GB DDR5: `10,240` experts fully resident (zero disk reads), bit-exact 0-bit optimizations reaching `2,036.5 tok/s` prefill (64K in `31.94s`, 128K in `66.28s`, 245K in `143.17s`) and `70–93 tok/s` decode.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Engine: Strata 0.1.77](https://img.shields.io/badge/Strata-0.1.77%20(sm__89)-blue.svg)](https://github.com/Niko1221/Strata)

## Highlights (Single Universal 256K Binary & Config, All 5/5 Quality Gate)

- **64K Cold TTFT**: `38.78s` (stock `0.1.77`) → **`31.94s` (`2,036.5 tok/s`, `+21.7%`)**
- **128K Cold TTFT**: `85.31s` → **`66.28s` (`1,955.0 tok/s`, `+28.7%`)**
- **245K Cold TTFT**: `169.39s` → **`143.17s` (`1,715.8 tok/s`, `-26.22s`)**
- **Warm Decode**: **`79.3 / 72.8 tok/s`** @ 64K (EN/ZH), **`79.0 / 64.4 tok/s`** @ 128K, **`65.7 / 62.0 tok/s`** @ 245K, and up to **`87–93 tok/s`** on real 20K–32K agent turns.
- **Same-Process `64K → 128K` Continuation**: Turn-2 `+64,112` tokens @ `35.20s` (`1,830.4 tok/s`), `73.5 tok/s` decode, zero duplicate tool calls.
- **Memory & Headroom**: `~7.1 GiB` VRAM used (`914 MiB` graph capture headroom), `9.54 GiB` page-locked experts + `1.99 GiB` pinned KV (`~14 GiB` total RAM footprint), peak `81.64°C` (`<85°C` external watchdog).

## Included 0-Bit Source Patches (`./patches`, targeting Strata `0.1.77` `84b1e8307f54`)

1. **`01-w45-3cta-prompt-attn.patch`** (`STRATA_AG_QSA_MODE3_COMPACT=1`): Compresses `prompt_attn_kernel` shared memory (`46,096 → 28,432 B`, `0` local spill) to unlock `3 CTAs/SM` on Ada `sm_89` (`36/36` 0-bit oracle pass).
2. **`02-df2-indexed-head.patch`** (`STRATA_DF2_HEAD=indexed`): Enables zero-copy `303 KiB` `r91` indexed Q6_K DFlash2 head instead of `121.4 MiB` gathered rows, freeing **`+120 MiB` VRAM** (`75,785` rows × 7 widths 0-bit oracle pass).
3. **`03-v2-universal-64m-w16.patch`** (`STRATA_AG_V2_W16_70=1` + dynamic `S=12,288` super-chunks): Reuses a `64 MiB` layer-local FP16 dequantization arena across all 40 layers (`110/110` dense projections/chunk, `0 MiB` decode footprint, `8,800` 0-bit checks pass) and reinvests the `+120 MiB` VRAM into `S=12,288` super-chunks (cutting 245K PCIe expert streaming from `~307 GB` to `195 GB`).
4. **Launcher Fixes (`./scripts/launch.py`)**: Enforces Windows `NORMAL_PRIORITY_CLASS` (eliminating `-28%` `BelowNormal` CPU throttling) and provides a standalone `http://127.0.0.1:18082/v1` OpenAI-compatible endpoint.

## Quick Start

See [`README.md`](./README.md) (Chinese) and [`benchmarks/SUMMARY.md`](./benchmarks/SUMMARY.md) for full reproduction details, model asset layout under `./models/`, and [`NOTICE.md`](./NOTICE.md) for MIT/Apache-2.0 acknowledgements.
