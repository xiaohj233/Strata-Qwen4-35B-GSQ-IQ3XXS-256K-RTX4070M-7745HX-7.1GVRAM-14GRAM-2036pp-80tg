# Open Source Notices & Acknowledgements

This repository packages reproducible patches, launcher scripts, configurations, and benchmark methodology under the **MIT License** (`LICENSE`). It builds upon and owes gratitude to the following open-source projects, models, and community contributors:

1. **Strata Inference Engine (`0.1.77`, commit `84b1e8307f54`)**
   - Upstream: https://github.com/Niko1221/Strata
   - License: MIT License (`Copyright (c) 2026 Niko1221 and the Strata contributors`)
   - Note: All C++/CUDA patches in `patches/` are derived from and target Strata `0.1.77` and follow MIT terms.

2. **Qwen4-35B-A3B Base Model**
   - License: Apache License 2.0
   - Note: Model weights are NOT redistributed in this repository; users download GGUF weights from their respective Hugging Face maintainers.

3. **GSQ-RCO-IQ3_XXS Quantization (`Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_XXS`) & Unsloth PLE (`UD-Q8_K_XL`)**
   - Used for hybrid VRAM + page-locked RAM expert execution (`10,240` experts, zero disk fallback) and external Q8_0 PLE direct I/O shard reuse.

4. **DFlash2 Speculative Decoding (`radixark-cb9d9b2-q4-q4.pack`)**
   - License: MIT / Apache-2.0 (see upstream Strata `notices/DFLASH2-TJM8874-MIT.txt` and `notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt`).
   - Paired with `r91` compact 75,785-token draft vocabulary index (`303,140 B`) for zero-copy indexed draft head execution.
