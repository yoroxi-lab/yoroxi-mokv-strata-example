# yoroxi-mokv-strata-example — Native MoKV on Strata (`Qwen3.8-Flash-Next` IQ2_XS)

[日本語版 (MOKV.ja.md)](MOKV.ja.md) | [Original Strata README](README.md) | [Core MoKV Repo](https://github.com/yoroxi-lab/yoroxi-mokv) | [`llama.cpp` Integration](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)

**Native Split-KV MoKV integrated into a fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (upstream commit [`7f7dda38`](https://github.com/Niko1221/Strata/commit/7f7dda380ce302f21439c5ad7f94d854f6048afd)), demonstrating sub-millisecond external KV memory on a 2-bit (`IQ2_XS`) Hybrid Linear+Full-Attention MoE model (`Qwen3.8-Flash-Next`) on a single 16 GB consumer GPU.**

---

## Key Benefits & Finding (25% Full-Attention Layer-Only MoKV)

`Qwen3.8-Flash-Next` has **48 layers**: **36 GDN (Linear Attention / recurrent) layers (75%)** and **12 QSA (Full Attention) layers (25%)**.

- **Only the 12 QSA layers (25%) need `.mokv_strata` KV injection**: All 36 GDN recurrent layers and the prompt prefix `[0..L1-1]` stay **100% untouched** (`+0` document prompt tokens).
- **Sub-Millisecond Save & Mount on a 38 GB 2-bit MoE**: Saving/mounting 26–27 tokens across all 12 QSA layers takes **`0.70–0.83 ms`** and uses only **`624–648 KB`** on disk (`24 KiB/token` in FP16).
- **Decode Speed**: Runs at **`32.0–36.4 tok/s`** on a single 16 GB RTX 5060 Ti with `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS` (`hyperion9`: `36.41 tok/s` vs `36.32 tok/s` off; `aurelia7`: `31.99 tok/s` vs `37.24 tok/s` off, `-14.1%`).

> **Minimal PoC Scope**: This fork is a minimal **manual-mount PoC** (`N = 2` synthetic facts, `--mokv-mount` passed explicitly on the CLI, no automatic router integrated yet). See [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv) or [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) for full router-driven retrieval.

---

## Live Measured Results (Single Idle RTX 5060 Ti 16 GB, CUDA 13.4)

Raw JSON: [`benchmarks/raw/demo_qwen38_flash_next_iq2xs.json`](benchmarks/raw/demo_qwen38_flash_next_iq2xs.json) | Reproduction script: [`scripts/demo_mokv_strata.py`](scripts/demo_mokv_strata.py)

| Fact | Prompt Tok | `.mokv_strata` Size (12 QSA) | Mount Latency | `mokv_off` Output & Speed (Base IQ2_XS) | **`mokv_on` Output & Speed (`+0` Prompt Tok, 12 QSA Only)** |
|---|---:|---:|---:|---|---|
| **`hyperion9`** | `40` (`+0`) | `624.0 KB` (26 tok) | **`0.83 ms`** | `"1,200°C"` *(hallucinated)* · `36.32 tok/s` | **`"1842 Kelvin"` (✓)** · `36.41 tok/s` |
| **`aurelia7`** | `40` (`+0`) | `648.0 KB` (27 tok) | **`0.82 ms`** | `"Aurelia-7ite"` *(hallucinated)* · `37.24 tok/s` | **`"Veridite"` (✓)**\* · `31.99 tok/s` (`-14.1%`) |
| **Unrelated** *(no mount)* | `35` | — | `0.00 ms` | `"The capital of France is Paris."` (✓) | — *(manual-mount PoC; no router)* |

*\*Note on `aurelia7` raw output: the model correctly recalls `Veridite`, but under `--max-new 32` without a chat stop-string it continues emitting trailing template tokens (`\nuser\n\nassistant\n<think>`) — see the raw JSON for the exact unedited string.*

---

## What Changed vs. Upstream `Strata` (`7f7dda38`)

Run `git diff 7f7dda38..HEAD` to inspect the exact diff — only **2 engine files** are touched:
1. [`engine/include/strata/core/mokv_strata.hpp`](engine/include/strata/core/mokv_strata.hpp): Self-contained `mokv_save_qsa` / `mokv_mount_qsa` (`YRMKVST1` binary format, FP16 QSA KV pool read/write, exact orthogonal NeoX RoPE shift `R(-skip)` / `R(+L1)` via Strata's `rope_neox_pair`).
2. [`engine/src/program/generate.cpp`](engine/src/program/generate.cpp): 40-line CLI hook adding `--mokv-save PATH`, `--mokv-skip N`, and `--mokv-mount PATH[,PATH2,...]` right between prefill and decode.

---

## Build & Reproduce (CUDA)

```bash
# 1) Build Strata CUDA engine (e.g., sm_120 for RTX 50 series, or native)
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target strata -j

# 2) Run the Qwen3.8-Flash-Next (IQ2_XS) MoKV verification demo
python scripts/demo_mokv_strata.py \
  --strata ./build/strata \
  --pack /path/to/swift-iq2_xs \
  --native /path/to/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
  --expert-profile /path/to/expert-profile.bin \
  --tokenizer /path/to/Qwen3.8-Flash-Next \
  --gpu 0 --max-new 32 \
  --output benchmarks/raw/demo_qwen38_flash_next_iq2xs.json
```

*Scope note: The current prototype requires `--kv fp16` resident QSA KV (`kv_mode == 0`) and single-turn `--mokv-save` / `--mokv-mount` CLI flags. Extending to INT8/K8V4 QSA pools and resident `--serve` routing is straightforward follow-up work.*

## Acknowledgments & Fork Notice

This repository is an **unofficial experimental fork** of **[`Niko1221/Strata`](https://github.com/Niko1221/Strata)** (based on upstream commit [`7f7dda38`](https://github.com/Niko1221/Strata/commit/7f7dda380ce302f21439c5ad7f94d854f6048afd)), applying a minimal 2-file engine patch solely to demonstrate Split-KV MoKV on QSA layers. We deeply thank **Niko1221** and all Strata contributors for creating and open-sourcing Strata. For the official engine, desktop app, and latest releases, please visit the [upstream `Niko1221/Strata` repository](https://github.com/Niko1221/Strata).

## License

MIT License — inherits upstream [`LICENSE`](LICENSE) from [`Niko1221/Strata`](https://github.com/Niko1221/Strata).
