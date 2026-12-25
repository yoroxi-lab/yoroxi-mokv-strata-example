#!/usr/bin/env python3
"""Live End-to-End MoKV Verification on Strata (Qwen3.8-Flash-Next IQ2_XS, Hybrid 36 GDN + 12 QSA).

Demonstrates that in a 48-layer Hybrid Linear+Full-Attention MoE model (75% GDN + 25% QSA),
mounting quantized/FP16 .mokv_strata experts ONLY into the 12 QSA full-attention layers
(leaving all 36 GDN recurrent layers and the prompt prefix 100% untouched) achieves exact
factual recall at +0 document prompt tokens on a single 16 GB consumer GPU.

Usage:
    python scripts/demo_mokv_strata.py \
      --strata ./build/strata \
      --pack /path/to/swift-iq2_xs \
      --native /path/to/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
      --expert-profile /path/to/expert-profile.bin \
      --tokenizer /path/to/swift-iq2_xs/tokenizer \
      --gpu 0 \
      --output benchmarks/raw/demo_qwen38_flash_next_iq2xs.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


class _SimpleTok:
    def __init__(self, path: str) -> None:
        p = Path(path)
        tj = p / "tokenizer.json" if p.is_dir() else p
        try:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(str(p), trust_remote_code=True)
            self._mode = "hf"
        except Exception:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_file(str(tj))
            self._mode = "fast"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if self._mode == "hf":
            return self._tok.encode(text, add_special_tokens=add_special_tokens)
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


FACTS = [
    (
        "hyperion9",
        "Engineering record: Project Hyperion-9 uses a titanium-cobalt alloy with melting point 1842 Kelvin.",
        "According to the engineering record, what is the melting point of Project Hyperion-9's alloy? State the exact value concisely.",
        "1842",
    ),
    (
        "aurelia7",
        "Expedition record: Deep-sea probe Aurelia-7 discovered the rare mineral Veridite in trench sector 4.",
        "According to the expedition record, which rare mineral did deep-sea probe Aurelia-7 discover? State the exact name concisely.",
        "veridite",
    ),
]

UNRELATED = (
    "What is the capital of France? Answer concisely in one short sentence.",
    "paris",
)


def parse_generated_tokens(stdout: str, stderr: str) -> list[int]:
    m = re.search(r"^output\s*:\s*([0-9\s]+)$", stdout, re.M)
    if m:
        return [int(x) for x in m.group(1).split()]
    return []


def parse_perf(stdout: str) -> tuple[float, float]:
    dec_tps = 0.0
    ttft_ms = 0.0
    m_dec = re.search(r"decode\s+\d+\s+tokens\s+in\s+[0-9.]+\s+ms\s+->\s+([0-9.]+)\s+tok/s", stdout)
    if m_dec:
        dec_tps = float(m_dec.group(1))
    m_ttft = re.search(r"time to first token\s+([0-9.]+)\s+ms", stdout)
    if m_ttft:
        ttft_ms = float(m_ttft.group(1))
    return dec_tps, ttft_ms


def run_strata(
    strata_bin: str,
    pack: str,
    native_gguf: str,
    expert_profile: str,
    tokens: list[int],
    max_new: int,
    gpu_env: dict[str, str],
    extra_args: list[str],
) -> tuple[str, str, float]:
    cmd = [
        strata_bin,
        "--pack", pack,
        "--native", native_gguf,
        "--ple-gguf", native_gguf,
        "--expert-profile", expert_profile,
        "--expert-cache", "auto",
        "--prefill", "auto",
        "--spec", "4",
        "--kv", "fp16",
        "--max-context", "4096",
        "--max-new", str(max_new),
        "--greedy",
        "--tokens", ",".join(str(t) for t in tokens),
    ] + extra_args
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=gpu_env)
    if proc.returncode != 0:
        raise RuntimeError(f"strata exit {proc.returncode}:\nSTDOUT:\n{proc.stdout[-1000:]}\nSTDERR:\n{proc.stderr[-1500:]}")
    wall_s = round(time.perf_counter() - t0, 2)
    return proc.stdout, proc.stderr, wall_s


def build_chat_tokens(tok, user_text: str) -> list[int]:
    # Standard Qwen chat template without thinking trace for concise factual answers
    prompt = f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(prompt, add_special_tokens=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strata", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--native", required=True)
    ap.add_argument("--expert-profile", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    tok = _SimpleTok(args.tokenizer)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    tmp = Path(tempfile.mkdtemp(prefix="mokv_strata_demo_"))
    try:
        saved_files: dict[str, dict] = {}
        # Step 1: Save each fact into .mokv_strata (12 QSA layers only, stripping BOS/header prefix)
        header_toks = tok.encode("<|im_start|>user\n", add_special_tokens=False)
        for fid, fact_text, _, _ in FACTS:
            fact_toks = tok.encode(fact_text + "\n", add_special_tokens=False)
            # Append 1 dummy trailing token so prefill processes all fact_toks (n_batched = len - 1)
            full_toks = header_toks + fact_toks + [header_toks[0]]
            out_file = tmp / f"{fid}.mokv_strata"
            _, err, wall_s = run_strata(
                args.strata, args.pack, args.native, args.expert_profile, full_toks, 1, env,
                ["--mokv-save", str(out_file), "--mokv-skip", str(len(header_toks))],
            )
            m = re.search(r"saved (\d+) tokens \((\d+) QSA layers.*?in ([0-9.]+) ms", err)
            saved_files[fid] = {
                "path": str(out_file),
                "size_kb": round(out_file.stat().st_size / 1024.0, 1),
                "tokens": int(m.group(1)) if m else len(fact_toks),
                "qsa_layers": int(m.group(2)) if m else 12,
                "save_ms": float(m.group(3)) if m else 0.0,
                "wall_s": wall_s,
            }
            print(f"[SAVE] {fid}: {saved_files[fid]}")

        results = []
        # Step 2: Evaluate mokv_off vs mokv_on for each fact
        for fid, _, question, gold in FACTS:
            q_toks = build_chat_tokens(tok, question)

            out_off, err_off, w_off = run_strata(args.strata, args.pack, args.native, args.expert_profile, q_toks, args.max_new, env, [])
            ids_off = parse_generated_tokens(out_off, err_off)
            txt_off = tok.decode(ids_off, skip_special_tokens=True).strip()
            hit_off = gold in txt_off.lower()
            tps_off, ttft_off = parse_perf(out_off)

            out_on, err_on, w_on = run_strata(
                args.strata, args.pack, args.native, args.expert_profile, q_toks, args.max_new, env,
                ["--mokv-mount", saved_files[fid]["path"]],
            )
            ids_on = parse_generated_tokens(out_on, err_on)
            txt_on = tok.decode(ids_on, skip_special_tokens=True).strip()
            hit_on = gold in txt_on.lower()
            tps_on, ttft_on = parse_perf(out_on)
            m_mnt = re.search(r"mounted (\d+) tokens at pos (\d+).*?in ([0-9.]+) ms", err_on)
            mount_ms = float(m_mnt.group(3)) if m_mnt else 0.0

            rec = {
                "fact_id": fid,
                "prompt_tokens": len(q_toks),
                "mokv_off_hit": hit_off,
                "mokv_off_output": txt_off,
                "mokv_off_decode_tok_s": tps_off,
                "mokv_on_hit": hit_on,
                "mokv_on_output": txt_on,
                "mokv_on_decode_tok_s": tps_on,
                "mount_ms": mount_ms,
                "expert_size_kb": saved_files[fid]["size_kb"],
                "expert_tokens": saved_files[fid]["tokens"],
                "qsa_layers_mounted": saved_files[fid]["qsa_layers"],
            }
            results.append(rec)
            print(f"[EVAL] {fid}: off={hit_off} ({txt_off!r}, {tps_off} tok/s) -> on={hit_on} ({txt_on!r}, {tps_on} tok/s) | mount={mount_ms}ms")

        # Step 3: Unrelated query (no mount)
        uq_toks = build_chat_tokens(tok, UNRELATED[0])
        out_u, err_u, _ = run_strata(args.strata, args.pack, args.native, args.expert_profile, uq_toks, args.max_new, env, [])
        txt_u = tok.decode(parse_generated_tokens(out_u, err_u), skip_special_tokens=True).strip()
        unrel_hit = UNRELATED[1] in txt_u.lower()
        print(f"[UNRELATED] hit={unrel_hit} ({txt_u!r})")

        summary = {
            "engine": "Strata (CUDA 13.4, Hybrid 36 GDN + 12 QSA)",
            "model": "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS",
            "qsa_layers_only": True,
            "gdn_layers_untouched": 36,
            "saved_experts": saved_files,
            "fact_results": results,
            "unrelated_check": {"hit": unrel_hit, "output": txt_u},
        }
        if args.output:
            outp = Path(args.output)
            outp.parent.mkdir(parents=True, exist_ok=True)
            outp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
