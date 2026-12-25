# yoroxi-mokv-strata-example — Strata ネイティブ MoKV 統合（`Qwen3.8-Flash-Next` IQ2_XS）

[English (MOKV.md)](MOKV.md) | [元 Strata README](README.md) | [MoKV 本体リポジトリ](https://github.com/yoroxi-lab/yoroxi-mokv) | [`llama.cpp` 統合版](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example)

**[`Niko1221/Strata`](https://github.com/Niko1221/Strata)（上流コミット [`7f7dda38`](https://github.com/Niko1221/Strata/commit/7f7dda380ce302f21439c5ad7f94d854f6048afd)）をベースに Split-KV MoKV を統合したフォーク実装です。単一 16 GB コンシューマ GPU 上の 2-bit（`IQ2_XS`）ハイブリッド MoE モデル（`Qwen3.8-Flash-Next`）で、サブミリ秒の外部 KV 記憶想起を実証しています。**

---

## 何が嬉しいのか？（全層の 25%・QSA 12 層のみへの MoKV 注入）

`Qwen3.8-Flash-Next` は **全 48 層** のうち **36 層が GDN（線形アテンション／75%）**、**12 層のみが QSA（フルアテンション／25%）** です。

- **QSA 12 層（25%）だけへの `.mokv_strata` 注入で想起が成立**：残り 36 層の GDN 状態と元のプロンプト `[0..L1-1]` には一切手を触れず、追加プロンプト **`+0` トークン** で外部事実を想起できます。
- **38 GB 2-bit MoE で 1 ms 未満の超高速セーブ＆マウント**：12 QSA 層への保存・マウントは **`0.70〜0.83 ms`**、サイズも **`624〜648 KB`**（FP16 で `24 KiB/トークン`）と極めて軽量です。
- **Decode 速度**：単一 16 GB RTX 5060 Ti 上の `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS` で **`32.0〜36.4 tok/s`** で動作（`hyperion9`: `36.41` vs `36.32 tok/s`、`aurelia7`: `31.99` vs `37.24 tok/s` [`-14.1%`]）。

> **最小 PoC の適用範囲**：本フォークは **手動マウント最小 PoC**（合成事実 `N = 2`、CLI で `--mokv-mount` を明示指定、自動ルーター未統合）です。ルーター付きの完全実装は [`yoroxi-mokv`](https://github.com/yoroxi-lab/yoroxi-mokv) または [`yoroxi-mokv-llama-example`](https://github.com/yoroxi-lab/yoroxi-mokv-llama-example) を参照してください。

---

## 実測結果（単一アイドル RTX 5060 Ti 16 GB, CUDA 13.4）

生 JSON：[`benchmarks/raw/demo_qwen38_flash_next_iq2xs.json`](benchmarks/raw/demo_qwen38_flash_next_iq2xs.json) | 再現スクリプト：[`scripts/demo_mokv_strata.py`](scripts/demo_mokv_strata.py)

| テスト事実 | Prompt tok | `.mokv_strata` サイズ（12 QSA） | マウント時間 | `mokv_off` 出力＆速度（素の IQ2_XS） | **`mokv_on` 出力＆速度（`+0` tok・12 QSA のみ）** |
|---|---:|---:|---:|---|---|
| **`hyperion9`** | `40` (`+0`) | `624.0 KB` (26 tok) | **`0.83 ms`** | `"1,200°C"` *（幻覚）* · `36.32 tok/s` | **`"1842 Kelvin"` (✓)** · `36.41 tok/s` |
| **`aurelia7`** | `40` (`+0`) | `648.0 KB` (27 tok) | **`0.82 ms`** | `"Aurelia-7ite"` *（幻覚）* · `37.24 tok/s` | **`"Veridite"` (✓)**\* · `31.99 tok/s` (`-14.1%`) |
| **無関係質問** *（未マウント）* | `35` | — | `0.00 ms` | `"The capital of France is Paris."` (✓) | — *（手動マウント PoC・ルーターなし）* |

*\*`aurelia7` 生出力の注記：正答 `Veridite` を正しく想起したあと、チャット停止文字列なしの `--max-new 32` 実行のため末尾にテンプレートトークン（`\nuser\n\nassistant\n<think>`）が継続生成されています（未編集の完全出力は生 JSON を参照）。*

---

## 上流 `Strata`（`7f7dda38`）からの変更点

`git diff 7f7dda38..HEAD` で差分全体を確認できます。変更したエンジンファイルは **たった 2 つ** です：
1. [`engine/include/strata/core/mokv_strata.hpp`](engine/include/strata/core/mokv_strata.hpp)：`mokv_save_qsa` / `mokv_mount_qsa`（`YRMKVST1` バイナリ形式、FP16 QSA KV プール読み書き、Strata の `rope_neox_pair` による厳密な直交 NeoX RoPE シフト `R(-skip)` / `R(+L1)`）。
2. [`engine/src/program/generate.cpp`](engine/src/program/generate.cpp)：Prefill 直後・Decode 直前に `--mokv-save PATH` / `--mokv-skip N` / `--mokv-mount PATH[,PATH2,...]` を挟む約 40 行のフック。

---

## ビルド＆再現手順（CUDA）

```bash
# 1) Strata CUDA エンジンをビルド（RTX 50 系は 120、または native）
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target strata -j

# 2) Qwen3.8-Flash-Next (IQ2_XS) MoKV 実機検証デモを実行
python scripts/demo_mokv_strata.py \
  --strata ./build/strata \
  --pack /path/to/swift-iq2_xs \
  --native /path/to/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
  --expert-profile /path/to/expert-profile.bin \
  --tokenizer /path/to/Qwen3.8-Flash-Next \
  --gpu 0 --max-new 32 \
  --output benchmarks/raw/demo_qwen38_flash_next_iq2xs.json
```

*注記：現在のプロトタイプは `--kv fp16` 常駐 QSA KV（`kv_mode == 0`）および単発 CLI フラグ（`--mokv-save` / `--mokv-mount`）に対応しています。INT8/K8V4 KV プールや常駐 `--serve` への拡張は今後の課題です。*

## 謝辞・フォークに関する注記

本リポジトリは、**[`Niko1221/Strata`](https://github.com/Niko1221/Strata)**（上流コミット [`7f7dda38`](https://github.com/Niko1221/Strata/commit/7f7dda380ce302f21439c5ad7f94d854f6048afd)）をベースに、QSA 層での Split-KV MoKV 実証用の最小パッチ（エンジン 2 ファイル差分）を当てた **非公式の実験フォーク版** です。オリジナルの Strata エンジンを開発・公開されている **Niko1221 氏** およびコントリビューターの皆様に深く感謝いたします。公式エンジン・デスクトップアプリ・最新版については [上流 `Niko1221/Strata` リポジトリ](https://github.com/Niko1221/Strata) をご参照ください。

## ライセンス

MIT License — 上流 [`Niko1221/Strata`](https://github.com/Niko1221/Strata) の [`LICENSE`](LICENSE) を継承します。
