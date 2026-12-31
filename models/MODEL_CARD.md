---
license: mit
language:
  - sa
  - ta
tags:
  - sanskrit
  - tamil
  - manipravala
  - onnx
  - conformer
  - transliteration
  - sanskrit-coders
  - indic-transliteration
---

# `sanskrit-coders/manipravaalifier-slp1`

Compact CPU-first **Extended-SLP1 Bidirectional Conformer Edit-Tagger** (ONNX FP32 + INT8) + **Dual Sanskrit/Native-Tamil FST Dictionaries** for restoring Sanskrit words — including Sanskrit stems inside Tamil-inflected hybrid words — mangled by being written in the deficient Tamil script and converted to Devanāgarī via `sanscript::tamil::transliterate_tamil`, while leaving Tamil untouched.

- **Canonical Rust Repo & CLI:** [`indic-transliteration/manipravaalifier`](https://github.com/indic-transliteration/manipravaalifier)
- **Kaggle Training Data / Kernel:** `vishvasvasuki/manipravaalifier-slp1-data` · `vishvasvasuki/manipravaalifier-slp1-conformer-train`

## Artifacts

| File | Description |
|---|---|
| `manipravaalifier_slp1.onnx` | Single-file FP32 opset-18 ONNX graph (`49.9 MB`, 8-layer Extended-SLP1 Conformer Edit-Tagger + Sanskrit/Tamil ID head, 9 epochs on `114,409` dictionary-enriched sequences) |
| `manipravaalifier_slp1_int8.onnx` | Single-file dynamic INT8 quantized ONNX graph (`13.5 MB`) for lightweight CPU inference |
| `sanskrit.fst` | `648,251`-entry Extended-SLP1 Sanskrit FST compiled from Monier-Williams, Apte, Śabdasāgara, and `doc_curation` padas/stems |
| `tamil_native.fst` | `168,555`-entry Extended-SLP1 Native Tamil FST compiled from Madras University Tamil Lexicon, CRE-A, and *Nālāyira Divya Prabandham* |
| `config.json`, `codec_spec.json`, `train_report.json`, `eval_report.json` | Model architecture metadata, Extended-SLP1 codec spec, training curve, and gold evaluation report |

## Evaluation (`eval/gold_benchmark.toml`, 100% Unseen Real Texts)

| Engine | CER ↓ | WER ↓ | Word Edit Prec ↑ | Word Edit Rec ↑ | Word Edit F1 ↑ | Pure Tamil FP ↓ | CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| No-op (raw `transliterate_tamil`) | `6.39%` | `37.27%` | `100.00%` | `0.00%` | `0.00%` | `0 / 56` | `0.08 ms` |
| Legacy `sanscript::tamil::manipravaalify` (`manual.tsv`) | `4.97%` | `29.81%` | `87.80%` | `20.00%` | `32.58%` | `0 / 56` | `0.75 ms` |
| Neural ONNX v0.2.0 (raw, 1-pass) | `1.15%` | `8.07%` | `87.73%` | `79.44%` | `83.38%` | `0 / 56` | `48.7 ms` |
| **Neural ONNX v0.2.0 + Dual Sanskrit/Tamil FST** | **`1.13%`** | **`7.87%`** | **`88.89%`** | **`80.00%`** | **`84.21%`** | **`0 / 56`** | **`44.1 ms`** |

- Held-out *Rahasyatraya-sāra* validation (`3,142` sequences): **`96.25%`** char-edit F1 (`95.49%` precision, `97.02%` recall, `0.044%` Tamil char FPR).

## Usage

```bash
git clone https://github.com/indic-transliteration/manipravaalifier
cd manipravaalifier
cargo build --release
./target/release/manipravaalifier download-model
./target/release/manipravaalifier run --text "वेदार्त्तमऱुदियिडुवदु स्म्रुदीदिहासबुराणङ्गळाले।"
# -> वेदार्थमऱुदियिडुवदु स्मृतीतिहासपुराणङ्गळाले।
```
