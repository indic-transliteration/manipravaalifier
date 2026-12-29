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
| `manipravaalifier_slp1.onnx` (+ `.onnx.data`) | FP32 opset-18 ONNX graph (Extended-SLP1 Conformer Edit-Tagger + Sanskrit/Tamil ID head) |
| `manipravaalifier_slp1_int8.onnx` | Single-file dynamic INT8 quantized ONNX graph for lightweight CPU inference |
| `sanskrit.fst` | `648,251`-entry Extended-SLP1 Sanskrit FST compiled from Monier-Williams, Apte, Śabdasāgara, and `doc_curation` padas/stems |
| `tamil_native.fst` | `168,555`-entry Extended-SLP1 Native Tamil FST compiled from Madras University Tamil Lexicon, CRE-A, and *Nālāyira Divya Prabandham* |
| `config.json`, `codec_spec.json`, `train_report.json`, `eval_report.json` | Model architecture metadata, Extended-SLP1 codec spec, training curve, and gold evaluation report |

## Evaluation (`eval/gold_benchmark.toml`, 100% Unseen Real Texts)

| Engine | CER ↓ | WER ↓ | Word Edit Prec ↑ | Word Edit Rec ↑ | Word Edit F1 ↑ | Pure Tamil FP ↓ | CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| No-op (raw `transliterate_tamil`) | `6.39%` | `37.27%` | `100.00%` | `0.00%` | `0.00%` | `0 / 56` | `0.10 ms` |
| Legacy `sanscript::tamil::manipravaalify` (`manual.tsv`) | `4.97%` | `29.81%` | `87.80%` | `20.00%` | `32.58%` | `0 / 56` | `0.75 ms` |
| **Neural ONNX + Dual Sanskrit/Tamil FST** | **`1.32%`** | **`10.14%`** | **`83.03%`** | **`76.11%`** | **`79.42%`** | **`0 / 56`** | **`51.0 ms`** |

- Held-out *Rahasyatraya-sāra* validation (`3,142` sequences): **`93.77%`** char-edit F1 (`0.10%` Tamil char FPR).

## Usage

```bash
git clone https://github.com/indic-transliteration/manipravaalifier
cd manipravaalifier
cargo build --release
./target/release/manipravaalifier download-model
./target/release/manipravaalifier run --text "वेदार्त्तमऱुदियिडुवदु स्म्रुदीदिहासबुराणङ्गळाले।"
# -> वेदार्थमऱुदियिडुवदु स्मृतीतिहासपुराणङ्गळाले।
```
