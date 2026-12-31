# `manipravaalifier`

Neural + phonetic-constrained **Maṇipravāḷifier** in Rust: restores Sanskrit words — including Sanskrit stems embedded inside Tamil-inflected hybrid words (`वेदार्त्तमऱुदियिडुवदु` → `वेदार्थमऱुदियिडुवदु`, `पाह्यगुत्रुष्टिगळैप्` → `बाह्यकुदृष्टिगळैप्`, `स्वर्क्कत्तिनिण्ड्रुम्` → `स्वर्गत्तिनिण्ड्रुम्`) — that were mangled by being written in the deficient Tamil script and transliterated to Devanāgarī via `sanscript::tamil::transliterate_tamil`, while leaving native Tamil words and suffixes untouched.

---

## Why Not a Lookup Table (or a Raw Unconstrained LLM)?

1. **Lookup tables (`manual.tsv`) fail on recall and context:**
   - Even with 365 hand-curated regex rules, `sanscript::tamil::manipravaalify` recovers only ~20% of mangled Sanskrit words in real texts (*Śrī-vacana-bhūṣaṇam*, *Strī-dharma-paddhati*) and cannot disambiguate context-sensitive homographs:
     - `पल` (Tamil *"many"*, e.g. `पल वरिगळिल्` — must stay `पल`) vs. `फल` (Sanskrit *"fruit"*, e.g. `स्वरूपाङ्ग फलादिगळैयुम्`)
     - `शयन` (*"sleeping"*, `तम्बदिगळ् सयनत्तै` → `दम्पतिगळ् शयनत्तै`) vs. `चयन` (*"fire-altar piling"*, `अक्निसयनम्` → `अग्निचयनम्`)
     - `प्रमाता` (*"knower"*) vs. `प्रमाद` (*"negligence"*)
     - `भाग` (*"part"*) vs. `पाक` (*"cooking/ripening"*)
2. **Unconstrained large LLMs** require remote GPUs, run slowly, and occasionally drop clauses or corrupt Tamil prose.
3. **`manipravaalifier` combines three complementary layers:**
   - **Extended-SLP1 Bidirectional Conformer Edit-Tagger (`~13.8M` params, ONNX FP32/INT8, CPU-first):** Runs locally in Rust via `ort` (ONNX Runtime) in milliseconds with full 512-character bidirectional context. Predicts exact per-character edit operations (`KEEP`, `DEL`, `SUB(c)`, `REP2(jY/cC/...)`) plus an auxiliary Sanskrit-vs-Tamil language-ID head.
   - **Hard Phonetic Legality Masking & Phonetic-Equivalence Guard (`src/codec.rs`, `src/phonetic_guard.rs`):** Every position can only emit phonetically reachable Sanskrit restorations; Tamil-exclusive phonemes (`ऎ`, `ऒ`, `ऴ`) are strictly `KEEP`-only. Zero structural hallucination or dropped text by construction.
   - **Optional Sanskrit FST Lexicon Beam Reranker (`src/lexicon.rs`):** Memory-maps Sanskrit FSTs (`padas.fst`, `nominal-stems.fst`, `dcs-stems.fst`, `verb-stems.fst`, `avyayas.fst`), strips common Maṇipravāḷa Tamil suffixes (`त्तै`, `त्तिल्`, `गळ्`, `आले`, `आग`, `आऩ`, …), and reranks uncertain words to eliminate invalid hybrid chimeras.
   - **Optional OpenAI-Compatible LLM Backend (`src/llm_backend.rs`):** Supports vLLM / Ollama / Gemini / OpenRouter endpoints wrapped with the exact same word-level `phonetic_guard` verifier.

---

## Architecture & Training Data

- **Lossless Extended-SLP1 + Tamil Codec (`src/codec.rs`):** Maps Devanāgarī + Tamil extensions (`ऩ ऱ ऴ ळ ऎ ऒ`) to single-byte ASCII phonemes (`vocab_size = 86`) with lossless passthrough for smart quotes, Devanāgarī digits, punctuation, and Markdown markers.
- **Realistic Multi-Profile Forward Mangling Simulator (`src/degrade.rs`):** Simulates deficient Tamil script + `sanscript::tamil::transliterate_tamil` across 5 profiles:
  - `Standard` (`preserve_alveolar_na_ra = true`: `ऩ`, `ऱ`)
  - `NoAlveolar` (`preserve_alveolar_na_ra = false`: `ण्ड्र`, `ट्र`, `न` as in *Strī-dharma-paddhati*)
  - `Scribal` (`ऋ→रु/इरु/अरु`, `ज्ञ→ञ`, `श→स/च`, post-`r` stop doubling `अर्थ→अर्त्त`/`स्वर्ग→स्वर्क्क`, `ह्म→म्ह`, `ंस→म्स`)
  - `HeavyScribal` (Tamil svarabhakti epenthesis: `प्र→पिर`, `कृ→किरु`, `C्य→Cिय`, `त्त्व→त्तुव`, `ह→ग`, `क्ष→ट्च`)
  - `Partial` + Identity examples (teaches idempotency and multi-pass self-correction)
- **Zero-Leakage Training Corpus (`src/data_builder.rs`, 114K dictionary-enriched training / 3.1K held-out val sequences):**
  - Clean Maṇipravāḷa: *Rahasya-traya-sāra* core (`विश्वास-प्रस्तुतिः`/`मूलम्`), *Sārabodhinī* (`४२तमाहोबिल-यतिः`), 2-script `RTS/mUlam/2-script` (exact character-level Sanskrit/Tamil boundaries), filtered *Sārāsvādinī* & *Sāra-dīpikā*.
  - Broad Sanskrit + Synthetic Maṇipravāḷa hybrids: Dharmaśāstra (strictly excluding *Strī-dharma-paddhati*), Vedānta (strictly excluding *Śrī-vacana-bhūṣaṇam*), Rāmāyaṇa, plus `2,255` Madras Tamil Lexicon Sanskrit-etymology pairs and `45,000` sampled Monier-Williams / Apte headwords.
  - Pure Tamil negatives (`100% KEEP`): *Nālāyira Divya Prabandham* `mUlam.md`, RTS pure Tamil verses (`मूलम् (त॰प॰)`), pure Tamil spans from `2-script`, and CRE-A native Tamil example sentences.
  - Held-out evaluation: 5 unseen RTS chapters (`20`, `21`, `22`, `26`, `31`) + completely unseen real gold passages in `eval/gold_benchmark.toml` (*Śrī-vacana-bhūṣaṇam* core & *Saumya-jāmātā* commentary, *Tryambaka-makhin's Strī-dharma-paddhati* commentary, contextual minimal pairs, and pure Tamil guard sentences).

---

## Benchmarks (100% Held-Out Real Texts)

Evaluated on `eval/gold_benchmark.toml` (**44 hand-verified cases** including real passages from completely unseen *Śrī-vacana-bhūṣaṇam* core & *Saumya-jāmātā* commentary, *Tryambaka-makhin's Strī-dharma-paddhati* commentary in `ण्ड्र/ट्र` no-alveolar style, contextual minimal pairs, and pure Tamil preservation tests — none present in training):

| Engine | CER ↓ | WER ↓ | Word Edit Prec ↑ | Word Edit Rec ↑ | Word Edit F1 ↑ | Pure Tamil FP ↓ | CPU Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| No-op (raw `transliterate_tamil`) | `6.39%` | `37.27%` | `100.00%` | `0.00%` | `0.00%` | `0 / 56` | `0.08 ms` |
| Legacy `sanscript::tamil::manipravaalify` (`manual.tsv`, 365 rules) | `4.97%` | `29.81%` | `87.80%` | `20.00%` | `32.58%` | `0 / 56` | `0.75 ms` |
| `manipravaalifier` v0.1.0 (3 ep, 102K seqs) + Dual FST | `1.32%` | `10.14%` | `83.03%` | `76.11%` | `79.42%` | `0 / 56` | `51.0 ms` |
| **`manipravaalifier` v0.2.0 Neural ONNX (raw, 9 ep, 12.2M params)** | **`1.15%`** | **`8.07%`** | `87.73%` | `79.44%` | `83.38%` | **`0 / 56`** | `48.7 ms` |
| **`manipravaalifier` v0.2.0 Neural ONNX + Dual Sanskrit/Tamil FST** | **`1.13%`** | **`7.87%`** | **`88.89%`** | **`80.00%`** | **`84.21%`** | **`0 / 56`** | **`44.1 ms`** |

By category (`v0.2.0` Neural ONNX + Dual FST):
- **Pure Tamil preservation (`pure_tamil`):** `0.00% CER`, `0.00% WER`, **`100.0%` exact match (`0 / 56` false positives)**
- **Contextual minimal pairs (`contextual`):** `0.89% CER`, `91.30%` prec / `84.00%` rec / **`87.50%` F1**
- **Unseen *Strī-dharma-paddhati* (`sdp_real`, `ण्ड्र/ट्र` style):** `1.74% CER`, `93.88%` prec / `76.67%` rec / **`84.40%` F1**
- **Unseen *Śrī-vacana-bhūṣaṇam* (`svb_real`):** `0.85% CER`, `85.37%` prec / `81.40%` rec / **`83.33%` F1**

- **Held-out *Rahasyatraya-sāra* validation (`3,142` sequences across 5 unseen chapters):** **`96.25%`** character-edit F1 (`95.49%` precision, `97.02%` recall, `0.044%` Tamil char FPR).
- **Published Hugging Face Model & Dictionaries:** [`sanskrit-coders/manipravaalifier-slp1`](https://huggingface.co/sanskrit-coders/manipravaalifier-slp1)
  - FP32 ONNX: `models/manipravaalifier_slp1.onnx` (`49.9 MB`, single-file)
  - INT8 ONNX: `models/manipravaalifier_slp1_int8.onnx` (`13.5 MB`, single-file)
  - Dual Extended-SLP1 FSTs (`manipravaalifier build-dicts` or `download-model`):
    - `data/sanskrit.fst` (`648,251` entries, `2.5 MB` — Monier-Williams, Apte, Śabdasāgara, `doc_curation` padas/stems)
    - `data/tamil_native.fst` (`168,555` entries, `965 KB` — Madras University Tamil Lexicon, CRE-A, *Nālāyira Divya Prabandham*)
  - Kaggle Dataset / Training Kernel: `vishvasvasuki/manipravaalifier-slp1-data` · `vishvasvasuki/manipravaalifier-slp1-conformer-train`

### Real-World Examples (Unseen *Śrī-vacana-bhūṣaṇam* & *Strī-dharma-paddhati*)

| Input (deficient Tamil → Devanāgarī) | `manipravaalifier` Output |
|---|---|
| `तर्म अर्त्त` | `धर्म अर्थ` |
| `वेदार्त्तमऱुदियिडुवदु स्म्रुदीदिहासबुराणङ्गळाले।` | `वेदार्थमऱुदियिडुवदु स्मृतीतिहासपुराणङ्गळाले।` |
| `पाह्यगुत्रुष्टिगळैप् पोलऩ्ऱिये, प्रत्यक्षानुमानागमङ्गळ् मूऩ्ऱैयुम् प्रमाणदया अङ्गीगरित्तु` | `बाह्यकुदृष्टिगळैप् पोलऩ्ऱिये, प्रत्यक्षानुमानागमङ्गळ् मूऩ्ऱैयुम् प्रमाणतया अङ्गीकरित्तु` |
| `अडुत्तुळ्ळ पल वरिगळिल् कूऱुगिऱार्।` *(Tamil "many")* | `अडुत्तुळ्ळ पल वरिगळिल् कूऱुगिऱार्।` *(untouched!)* |
| `कर्मत्तिऩुडैय स्वरूपाङ्ग पलादिगळैयुम् अनन्द स्तिरबल प्रह्मप्राप्तिगामराऩ सादगर्क्कु इदु उबादेयम्।` | `कर्मत्तिऩुडैय स्वरूपाङ्ग फलादिगळैयुम् अनन्त स्थिरफल ब्रह्मप्राप्तिकामराऩ साधकर्क्कु इदु उपादेयम्।` |
| `तेहत्तैत् तरिक्कवुम्। आगैयाल् पदिक्कुप् परलोक सौक्यत्तै विरुम्बिप् पूमियिलेये पडुक्क वेण्डुम्।` | `देहत्तैत् धरिक्कवुम्। आगैयाल् पतिक्कुप् परलोक सौख्यत्तै विरुम्बिप् भूमियिलेये पडुक्क वेण्डुम्।` |
| `ऎप्पॊऴुदुम् ऒरु वेळै पुजिक्कवुम्। मूण्ड्रु नाळ् व्रदम्, क्रुच्रम्, मासोबवासम्, सान्द्रायणम् अनुष्टिक्कवुम्।` | `ऎप्पॊऴुदुम् ऒरु वेळै भुजिक्कवुम्। मूण्ड्रु नाळ् व्रतम्, कृच्छ्रम्, मासोपवासम्, चान्द्रायणम् अनुष्ठिक्कवुम्।` |

---

## Quick Start

### Rust Library

```rust
use manipravaalifier::{manipravaalify, Manipravaalifier};

assert_eq!(manipravaalify("तर्म अर्त्त"), "धर्म अर्थ");

let mp = Manipravaalifier::new().with_passes(2);
let out = mp.restore("वेदार्त्तमऱुदियिडुवदु स्म्रुदीदिहासबुराणङ्गळाले।").unwrap();
// -> "वेदार्थमऱुदियिडुवदु स्मृतीतिहासपुराणङ्गळाले।"

// Markdown-safe restoration (protects frontmatter, <details>, [[P...]], [[OLD|NEW]], code, URLs)
let clean_md = mp.restore_markdown(raw_hugo_md).unwrap();
```

### CLI

```bash
# Restore inline text
cargo run --release -- run --text "वेदार्त्तमऱुदियिडुवदु स्म्रुदीदिहासबुराणङ्गळाले।"

# Restore a Hugo Markdown file safely
cargo run --release -- run --markdown --in-file input.md --out-file output.md

# Batch-restore a directory of Maṇipravāḷam Markdown files (reuses one ONNX session + FSTs,
# skips _index.md and _en/_hi/_te/_kn/_ml translations automatically)
cargo run --release -- batch-dir --path /path/to/corpus --threads 2

# Restore only matching <details><summary>...</summary> blocks across a Hugo directory
cargo run --release -- process-details --path /path/to/sarva-prastutiH --keys "मूलम्,सौम्य-जामाता" --threads 2

# Scan a Hugo repo and rank Tamil-mangled Maṇipravāḷa files by mangle density
cargo run --release -- scan-mangled --path /path/to/repo/content --top 30

# Run the gold benchmark evaluation suite
cargo run --release -- eval --suite eval/gold_benchmark.toml

# Rebuild training/validation shards from ~/gitland/vishvAsa
cargo run --release -- build-data --out-dir data_staged
```

### Python Wrapper

```python
from python.manipravaalifier import manipravaalify

print(manipravaalify("वेदार्त्तमऱुदियिडुवदु स्म्रुदीदिहासबुराणङ्गळाले।"))
```

### Retraining on Colab T4 GPU

```bash
./target/release/manipravaalifier export-codec --out training/codec_spec.json
./target/release/manipravaalifier build-data --out-dir data_staged
python training/stage_colab.py --stage --upload --epochs 16 --batch-size 64
# Run unattended via doc-curation remote-jobs colab-run --notebook <drive-id>
python training/stage_colab.py --fetch-results
```
