//! Fast parallel Rust training & held-out validation dataset builder.
//!
//! Harvests clean Maṇipravāḷa (`rahasya-traya-sAraH` core, `sArabodhinI`, 2-script `mUlam`,
//! filtered `sArAsvAdinI` / `sAra-dIpikA`), broad pure Sanskrit (Dharmaśāstra, Vedānta, Epics),
//! synthetic Maṇipravāḷa hybrids, and pure Tamil negatives (`4k-divya-prabandha/mUlam.md`,
//! Tamil spans from 2-script RTS), degrades them with realistic multi-profile Tamil mangling,
//! computes exact Needleman-Wunsch Extended-SLP1 edit labels, and writes compact JSONL shards.
//!
//! Strict Zero-Leakage Guarantees:
//! - Held-out RTS chapters (`20_`, `21_`, `22_`, `26_`, `31_`) go exclusively to `val.jsonl`.
//! - `shrI-vachana-bhUShaNam` and `strI-dharmaH` are NEVER included in training or val shards.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use walkdir::WalkDir;

use crate::codec::{
    align_eslp_exact, apply_ops_to_encoded, encode_devanagari, OP_KEEP,
};
use crate::degrade::{
    degrade_text, degrade_two_script, normalize_final_anusvara, roundtrip_through_deficient_tamil,
    DegradeProfile,
};

const HELDOUT_RTS_CHAPTER_PREFIXES: &[&str] = &[
    "20_niryANAdhikAraH",
    "21_gatichintanAdhikAraH",
    "22_paripUrNabrahmAnubhavAdhikAraH",
    "26_prabhAva-raxAdhikAraH",
    "31_shiShya-kRtyAdhikAraH",
];

/// Tamil inflectional suffixes & frame words used to synthesize Maṇipravāḷa hybrids from pure Sanskrit.
const SYNTH_TAMIL_SUFFIXES: &[&str] = &[
    "त्तै",
    "त्तिल्",
    "त्तिले",
    "त्ताले",
    "त्ताल्",
    "त्तुक्कु",
    "त्तिऩुडैय",
    "गळ्",
    "गळै",
    "गळिल्",
    "गळाल्",
    "गळाले",
    "गळुक्कु",
    "गळुडैय",
    "गळॆल्लाम्",
    "आऩ",
    "आग",
    "आगैयाले",
    "आले",
    "आल्",
    "आय्",
    "उम्",
    "उडैय",
    "उक्कु",
    "ऎऩ्ऱु",
    "ऎऩ्गिऱ",
    "ऎऩ्बदु",
    "ऎऩ्ऱुम्",
    "मुडैय",
    "माऩ",
    "माग",
    "माय्",
    "मायिरुक्कुम्",
    "क्कु",
    "र्",
    "र्गळ्",
    "र्गळाल्",
];

const SYNTH_TAMIL_FRAMES: &[(&str, &str)] = &[
    ("इदिल् ", " ऎऩ्ऱु सॊल्लप्पडुगिऱदु।"),
    ("आगैयाले ", " ऎऩ्बदु तॆळिवागुम्।"),
    ("अप्पडिये ", " ऎऩ्ऱु अरुळिच्चॆय्गिऱार्।"),
    ("इप्पडियिरुक्कैयाले ", " ऎऩ्ऱऱियलाम्।"),
    ("अन्द ", " कॊण्डु निर्णयिक्कवेण्डुम्।"),
    ("इन्द ", " पऱ्ऱि अऱिन्दु कॊळ्ळवेण्डुम्।"),
    ("ऎल्ला ", " आगियवऱ्ऱै अऱियवेण्डुम्।"),
    ("मुदलिल् ", " ऎऩ्ऱु कूऱप्पट्टदु।"),
    ("तन् ", " सॆय्यवेण्डुम्।"),
    ("इवै अऩैत्तुम् ", " ऎऩ्ऱु उरैत्तार्।"),
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingExample {
    pub source: String,
    pub mangled: String,
    pub clean: String,
    pub ids: Vec<u16>,
    pub cats: Vec<u16>,
    pub ops: Vec<u16>,
    /// 0 = Tamil/other, 1 = Sanskrit, 2 = ignore in aux loss
    pub skt: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct BuildDataConfig {
    pub vishvasa_root: PathBuf,
    pub out_dir: PathBuf,
    pub max_seq_eslp: usize,
    pub seed: u64,
    pub max_sanskrit_chunks: usize,
    pub max_tamil_chunks: usize,
    pub max_silver_chunks: usize,
}

impl Default for BuildDataConfig {
    fn default() -> Self {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/home/vvasuki".to_string());
        Self {
            vishvasa_root: PathBuf::from(home).join("gitland/vishvAsa"),
            out_dir: PathBuf::from("data_staged"),
            max_seq_eslp: 480,
            seed: 20261229,
            max_sanskrit_chunks: 18_000,
            max_tamil_chunks: 10_000,
            max_silver_chunks: 12_000,
        }
    }
}

#[derive(Debug, Default)]
pub struct BuildStats {
    pub train_examples: usize,
    pub val_examples: usize,
    pub skipped_unalignable: usize,
    pub by_source: std::collections::BTreeMap<String, usize>,
}

/// Linear-time leaf `<details><summary>...</summary>...</details>` parser.
pub fn parse_leaf_details(text: &str) -> Vec<(String, String)> {
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    let n = text.len();
    let mut stack: Vec<(String, usize, bool)> = Vec::new();
    while pos < n {
        let i_open = text[pos..].find("<details").map(|o| pos + o);
        let i_close = text[pos..].find("</details>").map(|o| pos + o);
        if i_open.is_none() && i_close.is_none() {
            break;
        }
        let open_first = match (i_open, i_close) {
            (Some(o), Some(c)) => o < c,
            (Some(_), None) => true,
            _ => false,
        };
        if open_first {
            let o = i_open.unwrap();
            if let Some(s_rel) = text[o..].find("<summary>") {
                let s_start = o + s_rel;
                if s_start - o < 64 {
                    if let Some(e_rel) = text[s_start..].find("</summary>") {
                        let s_end = s_start + e_rel;
                        let summ = text[s_start + 9..s_end].trim().to_string();
                        if let Some(parent) = stack.last_mut() {
                            parent.2 = true;
                        }
                        stack.push((summ, s_end + 10, false));
                        pos = s_end + 10;
                        continue;
                    }
                }
            }
            pos = o + 8;
        } else {
            let c = i_close.unwrap();
            if let Some((summ, body_start, has_child)) = stack.pop() {
                if !has_child && body_start <= c {
                    blocks.push((summ, text[body_start..c].to_string()));
                }
            }
            pos = c + 10;
        }
    }
    blocks
}

/// Clean Hugo Markdown annotations (`+++(...)+++`, `[[P...]]`, `[[OLD|NEW]]`, bold/blockquote/HTML)
/// into clean prose for training data generation.
pub fn clean_markdown_prose(raw: &str) -> String {
    static GLOSS_RE: OnceLock<Regex> = OnceLock::new();
    static EDIT_RE: OnceLock<Regex> = OnceLock::new();
    static PAGE_RE: OnceLock<Regex> = OnceLock::new();
    static TAG_RE: OnceLock<Regex> = OnceLock::new();
    static WS_RE: OnceLock<Regex> = OnceLock::new();

    let gloss_re = GLOSS_RE.get_or_init(|| Regex::new(r"\+\+\+\([^)]*\)\+\+\+").unwrap());
    let edit_re = EDIT_RE.get_or_init(|| Regex::new(r"\[\[[^\]|]+\|([^\]]+)\]\]").unwrap());
    let page_re = PAGE_RE.get_or_init(|| Regex::new(r"\[\[(?:P[^\]]+|\?\?)\]\]").unwrap());
    let tag_re = TAG_RE.get_or_init(|| Regex::new(r"<[^>]+>").unwrap());
    let ws_re = WS_RE.get_or_init(|| Regex::new(r"[ \t]+").unwrap());

    let s = gloss_re.replace_all(raw, "");
    let s = edit_re.replace_all(&s, "$1");
    let s = page_re.replace_all(&s, "");
    let s = tag_re.replace_all(&s, "");
    let s = s
        .replace("**", "")
        .replace("__", "")
        .replace("`", "")
        .replace("''", "\"")
        .replace("‘‘", "“")
        .replace("’’", "”");

    let mut out_lines = Vec::new();
    for line in s.lines() {
        let trimmed = line.trim_start_matches(['>', '#', ' ', '\t', '-', '*']).trim();
        if trimmed.is_empty() {
            continue;
        }
        // Skip noisy OCR or editorial artifact lines
        if trimmed.contains("॥।")
            || trimmed.contains("[[")
            || trimmed.contains("http")
            || trimmed.contains("($")
        {
            continue;
        }
        // Skip lines with significant Latin text
        let latin = trimmed.chars().filter(|c| c.is_ascii_alphabetic()).count();
        if latin > 4 {
            continue;
        }
        let deva = trimmed
            .chars()
            .filter(|&c| ('\u{0900}'..='\u{097F}').contains(&c) || ('\u{0B80}'..='\u{0BFF}').contains(&c))
            .count();
        if deva < 12 {
            continue;
        }
        out_lines.push(ws_re.replace_all(trimmed, " ").into_owned());
    }
    out_lines.join(" ")
}

/// Split a long prose paragraph into sentence/clause chunks whose Extended-SLP1 length fits `max_eslp`.
fn chunk_prose(text: &str, max_eslp: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_len = 0usize;

    // Split softly on sentence boundaries (। ॥ . ? ! ;) or word boundaries
    for token in text.split_whitespace() {
        let tlen = encode_devanagari(token).len() + 1;
        if cur_len + tlen > max_eslp && !cur.is_empty() {
            if cur_len >= 18 {
                chunks.push(cur.trim().to_string());
            }
            cur.clear();
            cur_len = 0;
        }
        if tlen > max_eslp {
            continue; // skip abnormally long unbroken token
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(token);
        cur_len += tlen;

        // Flush on strong sentence delimiter if chunk is already reasonably sized
        if cur_len >= max_eslp * 2 / 3
            && (token.ends_with('।') || token.ends_with('॥') || token.ends_with('.'))
        {
            chunks.push(cur.trim().to_string());
            cur.clear();
            cur_len = 0;
        }
    }
    if cur_len >= 18 {
        chunks.push(cur.trim().to_string());
    }
    chunks
}

fn is_heldout_rts_path(path: &Path) -> bool {
    let s = path.to_string_lossy();
    HELDOUT_RTS_CHAPTER_PREFIXES.iter().any(|p| s.contains(p))
}

/// Heuristic per-character Sanskrit vs Tamil auxiliary supervision for clean Devanāgarī Maṇipravāḷa
/// (where ground-truth 2-script boundaries aren't explicit).
fn infer_skt_flags_from_alignment(mangled_eslp: &[u8], ops: &[u16], force_mode: Option<u8>) -> Vec<u8> {
    let n = mangled_eslp.len();
    if let Some(v) = force_mode {
        return mangled_eslp
            .iter()
            .map(|&b| {
                if b > 1 && !matches!(b, b' ' | b'\n' | b',' | b'.' | b'|' | b'}' | b'?' | b'!' | b'"' | b'(' | b')') {
                    v
                } else {
                    0
                }
            })
            .collect();
    }

    let mut flags = vec![2u8; n];
    let mut i = 0;
    while i < n {
        if mangled_eslp[i] <= 1 || mangled_eslp[i] == b' ' || mangled_eslp[i] == b'\n' {
            flags[i] = 0;
            i += 1;
            continue;
        }
        let start = i;
        while i < n && mangled_eslp[i] > 1 && mangled_eslp[i] != b' ' && mangled_eslp[i] != b'\n' {
            i += 1;
        }
        let slice_b = &mangled_eslp[start..i];
        let slice_ops = &ops[start..i];
        let has_edit = slice_ops.iter().any(|&op| op != OP_KEEP);
        let has_tam_excl = slice_b.iter().any(|&b| matches!(b, b'V' | b'Z' | b'$' | b'@' | b'#'));
        let has_skt_excl = slice_b.iter().any(|&b| {
            matches!(
                b,
                b'K' | b'G' | b'C' | b'J' | b'W' | b'Q' | b'T' | b'D' | b'P' | b'B' | b'S' | b'z' | b'f' | b'F' | b'H'
            )
        });
        for k in start..i {
            if ops[k] != OP_KEEP {
                flags[k] = 1;
            } else if has_edit || has_skt_excl {
                // In hybrid words, Tamil-exclusive chars stay 0, Sanskrit chars 1
                if matches!(mangled_eslp[k], b'V' | b'Z' | b'$' | b'@' | b'#') {
                    flags[k] = 0;
                } else if has_tam_excl {
                    flags[k] = 2; // uncertain hybrid boundary
                } else {
                    flags[k] = 1;
                }
            } else if has_tam_excl {
                flags[k] = 0;
            } else {
                flags[k] = 2; // neutral word
            }
        }
    }
    flags
}

/// Build one aligned `TrainingExample` from `(mangled, clean)`. Returns `None` if unalignable.
fn make_example(
    source: &str,
    mangled: &str,
    clean: &str,
    max_seq_eslp: usize,
    force_skt: Option<u8>,
) -> Option<TrainingExample> {
    let clean_norm = normalize_final_anusvara(clean);
    let em = encode_devanagari(mangled);
    let ec = encode_devanagari(&clean_norm);
    if em.is_empty() || em.len() > max_seq_eslp || ec.len() > max_seq_eslp + 32 {
        return None;
    }
    let ops = align_eslp_exact(&em.eslp, &ec.eslp)?;
    // Verify exact roundtrip reconstruction!
    let rebuilt = apply_ops_to_encoded(&em, &ops);
    if rebuilt != clean_norm {
        return None;
    }
    let skt = infer_skt_flags_from_alignment(&em.eslp, &ops, force_skt);
    Some(TrainingExample {
        source: source.to_string(),
        mangled: mangled.to_string(),
        clean: clean_norm,
        ids: em.vocab_ids(),
        cats: em.phon_cats(),
        ops,
        skt,
    })
}

/// Synthesize a Maṇipravāḷa hybrid chunk from pure Sanskrit text by attaching Tamil suffixes
/// to Sanskrit stems and wrapping in Tamil Maṇipravāḷa framing clauses.
fn synthesize_manipravala_from_sanskrit<R: Rng>(skt_chunk: &str, rng: &mut R) -> String {
    let words: Vec<&str> = skt_chunk.split_whitespace().collect();
    if words.is_empty() {
        return skt_chunk.to_string();
    }
    let mut out_words = Vec::with_capacity(words.len() + 2);
    for w in words {
        let stripped = w.trim_end_matches(['।', '॥', ',', '.', ';', ':']);
        let punct = &w[stripped.len()..];
        let chars: Vec<char> = stripped.chars().collect();
        if chars.len() >= 4 && rng.random_bool(0.35) {
            // Strip common Sanskrit nominative/accusative ending (`ः`, `म्`, `ं`) before attaching Tamil suffix
            let stem = stripped
                .strip_suffix("म्")
                .or_else(|| stripped.strip_suffix('ः'))
                .or_else(|| stripped.strip_suffix('ं'))
                .unwrap_or(stripped);
            if stem.chars().count() >= 3 {
                let suf = SYNTH_TAMIL_SUFFIXES[rng.random_range(0..SYNTH_TAMIL_SUFFIXES.len())];
                out_words.push(format!("{stem}{suf}{punct}"));
                continue;
            }
        }
        out_words.push(w.to_string());
    }
    let body = out_words.join(" ");
    if rng.random_bool(0.65) {
        let (pre, post) = SYNTH_TAMIL_FRAMES[rng.random_range(0..SYNTH_TAMIL_FRAMES.len())];
        format!("{pre}{body}{post}")
    } else {
        body
    }
}

/// Convert Tamil-alveolar spellings (`ऩ्ऱ`, `ऱ्ऱ`, `ऩ`) in clean Maṇipravāḷa to `NoAlveolar`
/// (`ण्ड्र`, `ट्र`, `न`) so `NoAlveolar` training pairs teach the model to preserve `ण्ड्र`/`ट्र`
/// Tamil words (like `strI-dharma-paddhati`) rather than rewriting them.
fn to_no_alveolar_tamil(s: &str) -> String {
    s.replace("ऩ्ऱ", "ण्ड्र")
        .replace("ऱ्ऱ", "ट्र")
        .replace('ऩ', "न")
}

/// Strip intra-word compound hyphens (`-`, `–`) in clean `विश्वास-प्रस्तुतिः` prose so the
/// model trains mostly on realistic unhyphenated Maṇipravāḷa compounds like `SVB` and `SDP`.
fn strip_intra_word_hyphens(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (i, &c) in chars.iter().enumerate() {
        if (c == '-' || c == '–')
            && i > 0
            && i + 1 < chars.len()
            && !chars[i - 1].is_whitespace()
            && !chars[i + 1].is_whitespace()
        {
            continue;
        }
        out.push(c);
    }
    out
}

/// Check if a silver Maṇipravāḷa chunk looks genuinely clean (not already Tamil-mangled).
fn looks_clean_manipravala(chunk: &str) -> bool {
    // Reject chunks containing telltale mangled Sanskrit strings
    for bad in [
        "अर्त्त",
        "तर्म",
        "क्रुष्ण",
        "स्म्रुदि",
        "प्रदिबात्य",
        "उबदेस",
        "कुरुबर",
        "प्रह्म",
        "पक्ति",
        "स्रुदि",
        "च्रुदि",
    ] {
        if chunk.contains(bad) {
            return false;
        }
    }
    true
}

/// Build the full training (`train.jsonl`) and held-out validation (`val.jsonl`) datasets.
pub fn build_datasets(cfg: &BuildDataConfig) -> Result<BuildStats, String> {
    fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("create out_dir {}: {e}", cfg.out_dir.display()))?;

    let mut gold_mp_train: Vec<String> = Vec::new();
    let mut gold_mp_val: Vec<String> = Vec::new();
    let mut two_script_train: Vec<String> = Vec::new();
    let mut two_script_val: Vec<String> = Vec::new();
    let mut silver_mp_train: Vec<String> = Vec::new();
    let mut pure_skt_train: Vec<String> = Vec::new();
    let mut pure_tam_train: Vec<String> = Vec::new();
    let mut pure_tam_val: Vec<String> = Vec::new();

    // 1. Harvest RTS sarva-prastutiH
    let rts_sp = cfg
        .vishvasa_root
        .join("rAmAnujIyam/content/tattvam/venkaTa-nAtha-shAkhA/venkaTanAthaH/rahasya-traya-sAraH/sarva-prastutiH");
    if rts_sp.is_dir() {
        for entry in WalkDir::new(&rts_sp).into_iter().flatten() {
            let p = entry.path();
            if !p.is_file() || p.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let Ok(txt) = fs::read_to_string(p) else {
                continue;
            };
            let is_val = is_heldout_rts_path(p);
            for (summ, body) in parse_leaf_details(&txt) {
                let key = summ.split(" - ").next().unwrap_or("").trim();
                let cleaned = clean_markdown_prose(&body);
                if cleaned.is_empty() {
                    continue;
                }
                let chunks = chunk_prose(&cleaned, cfg.max_seq_eslp - 40);
                if key == "४२तमाहोबिल-यतिः" || key == "विश्वास-प्रस्तुतिः" || key == "मूलम्" {
                    if is_val {
                        gold_mp_val.extend(chunks);
                    } else {
                        gold_mp_train.extend(chunks);
                    }
                } else if key == "मूलम् (त॰प॰)" {
                    if is_val {
                        pure_tam_val.extend(chunks);
                    } else {
                        pure_tam_train.extend(chunks);
                    }
                } else if !is_val
                    && (key.starts_with("१७५० गोपाल-देशिकः") || key.starts_with("१७५५ श्रीनिवासः"))
                {
                    for c in chunks {
                        if looks_clean_manipravala(&c) {
                            silver_mp_train.push(c);
                        }
                    }
                } else if !is_val
                    && (key.starts_with("नीलमेघः")
                        || key.starts_with("१९०७ भारद्वाज")
                        || key.starts_with("श्रीशैल-श्रीनिवासः")
                        || key.starts_with("परकाल-यतिः"))
                {
                    pure_skt_train.extend(chunks);
                }
            }
        }
    }

    // 2. Harvest RTS/mUlam/2-script (EXACT script-separated ground truth!)
    let rts_2s = cfg
        .vishvasa_root
        .join("rAmAnujIyam/content/tattvam/venkaTa-nAtha-shAkhA/venkaTanAthaH/rahasya-traya-sAraH/mUlam/2-script");
    if rts_2s.is_dir() {
        for entry in WalkDir::new(&rts_2s).into_iter().flatten() {
            let p = entry.path();
            if !p.is_file() || p.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let Ok(txt) = fs::read_to_string(p) else {
                continue;
            };
            let is_val = is_heldout_rts_path(p);
            for (_summ, body) in parse_leaf_details(&txt) {
                let cleaned = clean_markdown_prose(&body);
                if cleaned.is_empty() {
                    continue;
                }
                // Split into <=220-char chunks (char count, since Tamil converts ~1.5x to eslp)
                let mut cur = String::new();
                for w in cleaned.split_whitespace() {
                    if cur.chars().count() + w.chars().count() > 210 && !cur.is_empty() {
                        if is_val {
                            two_script_val.push(cur.clone());
                        } else {
                            two_script_train.push(cur.clone());
                        }
                        cur.clear();
                    }
                    if !cur.is_empty() {
                        cur.push(' ');
                    }
                    cur.push_str(w);
                }
                if cur.chars().count() >= 15 {
                    if is_val {
                        two_script_val.push(cur);
                    } else {
                        two_script_train.push(cur);
                    }
                }
            }
        }
    }

    // 3. Harvest pure Tamil Divyaprabandham mUlam (ZERO Sanskrit mangling!)
    let dp_mulam = cfg
        .vishvasa_root
        .join("rAmAnujIyam/content/kAvyam/drAviDam/4k-divya-prabandha/mUlam.md");
    if dp_mulam.is_file() {
        if let Ok(txt) = fs::read_to_string(&dp_mulam) {
            let cleaned = clean_markdown_prose(&txt);
            let chunks = chunk_prose(&cleaned, cfg.max_seq_eslp - 40);
            for (idx, c) in chunks.into_iter().enumerate() {
                if idx % 10 == 0 {
                    pure_tam_val.push(c);
                } else {
                    pure_tam_train.push(c);
                }
            }
        }
    }

    // Also harvest pure Tamil sentences from श्रीधरः (त) in RTS (sentences with zero Sanskrit asp/voiced stops)
    if rts_sp.is_dir() {
        for entry in WalkDir::new(&rts_sp).into_iter().flatten() {
            let p = entry.path();
            if !p.is_file() || p.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let Ok(txt) = fs::read_to_string(p) else {
                continue;
            };
            let is_val = is_heldout_rts_path(p);
            for (summ, body) in parse_leaf_details(&txt) {
                if summ.starts_with("श्रीधरः (त)") {
                    let cleaned = clean_markdown_prose(&body);
                    for c in chunk_prose(&cleaned, cfg.max_seq_eslp - 40) {
                        // Only keep purely Tamil lines (high Tamil marker density, no mangled Sanskrit clues)
                        let tam_m = c.chars().filter(|&x| matches!(x, 'ऩ' | 'ऱ' | 'ऴ' | 'ऎ' | 'ऒ')).count();
                        let len = c.chars().count().max(1);
                        if tam_m * 100 / len >= 9 && looks_clean_manipravala(&c) {
                            if is_val {
                                pure_tam_val.push(c);
                            } else {
                                pure_tam_train.push(c);
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Harvest broad pure Sanskrit (Dharmaśāstra EXCLUDING strI-dharmaH, Vedānta, Epics)
    let dharma_root = cfg.vishvasa_root.join("kalpAntaram/content/dharmaH");
    let extra_skt_roots = [
        dharma_root,
        cfg.vishvasa_root.join("rAmAnujIyam/content/tattvam/rAmAnujaH/brahma-sUtrANi/shrI-bhAShyam"),
        cfg.vishvasa_root.join("rAmAnujIyam/content/tattvam/rAmAnujaH/vedArtha-sangrahaH"),
        cfg.vishvasa_root.join("rAmAyaNam/content/vAlmIkIyam"),
    ];
    for root in extra_skt_roots {
        if !root.is_dir() {
            continue;
        }
        for entry in WalkDir::new(&root).into_iter().flatten() {
            let p = entry.path();
            if !p.is_file() || p.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let ps = p.to_string_lossy();
            // STRICT ZERO-LEAKAGE EXCLUSIONS!
            if ps.contains("strI-dharma")
                || ps.contains("shrI-vachana-bhUShaNam")
                || ps.contains("/en/")
                || ps.contains("/hi/")
                || ps.contains("/kn/")
                || ps.contains("/ta_")
            {
                continue;
            }
            let Ok(txt) = fs::read_to_string(p) else {
                continue;
            };
            // Skip files containing Tamil-extension chars (we only want pure Sanskrit here)
            if txt.contains('ऩ') || txt.contains('ऱ') || txt.contains('ऴ') {
                continue;
            }
            let blocks = parse_leaf_details(&txt);
            let sources: Vec<String> = if blocks.is_empty() {
                vec![txt]
            } else {
                blocks
                    .into_iter()
                    .filter(|(s, _)| {
                        s.starts_with("मूलम्")
                            || s.starts_with("विश्वास-प्रस्तुतिः")
                            || s.contains("भाष्य")
                    })
                    .map(|(_, b)| b)
                    .collect()
            };
            for b in sources {
                let cleaned = clean_markdown_prose(&b);
                if cleaned.is_empty() {
                    continue;
                }
                pure_skt_train.extend(chunk_prose(&cleaned, cfg.max_seq_eslp - 60));
                if pure_skt_train.len() >= cfg.max_sanskrit_chunks * 2 {
                    break;
                }
            }
            if pure_skt_train.len() >= cfg.max_sanskrit_chunks * 2 {
                break;
            }
        }
    }

    let mut rng = StdRng::seed_from_u64(cfg.seed);

    // 5. Harvest dictionary-mined CRE-A native Tamil sentences + Madras Tamil Lexicon (mangled, clean) pairs
    // + sampled MW/Apte Sanskrit dictionary headwords (gives broad Dharmaśāstra/Vedānta/literary Sanskrit coverage!)
    let mut dict_pair_jobs: Vec<(String, String)> = Vec::new();
    let data_dir = Path::new("data");
    if let Ok(raw_crea) = fs::read_to_string(data_dir.join("crea_tamil_sents.txt")) {
        let mut sents: Vec<String> = raw_crea
            .lines()
            .map(str::trim)
            .filter(|s| s.chars().count() >= 20)
            .map(String::from)
            .collect();
        sents.shuffle(&mut rng);
        sents.truncate(4500);
        pure_tam_train.extend(sents);
    }
    if let Ok(raw_pairs) = fs::read_to_string(data_dir.join("lexicon_skt_tam_pairs.tsv")) {
        let mut pairs: Vec<(String, String)> = raw_pairs
            .lines()
            .filter_map(|l| {
                let (m, c) = l.split_once('\t')?;
                Some((m.trim().to_string(), c.trim().to_string()))
            })
            .collect();
        pairs.shuffle(&mut rng);
        // Pack 4–6 dictionary pairs per Maṇipravāḷa context sentence (2 epochs of shuffling)
        for _ in 0..3 {
            pairs.shuffle(&mut rng);
            for chunk in pairs.chunks(5) {
                let (pre, post) = SYNTH_TAMIL_FRAMES[rng.random_range(0..SYNTH_TAMIL_FRAMES.len())];
                let m_body = chunk.iter().map(|(m, _)| m.as_str()).collect::<Vec<_>>().join(", ");
                let c_body = chunk.iter().map(|(_, c)| c.as_str()).collect::<Vec<_>>().join(", ");
                dict_pair_jobs.push((format!("{pre}{m_body}{post}"), format!("{pre}{c_body}{post}")));
            }
        }
    }
    // Sample diverse Sanskrit headwords from data/sanskrit.fst (MW + Apte + Sabdasagara + DCS)
    // and pack them into Maṇipravāḷa hybrid chunks!
    if let Ok(fst_bytes) = fs::read(data_dir.join("sanskrit.fst")) {
        if let Ok(set) = fst::Set::new(fst_bytes) {
            use fst::Streamer;
            let mut all_skt: Vec<String> = Vec::new();
            let mut stream = set.stream();
            while let Some(k) = stream.next() {
                if (5..=20).contains(&k.len()) {
                    // Only take words containing non-trivial Sanskrit phonemes (voiced/asp/sibilant/vocalic r)
                    if k.iter().any(|&b| {
                        matches!(
                            b,
                            b'K' | b'G' | b'C' | b'J' | b'W' | b'Q' | b'T' | b'D' | b'P' | b'B' | b'S' | b'z' | b'f' | b'F'
                        )
                    }) {
                        all_skt.push(crate::codec::decode_eslp(k));
                    }
                }
            }
            all_skt.shuffle(&mut rng);
            all_skt.truncate(45_000);
            for chunk in all_skt.chunks(7) {
                pure_skt_train.push(chunk.join(" "));
            }
        }
    }

    // Shuffle and cap oversized pools deterministically
    silver_mp_train.shuffle(&mut rng);
    silver_mp_train.truncate(cfg.max_silver_chunks);
    pure_skt_train.shuffle(&mut rng);
    pure_skt_train.truncate(cfg.max_sanskrit_chunks + 6000);
    pure_tam_train.shuffle(&mut rng);
    pure_tam_train.truncate(cfg.max_tamil_chunks + 4500);

    eprintln!(
        "[build-data] Harvested chunks: gold_mp_train={}, gold_mp_val={}, 2script_train={}, 2script_val={}, silver_mp={}, pure_skt={}, pure_tam_train={}, pure_tam_val={}",
        gold_mp_train.len(),
        gold_mp_val.len(),
        two_script_train.len(),
        two_script_val.len(),
        silver_mp_train.len(),
        pure_skt_train.len(),
        pure_tam_train.len(),
        pure_tam_val.len(),
    );

    // Prepare parallel jobs for training examples
    enum RawJob {
        CleanMp { src: &'static str, text: String, profile: DegradeProfile, identity: bool },
        TwoScript { src: &'static str, text: String, heavy: bool, preserve_alv: bool },
        PureSkt { src: &'static str, text: String, make_hybrid: bool, profile: DegradeProfile },
        PureTamil { src: &'static str, text: String, preserve_alv: bool },
        DirectPair { src: &'static str, mangled: String, clean: String },
    }

    let mut train_jobs: Vec<RawJob> = Vec::new();
    for (m, c) in dict_pair_jobs {
        train_jobs.push(RawJob::DirectPair { src: "madras_dict_pairs", mangled: m, clean: c });
    }

    // Gold clean Maṇipravāḷa: 4 diverse profiles + identity (idempotency!)
    for c in gold_mp_train {
        train_jobs.push(RawJob::CleanMp { src: "rts_gold_std", text: c.clone(), profile: DegradeProfile::Standard, identity: false });
        train_jobs.push(RawJob::CleanMp { src: "rts_gold_noalv", text: c.clone(), profile: DegradeProfile::NoAlveolar, identity: false });
        train_jobs.push(RawJob::CleanMp { src: "rts_gold_scribal", text: c.clone(), profile: DegradeProfile::Scribal, identity: false });
        train_jobs.push(RawJob::CleanMp { src: "rts_gold_heavy", text: c.clone(), profile: DegradeProfile::HeavyScribal, identity: false });
        train_jobs.push(RawJob::CleanMp { src: "rts_gold_partial", text: c.clone(), profile: DegradeProfile::Partial, identity: false });
        if rng.random_bool(0.35) {
            train_jobs.push(RawJob::CleanMp { src: "rts_gold_id", text: c, profile: DegradeProfile::Standard, identity: true });
        }
    }

    // 2-script RTS mUlam: 4 profiles with exact Sanskrit/Tamil boundaries
    for c in two_script_train {
        train_jobs.push(RawJob::TwoScript { src: "rts_2script_std", text: c.clone(), heavy: false, preserve_alv: true });
        train_jobs.push(RawJob::TwoScript { src: "rts_2script_noalv", text: c.clone(), heavy: false, preserve_alv: false });
        train_jobs.push(RawJob::TwoScript { src: "rts_2script_heavy", text: c.clone(), heavy: true, preserve_alv: true });
        train_jobs.push(RawJob::TwoScript { src: "rts_2script_heavy_noalv", text: c, heavy: true, preserve_alv: false });
    }

    // Silver clean Maṇipravāḷa: 2 profiles each
    for c in silver_mp_train {
        train_jobs.push(RawJob::CleanMp { src: "rts_silver_scribal", text: c.clone(), profile: DegradeProfile::Scribal, identity: false });
        train_jobs.push(RawJob::CleanMp { src: "rts_silver_heavy", text: c, profile: DegradeProfile::HeavyScribal, identity: false });
    }

    // Broad Sanskrit + Synthetic Maṇipravāḷa Hybrids!
    for c in pure_skt_train {
        let prof = match rng.random_range(0..4) {
            0 => DegradeProfile::Standard,
            1 => DegradeProfile::NoAlveolar,
            2 => DegradeProfile::Scribal,
            _ => DegradeProfile::HeavyScribal,
        };
        let make_hybrid = rng.random_bool(0.45);
        train_jobs.push(RawJob::PureSkt {
            src: if make_hybrid { "synth_mp_hybrid" } else { "pure_sanskrit" },
            text: c,
            make_hybrid,
            profile: prof,
        });
    }

    // Pure Tamil negatives (both alveolar-preserved and `ण्ड्र/ट्र` no-alveolar style!)
    for c in pure_tam_train {
        train_jobs.push(RawJob::PureTamil { src: "pure_tamil_alv", text: c.clone(), preserve_alv: true });
        if rng.random_bool(0.45) {
            train_jobs.push(RawJob::PureTamil { src: "pure_tamil_noalv", text: c, preserve_alv: false });
        }
    }

    // Validation jobs (held-out RTS chapters + held-out 2-script + held-out pure Tamil!)
    let mut val_jobs: Vec<RawJob> = Vec::new();
    for c in gold_mp_val {
        val_jobs.push(RawJob::CleanMp { src: "val_rts_scribal", text: c.clone(), profile: DegradeProfile::Scribal, identity: false });
        val_jobs.push(RawJob::CleanMp { src: "val_rts_heavy", text: c, profile: DegradeProfile::HeavyScribal, identity: false });
    }
    for c in two_script_val {
        val_jobs.push(RawJob::TwoScript { src: "val_2script_std", text: c.clone(), heavy: false, preserve_alv: true });
        val_jobs.push(RawJob::TwoScript { src: "val_2script_heavy", text: c, heavy: true, preserve_alv: false });
    }
    for c in pure_tam_val {
        val_jobs.push(RawJob::PureTamil { src: "val_pure_tamil", text: c, preserve_alv: true });
    }

    let process_job = |idx: usize, job: &RawJob, base_seed: u64, max_eslp: usize| -> Option<TrainingExample> {
        let mut r = StdRng::seed_from_u64(base_seed.wrapping_add((idx as u64).wrapping_mul(6364136223846793005)));
        match job {
            RawJob::CleanMp { src, text, profile, identity } => {
                let base_clean = if r.random_bool(0.75) {
                    strip_intra_word_hyphens(text)
                } else {
                    text.clone()
                };
                let mut clean = normalize_final_anusvara(&base_clean);
                if *profile == DegradeProfile::NoAlveolar {
                    clean = to_no_alveolar_tamil(&clean);
                }
                let mangled = if *identity {
                    clean.clone()
                } else {
                    degrade_text(&clean, *profile, &mut r)
                };
                make_example(src, &mangled, &clean, max_eslp, None)
            }
            RawJob::TwoScript { src, text, heavy, preserve_alv } => {
                let (mangled, clean, _char_flags) = degrade_two_script(text, *heavy, *preserve_alv, &mut r);
                make_example(src, &mangled, &clean, max_eslp, None)
            }
            RawJob::PureSkt { src, text, make_hybrid, profile } => {
                let clean = if *make_hybrid {
                    synthesize_manipravala_from_sanskrit(text, &mut r)
                } else {
                    text.clone()
                };
                let mangled = degrade_text(&clean, *profile, &mut r);
                let force_skt = if *make_hybrid { None } else { Some(1) };
                make_example(src, &mangled, &clean, max_eslp, force_skt)
            }
            RawJob::PureTamil { src, text, preserve_alv } => {
                // Roundtrip pure Tamil so `preserve_alv=false` generates genuine `ण्ड्र/ट्र` Tamil negatives
                let tam = if *preserve_alv {
                    text.clone()
                } else {
                    roundtrip_through_deficient_tamil(text, false, false)
                };
                make_example(src, &tam, &tam, max_eslp, Some(0))
            }
            RawJob::DirectPair { src, mangled, clean } => {
                make_example(src, mangled, clean, max_eslp, None)
            }
        }
    };

    let train_results: Vec<Option<TrainingExample>> = train_jobs
        .par_iter()
        .enumerate()
        .map(|(i, j)| process_job(i, j, cfg.seed, cfg.max_seq_eslp))
        .collect();
    let val_results: Vec<Option<TrainingExample>> = val_jobs
        .par_iter()
        .enumerate()
        .map(|(i, j)| process_job(i, j, cfg.seed ^ 0xA5A5_5A5A, cfg.max_seq_eslp))
        .collect();

    let mut stats = BuildStats::default();
    let mut train_examples: Vec<TrainingExample> = Vec::new();
    for res in train_results {
        if let Some(ex) = res {
            *stats.by_source.entry(ex.source.clone()).or_insert(0) += 1;
            train_examples.push(ex);
        } else {
            stats.skipped_unalignable += 1;
        }
    }
    let mut val_examples: Vec<TrainingExample> = Vec::new();
    for res in val_results {
        if let Some(ex) = res {
            *stats.by_source.entry(ex.source.clone()).or_insert(0) += 1;
            val_examples.push(ex);
        } else {
            stats.skipped_unalignable += 1;
        }
    }

    // Shuffle train examples so batches have diverse mixtures
    train_examples.shuffle(&mut rng);
    stats.train_examples = train_examples.len();
    stats.val_examples = val_examples.len();

    write_jsonl(&cfg.out_dir.join("train.jsonl"), &train_examples)?;
    write_jsonl(&cfg.out_dir.join("val.jsonl"), &val_examples)?;

    Ok(stats)
}

fn write_jsonl(path: &Path, items: &[TrainingExample]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    for item in items {
        let line = serde_json::to_string(item).map_err(|e| format!("serialize json: {e}"))?;
        w.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}
