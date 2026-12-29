//! Comprehensive evaluation harness for Maṇipravāḷifiers.
//!
//! Measures:
//! - Character Error Rate (CER ↓)
//! - Word Error Rate (WER ↓)
//! - Sanskrit Restoration Precision / Recall / F1 (↑)
//! - Pure Tamil False-Positive Rate (FPR ↓)
//! - Exact-sentence match & CPU latency (ms/sentence)

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Deserialize)]
pub struct BenchmarkSuite {
    pub case: Vec<BenchmarkCase>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BenchmarkCase {
    pub id: String,
    pub category: String,
    pub input: String,
    pub expected: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CategoryMetrics {
    pub cases: usize,
    pub cer_pct: f64,
    pub wer_pct: f64,
    pub word_edit_precision_pct: f64,
    pub word_edit_recall_pct: f64,
    pub word_edit_f1_pct: f64,
    pub exact_match_pct: f64,
    pub false_positive_words: usize,
    pub total_unchanged_words: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalReport {
    pub engine: String,
    pub overall: CategoryMetrics,
    pub by_category: BTreeMap<String, CategoryMetrics>,
    pub avg_ms_per_case: f64,
    pub sample_diffs: Vec<(String, String, String, String)>,
}

pub fn load_benchmark_suite(path: &Path) -> Result<BenchmarkSuite, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    toml::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))
}

fn char_levenshtein(a: &str, b: &str) -> usize {
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    if av.len() < bv.len() {
        return char_levenshtein(b, a);
    }
    let mut prev: Vec<usize> = (0..=bv.len()).collect();
    let mut curr = vec![0usize; bv.len() + 1];
    for (i, &ac) in av.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in bv.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bv.len()]
}

#[derive(Default)]
struct Accum {
    cases: usize,
    exact: usize,
    char_edits: usize,
    ref_chars: usize,
    word_errors: usize,
    ref_words: usize,
    tp_words: usize,
    fp_words: usize,
    fn_words: usize,
    unchanged_words: usize,
}

impl Accum {
    fn add(&mut self, inp: &str, pred: &str, gold: &str) {
        self.cases += 1;
        if pred == gold {
            self.exact += 1;
        }
        self.char_edits += char_levenshtein(pred, gold);
        self.ref_chars += gold.chars().count().max(1);

        let iw: Vec<&str> = inp.split_whitespace().collect();
        let pw: Vec<&str> = pred.split_whitespace().collect();
        let gw: Vec<&str> = gold.split_whitespace().collect();
        self.ref_words += gw.len().max(1);

        if iw.len() == pw.len() && iw.len() == gw.len() {
            for ((i, p), g) in iw.iter().zip(pw.iter()).zip(gw.iter()) {
                if p != g {
                    self.word_errors += 1;
                }
                let needed_edit = i != g;
                let made_edit = i != p;
                if !needed_edit {
                    self.unchanged_words += 1;
                    if made_edit {
                        self.fp_words += 1;
                    }
                } else if p == g {
                    self.tp_words += 1;
                } else {
                    self.fn_words += 1;
                    if made_edit {
                        self.fp_words += 1;
                    }
                }
            }
        } else {
            // Fallback word-level edit distance if token counts differ
            self.word_errors += word_levenshtein(&pw, &gw);
        }
    }

    fn finalize(&self) -> CategoryMetrics {
        let cer = 100.0 * self.char_edits as f64 / self.ref_chars.max(1) as f64;
        let wer = 100.0 * self.word_errors as f64 / self.ref_words.max(1) as f64;
        let prec = if self.tp_words + self.fp_words == 0 {
            100.0
        } else {
            100.0 * self.tp_words as f64 / (self.tp_words + self.fp_words) as f64
        };
        let rec = if self.tp_words + self.fn_words == 0 {
            100.0
        } else {
            100.0 * self.tp_words as f64 / (self.tp_words + self.fn_words) as f64
        };
        let f1 = if prec + rec == 0.0 {
            0.0
        } else {
            2.0 * prec * rec / (prec + rec)
        };
        CategoryMetrics {
            cases: self.cases,
            cer_pct: (cer * 100.0).round() / 100.0,
            wer_pct: (wer * 100.0).round() / 100.0,
            word_edit_precision_pct: (prec * 100.0).round() / 100.0,
            word_edit_recall_pct: (rec * 100.0).round() / 100.0,
            word_edit_f1_pct: (f1 * 100.0).round() / 100.0,
            exact_match_pct: (10000.0 * self.exact as f64 / self.cases.max(1) as f64).round()
                / 100.0,
            false_positive_words: self.fp_words,
            total_unchanged_words: self.unchanged_words,
        }
    }
}

fn word_levenshtein(a: &[&str], b: &[&str]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &aw) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bw) in b.iter().enumerate() {
            let cost = usize::from(aw != bw);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

pub fn evaluate_engine<F>(engine_name: &str, suite: &BenchmarkSuite, mut f: F) -> EvalReport
where
    F: FnMut(&str) -> String,
{
    let mut overall = Accum::default();
    let mut by_cat: BTreeMap<String, Accum> = BTreeMap::new();
    let mut sample_diffs = Vec::new();

    let t0 = Instant::now();
    for c in &suite.case {
        let pred = f(&c.input);
        overall.add(&c.input, &pred, &c.expected);
        by_cat
            .entry(c.category.clone())
            .or_default()
            .add(&c.input, &pred, &c.expected);
        if pred != c.expected && sample_diffs.len() < 15 {
            sample_diffs.push((
                c.id.clone(),
                c.input.clone(),
                pred,
                c.expected.clone(),
            ));
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    EvalReport {
        engine: engine_name.to_string(),
        overall: overall.finalize(),
        by_category: by_cat
            .into_iter()
            .map(|(k, v)| (k, v.finalize()))
            .collect(),
        avg_ms_per_case: (elapsed_ms / suite.case.len().max(1) as f64 * 100.0).round() / 100.0,
        sample_diffs,
    }
}
