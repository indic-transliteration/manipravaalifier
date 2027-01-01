//! Pure Rust ONNX Runtime (`ort`) inference engine for the Extended-SLP1 Conformer
//! Maṇipravāḷifier edit-tagger.
//!
//! Features:
//! - Lazy, cached `ort::Session` with `intra_threads = 2` (CPU-friendly, never hogs cores)
//! - Sliding-window (`MAX_WINDOW = 512`, `OVERLAP = 64`) center-weighted logit blending
//! - Hard per-position phonetic legality masking (`codec::legal_ops_mask`)
//! - Optional Sanskrit FST word-level beam reranking (`lexicon::SanskritLexicon`)
//! - Optional multi-pass iterative refinement (`passes = 2`)
//! - Zero-corruption passthrough of Markdown, Latin, punctuation, and untouched Tamil words

use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::codec::{
    apply_ops_to_encoded, encode_devanagari, legal_ops_mask, EncodedText, NUM_EDIT_OPS, OP_KEEP,
};
use crate::lexicon::SanskritLexicon;
use crate::phonetic_guard::{mask_markdown_spans, restore_markdown_spans};

pub const MAX_WINDOW: usize = 512;
pub const OVERLAP: usize = 64;

static SESSION_CACHE: OnceLock<Mutex<HashMap<PathBuf, Session>>> = OnceLock::new();

#[derive(Debug, Clone)]
pub struct NeuralConfig {
    /// Directory containing `manipravaalifier_slp1.onnx` or `manipravaalifier_slp1_int8.onnx`.
    pub model_dir: Option<PathBuf>,
    /// Minimum probability required to apply a non-KEEP edit (default: `0.50`).
    /// Higher values make the model even more conservative on Tamil prose.
    pub edit_threshold: f32,
    /// Minimum `p_sanskrit` (from the auxiliary Sanskrit/Tamil head) to permit edits (default: `0.25`).
    pub min_sanskrit_prob: f32,
    /// Number of iterative refinement passes (`1` or `2`; default `1`).
    pub passes: usize,
    /// Whether to use the Sanskrit FST lexicon beam reranker on uncertain words.
    pub use_lexicon_rerank: bool,
    /// Uncertainty probability threshold below which FST beam reranking activates (default: `0.90`).
    pub rerank_uncertainty_threshold: f32,
    /// Prefer INT8 quantized ONNX if both FP32 and INT8 exist.
    pub prefer_int8: bool,
    /// Number of ONNX Runtime intra-op CPU threads (default: `1`, or `ORT_NUM_THREADS` env var).
    pub intra_threads: usize,
}

impl Default for NeuralConfig {
    fn default() -> Self {
        let env_threads = std::env::var("ORT_NUM_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(1);
        Self {
            model_dir: None,
            edit_threshold: 0.50,
            min_sanskrit_prob: 0.20,
            passes: 1,
            use_lexicon_rerank: true,
            rerank_uncertainty_threshold: 0.90,
            prefer_int8: false,
            intra_threads: env_threads,
        }
    }
}

pub fn default_model_dir() -> PathBuf {
    let manifest_cand = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
    if manifest_cand.is_dir() {
        return manifest_cand;
    }
    PathBuf::from("models")
}

pub fn resolve_onnx_model_path(model_dir: Option<&Path>, prefer_int8: bool) -> Option<PathBuf> {
    let base = match model_dir {
        Some(p) => p.to_path_buf(),
        None => match std::env::var("MANIPRAVAALIFIER_MODEL_DIR") {
            Ok(d) if !d.is_empty() => PathBuf::from(d),
            _ => default_model_dir(),
        },
    };
    let names = if prefer_int8 {
        ["manipravaalifier_slp1_int8.onnx", "manipravaalifier_slp1.onnx"]
    } else {
        ["manipravaalifier_slp1.onnx", "manipravaalifier_slp1_int8.onnx"]
    };
    for fname in names {
        let cand = base.join(fname);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

pub fn resolve_ort_dylib_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    for cand in [
        "/usr/lib/libonnxruntime.so",
        "/usr/local/lib/libonnxruntime.so",
        "/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
    ] {
        let pb = PathBuf::from(cand);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let pattern = format!(
            "{home}/gitland/python_venv/lib/python*/site-packages/onnxruntime/capi/libonnxruntime.so*"
        );
        if let Ok(paths) = glob::glob(&pattern) {
            for p in paths.flatten() {
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn ensure_ort_initialized() -> Result<(), String> {
    static INIT: OnceLock<Result<(), String>> = OnceLock::new();
    INIT.get_or_init(|| {
        let dylib = resolve_ort_dylib_path().ok_or_else(|| {
            "libonnxruntime.so not found (set ORT_DYLIB_PATH or install onnxruntime)".to_string()
        })?;
        let builder = ort::init_from(&dylib)
            .map_err(|e| format!("ort::init_from {}: {e}", dylib.display()))?;
        let _ = builder.commit();
        Ok(())
    })
    .clone()
}

pub fn is_neural_available(model_dir: Option<&Path>) -> bool {
    resolve_onnx_model_path(model_dir, false).is_some() && resolve_ort_dylib_path().is_some()
}

fn load_session(onnx_path: &Path, intra_threads: usize) -> Result<Session, String> {
    ensure_ort_initialized()?;
    Session::builder()
        .map_err(|e| format!("ort SessionBuilder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ort optimization level: {e}"))?
        .with_intra_threads(intra_threads.max(1))
        .map_err(|e| format!("ort intra_threads: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("ort inter_threads: {e}"))?
        .with_config_entry("session.intra_op.allow_spinning", "0")
        .map_err(|e| format!("ort intra_op spinning: {e}"))?
        .with_config_entry("session.inter_op.allow_spinning", "0")
        .map_err(|e| format!("ort inter_op spinning: {e}"))?
        .commit_from_file(onnx_path)
        .map_err(|e| format!("ort commit_from_file {}: {e}", onnx_path.display()))
}

fn log_softmax_masked(logits: &[f32], mask: &[bool; NUM_EDIT_OPS]) -> [f32; NUM_EDIT_OPS] {
    let mut max_v = f32::NEG_INFINITY;
    for i in 0..NUM_EDIT_OPS {
        if mask[i] && logits[i] > max_v {
            max_v = logits[i];
        }
    }
    let mut sum_exp = 0.0f64;
    for i in 0..NUM_EDIT_OPS {
        if mask[i] {
            sum_exp += ((logits[i] - max_v) as f64).exp();
        }
    }
    let log_z = max_v as f64 + sum_exp.max(1e-12).ln();
    let mut out = [f32::NEG_INFINITY; NUM_EDIT_OPS];
    for i in 0..NUM_EDIT_OPS {
        if mask[i] {
            out[i] = (logits[i] as f64 - log_z) as f32;
        }
    }
    out
}

/// Run a single sliding-window ONNX pass over an `EncodedText`.
/// Returns `(blended_edit_logits, blended_skt_prob)` per position.
fn infer_encoded(
    session: &mut Session,
    enc: &EncodedText,
) -> Result<(Vec<[f32; NUM_EDIT_OPS]>, Vec<f32>), String> {
    let total = enc.len();
    if total == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let vocab_ids = enc.vocab_ids();
    let phon_cats = enc.phon_cats();

    let mut acc_logits = vec![[0.0f32; NUM_EDIT_OPS]; total];
    let mut acc_skt = vec![0.0f32; total];
    let mut acc_w = vec![0.0f32; total];

    let step = MAX_WINDOW - OVERLAP;
    let mut start = 0usize;
    while start < total {
        let end = (start + MAX_WINDOW).min(total);
        let win_len = end - start;

        let ids_i64: Vec<i64> = vocab_ids[start..end].iter().map(|&x| x as i64).collect();
        let cats_i64: Vec<i64> = phon_cats[start..end].iter().map(|&x| x as i64).collect();
        let mask_f32: Vec<f32> = vec![1.0f32; win_len];

        let t_ids = Tensor::from_array(([1usize, win_len], ids_i64))
            .map_err(|e| format!("tensor char_ids: {e}"))?;
        let t_cats = Tensor::from_array(([1usize, win_len], cats_i64))
            .map_err(|e| format!("tensor phon_cats: {e}"))?;
        let t_mask = Tensor::from_array(([1usize, win_len], mask_f32))
            .map_err(|e| format!("tensor attn_mask: {e}"))?;

        let outputs = session
            .run(ort::inputs![
                "char_ids" => t_ids,
                "phon_cats" => t_cats,
                "attn_mask" => t_mask,
            ])
            .map_err(|e| format!("ort run: {e}"))?;

        let (_, edit_slice) = outputs["edit_logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("extract edit_logits: {e}"))?;
        let (_, skt_slice) = outputs["skt_logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("extract skt_logits: {e}"))?;

        for (local_i, &skt_logit) in skt_slice.iter().enumerate().take(win_len) {
            let global_i = start + local_i;
            // Triangular center weighting so overlapping window boundaries blend smoothly
            let dist_edge = (local_i + 1).min(win_len - local_i) as f32;
            let w = if total <= MAX_WINDOW {
                1.0
            } else {
                (dist_edge / (OVERLAP as f32 * 0.5)).clamp(0.1, 1.0)
            };
            let base = local_i * NUM_EDIT_OPS;
            for op in 0..NUM_EDIT_OPS {
                acc_logits[global_i][op] += w * edit_slice[base + op];
            }
            let skt_p = 1.0 / (1.0 + (-skt_logit).exp());
            acc_skt[global_i] += w * skt_p;
            acc_w[global_i] += w;
        }

        if end == total {
            break;
        }
        start += step;
    }

    for i in 0..total {
        let inv = 1.0 / acc_w[i].max(1e-6);
        for v in &mut acc_logits[i] {
            *v *= inv;
        }
        acc_skt[i] *= inv;
    }

    Ok((acc_logits, acc_skt))
}

/// Run neural Maṇipravāḷification on plain text (single or multi-pass).
pub fn neural_manipravaalify(
    text: &str,
    cfg: &NeuralConfig,
    lexicon: Option<&SanskritLexicon>,
) -> Result<String, String> {
    let onnx_path = resolve_onnx_model_path(cfg.model_dir.as_deref(), cfg.prefer_int8)
        .ok_or_else(|| "ONNX model not found (manipravaalifier_slp1.onnx)".to_string())?;

    let cache = SESSION_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .map_err(|_| "ONNX session cache poisoned".to_string())?;
    if !guard.contains_key(&onnx_path) {
        let sess = load_session(&onnx_path, cfg.intra_threads)?;
        guard.insert(onnx_path.clone(), sess);
    }
    let session = guard.get_mut(&onnx_path).unwrap();

    let mut cur = text.to_string();
    let num_passes = cfg.passes.max(1);

    for _pass in 0..num_passes {
        let enc = encode_devanagari(&cur);
        if enc.is_empty() {
            return Ok(cur);
        }
        let (logits, skt_probs) = infer_encoded(session, &enc)?;

        // Compute masked log-probs and initial argmax ops
        let n = enc.len();
        let mut log_probs = Vec::with_capacity(n);
        let mut ops = vec![OP_KEEP; n];

        for i in 0..n {
            let b = enc.eslp[i];
            let mask = legal_ops_mask(b);
            let lp = log_softmax_masked(&logits[i], &mask);
            // Pick best legal op
            let mut best_op = OP_KEEP;
            let mut best_lp = lp[OP_KEEP as usize];
            for op in 1..NUM_EDIT_OPS {
                if mask[op] && lp[op] > best_lp {
                    best_lp = lp[op];
                    best_op = op as u16;
                }
            }
            // Apply confidence & Sanskrit-ID gating
            if best_op != OP_KEEP {
                let p = best_lp.exp();
                if p < cfg.edit_threshold || skt_probs[i] < cfg.min_sanskrit_prob {
                    best_op = OP_KEEP;
                }
            }
            ops[i] = best_op;
            log_probs.push(lp);
        }

        // Tamil morphological safety guards + optional Sanskrit FST word-level beam reranking
        {
            let mut w_start = 0usize;
            while w_start < n {
                if is_word_eslp(enc.eslp[w_start]) {
                    let mut w_end = w_start;
                    while w_end < n && is_word_eslp(enc.eslp[w_end]) {
                        w_end += 1;
                    }
                    let word_slice = &enc.eslp[w_start..w_end];
                    let has_tam_excl = word_slice
                        .iter()
                        .any(|&b| matches!(b, b'V' | b'Z' | b'$' | b'@' | b'#'));

                    // Optional dual-dictionary FST beam reranking
                    if cfg.use_lexicon_rerank {
                        if let Some(lex) = lexicon {
                            let max_skt = skt_probs[w_start..w_end]
                                .iter()
                                .copied()
                                .fold(0.0f32, f32::max);
                            let has_any_edit = ops[w_start..w_end].iter().any(|&o| o != OP_KEEP);
                            if max_skt >= cfg.min_sanskrit_prob || has_any_edit || !lex.is_native_tamil(word_slice) {
                                let reranked = lex.rerank_word_ops(
                                    word_slice,
                                    &log_probs[w_start..w_end],
                                    &ops[w_start..w_end],
                                    cfg.rerank_uncertainty_threshold,
                                );
                                ops[w_start..w_end].copy_from_slice(&reranked);
                            }
                        }
                    }

                    // Guard 1: Never flip native Tamil retroflex `ळ` (`L`) -> `ल` (`l`) unless
                    // the edited word is attested in `sanskrit.fst` (protects `पार्क्कमाट्टाळ्`,
                    // `नम्मैयळिक्कुम्`, `ळिरण्डुक्कुम्`, `आळुमडैक्कलमॆऩ्`).
                    let any_l_flip = (w_start..w_end).any(|k| enc.eslp[k] == b'L' && ops[k] != OP_KEEP);
                    if any_l_flip {
                        let cand_eslp = crate::codec::apply_ops(word_slice, &ops[w_start..w_end]);
                        let attested_skt = lexicon
                            .map(|lex| lex.sanskrit_attestation_bonus(&cand_eslp) > 0.0)
                            .unwrap_or(false);
                        if has_tam_excl || !attested_skt {
                            for (k, op) in ops.iter_mut().enumerate().take(w_end).skip(w_start) {
                                if enc.eslp[k] == b'L' && *op != OP_KEEP {
                                    *op = OP_KEEP;
                                }
                            }
                        }
                    }

                    // Guard 2: Never devoice `ग` (`g`) -> `क` (`k`) at the start of Tamil plural suffix `गळ्` (`gaL`)
                    for (k, op) in ops.iter_mut().enumerate().take(w_end).skip(w_start) {
                        if enc.eslp[k] == b'g'
                            && k + 2 < w_end
                            && enc.eslp[k + 1] == b'a'
                            && enc.eslp[k + 2] == b'L'
                            && *op != OP_KEEP
                        {
                            *op = OP_KEEP;
                        }
                    }

                    // Guard 3: Never introduce a phonotactically illegal mixed-voicing stop cluster
                    // (e.g. `मुहुर्त्तत्तिल्` -> `मुहुर्त्दत्तिल्`) if the input word did not already have one.
                    if !crate::lexicon::has_illegal_mixed_voicing_stop_cluster(word_slice) {
                        let cand_eslp = crate::codec::apply_ops(word_slice, &ops[w_start..w_end]);
                        if crate::lexicon::has_illegal_mixed_voicing_stop_cluster(&cand_eslp) {
                            for op in ops.iter_mut().take(w_end).skip(w_start) {
                                *op = OP_KEEP;
                            }
                        }
                    }

                    // Guard 4: Never delete a solitary non-glide consonant (e.g. `साम` -> `स`).
                    if crate::lexicon::has_illegal_solitary_consonant_deletion(
                        word_slice,
                        &ops[w_start..w_end],
                    ) {
                        for op in ops.iter_mut().take(w_end).skip(w_start) {
                            *op = OP_KEEP;
                        }
                    }

                    w_start = w_end;
                } else {
                    w_start += 1;
                }
            }
        }

        let next = apply_ops_to_encoded(&enc, &ops);
        if next == cur {
            break;
        }
        cur = next;
    }

    Ok(cur)
}

#[inline]
fn is_word_eslp(b: u8) -> bool {
    b > 1
        && !matches!(
            b,
            b' ' | b'\n'
                | b','
                | b'.'
                | b';'
                | b':'
                | b'?'
                | b'!'
                | b'-'
                | b'"'
                | b'('
                | b')'
                | b'|'
                | b'}'
                | b'0'..=b'9'
        )
}

/// Markdown-safe neural Maṇipravāḷification (protects frontmatter, `<details>`, `<summary>`,
/// `[[P...]]`, `[[OLD|NEW]]`, `+++(...)+++`, inline code, URLs).
pub fn neural_manipravaalify_markdown(
    md: &str,
    cfg: &NeuralConfig,
    lexicon: Option<&SanskritLexicon>,
) -> Result<String, String> {
    let masked = mask_markdown_spans(md);
    // Process line by line (or paragraph by paragraph) so line breaks & Markdown structure stay exact
    let mut out_lines = Vec::new();
    for line in masked.masked.split('\n') {
        if line.trim().is_empty()
            || !line
                .chars()
                .any(|c| ('\u{0900}'..='\u{097F}').contains(&c))
        {
            out_lines.push(line.to_string());
        } else {
            out_lines.push(neural_manipravaalify(line, cfg, lexicon)?);
        }
    }
    let joined = out_lines.join("\n");
    Ok(restore_markdown_spans(&joined, &masked.slots))
}
