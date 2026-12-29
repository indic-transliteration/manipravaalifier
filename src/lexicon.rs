//! Memory-mapped Sanskrit FST lexicon (`padas.fst`, `nominal-stems.fst`, `dcs-stems.fst`,
//! `verb-stems.fst`, `avyayas.fst`) + Tamil Maṇipravāḷa suffix stripper + neural beam reranker.
//!
//! When the neural model is uncertain on 1–3 characters in a word (e.g. `पाग` -> `भाग` vs `पाक`,
//! or `प्रमादा` -> `प्रमाता` vs `प्रमादा`), enumerates top-K joint word candidates from the neural
//! log-probabilities and adds a calibrated FST-attestation bonus so invalid hybrid chimeras
//! (like `बाक`) are eliminated while contextual neural log-probs still disambiguate valid words.

use fst::{Map, Set};
use std::fs;
use std::path::{Path, PathBuf};

use crate::codec::{apply_ops, legal_ops_mask, NUM_EDIT_OPS, OP_KEEP};

/// Common Tamil Maṇipravāḷa suffixes in Extended-SLP1 (sorted longest-first at lookup).
/// Stripping these lets us check whether the preceding stem is a valid Sanskrit pada/stem!
const TAMIL_SUFFIXES_ESLP: &[&str] = &[
    // Long compound suffixes
    "ttin2uqEya",
    "ttiVuqEya",
    "ttilE",
    "ttil",
    "ttilIRu",
    "ttin2Al",
    "ttiVAl",
    "ttin2Ale",
    "ttiVAle",
    "ttin2",
    "ttiV",
    "ttukku",
    "ttukkAga",
    "ttAl",
    "ttAle",
    "ttE",
    "ttEkk",
    "ttEyum",
    "ttOqu",
    "ttOqe",
    "gaLukku",
    "gaLuqEya",
    "gaLAl",
    "gaLAle",
    "gaLil",
    "gaLilum",
    "gaLE",
    "gaLEyum",
    "gaLEp",
    "gaLEk",
    "gaLEc",
    "gaLEt",
    "gaL",
    "gaLum",
    "gaLAga",
    "gaLAn2a",
    "gaLAVa",
    "gaLAy",
    "gaLin",
    "gaLiV",
    "kkaLukku",
    "kkaLAl",
    "kkaLil",
    "kkaLE",
    "kkaL",
    "kkaLum",
    "kkaLin",
    "kkaLiV",
    "kkukku",
    "kku",
    "rkku",
    "rkkum",
    "AgeyAle",
    "AgEyAle",
    "AgEyAl",
    "Agir2a",
    "AgiZa",
    "Agum",
    "Aga",
    "Agavum",
    "An2a",
    "AVa",
    "An2avaV",
    "AVavaV",
    "Ayirukkum",
    "Ayirukkir2a",
    "AyirukkiZa",
    "Ayirundu",
    "Ay",
    "Al",
    "Ale",
    "Alum",
    "um",
    "ukku",
    "ukkAga",
    "uqEya",
    "uqan2",
    "uqaV",
    "ikku",
    "ikka",
    "ikkum",
    "ikkir2a",
    "ikkiZa",
    "ikkavum",
    "ikkappadu",
    "ikkappaqugiZa",
    "ittu",
    "itta",
    "ippdu",
    "ippadu",
    "ppaqqa",
    "ppaqum",
    "ppaqugiZa",
    "rgaL",
    "rgaLE",
    "rgaLAl",
    "rgaLil",
    "rgaLukku",
    "rAl",
    "rAle",
    "r",
    "V",
    "VAy",
    "VAl",
    "VE",
    "Vukku",
    "n",
    "nAl",
    "nE",
    "vE",
    "vAl",
    "vAle",
    "vil",
    "vum",
    "vukku",
    "vukkum",
    "vuqan",
    "vuqaV",
    "E",
    "Eyum",
    "Epp",
    "Ekk",
    "Ecc",
    "Ett",
    "il",
    "ile",
    "ilum",
    "iV",
    "iVAl",
    "iVAle",
    "iVuqEya",
    "Oqu",
    "Oqe",
    "en2r2u",
    "@VZu",
    "@VZum",
    "@VgiZa",
    "@Vbadu",
    "@VbE",
    "@Vnum",
    "@VVum",
    "muqEya",
    "muqEyavaV",
    "muqEyavan",
    "muqEyavaLAy",
    "mAga",
    "mAgac",
    "mAVa",
    "mAy",
    "mAl",
    "mAle",
    "mE",
    "m",
    "yAl",
    "yAle",
    "yil",
    "yile",
    "yilum",
    "yE",
    "yum",
    "tvam",
    "tva",
    "tvattE",
    "tvattil",
    "tvattAl",
    "tvattAle",
    "tvaNgaL",
    "tvaNgaLE",
    "tvaNgaLAl",
    "tvaNgaLAle",
    "Adi",
    "AdigaL",
    "AdigaLE",
    "AdigaLEyum",
    "AdigaLAl",
    "AdigaLAle",
    "AdigaLil",
    "AdigaLilum",
    "AdigaLukku",
    "rUpa",
    "rUpam",
    "rUpamAVa",
    "rUpamAga",
    "rUpamAy",
    "rUpeRa",
    "BUta",
    "BUtam",
    "BUtaV",
    "BUtarAga",
];

enum FstIndex {
    Map(Map<Vec<u8>>),
    Set(Set<Vec<u8>>),
}

impl FstIndex {
    #[inline]
    fn contains(&self, key: &[u8]) -> bool {
        match self {
            FstIndex::Map(m) => m.contains_key(key),
            FstIndex::Set(s) => s.contains(key),
        }
    }
}

pub struct SanskritLexicon {
    indices: Vec<FstIndex>,
}

fn eslp_to_hk(slp1: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(slp1.len() + 8);
    for &b in slp1 {
        let s: &[u8] = match b {
            b'K' => b"kh",
            b'G' => b"gh",
            b'N' => b"G",
            b'C' => b"ch",
            b'J' => b"jh",
            b'Y' => b"J",
            b'w' => b"T",
            b'W' => b"Th",
            b'q' => b"D",
            b'Q' => b"Dh",
            b'R' => b"N",
            b'T' => b"th",
            b'D' => b"dh",
            b'P' => b"ph",
            b'B' => b"bh",
            b'S' => b"z",
            b'z' => b"S",
            b'f' => b"R",
            b'F' => b"RR",
            b'x' => b"lR",
            b'X' => b"lRR",
            b'E' => b"ai",
            b'O' => b"au",
            b'\'' => b"'",
            b'@' | b'#' | b'V' | b'Z' | b'$' => return None, // Tamil-exclusive chars cannot be pure Sanskrit
            _ => {
                out.push(b);
                continue;
            }
        };
        out.extend_from_slice(s);
    }
    Some(out)
}

impl SanskritLexicon {
    /// Load FST files (`fst::Map` or `fst::Set`) from `dir` (looks for `padas.fst`,
    /// `nominal-stems.fst`, `dcs-stems.fst`, `verb-stems.fst`, `avyayas.fst`).
    pub fn load_from_dir(dir: &Path) -> Option<Self> {
        let mut indices = Vec::new();
        for name in [
            "padas.fst",
            "nominal-stems.fst",
            "dcs-stems.fst",
            "verb-stems.fst",
            "avyayas.fst",
        ] {
            let p = dir.join(name);
            if p.is_file() {
                if let Ok(bytes) = fs::read(&p) {
                    if let Ok(map) = Map::new(bytes.clone()) {
                        indices.push(FstIndex::Map(map));
                    } else if let Ok(set) = Set::new(bytes) {
                        indices.push(FstIndex::Set(set));
                    }
                }
            }
        }
        if indices.is_empty() {
            None
        } else {
            Some(Self { indices })
        }
    }

    /// Auto-discover Sanskrit FST lexicon directory from env or standard local checkouts.
    pub fn auto_discover() -> Option<Self> {
        if let Ok(d) = std::env::var("MANIPRAVAALIFIER_LEXICON_DIR") {
            if !d.is_empty() {
                if let Some(lex) = Self::load_from_dir(Path::new(&d)) {
                    return Some(lex);
                }
            }
        }
        let mut cands: Vec<PathBuf> = vec![
            PathBuf::from("data/vocabulary"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/vocabulary"),
        ];
        if let Ok(home) = std::env::var("HOME") {
            cands.push(
                PathBuf::from(&home)
                    .join("gitland/sanskrit-coders/doc_curation/doc_curation/llm/proofreader/data/vocabulary"),
            );
        }
        for c in cands {
            if c.is_dir() {
                if let Some(lex) = Self::load_from_dir(&c) {
                    return Some(lex);
                }
            }
        }
        None
    }

    /// Exact lookup of an Extended-SLP1 token across all loaded Sanskrit FSTs (stored in Harvard-Kyoto).
    #[inline]
    pub fn contains_slp1(&self, slp1: &[u8]) -> bool {
        if slp1.len() < 2 {
            return false;
        }
        let Some(hk) = eslp_to_hk(slp1) else {
            return false;
        };
        self.indices.iter().any(|s| s.contains(&hk))
    }

    /// Score how strongly a candidate Extended-SLP1 word is attested as a Sanskrit word
    /// (either whole word, stem + Tamil suffix, or 2-part Sanskrit compound + optional Tamil suffix).
    /// Returns a small calibrated bonus in `[0.0, 2.5]` (log-prob scale).
    pub fn sanskrit_attestation_bonus(&self, eslp: &[u8]) -> f32 {
        // Contains Tamil-exclusive phonemes in root? Check after stripping suffix only
        if self.contains_slp1(eslp) {
            return 2.2;
        }
        // Check Sanskrit stem after stripping common Maṇipravāḷa Tamil suffixes
        for suf in TAMIL_SUFFIXES_ESLP {
            let sb = suf.as_bytes();
            if eslp.len() > sb.len() + 2 && eslp.ends_with(sb) {
                let stem = &eslp[..eslp.len() - sb.len()];
                if self.check_stem_or_compound(stem) {
                    return 1.8;
                }
                // Handle Tamil `-ै` (`E`) adaptation of Sanskrit `-आ` (`A`) feminines (`विधवै` -> `विधवा`)
                if stem.ends_with(b"E") {
                    let mut alt = stem.to_vec();
                    *alt.last_mut().unwrap() = b'A';
                    if self.check_stem_or_compound(&alt) {
                        return 1.6;
                    }
                }
                // Handle final `a` dropped before vowel-initial Tamil suffix (`अर्त्तम` -> `अर्थ` + `म`)
                let mut with_a = stem.to_vec();
                with_a.push(b'a');
                if self.check_stem_or_compound(&with_a) {
                    return 1.5;
                }
            }
        }
        // Check 2-part Sanskrit compound directly (e.g. `veda` + `arTa`)
        if eslp.len() >= 6 && self.check_two_part_compound(eslp) {
            return 1.4;
        }
        0.0
    }

    fn check_stem_or_compound(&self, stem: &[u8]) -> bool {
        if self.contains_slp1(stem) {
            return true;
        }
        // Final anusvāra / m normalization
        if stem.ends_with(b"m") && stem.len() >= 4 && self.contains_slp1(&stem[..stem.len() - 1]) {
            return true;
        }
        if stem.len() >= 6 && self.check_two_part_compound(stem) {
            return true;
        }
        false
    }

    fn check_two_part_compound(&self, s: &[u8]) -> bool {
        let n = s.len();
        for split in 3..=(n.saturating_sub(3)) {
            if self.contains_slp1(&s[..split]) && self.contains_slp1(&s[split..]) {
                return true;
            }
        }
        false
    }

    /// Rerank uncertain edit positions within a single word using top-K joint beam search
    /// over neural character log-probabilities + calibrated FST attestation bonus.
    pub fn rerank_word_ops(
        &self,
        word_eslp: &[u8],
        word_log_probs: &[[f32; NUM_EDIT_OPS]],
        base_ops: &[u16],
        uncertainty_threshold: f32,
    ) -> Vec<u16> {
        let n = word_eslp.len();
        if !(3..=48).contains(&n) {
            return base_ops.to_vec();
        }

        let base_cand = apply_ops(word_eslp, base_ops);
        let base_bonus = self.sanskrit_attestation_bonus(&base_cand);
        let orig_all_keep = base_ops.iter().all(|&o| o == OP_KEEP);
        let has_tam_excl = word_eslp
            .iter()
            .any(|&b| matches!(b, b'V' | b'Z' | b'$' | b'@' | b'#'));

        // If the neural 1-best already has an edit (i.e. neural knows it's Sanskrit)
        // yet is NOT attested in the Sanskrit FST, widen the uncertainty search threshold
        // so FST can rescue single-character slips like अधातो->अथातो, स्वयम्बुवा->स्वयम्भुवा, पापिष्टन्->पापिष्ठन्.
        let eff_thresh = if !orig_all_keep && base_bonus == 0.0 {
            uncertainty_threshold.max(0.992)
        } else {
            uncertainty_threshold
        };

        // Find positions where the top-1 neural probability is uncertain (< eff_thresh)
        let mut uncertain_positions: Vec<(usize, Vec<(u16, f32)>)> = Vec::new();
        for i in 0..n {
            let mask = legal_ops_mask(word_eslp[i]);
            let mut cands: Vec<(u16, f32)> = (0..NUM_EDIT_OPS)
                .filter(|&op| mask[op])
                .map(|op| (op as u16, word_log_probs[i][op]))
                .collect();
            cands.sort_by(|a, b| b.1.total_cmp(&a.1));
            if cands.len() >= 2 {
                let top1_p = cands[0].1.exp();
                if top1_p < eff_thresh {
                    cands.truncate(3);
                    uncertain_positions.push((i, cands));
                }
            }
        }

        if uncertain_positions.is_empty() {
            return base_ops.to_vec();
        }
        // Cap beam branching to the 5 most uncertain positions
        if uncertain_positions.len() > 5 {
            uncertain_positions.sort_by(|a, b| a.1[0].1.total_cmp(&b.1[0].1));
            uncertain_positions.truncate(5);
        }

        // Beam search over the uncertain positions (max 32 candidates)
        let mut beam: Vec<(Vec<u16>, f32)> = vec![(base_ops.to_vec(), 0.0)];
        for (pos, cands) in &uncertain_positions {
            let mut next_beam: Vec<(Vec<u16>, f32)> = Vec::new();
            for (ops, score) in &beam {
                for &(op, lp) in cands {
                    let mut new_ops = ops.clone();
                    let old_lp = word_log_probs[*pos][ops[*pos] as usize];
                    new_ops[*pos] = op;
                    next_beam.push((new_ops, score + (lp - old_lp)));
                }
            }
            next_beam.sort_by(|a, b| b.1.total_cmp(&a.1));
            next_beam.truncate(32);
            beam = next_beam;
        }

        // Score each candidate = neural_delta_logp + calibrated FST bonus
        let mut best_ops = base_ops.to_vec();
        let mut best_total = f32::NEG_INFINITY;
        for (ops, neural_delta) in beam {
            let cand_eslp = apply_ops(word_eslp, &ops);
            let bonus = self.sanskrit_attestation_bonus(&cand_eslp);
            let tam_guard = if orig_all_keep && ops.iter().any(|&o| o != OP_KEEP) {
                if has_tam_excl {
                    -2.0
                } else {
                    -1.2
                }
            } else {
                0.0
            };
            let total = neural_delta + bonus + tam_guard;
            if total > best_total {
                best_total = total;
                best_ops = ops;
            }
        }

        best_ops
    }
}
