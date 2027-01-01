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
    "yuqEya",
    "yuqEyavaV",
    "yuqEyavan",
    "vuqEya",
    "millAmal",
    "yillAmal",
    "illAmal",
    "millAda",
    "yillAda",
    "illAda",
    "yAga",
    "yAVa",
    "yAn2a",
    "yAy",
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

/// Returns `true` if `eslp` contains an adjacent pair of stops with conflicting voicing
/// (voiceless stop directly adjacent to voiced stop, e.g. `td` in `मुहुर्त्दत्तिल्` or `tB` in `अत्भुत`).
/// Both Sanskrit (`खरि च` 8.4.55 / `झलां जश् झशि` 8.4.53) and Tamil forbid mixed-voicing stop clusters.
#[inline]
pub fn has_illegal_mixed_voicing_stop_cluster(eslp: &[u8]) -> bool {
    #[inline]
    fn stop_voicing(b: u8) -> i8 {
        match b {
            b'k' | b'K' | b'c' | b'C' | b'w' | b'W' | b't' | b'T' | b'p' | b'P' => 1,
            b'g' | b'G' | b'j' | b'J' | b'q' | b'Q' | b'd' | b'D' | b'b' | b'B' => -1,
            _ => 0,
        }
    }
    for win in eslp.windows(2) {
        let v0 = stop_voicing(win[0]);
        let v1 = stop_voicing(win[1]);
        if v0 != 0 && v1 != 0 && v0 != v1 {
            return true;
        }
    }
    false
}

#[inline]
fn is_vowel_eslp(b: u8) -> bool {
    matches!(
        b,
        b'a' | b'A' | b'i' | b'I' | b'u' | b'U' | b'f' | b'F' | b'x' | b'X' | b'e' | b'E' | b'o' | b'O' | b'@' | b'#'
    )
}

/// Returns `true` if `ops` deletes a solitary non-glide consonant (not adjacent to any other
/// consonant — i.e., intervocalic or word-boundary `V C V` / `V C #`, like `साम` -> `स`),
/// or deletes a word-final inherent `a` (`साम` -> `सम्`, since Tamil never adds epenthetic final `-a`).
/// Genuine Tamil-mangling consonant deletions only occur in consonant clusters (geminate collapse
/// `र्त्त->र्थ`/`स्वर्क्क->स्वर्ग`, `म्ह->ह्म`, `यक्ञ->यज्ञ`) or Tamil glides `y`/`v`.
#[inline]
pub fn has_illegal_solitary_consonant_deletion(word_eslp: &[u8], ops: &[u16]) -> bool {
    let n = word_eslp.len().min(ops.len());
    for i in 0..n {
        if ops[i] == crate::codec::OP_DEL {
            let c = word_eslp[i];
            if i + 1 == n && c == b'a' {
                return true;
            }
            if !is_vowel_eslp(c) && c != b'y' && c != b'v' {
                let prev_cons = i > 0 && !is_vowel_eslp(word_eslp[i - 1]);
                let next_cons = i + 1 < n && !is_vowel_eslp(word_eslp[i + 1]);
                if !prev_cons && !next_cons {
                    return true;
                }
            }
        }
    }
    false
}

/// Tamil verbal / participial / compound endings in Extended-SLP1 (checked by `is_native_tamil`).
const TAMIL_VERBAL_SUFFIXES_ESLP: &[&str] = &[
    "ttakkavE",
    "ttakkadu",
    "ttakkavaV",
    "ttakkavan",
    "ttakkavar",
    "ttakka",
    "takkavE",
    "takkadu",
    "takka",
    "kkappaqugiZa",
    "kkappaqugiRqa",
    "kkappaqum",
    "kkappaqqa",
    "kkappadu",
    "kkir2ArgaL",
    "kkiZArgaL",
    "kkiZavaV",
    "kkiZavan",
    "kkiZadu",
    "kkiZa",
    "kkum",
    "kkavum",
    "kkoLLaveRqum",
    "kkoLLum",
    "kkoLLa",
    "kkoRqu",
    "kkoRqa",
    "mAwwAL",
    "mAwwAr",
    "mAwwA",
    "ppaqqadu",
    "ppaqugiRqa",
    "ppaqugiZa",
    "ppaqum",
    "ppaqqa",
    "veRqum",
    "veRqiya",
    "viqugiZa",
    "viqum",
    "pOgiZa",
    "pOgum",
    "irukkiZa",
    "irukkum",
    "irundu",
    "dE",
    "dAl",
    "dAle",
    "du",
    "da",
    "gaLE",
    "gaL",
    "gaLukku",
    "gaLil",
    "gaLAl",
    "kkaL",
    "yE",
    "yil",
    "yAl",
];

enum FstIndex {
    /// Extended-SLP1 `fst::Set` (our compiled `sanskrit.fst` / `tamil_native.fst`).
    EslpSet(Set<Vec<u8>>),
    /// Legacy Harvard-Kyoto `fst::Map` (`doc_curation` `padas.fst`, `nominal-stems.fst`, ...).
    HkMap(Map<Vec<u8>>),
}

impl FstIndex {
    #[inline]
    fn contains_eslp(&self, eslp: &[u8]) -> bool {
        match self {
            FstIndex::EslpSet(s) => s.contains(eslp),
            FstIndex::HkMap(m) => eslp_to_hk(eslp).is_some_and(|hk| m.contains_key(&hk)),
        }
    }
}

pub struct SanskritLexicon {
    sanskrit: Vec<FstIndex>,
    tamil_native: Option<Set<Vec<u8>>>,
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
    /// Load dual Extended-SLP1 FSTs (`sanskrit.fst`, `tamil_native.fst`) and/or legacy
    /// `doc_curation` Harvard-Kyoto FST maps from `dir`.
    pub fn load_from_dir(dir: &Path) -> Option<Self> {
        let mut sanskrit = Vec::new();
        let mut tamil_native = None;

        let skt_fst = dir.join("sanskrit.fst");
        if skt_fst.is_file() {
            if let Ok(bytes) = fs::read(&skt_fst) {
                if let Ok(set) = Set::new(bytes) {
                    sanskrit.push(FstIndex::EslpSet(set));
                }
            }
        }
        let tam_fst = dir.join("tamil_native.fst");
        if tam_fst.is_file() {
            if let Ok(bytes) = fs::read(&tam_fst) {
                if let Ok(set) = Set::new(bytes) {
                    tamil_native = Some(set);
                }
            }
        }
        if sanskrit.is_empty() {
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
                        if let Ok(map) = Map::new(bytes) {
                            sanskrit.push(FstIndex::HkMap(map));
                        }
                    }
                }
            }
        }
        if sanskrit.is_empty() && tamil_native.is_none() {
            None
        } else {
            Some(Self {
                sanskrit,
                tamil_native,
            })
        }
    }

    /// Auto-discover lexicon directory (prefers compiled `data/sanskrit.fst` + `data/tamil_native.fst`).
    pub fn auto_discover() -> Option<Self> {
        if let Ok(d) = std::env::var("MANIPRAVAALIFIER_LEXICON_DIR") {
            if !d.is_empty() {
                if let Some(lex) = Self::load_from_dir(Path::new(&d)) {
                    return Some(lex);
                }
            }
        }
        let mut cands: Vec<PathBuf> = vec![
            PathBuf::from("data"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data"),
            PathBuf::from("models"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"),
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

    /// Exact lookup of an Extended-SLP1 token across loaded Sanskrit FSTs.
    #[inline]
    pub fn contains_slp1(&self, slp1: &[u8]) -> bool {
        if slp1.len() < 2 {
            return false;
        }
        self.sanskrit.iter().any(|s| s.contains_eslp(slp1))
    }

    /// Check whether an Extended-SLP1 token (or its stem before Tamil inflectional suffixes)
    /// is an attested native Tamil word in `tamil_native.fst`.
    pub fn is_native_tamil(&self, eslp: &[u8]) -> bool {
        let Some(ref tam) = self.tamil_native else {
            return false;
        };
        if eslp.len() < 3 {
            return false;
        }
        if tam.contains(eslp) {
            return true;
        }
        // Check stem after stripping common Tamil suffixes (`गळ्`, `त्तै`, `त्तिल्`, `आल्`, `उक्कु`, `उम्`, `दै`, etc.)
        for suf in TAMIL_SUFFIXES_ESLP {
            let sb = suf.as_bytes();
            if eslp.len() > sb.len() + 2 && eslp.ends_with(sb) {
                let stem = &eslp[..eslp.len() - sb.len()];
                if tam.contains(stem) {
                    return true;
                }
            }
        }
        // Handle Tamil case/verbal/participial endings on native stems (e.g. `मुदलियदै`, `कडमैगळ्`, `पार्क्कत्तक्कवै`)
        for extra_suf in TAMIL_VERBAL_SUFFIXES_ESLP {
            let sb = extra_suf.as_bytes();
            if eslp.len() > sb.len() + 2 && eslp.ends_with(sb) {
                let stem = &eslp[..eslp.len() - sb.len()];
                if tam.contains(stem) {
                    return true;
                }
            }
        }
        // Check 2-part native Tamil compound (with optional Tamil sandhi geminate `k/c/t/p` at seam)
        if eslp.len() >= 8 {
            for split in 4..=(eslp.len() - 4) {
                if tam.contains(&eslp[..split]) {
                    let tail = &eslp[split..];
                    if tam.contains(tail) {
                        return true;
                    }
                    if tail.len() >= 5
                        && matches!(tail[0], b'k' | b'c' | b't' | b'p')
                        && tail[0] == tail[1]
                        && tam.contains(&tail[1..])
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Score how strongly a candidate Extended-SLP1 word is attested as a Sanskrit word
    /// (either whole word, stem + Tamil suffix, or 2-part Sanskrit compound + optional Tamil suffix).
    /// Returns a small calibrated bonus in `[0.0, 2.5]` (log-prob scale).
    pub fn sanskrit_attestation_bonus(&self, eslp: &[u8]) -> f32 {
        // Exact match or Sanskrit visarga-o sandhi (`-o` -> `-aH`, e.g. अथातो -> अथातः, धर्मो -> धर्मः)
        if self.contains_slp1_or_o_sandhi(eslp) {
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
                if stem.ends_with(b"E") && stem.len() >= 4 {
                    let mut alt = stem.to_vec();
                    *alt.last_mut().unwrap() = b'A';
                    if self.contains_slp1(&alt) {
                        return 1.7;
                    }
                }
                // Handle final `a` dropped before vowel-initial Tamil suffix (`अर्त्तम` -> `अर्थ` + `म`)
                if stem.len() >= 4 {
                    let mut with_a = stem.to_vec();
                    with_a.push(b'a');
                    if self.contains_slp1(&with_a) {
                        return 1.5;
                    }
                }
            }
        }
        // Also check 2-part Sanskrit compound directly (strict >=4+4 or >=8 total so 3+3 MW root stubs never collide!)
        if eslp.len() >= 8 && self.check_two_part_compound(eslp) {
            return 1.4;
        }
        // Also check Tamil `-ै` (`E`) feminine adaptation directly (`विधवै` -> `विधवा`)
        if eslp.ends_with(b"E") && eslp.len() >= 4 {
            let mut alt = eslp.to_vec();
            *alt.last_mut().unwrap() = b'A';
            if self.contains_slp1(&alt) {
                return 1.8;
            }
        }
        0.0
    }

    fn contains_slp1_or_o_sandhi(&self, eslp: &[u8]) -> bool {
        if self.contains_slp1(eslp) {
            return true;
        }
        if eslp.ends_with(b"o") && eslp.len() >= 4 {
            let mut alt = eslp[..eslp.len() - 1].to_vec();
            alt.extend_from_slice(b"aH");
            if self.contains_slp1(&alt) {
                return true;
            }
            // Also check savarna-dirgha compound + visarga-o (e.g. `aTAto` = `aTa` + `ataH`)
            if alt.len() >= 6 && self.check_two_part_compound(&alt) {
                return true;
            }
        }
        false
    }

    fn check_stem_or_compound(&self, stem: &[u8]) -> bool {
        if self.contains_slp1_or_o_sandhi(stem) {
            return true;
        }
        // Final anusvāra / m normalization
        if stem.ends_with(b"m") && stem.len() >= 4 && self.contains_slp1(&stem[..stem.len() - 1]) {
            return true;
        }
        if stem.len() >= 8 && self.check_two_part_compound(stem) {
            return true;
        }
        false
    }

    fn check_two_part_compound(&self, s: &[u8]) -> bool {
        let n = s.len();
        if n < 8 {
            return false;
        }
        for split in 4..=(n - 4) {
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
        let input_has_mixed_voicing = has_illegal_mixed_voicing_stop_cluster(word_eslp);
        let base_has_new_mixed_voicing =
            !input_has_mixed_voicing && has_illegal_mixed_voicing_stop_cluster(&base_cand);
        let base_has_illegal_del = has_illegal_solitary_consonant_deletion(word_eslp, base_ops);
        if base_has_illegal_del && self.contains_slp1(word_eslp) {
            return vec![OP_KEEP; n];
        }
        let has_tam_excl = word_eslp
            .iter()
            .any(|&b| matches!(b, b'V' | b'Z' | b'$' | b'@' | b'#'));
        let input_is_native_tamil = self.is_native_tamil(word_eslp);

        // Dual-dictionary OOV rescue mode:
        // When the neural 1-best is NOT attested in `sanskrit.fst` AND input is NOT a native Tamil word
        // (or introduces a phonotactically illegal mixed-voicing stop cluster like `मुहुर्त्दत्तिल्`,
        // or deletes a solitary intervocalic consonant like `साम` -> `स`),
        // inspect the 5 least-confident positions regardless of threshold so `sanskrit.fst` (MW+Apte+DCS)
        // can rescue overconfident single-char slips (e.g. अधातो->अथातो, स्वयम्बुवा->स्वयम्भुवा,
        // पापिष्टन्->पापिष्ठन्, विदवै->विधवै, च्मसान->श्मशान, पुभुक्षु->बुभुक्षु, समस्कृत->संस्कृत).
        let oov_rescue =
            (!input_is_native_tamil && base_bonus == 0.0) || base_has_new_mixed_voicing || base_has_illegal_del;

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
                if oov_rescue || top1_p < uncertainty_threshold {
                    cands.truncate(3);
                    uncertain_positions.push((i, cands));
                }
            }
        }

        if uncertain_positions.is_empty()
            && !(input_is_native_tamil && !orig_all_keep && base_bonus == 0.0)
        {
            return base_ops.to_vec();
        }
        // Cap beam branching to the 5 most uncertain positions
        if uncertain_positions.len() > 5 {
            uncertain_positions.sort_by(|a, b| a.1[0].1.total_cmp(&b.1[0].1));
            uncertain_positions.truncate(5);
        }

        // Beam search over the uncertain positions (max 48 candidates)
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
            next_beam.truncate(48);
            beam = next_beam;
        }

        // Always include all-KEEP in beam if input is an attested native Tamil word
        // or if the base prediction introduces an illegal mixed-voicing stop cluster or truncation!
        let all_keep_ops = vec![OP_KEEP; n];
        if (input_is_native_tamil || base_has_new_mixed_voicing || base_has_illegal_del)
            && !beam.iter().any(|(o, _)| o == &all_keep_ops)
        {
            let mut keep_delta = 0.0f32;
            for i in 0..n {
                if base_ops[i] != OP_KEEP {
                    keep_delta +=
                        word_log_probs[i][OP_KEEP as usize] - word_log_probs[i][base_ops[i] as usize];
                }
            }
            beam.push((all_keep_ops, keep_delta));
        }

        // Check whether ANY edited candidate in the beam is attested in Sanskrit FST
        let any_edit_attested_skt = beam.iter().any(|(ops, _)| {
            !ops.iter().all(|&o| o == OP_KEEP)
                && self.sanskrit_attestation_bonus(&apply_ops(word_eslp, ops)) > 0.0
        });

        let mut best_ops = base_ops.to_vec();
        let mut best_total = f32::NEG_INFINITY;
        for (ops, neural_delta) in beam {
            let cand_eslp = apply_ops(word_eslp, &ops);
            let is_keep = ops.iter().all(|&o| o == OP_KEEP);
            let raw_skt_bonus = self.sanskrit_attestation_bonus(&cand_eslp);
            // Scale Sanskrit bonus slightly higher in OOV rescue mode so attested Sanskrit words beat OOV typos
            let skt_bonus = if oov_rescue {
                raw_skt_bonus * 2.2
            } else {
                raw_skt_bonus
            };
            let tam_keep_bonus = if is_keep && input_is_native_tamil {
                if !any_edit_attested_skt {
                    // Input is an attested native Tamil word and NO edit produces a valid Sanskrit word!
                    // Hard-protect native Tamil words (कडमैगळ्, कडैसि, मुदलियदै, पार्क्कत्तक्कवै) against OOV chimeras.
                    12.0
                } else {
                    0.4
                }
            } else {
                0.0
            };
            let tam_guard = if orig_all_keep && !is_keep {
                if has_tam_excl {
                    -2.5
                } else {
                    -1.4
                }
            } else {
                0.0
            };
            let voicing_penalty = if !is_keep
                && !input_has_mixed_voicing
                && has_illegal_mixed_voicing_stop_cluster(&cand_eslp)
            {
                -8.0
            } else {
                0.0
            };
            let del_penalty = if !is_keep && has_illegal_solitary_consonant_deletion(word_eslp, &ops) {
                -10.0
            } else {
                0.0
            };
            let total = neural_delta + skt_bonus + tam_keep_bonus + tam_guard + voicing_penalty + del_penalty;
            if total > best_total {
                best_total = total;
                best_ops = ops;
            }
        }

        best_ops
    }
}
