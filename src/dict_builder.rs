//! Builds compact dual Extended-SLP1 FST lexicons (`sanskrit.fst` + `tamil_native.fst`)
//! and real Tamil-lexicon `(mangled_deva, clean_skt_deva)` etymology pairs directly from
//! local `indic-dict` Babylon dictionaries (`mw-cologne`, `apte-1957`, `shabda-sAgara`,
//! `tamil_lexicon`, `crea_dev`, `divya-p_pArthasArathi_dev`) and `doc_curation` FSTs.

use fst::{Map, SetBuilder, Streamer};
use regex::Regex;
use sanscript::tamil::{
    transliterate_tamil_with_options, TamilTranscribeMode, TamilTransliterateOptions,
};
use sanscript::transliterate_named;
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::codec::{align_eslp_exact, encode_devanagari};
use crate::phonetic_guard::is_phonetically_compatible;

#[derive(Debug, Clone)]
pub struct BuildDictsConfig {
    pub indic_dict_root: PathBuf,
    pub doc_curation_vocab_dir: PathBuf,
    pub vishvasa_root: PathBuf,
    pub out_dir: PathBuf,
}

impl Default for BuildDictsConfig {
    fn default() -> Self {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/home/vvasuki".to_string());
        let h = PathBuf::from(home);
        Self {
            indic_dict_root: h.join("gitland/indic-dict/dicts"),
            doc_curation_vocab_dir: h
                .join("gitland/sanskrit-coders/doc_curation/doc_curation/llm/proofreader/data/vocabulary"),
            vishvasa_root: h.join("gitland/vishvAsa"),
            out_dir: PathBuf::from("data"),
        }
    }
}

#[derive(Debug, Default)]
pub struct BuildDictsStats {
    pub sanskrit_entries: usize,
    pub tamil_native_entries: usize,
    pub etymology_pairs: usize,
}

fn is_pure_slp1_sanskrit(eslp: &[u8]) -> bool {
    if eslp.len() < 2 || eslp.len() > 48 {
        return false;
    }
    eslp.iter().all(|&b| {
        b.is_ascii_alphabetic()
            && !matches!(b, b'V' | b'Z') // exclude Tamil-exclusive ऩ/ऱ
    })
}

fn is_valid_tamil_eslp(eslp: &[u8]) -> bool {
    if eslp.len() < 2 || eslp.len() > 40 {
        return false;
    }
    eslp.iter().all(|&b| {
        b.is_ascii_alphabetic() || matches!(b, b'@' | b'#' | b'$')
    })
}

fn has_grantha_tamil(s: &str) -> bool {
    s.chars().any(|c| matches!(c, 'ஜ' | 'ஷ' | 'ஸ' | 'ஹ' | 'ஶ'))
}

fn hk_to_eslp(hk: &[u8]) -> Option<Vec<u8>> {
    let s = std::str::from_utf8(hk).ok()?;
    let mut out = Vec::with_capacity(s.len());
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let next = b.get(i + 1).copied();
        match (b[i], next) {
            (b'k', Some(b'h')) => { out.push(b'K'); i += 2; }
            (b'g', Some(b'h')) => { out.push(b'G'); i += 2; }
            (b'c', Some(b'h')) => { out.push(b'C'); i += 2; }
            (b'j', Some(b'h')) => { out.push(b'J'); i += 2; }
            (b'T', Some(b'h')) => { out.push(b'W'); i += 2; }
            (b'D', Some(b'h')) => { out.push(b'Q'); i += 2; }
            (b't', Some(b'h')) => { out.push(b'T'); i += 2; }
            (b'd', Some(b'h')) => { out.push(b'D'); i += 2; }
            (b'p', Some(b'h')) => { out.push(b'P'); i += 2; }
            (b'b', Some(b'h')) => { out.push(b'B'); i += 2; }
            (b'a', Some(b'i')) => { out.push(b'E'); i += 2; }
            (b'a', Some(b'u')) => { out.push(b'O'); i += 2; }
            (b'R', Some(b'R')) => { out.push(b'F'); i += 2; }
            (b'l', Some(b'R')) => {
                if b.get(i + 2) == Some(&b'R') {
                    out.push(b'X');
                    i += 3;
                } else {
                    out.push(b'x');
                    i += 2;
                }
            }
            (b'G', _) => { out.push(b'N'); i += 1; }
            (b'J', _) => { out.push(b'Y'); i += 1; }
            (b'T', _) => { out.push(b'w'); i += 1; }
            (b'D', _) => { out.push(b'q'); i += 1; }
            (b'N', _) => { out.push(b'R'); i += 1; }
            (b'z', _) => { out.push(b'S'); i += 1; }
            (b'S', _) => { out.push(b'z'); i += 1; }
            (b'R', _) => { out.push(b'f'); i += 1; }
            (c, _) if c.is_ascii_alphabetic() => { out.push(c); i += 1; }
            _ => return None,
        }
    }
    Some(out)
}

/// Extract Devanāgarī headwords from a Sanskrit `.babylon` file into Extended-SLP1 keys.
fn collect_sanskrit_babylon(path: &Path, keys: &mut BTreeSet<Vec<u8>>) {
    let Ok(f) = File::open(path) else { return; };
    let r = BufReader::new(f);
    let mut expect_hw = true;
    for line in r.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            expect_hw = true;
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }
        if expect_hw {
            expect_hw = false;
            for hw in trimmed.split('|') {
                let w = hw
                    .trim()
                    .trim_matches(['-', '–', '—', ' ', '।', '॥', '.', ',']);
                if w.is_empty() || w.contains(' ') {
                    continue;
                }
                if !w.chars().all(|c| ('\u{0900}'..='\u{097F}').contains(&c)) {
                    continue;
                }
                let enc = encode_devanagari(w);
                if is_pure_slp1_sanskrit(&enc.eslp) {
                    keys.insert(enc.eslp.clone());
                    // Also add base stem without trailing visarga/anusvara/m
                    if enc.eslp.ends_with(b"H") || enc.eslp.ends_with(b"M") || enc.eslp.ends_with(b"m") {
                        let stem = &enc.eslp[..enc.eslp.len() - 1];
                        if is_pure_slp1_sanskrit(stem) {
                            keys.insert(stem.to_vec());
                        }
                    }
                }
            }
        }
    }
}

/// Extract existing `doc_curation` HK `fst::Map` entries and convert them to Extended-SLP1.
fn collect_doc_curation_fsts(dir: &Path, keys: &mut BTreeSet<Vec<u8>>) {
    for name in [
        "padas.fst",
        "nominal-stems.fst",
        "dcs-stems.fst",
        "verb-stems.fst",
        "avyayas.fst",
    ] {
        let p = dir.join(name);
        if let Ok(bytes) = fs::read(&p) {
            if let Ok(map) = Map::new(bytes) {
                let mut stream = map.stream();
                while let Some((k, _v)) = stream.next() {
                    if let Some(eslp) = hk_to_eslp(k) {
                        if is_pure_slp1_sanskrit(&eslp) {
                            keys.insert(eslp);
                        }
                    }
                }
            }
        }
    }
}

fn translit_tamil_both(tamil_word: &str) -> (String, String) {
    let opts_alv = TamilTransliterateOptions {
        source_script: "tamil".to_string(),
        dest_script: "devanagari".to_string(),
        mode: TamilTranscribeMode::Transcribe,
        preserve_alveolar_na_ra: true,
        apply_helper_postprocess: true,
    };
    let opts_noalv = TamilTransliterateOptions {
        preserve_alveolar_na_ra: false,
        ..opts_alv.clone()
    };
    let a = transliterate_tamil_with_options(tamil_word, &opts_alv).unwrap_or_default();
    let b = transliterate_tamil_with_options(tamil_word, &opts_noalv).unwrap_or_default();
    (a, b)
}

/// Parse Madras University Tamil Lexicon (`tamil_lexicon.babylon`):
/// - Native Tamil entries (no Sanskrit/Prakrit/Urdu/English etymology, no Grantha letters)
///   are inserted into `tamil_keys` (both alveolar & no-alveolar Extended-SLP1).
/// - Sanskrit loanword entries (`&lt;<IAST_skt>`) whose phonetic skeleton matches the
///   transliterated Tamil headword are emitted into `pairs` (`mangled_deva`, `clean_skt_deva`).
fn parse_madras_tamil_lexicon(
    path: &Path,
    sanskrit_keys: &BTreeSet<Vec<u8>>,
    tamil_keys: &mut BTreeSet<Vec<u8>>,
    pairs: &mut BTreeSet<(String, String)>,
) {
    let Ok(f) = File::open(path) else { return; };
    let r = BufReader::new(f);
    let skt_etym_re = Regex::new(r"&lt;\s*([A-Za-zāīūṛṝḷḹēōṅñṭḍṇśṣḥṃṁ\-]+)").unwrap();
    let non_skt_tag_re = Regex::new(r"&lt;\s*(?:id\.|T\.|K\.|M\.|Te\.|Mal\.|Tu\.|U\.|Arab\.|Pers\.|E\.|Port\.|Hind\.|Mahr\.|Pkt\.)").unwrap();

    let mut cur_hws: Option<String> = None;
    let mut prev_was_skt = false;
    for line in r.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            cur_hws = None;
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }
        if cur_hws.is_none() {
            cur_hws = Some(trimmed.to_string());
            continue;
        }
        // Definition line
        let hws_line = cur_hws.take().unwrap();
        let header = trimmed.split("=====").next().unwrap_or(trimmed);

        // Extract clean Tamil-script headwords (strip _1 / -தல் suffixes)
        let mut tam_words: Vec<String> = Vec::new();
        for hw in hws_line.split('|') {
            let clean_hw = hw
                .split('_')
                .next()
                .unwrap_or("")
                .trim_matches(['-', ' ']);
            if clean_hw.is_empty()
                || clean_hw.contains(' ')
                || clean_hw.contains('-')
                || !clean_hw.chars().all(|c| ('\u{0B80}'..='\u{0BFF}').contains(&c))
            {
                continue;
            }
            if !tam_words.iter().any(|w| w == clean_hw) {
                tam_words.push(clean_hw.to_string());
            }
        }
        if tam_words.is_empty() {
            continue;
        }

        let inherits_id = header.contains("&lt;id.");
        let has_skt_marker = header.contains("Skt.")
            || (inherits_id && prev_was_skt)
            || (skt_etym_re.is_match(header) && !non_skt_tag_re.is_match(header));
        let has_foreign_marker = (non_skt_tag_re.is_match(header) && !inherits_id)
            || header.contains("Pkt.")
            || header.contains("U.")
            || header.contains("Arab.")
            || header.contains("cf.");
        prev_was_skt = has_skt_marker;

        if !has_skt_marker && !has_foreign_marker {
            // Native Tamil entry!
            for tw in &tam_words {
                if has_grantha_tamil(tw) || tw.chars().count() < 2 {
                    continue;
                }
                let (d_alv, d_noalv) = translit_tamil_both(tw);
                for d in [d_alv, d_noalv] {
                    let enc = encode_devanagari(&d);
                    if is_valid_tamil_eslp(&enc.eslp) && enc.eslp.len() >= 3 {
                        tamil_keys.insert(enc.eslp);
                    }
                }
            }
        } else if has_skt_marker && !non_skt_tag_re.is_match(header) {
            // Try extracting clean Sanskrit etymon in IAST -> Devanāgarī
            if let Some(cap) = skt_etym_re.captures(header) {
                let raw_iast = cap[1].replace('-', "").to_lowercase();
                if raw_iast.chars().count() >= 3 && !raw_iast.contains('+') {
                    if let Some(skt_deva) = transliterate_named(&raw_iast, "iast", "devanagari") {
                        let skt_enc = encode_devanagari(&skt_deva);
                        if is_pure_slp1_sanskrit(&skt_enc.eslp)
                            && sanskrit_keys.contains(&skt_enc.eslp)
                        {
                            for tw in &tam_words {
                                let (d_alv, _) = translit_tamil_both(tw);
                                // Handle Tamil -am ending matching Sanskrit stem
                                let skt_target = if d_alv.ends_with("म्") && !skt_deva.ends_with("म्") {
                                    format!("{skt_deva}म्")
                                } else {
                                    skt_deva.clone()
                                };
                                if d_alv != skt_target
                                    && is_phonetically_compatible(&d_alv, &skt_target)
                                {
                                    let em = encode_devanagari(&d_alv);
                                    let ec = encode_devanagari(&skt_target);
                                    if align_eslp_exact(&em.eslp, &ec.eslp).is_some() {
                                        pairs.insert((d_alv, skt_target));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Harvest native Tamil headwords & clean modern Tamil example sentences from `crea_dev.babylon`
/// (excluding Sanskrit/Grantha entries). Writes clean Tamil sentences to `crea_tamil_sents.txt`.
fn collect_crea_tamil(
    path: &Path,
    tamil_keys: &mut BTreeSet<Vec<u8>>,
    tamil_sents: &mut Vec<String>,
) {
    let Ok(f) = File::open(path) else { return; };
    let r = BufReader::new(f);
    let mut expect_hw = true;
    for line in r.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            expect_hw = true;
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }
        if expect_hw {
            expect_hw = false;
            let parts: Vec<&str> = trimmed.split('|').collect();
            let first_ta = parts.first().copied().unwrap_or("");
            if has_grantha_tamil(first_ta) {
                continue;
            }
            for &hw in parts.iter().skip(1) {
                let w = hw.trim();
                if w.contains(' ') || w.contains('-') || w.chars().count() < 2 {
                    continue;
                }
                if !w.chars().all(|c| ('\u{0900}'..='\u{097F}').contains(&c)) {
                    continue;
                }
                // Skip Sanskrit-only consonants
                if w.chars().any(|c| {
                    matches!(
                        c,
                        'ख' | 'घ' | 'छ' | 'झ' | 'ठ' | 'ढ' | 'थ' | 'ध' | 'फ' | 'भ' | 'श' | 'ष' | 'ऋ' | 'ॠ' | 'ः'
                    )
                }) {
                    continue;
                }
                let enc = encode_devanagari(w);
                if is_valid_tamil_eslp(&enc.eslp) && enc.eslp.len() >= 3 {
                    tamil_keys.insert(enc.eslp);
                }
            }
        } else if tamil_sents.len() < 12_000 {
            // Extract clean Tamil example sentences (after English gloss `;` or `/`)
            if let Some(after_br) = trimmed.split("<br>").nth(1) {
                for seg in after_br.split(['.', '/']) {
                    let s = seg.trim();
                    let deva = s.chars().filter(|c| ('\u{0900}'..='\u{097F}').contains(c)).count();
                    let latin = s.chars().filter(|c| c.is_ascii_alphabetic()).count();
                    let has_tam_m = s.chars().any(|c| matches!(c, 'ऩ' | 'ऱ' | 'ऴ' | 'ऎ' | 'ऒ'));
                    let has_skt_m = s.chars().any(|c| {
                        matches!(
                            c,
                            'ख' | 'घ' | 'छ' | 'झ' | 'ठ' | 'ढ' | 'थ' | 'ध' | 'फ' | 'भ' | 'श' | 'ष' | 'ऋ' | 'ॠ' | 'ः'
                        )
                    });
                    if (25..=220).contains(&deva)
                        && latin == 0
                        && has_tam_m
                        && !has_skt_m
                        && !s.contains(';')
                        && !s.contains(':')
                        && !s.contains('[')
                        && !s.contains('(')
                        && !s.contains("अक्किऩि")
                        && !s.contains("तर्म")
                        && !s.contains("अर्त्त")
                    {
                        tamil_sents.push(format!("{s}।"));
                    }
                }
            }
        }
    }
}

/// Also collect pure native Tamil words from `4k-divya-prabandha/mUlam.md` (which is 99.98% pure Tamil).
fn collect_divya_prabandham_tamil(vishvasa_root: &Path, tamil_keys: &mut BTreeSet<Vec<u8>>) {
    let dp = vishvasa_root.join("rAmAnujIyam/content/kAvyam/drAviDam/4k-divya-prabandha/mUlam.md");
    let Ok(txt) = fs::read_to_string(&dp) else { return; };
    for tok in txt.split_whitespace() {
        let w = tok.trim_matches(|c: char| !('\u{0900}'..='\u{097F}').contains(&c));
        if w.chars().count() < 2 {
            continue;
        }
        // Skip any rare Sanskrit loanwords containing aspirated stops or ś/ṣ/ṛ
        if w.chars().any(|c| {
            matches!(
                c,
                'ख' | 'घ' | 'छ' | 'झ' | 'ठ' | 'ढ' | 'थ' | 'ध' | 'फ' | 'भ' | 'श' | 'ष' | 'ऋ' | 'ॠ' | 'ः'
            )
        }) {
            continue;
        }
        let enc = encode_devanagari(w);
        if is_valid_tamil_eslp(&enc.eslp) && enc.eslp.len() >= 3 {
            tamil_keys.insert(enc.eslp);
        }
        let noalv = w
            .replace("ऩ्ऱ", "ण्ड्र")
            .replace("ऱ्ऱ", "ट्र")
            .replace('ऩ', "न");
        if noalv != w {
            let enc2 = encode_devanagari(&noalv);
            if is_valid_tamil_eslp(&enc2.eslp) && enc2.eslp.len() >= 3 {
                tamil_keys.insert(enc2.eslp);
            }
        }
    }
}

/// Build `sanskrit.fst`, `tamil_native.fst`, and `lexicon_skt_tam_pairs.tsv` in `cfg.out_dir`.
pub fn build_dictionaries(cfg: &BuildDictsConfig) -> Result<BuildDictsStats, String> {
    fs::create_dir_all(&cfg.out_dir).map_err(|e| e.to_string())?;

    let mut sanskrit_keys: BTreeSet<Vec<u8>> = BTreeSet::new();
    // 1. Existing doc_curation FSTs
    if cfg.doc_curation_vocab_dir.is_dir() {
        collect_doc_curation_fsts(&cfg.doc_curation_vocab_dir, &mut sanskrit_keys);
    }
    // 2. Local Sanskrit Babylon dictionaries (MW, Apte, Sabdasagara)
    for rel in [
        "stardict-sanskrit/sa-head/en-entries/mw-cologne/mw-cologne.babylon",
        "stardict-sanskrit/sa-head/en-entries/apte-1957/apte-1957.babylon",
        "stardict-sanskrit/sa-head/en-entries/shabda-sAgara/shabda-sAgara.babylon",
    ] {
        let p = cfg.indic_dict_root.join(rel);
        if p.is_file() {
            collect_sanskrit_babylon(&p, &mut sanskrit_keys);
        }
    }

    // 3. Native Tamil lexicon + real Sanskrit etymology pairs from Madras Tamil Lexicon & Divyaprabandham
    let mut tamil_keys: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut pairs: BTreeSet<(String, String)> = BTreeSet::new();
    let madras_path = cfg
        .indic_dict_root
        .join("stardict-tamil/ta-head/en-entries/tamil_lexicon_decorated/tamil_lexicon/tamil_lexicon.babylon");
    if madras_path.is_file() {
        parse_madras_tamil_lexicon(&madras_path, &sanskrit_keys, &mut tamil_keys, &mut pairs);
    }
    let mut crea_sents = Vec::new();
    let crea_path = cfg
        .indic_dict_root
        .join("stardict-tamil/ta-head/ta-entries_dev-script/crea_dev/crea_dev.babylon");
    if crea_path.is_file() {
        collect_crea_tamil(&crea_path, &mut tamil_keys, &mut crea_sents);
    }
    collect_divya_prabandham_tamil(&cfg.vishvasa_root, &mut tamil_keys);

    // Write sanskrit.fst
    write_fst_set(&cfg.out_dir.join("sanskrit.fst"), &sanskrit_keys)?;
    // Write tamil_native.fst
    write_fst_set(&cfg.out_dir.join("tamil_native.fst"), &tamil_keys)?;
    // Write crea_tamil_sents.txt for training pure-Tamil preservation
    let crea_out = cfg.out_dir.join("crea_tamil_sents.txt");
    let mut cw = BufWriter::new(File::create(&crea_out).map_err(|e| e.to_string())?);
    for s in &crea_sents {
        writeln!(cw, "{s}").map_err(|e| e.to_string())?;
    }
    cw.flush().map_err(|e| e.to_string())?;
    // Write lexicon_skt_tam_pairs.tsv
    let pairs_path = cfg.out_dir.join("lexicon_skt_tam_pairs.tsv");
    let mut pw = BufWriter::new(File::create(&pairs_path).map_err(|e| e.to_string())?);
    for (mangled, clean) in &pairs {
        writeln!(pw, "{mangled}\t{clean}").map_err(|e| e.to_string())?;
    }
    pw.flush().map_err(|e| e.to_string())?;

    Ok(BuildDictsStats {
        sanskrit_entries: sanskrit_keys.len(),
        tamil_native_entries: tamil_keys.len(),
        etymology_pairs: pairs.len(),
    })
}

fn write_fst_set(path: &Path, keys: &BTreeSet<Vec<u8>>) -> Result<(), String> {
    let w = BufWriter::new(File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?);
    let mut builder = SetBuilder::new(w).map_err(|e| e.to_string())?;
    for k in keys {
        builder.insert(k).map_err(|e| e.to_string())?;
    }
    builder.finish().map_err(|e| e.to_string())?;
    Ok(())
}
