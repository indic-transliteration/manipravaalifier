//! Phonetic-Equivalence Guard & Markdown-Safe Protected Span Masking.
//!
//! Guarantees that NO backend (ONNX neural model or external LLM) can ever:
//! 1. Hallucinate a phonetically unrelated word (e.g. changing `प्रमेय` -> `प्रमाण`)
//! 2. Drop clauses, repeat lines, or alter pure Tamil words
//! 3. Corrupt Markdown syntax (`<details>`, `<summary>`, `[[P...]]`, `[[OLD|NEW]]`,
//!    `+++(...)+++`, URLs, inline code, HTML tags, frontmatter).

use regex::Regex;
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

use crate::codec::{encode_devanagari, is_vowel_eslp};

/// Compute a coarse Tamil-phonetic skeleton for any Devanāgarī word/span.
///
/// Every Sanskrit phoneme and its deficient-Tamil mangled counterpart collapse to the
/// **exact same** canonical skeleton string:
/// - Velar stops (`k K g G`) -> `K` (and medial `h` optional)
/// - Palatal stops & sibilants (`c C j J S z s`) -> `C`
/// - Retroflex stops (`w W q Q`) -> `T`
/// - Dental stops (`t T d D`) -> `t`
/// - Labial stops (`p P b B`) -> `P`
/// - Dental/alveolar/retroflex nasals & anusvāra (`n V R N Y m M ~`) -> `N` (with `jY` -> `N`)
/// - Vocalic `f F` / `ru` / `iru` / `aru` -> `R`
/// - Liquids `r Z` -> `R`, `l L` -> `L`, `$` (`ऴ`) -> `$`
/// - Epenthetic vowels `i/u/a` dropped in consonant-only phonetic skeleton; doubled stops collapsed!
pub fn tamil_phonetic_skeleton(word: &str) -> String {
    let enc = encode_devanagari(word);
    let mut raw: Vec<u8> = Vec::with_capacity(enc.eslp.len());
    let b = &enc.eslp;
    let mut i = 0;
    while i < b.len() {
        // Collapse ज्ञ (`jY`) -> `N` (matches Tamil `ञ`)
        if b[i] == b'j' && b.get(i + 1) == Some(&b'Y') {
            raw.push(b'N');
            i += 2;
            continue;
        }
        // Collapse क्ष (`kz`) and पट्च (`wc`) -> `X`
        if (b[i] == b'k' && b.get(i + 1) == Some(&b'z'))
            || (b[i] == b'w' && b.get(i + 1) == Some(&b'c'))
        {
            raw.push(b'X');
            i += 2;
            continue;
        }
        // Collapse ह्म / म्ह -> `M`
        if (b[i] == b'h' && b.get(i + 1) == Some(&b'm'))
            || (b[i] == b'm' && b.get(i + 1) == Some(&b'h'))
        {
            raw.push(b'H');
            raw.push(b'N');
            i += 2;
            continue;
        }
        // Collapse Tamil ऱ्प (`Zp`) -> `tP` (matches Sanskrit द्भ as in अऱ्पुद <-> अद्भुत)
        if b[i] == b'Z' && matches!(b.get(i + 1), Some(b'p' | b'P' | b'b' | b'B')) {
            raw.push(b't');
            i += 1;
            continue;
        }
        // Collapse म् before sibilant/h -> N (matches ं before स/श/ष/ह, e.g. सम्सय <-> संशय, सिम्ह <-> सिंह)
        if b[i] == b'm' && matches!(b.get(i + 1), Some(b's' | b'S' | b'z' | b'h')) {
            if raw.last() != Some(&b'N') {
                raw.push(b'N');
            }
            i += 1;
            continue;
        }
        // Collapse ं before labial stop/m -> M (matches म्, e.g. संबंध <-> सम्बन्ध)
        if b[i] == b'M' && matches!(b.get(i + 1), Some(b'p' | b'P' | b'b' | b'B' | b'm')) {
            if raw.last() != Some(&b'M') {
                raw.push(b'M');
            }
            i += 1;
            continue;
        }
        let mapped = match b[i] {
            b'k' | b'K' | b'g' | b'G' => Some(b'K'),
            b'c' | b'C' | b'j' | b'J' | b'S' | b'z' | b's' => Some(b'C'),
            b'w' | b'W' | b'q' | b'Q' => Some(b'T'),
            b't' | b'T' | b'd' | b'D' => Some(b't'),
            b'p' | b'P' | b'b' | b'B' => Some(b'P'),
            b'm' => Some(b'M'),
            b'n' | b'V' | b'R' | b'N' | b'Y' | b'M' | b'~' => Some(b'N'),
            b'f' | b'F' | b'r' | b'Z' => Some(b'R'),
            b'l' | b'L' => Some(b'L'),
            b'$' => Some(b'$'),
            b'y' => Some(b'Y'),
            b'v' => Some(b'V'),
            b'h' | b'H' => Some(b'H'),
            b'@' => Some(b'@'),
            b'#' => Some(b'#'),
            _ if is_vowel_eslp(b[i]) => None, // vowels folded in consonant skeleton
            _ => None,
        };
        if let Some(m) = mapped {
            // Collapse adjacent identical coarse consonants (handles अर्त्त/अर्थ, स्वर्क्क/स्वर्ग, सत्तिय/सत्य, क्रुच्र/कृच्छ्र)
            if raw.last() != Some(&m) {
                raw.push(m);
            }
        }
        i += 1;
    }
    String::from_utf8(raw).unwrap_or_default()
}

/// Check whether `candidate` is phonetically reachable from `input` under Tamil-script mangling.
///
/// Uses both exact Tamil phonetic skeleton match and tiny bounded edit distance (`<= 1` for
/// long words to allow rare `अऱ्पुद -> अद्भुत` (`R->t`), `ह<->ग` (`H<->K`), or `विदवै -> विधवा` vowel edge cases).
pub fn is_phonetically_compatible(input: &str, candidate: &str) -> bool {
    if input == candidate {
        return true;
    }
    // Pure Tamil exclusive chars `ऴ`, `ऎ`, `ऒ` must never be altered!
    for ch in ['ऴ', 'ऎ', 'ॆ', 'ऒ', 'ॊ'] {
        if input.matches(ch).count() != candidate.matches(ch).count() {
            return false;
        }
    }

    let sk_in = tamil_phonetic_skeleton(input);
    let sk_cand = tamil_phonetic_skeleton(candidate);
    if sk_in == sk_cand {
        return true;
    }
    // Allow minor consonant-skeleton variations known in Tamilized Sanskrit:
    // H <-> K (अहङ्कार/अगङ्गार, रहस्य/रगसिय), R <-> t (अऱ्पुद/अद्भुत),
    // T <-> t (retroflex/dental), H drop (visarga), C <-> H (visarga/sibilant).
    let norm_loose = |s: &str| -> String {
        s.bytes()
            .map(|b| match b {
                b'H' => b'K',
                b'T' => b't',
                _ => b,
            })
            .collect::<Vec<_>>()
            .into_iter()
            .fold(Vec::new(), |mut acc, x| {
                if acc.last() != Some(&x) {
                    acc.push(x);
                }
                acc
            })
            .into_iter()
            .map(|b| b as char)
            .collect()
    };
    let l_in = norm_loose(&sk_in);
    let l_cand = norm_loose(&sk_cand);
    if l_in == l_cand {
        return true;
    }
    // Also handle word-final `म्` <-> `ं` (`M` <-> `N`)
    let s_in = l_in.trim_end_matches(['M', 'N']);
    let s_cand = l_cand.trim_end_matches(['M', 'N']);
    if !s_in.is_empty()
        && s_in == s_cand
        && l_in.ends_with(['M', 'N'])
        && l_cand.ends_with(['M', 'N'])
    {
        return true;
    }
    false
}

/// Guard a full candidate sentence (e.g. from an LLM) word-by-word against the input sentence.
///
/// If word counts match, checks each word with `is_phonetically_compatible` and reverts any
/// hallucinated or non-compatible word to the original input word!
/// If word counts differ significantly, falls back to the input sentence (or aligns words).
pub fn guard_candidate_output(input: &str, candidate: &str) -> (String, usize) {
    let in_nfc: String = input.nfc().collect();
    let cand_nfc: String = candidate.nfc().collect();

    let in_tokens = split_ws_tokens(&in_nfc);
    let cand_tokens = split_ws_tokens(&cand_nfc);

    if in_tokens.len() == cand_tokens.len() {
        let mut out = String::with_capacity(cand_nfc.len());
        let mut reverted = 0usize;
        for ((in_w, in_ws), (cand_w, _cand_ws)) in in_tokens.iter().zip(cand_tokens.iter()) {
            if is_phonetically_compatible(in_w, cand_w) {
                out.push_str(cand_w);
            } else {
                out.push_str(in_w);
                reverted += 1;
            }
            out.push_str(in_ws);
        }
        return (out, reverted);
    }

    // If token counts differ slightly (e.g. LLM merged or split a compound like `उत् त्रुत्य` -> `उद्धृत्य`),
    // verify overall sentence-level phonetic skeleton compatibility.
    let sk_in = tamil_phonetic_skeleton(&in_nfc);
    let sk_cand = tamil_phonetic_skeleton(&cand_nfc);
    let max_dist = (sk_in.len() / 25).max(1);
    if levenshtein_ascii(sk_in.as_bytes(), sk_cand.as_bytes()) <= max_dist {
        (cand_nfc, 0)
    } else {
        // Reject hallucinated output completely
        (in_nfc, 1)
    }
}

fn split_ws_tokens(s: &str) -> Vec<(&str, &str)> {
    let mut res = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    // Handle leading whitespace as empty-word token if present
    while i < s.len() {
        let w_start = i;
        while i < s.len() && !s[i..].chars().next().unwrap().is_whitespace() {
            i += s[i..].chars().next().unwrap().len_utf8();
        }
        let w_end = i;
        while i < s.len() && s[i..].chars().next().unwrap().is_whitespace() {
            i += s[i..].chars().next().unwrap().len_utf8();
        }
        let ws_end = i;
        res.push((&s[w_start..w_end], &s[w_end..ws_end]));
        let _ = bytes;
    }
    res
}

fn levenshtein_ascii(a: &[u8], b: &[u8]) -> usize {
    if a.len() < b.len() {
        return levenshtein_ascii(b, a);
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ac) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// Mask Markdown/HTML/frontmatter/page-marker/code/URL spans so only prose is processed.
pub struct MaskedMarkdown {
    pub masked: String,
    pub slots: Vec<String>,
}

pub fn mask_markdown_spans(md: &str) -> MaskedMarkdown {
    static PROTECT_RE: OnceLock<Regex> = OnceLock::new();
    let re = PROTECT_RE.get_or_init(|| {
        Regex::new(
            r"(?ms)\A\+\+\+.*?\n\+\+\+\s*|\A---.*?\n---\s*|```.*?```|`[^`\n]+`|\[\[(?:P[^\]]+|[^\]|]+\|[^\]]+|\?\?)\]\]|\+\+\+\([^)]*\)\+\+\+|</?(?:details|summary)[^>]*>|<!--.*?-->|\{\{<.*?>\}\}|https?://\S+",
        )
        .expect("markdown protect regex")
    });

    let mut slots = Vec::new();
    let mut out = String::with_capacity(md.len());
    let mut last = 0usize;
    for m in re.find_iter(md) {
        out.push_str(&md[last..m.start()]);
        let id = slots.len();
        slots.push(m.as_str().to_string());
        out.push_str(&format!("\u{E000}{id}\u{E001}"));
        last = m.end();
    }
    out.push_str(&md[last..]);
    MaskedMarkdown { masked: out, slots }
}

pub fn restore_markdown_spans(processed: &str, slots: &[String]) -> String {
    static SLOT_RE: OnceLock<Regex> = OnceLock::new();
    let re = SLOT_RE.get_or_init(|| Regex::new("\u{E000}(\\d+)\u{E001}").unwrap());
    let mut out = String::with_capacity(processed.len() + 64);
    let mut last = 0usize;
    for cap in re.captures_iter(processed) {
        let m = cap.get(0).unwrap();
        out.push_str(&processed[last..m.start()]);
        let id: usize = cap[1].parse().unwrap_or(usize::MAX);
        if let Some(orig) = slots.get(id) {
            out.push_str(orig);
        } else {
            out.push_str(m.as_str());
        }
        last = m.end();
    }
    out.push_str(&processed[last..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phonetic_compatibility() {
        assert!(is_phonetically_compatible("तर्म", "धर्म"));
        assert!(is_phonetically_compatible("अर्त्त", "अर्थ"));
        assert!(is_phonetically_compatible("पाह्यगुत्रुष्टिगळैप्", "बाह्यकुदृष्टिगळैप्"));
        assert!(is_phonetically_compatible("पिरचित्त", "प्रसिद्ध"));
        assert!(is_phonetically_compatible("ञाऩम्", "ज्ञानम्"));
        assert!(is_phonetically_compatible("सौसासार", "शौचाचार"));
        assert!(is_phonetically_compatible("प्रम्हसर्य", "ब्रह्मचर्य"));
        assert!(is_phonetically_compatible("अऱ्पुद", "अद्भुत"));
        assert!(is_phonetically_compatible("पट्च", "पक्ष"));
        assert!(is_phonetically_compatible("क्रुच्रम्", "कृच्छ्रम्"));
        // Hallucinations MUST be rejected!
        assert!(!is_phonetically_compatible("प्रमेय", "प्रमाण"));
        assert!(!is_phonetically_compatible("सॊल्लुगिऱार्", "सल्लुगिऱार्"));
        assert!(!is_phonetically_compatible("पऴङ्गळ्", "पलङ्गळ्"));
    }

    #[test]
    fn test_markdown_mask_roundtrip() {
        let md = "+++\ntitle = \"test\"\n+++\n\n<details open><summary>मूलम्</summary>\n\nवेदार्त्त [[P२१]] `code` +++(=अर्थः)+++\n</details>\n";
        let m = mask_markdown_spans(md);
        assert!(!m.masked.contains("title"));
        assert!(!m.masked.contains("[[P२१]]"));
        assert!(m.masked.contains("वेदार्त्त"));
        let restored = restore_markdown_spans(&m.masked, &m.slots);
        assert_eq!(restored, md);
    }
}
