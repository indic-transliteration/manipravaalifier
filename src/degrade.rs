//! Realistic forward Tamil-script mangling simulator for Maṇipravāḷa & Sanskrit texts.
//!
//! Takes clean Devanāgarī Maṇipravāḷa (or Sanskrit, or 2-script Devanāgarī+Tamil)
//! and produces realistic mangled Devanāgarī matching what deficient Tamil script +
//! `sanscript::tamil::transliterate_tamil` produces in real corpora like
//! `shrI-vachana-bhUShaNam` and `strI-dharma-paddhati`.

use rand::Rng;
use sanscript::tamil::{
    transliterate_tamil_with_options, TamilTranscribeMode, TamilTransliterateOptions,
};
use sanscript::transliterate_named;

/// Degradation profile controlling how aggressively Tamil scribal habits are simulated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DegradeProfile {
    /// Clean `Devanagari -> Tamil -> transliterate_tamil` (alveolar `ऩ`/`ऱ` preserved).
    Standard,
    /// Same as `Standard` with `preserve_alveolar_na_ra = false` (`strI-dharma-paddhati` style: `ण्ड्र`, `ट्र`, `न`).
    NoAlveolar,
    /// Realistic Maṇipravāḷa print scribal conventions (`ऋ->रु`, `ज्ञ->ञ`, `श->स/च`, `र्C->र्CC`, `ह्म->म्ह`, etc.).
    Scribal,
    /// Heavy Tamilization including svarabhakti epenthesis (`प्र->पिर`, `कृ->किरु`, `C्य->Cिय`, `त्त्व->त्तुव`, `ह->ग`, `ष->स`).
    HeavyScribal,
    /// Partial corruption (only 30–70% of words degraded) — teaches idempotency & self-correction!
    Partial,
}

/// Normalize word-final `ं` (before whitespace/punctuation/end) to `म्`,
/// while keeping medial `ं` (`संसार`, `संशय`, `सिंह`, `उपबृंहण`) intact.
pub fn normalize_final_anusvara(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == 'ं' {
            let next_is_deva_letter = chars.get(i + 1).is_some_and(|&nc| {
                ('\u{0904}'..='\u{0939}').contains(&nc) || ('\u{0958}'..='\u{0963}').contains(&nc)
            });
            if !next_is_deva_letter {
                out.push_str("म्");
                continue;
            }
        }
        out.push(c);
    }
    out
}

/// Apply stochastic Tamil scribal conventions to Devanāgarī BEFORE Tamil script conversion.
fn apply_scribal_pre_tamil<R: Rng>(text: &str, heavy: bool, rng: &mut R) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 32);
    let p_scale: f64 = if heavy { 1.0 } else { 0.55 };

    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();
        let next3 = chars.get(i + 3).copied();

        // 1. ज्ञ -> ञ (ज्ञान -> ञान/ञाऩ)
        if c == 'ज' && next == Some('्') && next2 == Some('ञ') && rng.random_bool(0.85) {
            out.push('ञ');
            i += 3;
            continue;
        }

        // 2. ह्म -> म्ह (ब्रह्म -> प्रम्ह, ब्राह्मण -> प्राम्हण)
        if c == 'ह' && next == Some('्') && next2 == Some('म') && rng.random_bool(0.45 * p_scale) {
            out.push_str("म्ह");
            i += 3;
            continue;
        }

        // 3. ं before स/श/ष/ह -> म् (संशय -> सम्सय, सिंह -> सिम्ह, उपबृंहण -> उबप्रुम्हण)
        if c == 'ं'
            && matches!(next, Some('स' | 'श' | 'ष' | 'ह'))
            && rng.random_bool(0.55 * p_scale)
        {
            out.push_str("म्");
            i += 1;
            continue;
        }

        // 4. Post-र stop doubling (अर्थ -> अर्त्त, स्वर्ग -> स्वर्क्क, तर्पण -> तर्प्पण, कीर्ति -> गीर्त्ति)
        if c == 'र'
            && next == Some('्')
            && matches!(
                next2,
                Some('क' | 'ख' | 'ग' | 'घ' | 'च' | 'छ' | 'ज' | 'झ' | 'त' | 'थ' | 'द' | 'ध' | 'प' | 'फ' | 'ब' | 'भ')
            )
            && next3 != Some('्')
        {
            let prob = match next2.unwrap() {
                'थ' | 'ग' | 'घ' | 'त' | 'प' | 'क' => 0.72 * p_scale,
                _ => 0.35 * p_scale,
            };
            if rng.random_bool(prob.min(0.9)) {
                let stop = next2.unwrap();
                out.push_str("र्");
                out.push(stop);
                out.push('्');
                out.push(stop);
                i += 3;
                continue;
            }
        }

        // 5. Vocalic ऋ / ृ -> रु / इरु / अरु (स्मृति -> स्म्रुदि/स्मरुदि, कृष्ण -> क्रुष्ण/किरुष्ण)
        if c == 'ृ' {
            let r: f64 = rng.random();
            if r < 0.72 {
                out.push_str("्रु");
            } else if r < 0.88 {
                out.push_str("िरु");
            } else {
                out.push_str("रु"); // स्मरुदि
            }
            i += 1;
            continue;
        }
        if c == 'ॄ' {
            out.push_str("्रू");
            i += 1;
            continue;
        }
        if c == 'ऋ' {
            if rng.random_bool(0.75) {
                out.push_str("रु");
            } else {
                out.push_str("रि");
            }
            i += 1;
            continue;
        }

        // 6. क्ष -> ट्च occasionally in heavy Tamilization (पक्ष -> पट्च)
        if heavy
            && c == 'क'
            && next == Some('्')
            && next2 == Some('ष')
            && rng.random_bool(0.08)
        {
            out.push_str("ट्च");
            i += 3;
            continue;
        }

        // 7. च्छ -> च (क्रुच्रम् for कृच्छ्रम्) occasionally
        if c == 'च' && next == Some('्') && next2 == Some('छ') && rng.random_bool(0.30 * p_scale)
        {
            out.push('च');
            i += 3;
            continue;
        }

        // 8. श -> च/स in Tamil script (real Tamil books often write च for श, yielding च्र/च्म/च्व or स)
        if c == 'श' {
            let r: f64 = rng.random();
            if next == Some('्') && r < 0.55 {
                // e.g. श्रुति -> च्रुदि, श्मशान -> च्मसान, आश्वलायन -> आच्वलायन
                out.push('च');
                i += 1;
                continue;
            } else if r < 0.85 {
                out.push('स');
                i += 1;
                continue;
            }
        }

        // 9. ष -> स occasionally (heavy)
        if heavy && c == 'ष' && rng.random_bool(0.18) {
            out.push('स');
            i += 1;
            continue;
        }

        // 10. ज -> च occasionally (when Tamil writes ச for ஜ)
        if c == 'ज' && next != Some('्') && rng.random_bool(0.15 * p_scale) {
            out.push('च');
            i += 1;
            continue;
        }

        // 11. ह -> ग in medial position occasionally (अहङ्कार -> अगङ्गार, सहज -> सगज, रहस्य -> रगसिय)
        if heavy && c == 'ह' && i > 0 && next != Some('्') && rng.random_bool(0.10) {
            out.push('ग');
            i += 1;
            continue;
        }

        // 12. Svarabhakti epenthesis in Tamilized Sanskrit conjuncts (heavy / occasional scribal)
        // C + ् + र -> C + इ + र (प्रसिद्ध -> पिरचित्त, प्रकृति -> पिरगिरुदि, सूत्र -> सूत्तिर)
        if matches!(
            c,
            'प' | 'भ' | 'क' | 'ग' | 'त' | 'द' | 'श' | 'स' | 'व'
        ) && next == Some('्')
            && next2 == Some('र')
            && rng.random_bool(if heavy { 0.22 } else { 0.05 })
        {
            out.push(c);
            if c == 'श' || c == 'स' {
                out.push('ु'); // श्रुति -> सुरुदि
            } else {
                out.push('ि');
            }
            out.push('र');
            i += 3;
            continue;
        }

        // C + ् + य -> C + इ + य (वाक्य -> वाक्किय, सत्य -> सत्तिय, न्याय -> नियाय)
        if matches!(
            c,
            'क' | 'ख' | 'ग' | 'घ' | 'त' | 'थ' | 'द' | 'ध' | 'न' | 'प' | 'ब' | 'भ' | 'र' | 'स' | 'श'
        ) && next == Some('्')
            && next2 == Some('य')
            && rng.random_bool(if heavy { 0.18 } else { 0.03 })
        {
            out.push(c);
            out.push('ि');
            out.push('य');
            i += 3;
            continue;
        }

        // त्त्व / सत्त्व -> तत्तुव / सत्तुव
        if c == 'त'
            && next == Some('्')
            && next2 == Some('व')
            && rng.random_bool(if heavy { 0.25 } else { 0.05 })
        {
            out.push_str("तुव");
            i += 3;
            continue;
        }

        // 13. न -> ऩ in Sanskrit words (e.g. ञाऩ, सादऩ, अऩुबव)
        if c == 'न' && next != Some('्') && rng.random_bool(0.22 * p_scale) {
            out.push('ऩ');
            i += 1;
            continue;
        }

        // 14. ल -> ळ occasionally (प्रलय -> पिरळय, शबल -> सबळ, मङ्गला -> मङ्गळा)
        if c == 'ल' && next != Some('्') && rng.random_bool(0.08 * p_scale) {
            out.push('ळ');
            i += 1;
            continue;
        }

        out.push(c);
        i += 1;
    }
    out
}

/// Convert Devanāgarī through deficient Tamil script (stripping all superscripts/voicing/aspiration)
/// and back to Devanāgarī via `sanscript::tamil::transliterate_tamil_with_options`.
pub fn roundtrip_through_deficient_tamil(
    devanagari: &str,
    preserve_alveolar_na_ra: bool,
    dialect: bool,
) -> String {
    // Step 1: Convert Devanagari -> Tamil script (plain Tamil without superscripts).
    // Note: sanscript's `tamil` scheme drops voicing/aspiration (क/ख/ग/घ -> க, etc.)
    // while mapping ऩ -> ன, ऱ -> ற, ऴ -> ழ, ऎ -> எ, ऒ -> ஒ.
    let tamil = transliterate_named(devanagari, "devanagari", "tamil")
        .unwrap_or_else(|| devanagari.to_string());

    // Strip any stray superscripts/subscripts or Vedic/nukta marks that could leak voicing
    let tamil_clean: String = tamil
        .chars()
        .filter(|&c| !matches!(c, '²' | '³' | '⁴' | '₂' | '₃' | '₄' | '¹' | '₁'))
        .collect();

    // Step 2: Convert Tamil -> Devanagari using the exact `sanscript::tamil` phonetic transliterator!
    let opts = TamilTransliterateOptions {
        source_script: "tamil".to_string(),
        dest_script: "devanagari".to_string(),
        mode: if dialect {
            TamilTranscribeMode::TranscribeDialect
        } else {
            TamilTranscribeMode::Transcribe
        },
        preserve_alveolar_na_ra,
        apply_helper_postprocess: true,
    };
    transliterate_tamil_with_options(&tamil_clean, &opts).unwrap_or(tamil_clean)
}

/// Degrade a clean Devanāgarī Maṇipravāḷa / Sanskrit sentence according to `profile`.
pub fn degrade_text<R: Rng>(clean_deva: &str, profile: DegradeProfile, rng: &mut R) -> String {
    let norm = normalize_final_anusvara(clean_deva);
    match profile {
        DegradeProfile::Standard => roundtrip_through_deficient_tamil(&norm, true, false),
        DegradeProfile::NoAlveolar => {
            let pre = if rng.random_bool(0.65) {
                apply_scribal_pre_tamil(&norm, rng.random_bool(0.35), rng)
            } else {
                norm
            };
            roundtrip_through_deficient_tamil(&pre, false, false)
        }
        DegradeProfile::Scribal => {
            let pre = apply_scribal_pre_tamil(&norm, false, rng);
            let dialect = rng.random_bool(0.08);
            roundtrip_through_deficient_tamil(&pre, true, dialect)
        }
        DegradeProfile::HeavyScribal => {
            let pre = apply_scribal_pre_tamil(&norm, true, rng);
            let dialect = rng.random_bool(0.10);
            roundtrip_through_deficient_tamil(&pre, true, dialect)
        }
        DegradeProfile::Partial => {
            // Word-by-word partial degradation (30–70% of words degraded, rest kept clean)
            // Teaches the model idempotency & iterative self-correction!
            let degrade_prob: f64 = rng.random_range(0.25..0.75);
            let mut out = String::with_capacity(norm.len());
            for piece in split_preserving_ws(&norm) {
                if piece.chars().all(char::is_whitespace) || !rng.random_bool(degrade_prob) {
                    out.push_str(piece);
                } else {
                    let pre = apply_scribal_pre_tamil(piece, false, rng);
                    out.push_str(&roundtrip_through_deficient_tamil(&pre, true, false));
                }
            }
            out
        }
    }
}

/// Degrade a 2-script mixed Devanāgarī (Sanskrit) + Tamil (Tamil) passage (e.g. `RTS/mUlam/2-script`),
/// returning `(mangled_devanagari, clean_devanagari, clean_is_sanskrit_char_flags)`.
///
/// The Devanāgarī spans are ground-truth Sanskrit (`is_sanskrit = true`), while the Tamil-script
/// spans are ground-truth Tamil (`is_sanskrit = false`, converted via `transliterate_tamil`).
pub fn degrade_two_script<R: Rng>(
    two_script: &str,
    heavy: bool,
    preserve_alveolar: bool,
    rng: &mut R,
) -> (String, String, Vec<u8>) {
    let mut clean_deva = String::with_capacity(two_script.len() * 2);
    let mut mangled_deva = String::with_capacity(two_script.len() * 2);
    let mut is_skt_flags: Vec<u8> = Vec::with_capacity(two_script.len() * 2);

    // Split into contiguous runs of Devanāgarī vs Tamil vs Other
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Script {
        Deva,
        Tamil,
        Other,
    }
    let classify = |c: char| -> Script {
        if ('\u{0900}'..='\u{097F}').contains(&c) {
            Script::Deva
        } else if ('\u{0B80}'..='\u{0BFF}').contains(&c) {
            Script::Tamil
        } else {
            Script::Other
        }
    };

    let mut run = String::new();
    let mut cur_script: Option<Script> = None;

    let flush = |script: Script,
                 seg: &str,
                 clean_deva: &mut String,
                 mangled_deva: &mut String,
                 is_skt_flags: &mut Vec<u8>,
                 rng: &mut R| {
        match script {
            Script::Deva => {
                let c_norm = normalize_final_anusvara(seg);
                let pre = apply_scribal_pre_tamil(&c_norm, heavy, rng);
                let m_seg = roundtrip_through_deficient_tamil(&pre, preserve_alveolar, false);
                clean_deva.push_str(&c_norm);
                mangled_deva.push_str(&m_seg);
                for _ in c_norm.chars() {
                    is_skt_flags.push(1);
                }
            }
            Script::Tamil => {
                let opts = TamilTransliterateOptions {
                    source_script: "tamil".to_string(),
                    dest_script: "devanagari".to_string(),
                    mode: TamilTranscribeMode::Transcribe,
                    preserve_alveolar_na_ra: preserve_alveolar,
                    apply_helper_postprocess: true,
                };
                let t_deva =
                    transliterate_tamil_with_options(seg, &opts).unwrap_or_else(|_| seg.to_string());
                clean_deva.push_str(&t_deva);
                mangled_deva.push_str(&t_deva);
                for _ in t_deva.chars() {
                    is_skt_flags.push(0);
                }
            }
            Script::Other => {
                clean_deva.push_str(seg);
                mangled_deva.push_str(seg);
                for _ in seg.chars() {
                    is_skt_flags.push(0);
                }
            }
        }
    };

    for ch in two_script.chars() {
        let sc = classify(ch);
        if let Some(prev) = cur_script {
            if prev != sc {
                flush(prev, &run, &mut clean_deva, &mut mangled_deva, &mut is_skt_flags, rng);
                run.clear();
                cur_script = Some(sc);
            }
        } else {
            cur_script = Some(sc);
        }
        run.push(ch);
    }
    if let Some(prev) = cur_script {
        flush(prev, &run, &mut clean_deva, &mut mangled_deva, &mut is_skt_flags, rng);
    }

    (mangled_deva, clean_deva, is_skt_flags)
}

fn split_preserving_ws(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_ws = false;
    for (idx, c) in s.char_indices() {
        let w = c.is_whitespace();
        if idx == 0 {
            in_ws = w;
        } else if w != in_ws {
            out.push(&s[start..idx]);
            start = idx;
            in_ws = w;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn test_degrade_preserves_tamil_and_mangles_sanskrit() {
        let clean = "इऩि ग्रन्थत्तै उपक्रमिक्कप् पोगिऱवराय् आदरातिशयत्ताले अन्द गुरुपङ्क्तियै यथास्थापनम् पुनरपि वणङ्गि।";
        let mangled = roundtrip_through_deficient_tamil(clean, true, false);
        // Tamil words should survive intact!
        assert!(mangled.contains("पोगिऱवराय्"), "Tamil word altered: {mangled}");
        assert!(mangled.contains("अन्द"), "Tamil word altered: {mangled}");
        assert!(mangled.contains("वणङ्गि"), "Tamil word altered: {mangled}");
        // Sanskrit words should be realistically mangled
        assert!(mangled.contains("क्रन्दत्तै"), "Expected ग्रन्थत्तै -> क्रन्दत्तै, got: {mangled}");
        assert!(mangled.contains("उबक्रमिक्कप्"), "Expected उपक्रमिक्कप् -> उबक्रमिक्कप्, got: {mangled}");
        assert!(mangled.contains("पुनरबि"), "Expected पुनरपि -> पुनरबि, got: {mangled}");
    }

    #[test]
    fn test_degrade_two_script() {
        let mut rng = StdRng::seed_from_u64(42);
        let two = "श्रियःपतिயான सर्वेश्वरனுக்கு श्रीकौस्तुभस्थानीयனாய்க் கொண்டு हृदयङ्गमனாய்";
        let (mangled, clean, flags) = degrade_two_script(two, false, true, &mut rng);
        assert!(clean.contains("श्रियःपतियाऩ"));
        assert!(clean.contains("हृदयङ्गमऩाय्"));
        assert_eq!(clean.chars().count(), flags.len());
        assert_ne!(mangled, clean);
    }
}
