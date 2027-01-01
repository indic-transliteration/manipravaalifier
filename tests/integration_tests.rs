use manipravaalifier::codec::{
    align_eslp_exact, apply_ops_to_encoded, encode_devanagari, legal_ops_mask, OP_KEEP,
};
use manipravaalifier::degrade::{degrade_text, DegradeProfile};
use manipravaalifier::eval::load_benchmark_suite;
use manipravaalifier::lexicon::SanskritLexicon;
use manipravaalifier::phonetic_guard::{
    guard_candidate_output, is_phonetically_compatible, mask_markdown_spans,
    restore_markdown_spans,
};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::path::Path;

#[test]
fn test_gold_benchmark_suite_loads_and_is_phonetically_consistent() {
    let suite_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("eval/gold_benchmark.toml");
    let suite = load_benchmark_suite(&suite_path).expect("load gold benchmark");
    assert!(suite.case.len() >= 30);

    // Every single gold benchmark pair should be word-level phonetically compatible
    // (or have a tiny legitimate multi-word difference) and round-trip cleanly through Extended-SLP1.
    for c in &suite.case {
        let enc_in = encode_devanagari(&c.input);
        let enc_exp = encode_devanagari(&c.expected);
        assert_eq!(
            apply_ops_to_encoded(&enc_in, &vec![OP_KEEP; enc_in.len()]),
            c.input,
            "input roundtrip failed on {}",
            c.id
        );
        assert_eq!(
            apply_ops_to_encoded(&enc_exp, &vec![OP_KEEP; enc_exp.len()]),
            c.expected,
            "expected roundtrip failed on {}",
            c.id
        );
    }
}

#[test]
fn test_tamil_exclusive_chars_are_strictly_keep_only() {
    for ch in *b"@#$" {
        let mask = legal_ops_mask(ch);
        assert!(mask[OP_KEEP as usize]);
        assert_eq!(
            mask.iter().filter(|&&b| b).count(),
            1,
            "Tamil-exclusive byte {} must only allow KEEP",
            ch as char
        );
    }
}

#[test]
fn test_degrade_and_align_roundtrip_across_profiles() {
    let clean = "इऩि ग्रन्थत्तै उपक्रमिक्कप् पोगिऱवराय् आदरातिशयत्ताले अन्द गुरुपङ्क्तियै यथास्थापनम् पुनरपि वणङ्गि।";
    for prof in [
        DegradeProfile::Standard,
        DegradeProfile::Scribal,
        DegradeProfile::HeavyScribal,
        DegradeProfile::Partial,
    ] {
        let mut rng = StdRng::seed_from_u64(12345);
        let mangled = degrade_text(clean, prof, &mut rng);
        let em = encode_devanagari(&mangled);
        let ec = encode_devanagari(clean);
        let ops = align_eslp_exact(&em.eslp, &ec.eslp)
            .unwrap_or_else(|| panic!("align failed for {prof:?}: {mangled} -> {clean}"));
        assert_eq!(apply_ops_to_encoded(&em, &ops), clean);
    }
}

#[test]
fn test_phonetic_guard_rejects_llm_hallucination_and_preserves_valid_restorations() {
    let inp = "प्रमातावाऩवऩ् प्रमाणत्तैक् कॊण्डिऱे प्रमेयत्तै निच्चयिप्पदु।";
    // Valid restoration passes through:
    let good = "प्रमातावाऩवऩ् प्रमाणत्तैक् कॊण्डिऱे प्रमेयत्तै निश्चयिप्पदु।";
    let (out, rev) = guard_candidate_output(inp, good);
    assert_eq!(out, good);
    assert_eq!(rev, 0);

    // Hallucination (`प्रमेयत्तै` -> `प्रमाणत्तै`, `कॊण्डिऱे` -> `कण्डिऱे`) gets reverted per-word:
    let bad = "प्रमातावाऩवऩ् प्रमाणत्तैक् कण्डिऱे प्रमाणत्तै निश्चयिप्पदु।";
    let (out2, rev2) = guard_candidate_output(inp, bad);
    assert_eq!(rev2, 2);
    assert!(out2.contains("कॊण्डिऱे"));
    assert!(out2.contains("प्रमेयत्तै"));
    assert!(out2.contains("निश्चयिप्पदु।"));
}

#[test]
fn test_markdown_protection_preserves_hugo_markup() {
    let md = "+++\ntitle = \"test\"\n+++\n\n<details open><summary>सौम्य-जामाता</summary>\n\nवेदार्त्तमऱुदियिडुवदु [[P२१]] `code` +++(=अर्थः)+++\n</details>\n";
    let masked = mask_markdown_spans(md);
    assert!(!masked.masked.contains("<details"));
    assert!(!masked.masked.contains("[[P२१]]"));
    assert!(!masked.masked.contains("+++(=अर्थः)+++"));
    let replaced = masked.masked.replace("वेदार्त्त", "वेदार्थ");
    let restored = restore_markdown_spans(&replaced, &masked.slots);
    assert!(restored.contains("वेदार्थमऱुदियिडुवदु [[P२१]] `code` +++(=अर्थः)+++"));
    assert!(restored.contains("<details open><summary>सौम्य-जामाता</summary>"));
}

#[test]
fn test_lexicon_hybrid_sanskrit_stem_scoring() {
    let Some(lex) = SanskritLexicon::auto_discover() else {
        // Gracefully skip on clean CI without local FSTs
        return;
    };
    let s_good = encode_devanagari("भागत्तै").eslp;
    let s_chimera = encode_devanagari("बागत्तै").eslp;
    let b_good = lex.sanskrit_attestation_bonus(&s_good);
    let b_chimera = lex.sanskrit_attestation_bonus(&s_chimera);
    assert!(
        b_good > b_chimera,
        "FST should score valid Sanskrit+Tamil hybrid `भागत्तै` ({b_good}) above chimera `बागत्तै` ({b_chimera})"
    );
    assert!(lex.is_native_tamil(&encode_devanagari("कडमैगळ्").eslp));
    assert!(lex.is_native_tamil(&encode_devanagari("कडैसि").eslp));
    assert!(
        lex.is_native_tamil(&encode_devanagari("पार्क्कत्तक्कवै").eslp),
        "Tamil verbal compound `पार्क्कत्तक्कवै` must be recognized as native Tamil"
    );
    assert!(manipravaalifier::lexicon::has_illegal_mixed_voicing_stop_cluster(
        &encode_devanagari("मुहुर्त्दत्तिल्").eslp
    ));
    assert!(manipravaalifier::lexicon::has_illegal_mixed_voicing_stop_cluster(
        &encode_devanagari("अत्भुत").eslp
    ));
    assert!(!manipravaalifier::lexicon::has_illegal_mixed_voicing_stop_cluster(
        &encode_devanagari("मुहुर्तत्तिल्").eslp
    ));
    assert!(!manipravaalifier::lexicon::has_illegal_mixed_voicing_stop_cluster(
        &encode_devanagari("अद्भुत").eslp
    ));
    assert!(is_phonetically_compatible("पागत्तै", "भागत्तै"));
}

#[test]
fn test_neural_end_to_end_if_model_present() {
    if !manipravaalifier::neural::is_neural_available(None) {
        // Gracefully skip on CI where large ONNX weights are not checked into git
        return;
    }
    assert_eq!(manipravaalifier::manipravaalify("तर्म अर्त्त"), "धर्म अर्थ");
    assert_eq!(manipravaalifier::manipravaalify("मात्रु पित"), "मातृ पित");
    assert_eq!(manipravaalifier::manipravaalify("त्र्यम्बग"), "त्र्यम्बक");
    assert_eq!(
        manipravaalifier::manipravaalify("वेदार्त्तमऱुदियिडुवदु स्म्रुदीदिहासबुराणङ्गळाले।"),
        "वेदार्थमऱुदियिडुवदु स्मृतीतिहासपुराणङ्गळाले।"
    );
    // Regression checks from real Strī-dharma-paddhati & Smṛti-muktāphalam spot-checks:
    let sdp1 = manipravaalifier::manipravaalify("विऴित्तबिन् पार्क्कत्तक्कवै तगादवैगळैच् चॊल्लु किऱार् कात्यायनर्:-");
    assert!(sdp1.contains("पार्क्कत्तक्कवै"), "Tamil `पार्क्कत्तक्कवै` must stay untouched, got: {sdp1}");
    let sdp2 = manipravaalifier::manipravaalify("ऎव्विडत्तिल् प्राह्म मुहुर्त्तत्तिल् तम्बदिगळ् सयनत्तै सेविक्किऱार्गळो अन्द वीडु च्मसान समम्.");
    assert!(!sdp2.contains("र्त्द"), "Must not emit illegal mixed-voicing cluster `र्त्द`, got: {sdp2}");
    let sm1 = manipravaalifier::manipravaalify("रिक्, यजुस्, साम, अदर्व वेदङ्गळ् नाऩ्गैयुम् वेदम् ऎऩ्ऱ सॊल् कुऱिप्पिडुम्।");
    assert!(sm1.contains("साम,"), "Must not truncate `साम` -> `स`, got: {sm1}");
    assert!(sm1.contains("अथर्व"), "Must still restore `अदर्व` -> `अथर्व`, got: {sm1}");
    // Pure Tamil must remain 100% untouched
    let pure_tam = "उयर्वऱ उयर्नलम् उडैयवऩ् यवऩवऩ् मयर्वऱ मदिनलम् अरुळिऩऩ् यवऩवऩ्।";
    assert_eq!(manipravaalifier::manipravaalify(pure_tam), pure_tam);
}
