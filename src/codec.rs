//! Lossless Extended-SLP1 + Tamil codec, edit-operation algebra,
//! phonetic legality masks, and exact weighted Needleman-Wunsch aligner.
//!
//! Extended-SLP1 encodes every Devanāgarī + Tamil-extension phoneme as a single
//! ASCII byte so character-level neural models see transparent consonant/vowel
//! boundaries without virama/mātrā clutter:
//! - Standard SLP1 vowels: `a A i I u U f F x X e E o O`
//! - Tamil short vowels: `@` (`ऎ`/`ॆ`), `#` (`ऒ`/`ॊ`)
//! - Candra vowels: `%` (`ऍ`/`ॅ`), `&` (`ऑ`/`ॉ`)
//! - Standard SLP1 consonants: `k K g G N c C j J Y w W q Q R t T d D n p P b B m y r l L v S z s h`
//! - Tamil-extension consonants: `V` (`ऩ`), `Z` (`ऱ`), `$` (`ऴ`)
//! - Signs: `M` (`ं`), `H` (`ः`), `~` (`ँ`), `'` (`ऽ`), `|` (`।`), `}` (`॥`)

use unicode_normalization::UnicodeNormalization;

/// Pad token ID (0) and UNK/OTHER token ID (1).
pub const PAD_ID: u16 = 0;
pub const UNK_ID: u16 = 1;

/// Fixed input alphabet for Extended-SLP1 + structural context tokens.
/// Token IDs are `2 + index_in_VOCAB_CHARS`.
pub const VOCAB_CHARS: &[u8] = concat!(
    "aAiIuUfFxX@eE#oO%&",
    "kKgGNcCjJYwWqQRtTdDnVpPbBmyrlL$vSZzsh",
    "MH~'|}",
    " \n,.;:?!-\"()0123456789"
)
.as_bytes();

/// Total input vocabulary size (PAD + UNK + VOCAB_CHARS).
pub const VOCAB_SIZE: usize = 2 + VOCAB_CHARS.len();

/// Phonetic category count for auxiliary feature embeddings.
pub const NUM_PHON_CATS: usize = 14;

/// Target single-character substitution phonemes (in fixed order).
pub const SUB_TARGETS: &[u8] = concat!(
    "aAiIuUfF@eE#oO",
    "kKgGNcCjJYwWqQRtTdDnVpPbBmyrlL$vSZzsh",
    "MH~'"
)
.as_bytes();

/// Multi-character (1 -> 2) target expansions for Tamil-mangled -> Sanskrit restoration.
pub const REP2_TARGETS: &[&str] = &[
    "jY", // ञ -> ज्ञ
    "cC", // च -> च्छ (e.g. क्रुच्र -> कृच्छ्र)
    "dD", // त/द -> द्ध (e.g. प्रसित -> प्रसिद्ध)
    "tt", // त -> त्त (e.g. सत्व -> सत्त्व)
    "tT", // त -> त्थ
    "dd", // द -> द्द
    "sT", // त/स -> स्थ
    "zW", // ट -> ष्ठ
    "kz", // क/क्ष
    "hm", // ह/म -> ह्म
    "Sr", // श/स -> श्र
    "pr", // प -> प्र
    "tr", // त -> त्र
    "bD", // ब/प -> ब्ध
    "gD", // ग/क -> ग्ध
    "Sc", // च/स -> श्च
];

pub const OP_KEEP: u16 = 0;
pub const OP_DEL: u16 = 1;
pub const OP_SUB_OFFSET: u16 = 2;
pub const OP_REP2_OFFSET: u16 = OP_SUB_OFFSET + SUB_TARGETS.len() as u16;
pub const NUM_EDIT_OPS: usize = OP_REP2_OFFSET as usize + REP2_TARGETS.len();

/// Map an ASCII Extended-SLP1 byte to its input vocab ID.
#[inline]
pub fn char_to_vocab_id(b: u8) -> u16 {
    if let Some(pos) = VOCAB_CHARS.iter().position(|&c| c == b) {
        2 + pos as u16
    } else {
        UNK_ID
    }
}

/// Map an ASCII Extended-SLP1 byte to its phonetic category ID (0..NUM_PHON_CATS).
#[inline]
pub fn char_to_phon_cat(b: u8) -> u16 {
    match b {
        b'a' | b'i' | b'u' | b'f' | b'x' => 1,                        // short Sanskrit vowel
        b'A' | b'I' | b'U' | b'F' | b'X' | b'e' | b'E' | b'o' | b'O' | b'%' | b'&' => 2, // long/diphthong vowel
        b'@' | b'#' => 3,                                             // Tamil short e/o
        b'k' | b'c' | b'w' | b't' | b'p' => 4,                        // voiceless unaspirated stop
        b'K' | b'C' | b'W' | b'T' | b'P' => 5,                        // voiceless aspirated stop
        b'g' | b'j' | b'q' | b'd' | b'b' => 6,                        // voiced unaspirated stop
        b'G' | b'J' | b'Q' | b'D' | b'B' => 7,                        // voiced aspirated stop
        b'N' | b'Y' | b'R' | b'n' | b'm' => 8,                        // Sanskrit nasal
        b'V' | b'Z' | b'$' => 9,                                      // Tamil-exclusive consonant (ऩ ऱ ऴ)
        b'y' | b'r' | b'l' | b'L' | b'v' => 10,                       // semivowel / liquid
        b'S' | b'z' | b's' | b'h' => 11,                              // sibilant / aspirate
        b'M' | b'H' | b'~' | b'\'' => 12,                             // anusvara / visarga / avagraha
        b' ' | b'\n' => 13,                                           // whitespace
        _ => 0,                                                       // punct / digit / other
    }
}

#[inline]
pub fn is_vowel_eslp(b: u8) -> bool {
    matches!(
        b,
        b'a' | b'A'
            | b'i'
            | b'I'
            | b'u'
            | b'U'
            | b'f'
            | b'F'
            | b'x'
            | b'X'
            | b'@'
            | b'e'
            | b'E'
            | b'#'
            | b'o'
            | b'O'
            | b'%'
            | b'&'
    )
}

#[inline]
pub fn is_consonant_eslp(b: u8) -> bool {
    matches!(
        b,
        b'k' | b'K'
            | b'g'
            | b'G'
            | b'N'
            | b'c'
            | b'C'
            | b'j'
            | b'J'
            | b'Y'
            | b'w'
            | b'W'
            | b'q'
            | b'Q'
            | b'R'
            | b't'
            | b'T'
            | b'd'
            | b'D'
            | b'n'
            | b'V'
            | b'p'
            | b'P'
            | b'b'
            | b'B'
            | b'm'
            | b'y'
            | b'r'
            | b'Z'
            | b'l'
            | b'L'
            | b'$'
            | b'v'
            | b'S'
            | b'z'
            | b's'
            | b'h'
    )
}

#[inline]
pub fn sub_op_for_char(target: u8) -> Option<u16> {
    SUB_TARGETS
        .iter()
        .position(|&c| c == target)
        .map(|i| OP_SUB_OFFSET + i as u16)
}

#[inline]
pub fn rep2_op_for_pair(a: u8, b: u8) -> Option<u16> {
    let pair = [a, b];
    REP2_TARGETS
        .iter()
        .position(|s| s.as_bytes() == pair)
        .map(|i| OP_REP2_OFFSET + i as u16)
}

/// Describe an edit op ID as a human-readable string (useful for debugging & JSON config).
pub fn op_name(op: u16) -> String {
    if op == OP_KEEP {
        "KEEP".to_string()
    } else if op == OP_DEL {
        "DEL".to_string()
    } else if op < OP_REP2_OFFSET {
        let ch = SUB_TARGETS[(op - OP_SUB_OFFSET) as usize] as char;
        format!("SUB:{ch}")
    } else {
        let s = REP2_TARGETS[(op - OP_REP2_OFFSET) as usize];
        format!("REP2:{s}")
    }
}

/// Returns all edit op names in canonical index order (0..NUM_EDIT_OPS).
pub fn all_op_names() -> Vec<String> {
    (0..NUM_EDIT_OPS as u16).map(op_name).collect()
}

/// Apply a single edit op to an input Extended-SLP1 byte, appending result to `out`.
pub fn apply_op(input_b: u8, op: u16, out: &mut Vec<u8>) {
    if op == OP_KEEP {
        out.push(input_b);
    } else if op == OP_DEL {
        // delete
    } else if op < OP_REP2_OFFSET {
        let idx = (op - OP_SUB_OFFSET) as usize;
        if let Some(&ch) = SUB_TARGETS.get(idx) {
            out.push(ch);
        } else {
            out.push(input_b);
        }
    } else {
        let idx = (op - OP_REP2_OFFSET) as usize;
        if let Some(&pair) = REP2_TARGETS.get(idx) {
            out.extend_from_slice(pair.as_bytes());
        } else {
            out.push(input_b);
        }
    }
}

/// Apply a sequence of edit ops to an Extended-SLP1 byte sequence.
pub fn apply_ops(input: &[u8], ops: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() + 8);
    for (&b, &op) in input.iter().zip(ops.iter()) {
        apply_op(b, op, &mut out);
    }
    out
}

/// Build the binary legality mask (`NUM_EDIT_OPS` bools) for a given input Extended-SLP1 byte.
///
/// This hard phonetic constraint guarantees the neural model can NEVER hallucinate
/// phonetically unrelated characters or corrupt Tamil-exclusive phonemes (`ऎ`, `ऒ`, `ऴ`).
pub fn legal_ops_mask(input_b: u8) -> [bool; NUM_EDIT_OPS] {
    let mut mask = [false; NUM_EDIT_OPS];
    mask[OP_KEEP as usize] = true;

    let allow_sub = |mask: &mut [bool; NUM_EDIT_OPS], targets: &[u8]| {
        for &t in targets {
            if t != input_b {
                if let Some(op) = sub_op_for_char(t) {
                    mask[op as usize] = true;
                }
            }
        }
    };
    let allow_rep2 = |mask: &mut [bool; NUM_EDIT_OPS], pairs: &[&str]| {
        for &p in pairs {
            let b = p.as_bytes();
            if let Some(op) = rep2_op_for_pair(b[0], b[1]) {
                mask[op as usize] = true;
            }
        }
    };

    match input_b {
        // Velar stops (+ occasional h <-> g/k in Tamilized Sanskrit like अगङ्गार/रगसिय, क्ष)
        b'k' | b'K' | b'g' | b'G' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"kKgGh");
            allow_rep2(&mut mask, &["kz", "gD"]);
        }
        // Palatal stops & sibilants (Tamil च <-> स/श/छ/ज/झ/ष)
        b'c' | b'C' | b'j' | b'J' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"cCjJSzs");
            allow_rep2(&mut mask, &["cC", "Sc", "Sr"]);
        }
        b's' | b'S' | b'z' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"sSzcCjJH");
            allow_rep2(&mut mask, &["cC", "Sc", "Sr", "sT"]);
        }
        // Retroflex stops (also पट्च -> पक्ष where w->k, or occasional dental/retroflex mix)
        b'w' | b'W' | b'q' | b'Q' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"wWqQtTdDk");
            allow_rep2(&mut mask, &["zW"]);
        }
        // Dental stops (t/T/d/D + occasional retroflex + geminate collapse/expansion)
        b't' | b'T' | b'd' | b'D' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"tTdDwWqQ");
            allow_rep2(&mut mask, &["tt", "tT", "dD", "dd", "sT", "tr"]);
        }
        // Labial stops
        b'p' | b'P' | b'b' | b'B' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"pPbBv");
            allow_rep2(&mut mask, &["pr", "bD"]);
        }
        // Nasals & anusvara (including ञ -> ज्ञ, ऩ -> न, म्ह -> ह्म, म् -> ं)
        b'n' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"nVRYNMm");
        }
        b'V' => {
            // Tamil ऩ -> Sanskrit न (or rarely ण/ञ/ं)
            allow_sub(&mut mask, b"nRYM");
        }
        b'R' => {
            allow_sub(&mut mask, b"nRV");
        }
        b'N' => {
            allow_sub(&mut mask, b"nMR");
        }
        b'Y' => {
            allow_sub(&mut mask, b"nRNM");
            allow_rep2(&mut mask, &["jY"]);
        }
        b'm' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"Mnh"); // म्स->ंस, म्ह->ह्म
            allow_rep2(&mut mask, &["hm"]);
        }
        b'M' => {
            allow_sub(&mut mask, b"mnNYR~");
        }
        // Liquids, semivowels, aspirate
        b'r' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"fFZrl"); // रु->ऋ, रू->ॠ
        }
        b'Z' => {
            // Tamil ऱ: almost always KEEP, except अऱ्पुद -> अद्भुत (d) or rare r
            allow_sub(&mut mask, b"dr");
        }
        b'l' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"Lr");
        }
        b'L' => {
            allow_sub(&mut mask, b"l");
        }
        b'y' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"iIj");
        }
        b'v' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"bBpPuU");
        }
        b'h' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"HmgGkK"); // ह्->ः, म्ह->ह्म, ह<->ग
            allow_rep2(&mut mask, &["hm"]);
        }
        b'H' => {
            mask[OP_DEL as usize] = true;
            allow_sub(&mut mask, b"hsS");
        }
        // Vowels: handle epenthetic deletion (पिर->प्र, किरु->कृ, वाक्किय->वाक्य, सत्तुव->सत्त्व),
        // vowel length & Tamil ऐ/आ adaptation (विधवै->विधवा? Wait: in Manipravala विधवै stays विधवै or विधवा!),
        // and short/long vowel flips
        b'a' => {
            mask[OP_DEL as usize] = true; // e.g. स्मरुदि->स्मृति, समस्किरुद->संस्कृत, halant
            allow_sub(&mut mask, b"AiuUf");
        }
        b'A' => {
            allow_sub(&mut mask, b"aE");
        }
        b'i' => {
            mask[OP_DEL as usize] = true; // svarabhakti: पिर->प्र, वाक्किय->वाक्य, किरु->कृ
            allow_sub(&mut mask, b"Iaefy");
        }
        b'I' => {
            allow_sub(&mut mask, b"iE");
        }
        b'u' => {
            mask[OP_DEL as usize] = true; // रु->ऋ (r->f, u->DEL), सत्तुव->सत्त्व, वरुष->वर्ष
            allow_sub(&mut mask, b"Uafov");
        }
        b'U' => {
            mask[OP_DEL as usize] = true; // रू->ॠ (r->F, U->DEL)
            allow_sub(&mut mask, b"uFO");
        }
        b'f' | b'F' => {
            allow_sub(&mut mask, b"fFr");
        }
        b'e' => {
            allow_sub(&mut mask, b"E@i");
        }
        b'E' => {
            allow_sub(&mut mask, b"eA");
        }
        b'o' => {
            allow_sub(&mut mask, b"O#u");
        }
        b'O' => {
            allow_sub(&mut mask, b"oA");
        }
        // Tamil-exclusive vowels ऎ (@), ऒ (#), and ऴ ($): STRICTLY KEEP ONLY!
        b'@' | b'#' | b'$' => {}
        // Punctuation, spaces, digits, other: STRICTLY KEEP ONLY!
        _ => {}
    }

    mask
}

/// A Devanāgarī character encoded into Extended-SLP1.
/// Non-Devanāgarī / unencoded characters are tracked via `OrigSlot` so decoding is 100% lossless.
#[derive(Debug, Clone)]
pub struct EncodedText {
    /// Extended-SLP1 bytes (each byte has a corresponding vocab ID).
    /// Non-vocab original chars are represented as `b'\x01'` (maps to UNK_ID) with orig char stored in `passthrough`.
    pub eslp: Vec<u8>,
    /// For indices where `eslp[i] == b'\x01'`, stores the original Unicode char.
    pub passthrough: Vec<Option<char>>,
}

impl EncodedText {
    pub fn len(&self) -> usize {
        self.eslp.len()
    }
    pub fn is_empty(&self) -> bool {
        self.eslp.is_empty()
    }
    pub fn vocab_ids(&self) -> Vec<u16> {
        self.eslp.iter().map(|&b| char_to_vocab_id(b)).collect()
    }
    pub fn phon_cats(&self) -> Vec<u16> {
        self.eslp.iter().map(|&b| char_to_phon_cat(b)).collect()
    }
}

fn deva_consonant_to_eslp(c: char) -> Option<u8> {
    Some(match c {
        'क' => b'k',
        'ख' => b'K',
        'ग' => b'g',
        'घ' => b'G',
        'ङ' => b'N',
        'च' => b'c',
        'छ' => b'C',
        'ज' => b'j',
        'झ' => b'J',
        'ञ' => b'Y',
        'ट' => b'w',
        'ठ' => b'W',
        'ड' => b'q',
        'ढ' => b'Q',
        'ण' => b'R',
        'त' => b't',
        'थ' => b'T',
        'द' => b'd',
        'ध' => b'D',
        'न' => b'n',
        'ऩ' => b'V',
        'प' => b'p',
        'फ' => b'P',
        'ब' => b'b',
        'भ' => b'B',
        'म' => b'm',
        'य' => b'y',
        'र' => b'r',
        'ऱ' => b'Z',
        'ल' => b'l',
        'ळ' => b'L',
        'ऴ' => b'$',
        'व' => b'v',
        'श' => b'S',
        'ष' => b'z',
        'स' => b's',
        'ह' => b'h',
        _ => return None,
    })
}

fn deva_indep_vowel_to_eslp(c: char) -> Option<u8> {
    Some(match c {
        'अ' => b'a',
        'आ' => b'A',
        'इ' => b'i',
        'ई' => b'I',
        'उ' => b'u',
        'ऊ' => b'U',
        'ऋ' => b'f',
        'ॠ' => b'F',
        'ऌ' => b'x',
        'ॡ' => b'X',
        'ऎ' => b'@',
        'ए' => b'e',
        'ऐ' => b'E',
        'ऒ' => b'#',
        'ओ' => b'o',
        'औ' => b'O',
        'ऍ' => b'%',
        'ऑ' => b'&',
        _ => return None,
    })
}

fn deva_matra_to_eslp(c: char) -> Option<u8> {
    Some(match c {
        'ा' => b'A',
        'ि' => b'i',
        'ी' => b'I',
        'ु' => b'u',
        'ू' => b'U',
        'ृ' => b'f',
        'ॄ' => b'F',
        'ॢ' => b'x',
        'ॣ' => b'X',
        'ॆ' => b'@',
        'े' => b'e',
        'ै' => b'E',
        'ॊ' => b'#',
        'ो' => b'o',
        'ौ' => b'O',
        'ॅ' => b'%',
        'ॉ' => b'&',
        _ => return None,
    })
}

fn deva_sign_to_eslp(c: char) -> Option<u8> {
    Some(match c {
        'ं' => b'M',
        'ः' => b'H',
        'ँ' => b'~',
        'ऽ' => b'\'',
        '।' => b'|',
        '॥' => b'}',
        _ => return None,
    })
}

fn eslp_to_deva_consonant(b: u8) -> Option<char> {
    Some(match b {
        b'k' => 'क',
        b'K' => 'ख',
        b'g' => 'ग',
        b'G' => 'घ',
        b'N' => 'ङ',
        b'c' => 'च',
        b'C' => 'छ',
        b'j' => 'ज',
        b'J' => 'झ',
        b'Y' => 'ञ',
        b'w' => 'ट',
        b'W' => 'ठ',
        b'q' => 'ड',
        b'Q' => 'ढ',
        b'R' => 'ण',
        b't' => 'त',
        b'T' => 'थ',
        b'd' => 'द',
        b'D' => 'ध',
        b'n' => 'न',
        b'V' => 'ऩ',
        b'p' => 'प',
        b'P' => 'फ',
        b'b' => 'ब',
        b'B' => 'भ',
        b'm' => 'म',
        b'y' => 'य',
        b'r' => 'र',
        b'Z' => 'ऱ',
        b'l' => 'ल',
        b'L' => 'ळ',
        b'$' => 'ऴ',
        b'v' => 'व',
        b'S' => 'श',
        b'z' => 'ष',
        b's' => 'स',
        b'h' => 'ह',
        _ => return None,
    })
}

fn eslp_to_deva_indep_vowel(b: u8) -> Option<char> {
    Some(match b {
        b'a' => 'अ',
        b'A' => 'आ',
        b'i' => 'इ',
        b'I' => 'ई',
        b'u' => 'उ',
        b'U' => 'ऊ',
        b'f' => 'ऋ',
        b'F' => 'ॠ',
        b'x' => 'ऌ',
        b'X' => 'ॡ',
        b'@' => 'ऎ',
        b'e' => 'ए',
        b'E' => 'ऐ',
        b'#' => 'ऒ',
        b'o' => 'ओ',
        b'O' => 'औ',
        b'%' => 'ऍ',
        b'&' => 'ऑ',
        _ => return None,
    })
}

fn eslp_to_deva_matra(b: u8) -> Option<char> {
    Some(match b {
        b'A' => 'ा',
        b'i' => 'ि',
        b'I' => 'ी',
        b'u' => 'ु',
        b'U' => 'ू',
        b'f' => 'ृ',
        b'F' => 'ॄ',
        b'x' => 'ॢ',
        b'X' => 'ॣ',
        b'@' => 'ॆ',
        b'e' => 'े',
        b'E' => 'ै',
        b'#' => 'ॊ',
        b'o' => 'ो',
        b'O' => 'ौ',
        b'%' => 'ॅ',
        b'&' => 'ॉ',
        _ => return None,
    })
}

fn eslp_to_deva_sign(b: u8) -> Option<char> {
    Some(match b {
        b'M' => 'ं',
        b'H' => 'ः',
        b'~' => 'ँ',
        b'\'' => 'ऽ',
        b'|' => '।',
        b'}' => '॥',
        _ => return None,
    })
}

fn is_context_ascii(c: char) -> bool {
    matches!(
        c,
        ' ' | '\n' | ',' | '.' | ';' | ':' | '?' | '!' | '-' | '"' | '(' | ')' | '0'..='9'
    )
}

/// Encode Devanāgarī + mixed text into Extended-SLP1 with lossless passthrough tracking.
pub fn encode_devanagari(text: &str) -> EncodedText {
    let nfc: String = text.nfc().collect();
    let chars: Vec<char> = nfc.chars().collect();
    let mut eslp = Vec::with_capacity(chars.len() * 2);
    let mut passthrough = Vec::with_capacity(chars.len() * 2);

    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if let Some(cb) = deva_consonant_to_eslp(c) {
            eslp.push(cb);
            passthrough.push(None);
            if i + 1 < chars.len() {
                let next = chars[i + 1];
                if next == '्' {
                    i += 2;
                    continue;
                } else if let Some(mb) = deva_matra_to_eslp(next) {
                    eslp.push(mb);
                    passthrough.push(None);
                    i += 2;
                    continue;
                }
            }
            // Inherent 'a'
            eslp.push(b'a');
            passthrough.push(None);
            i += 1;
        } else if let Some(vb) = deva_indep_vowel_to_eslp(c) {
            eslp.push(vb);
            passthrough.push(None);
            i += 1;
        } else if let Some(sb) = deva_sign_to_eslp(c) {
            eslp.push(sb);
            passthrough.push(None);
            i += 1;
        } else if is_context_ascii(c) {
            eslp.push(c as u8);
            passthrough.push(None);
            i += 1;
        } else {
            // Passthrough any other Unicode char (smart quotes, Latin, Devanāgarī digits, stray matras, etc.)
            eslp.push(1u8);
            passthrough.push(Some(c));
            i += 1;
        }
    }

    EncodedText { eslp, passthrough }
}

/// Decode Extended-SLP1 bytes + optional passthrough chars back to Devanāgarī.
pub fn decode_eslp_with_passthrough(eslp: &[u8], passthrough: &[Option<char>]) -> String {
    let mut out = String::with_capacity(eslp.len() * 3);
    let mut i = 0;
    while i < eslp.len() {
        let b = eslp[i];
        if b == 1u8 {
            if let Some(Some(orig)) = passthrough.get(i) {
                out.push(*orig);
            }
            i += 1;
            continue;
        }
        if let Some(dc) = eslp_to_deva_consonant(b) {
            out.push(dc);
            if i + 1 < eslp.len() {
                let nb = eslp[i + 1];
                if nb == b'a' {
                    i += 2;
                    continue;
                } else if let Some(matra) = eslp_to_deva_matra(nb) {
                    out.push(matra);
                    i += 2;
                    continue;
                }
            }
            out.push('्');
            i += 1;
        } else if let Some(dv) = eslp_to_deva_indep_vowel(b) {
            out.push(dv);
            i += 1;
        } else if let Some(ds) = eslp_to_deva_sign(b) {
            out.push(ds);
            i += 1;
        } else {
            out.push(b as char);
            i += 1;
        }
    }
    out
}

/// Decode pure Extended-SLP1 bytes (no passthrough slots) back to Devanāgarī.
pub fn decode_eslp(eslp: &[u8]) -> String {
    let empty: Vec<Option<char>> = Vec::new();
    decode_eslp_with_passthrough(eslp, &empty)
}

/// Apply per-position edit ops to an `EncodedText`, returning restored Devanāgarī.
/// Unmodified passthrough characters are preserved verbatim.
pub fn apply_ops_to_encoded(enc: &EncodedText, ops: &[u16]) -> String {
    let mut new_eslp = Vec::with_capacity(enc.eslp.len() + 8);
    let mut new_pt = Vec::with_capacity(enc.eslp.len() + 8);
    for (idx, (&b, &op)) in enc.eslp.iter().zip(ops.iter()).enumerate() {
        if b == 1u8 {
            new_eslp.push(1u8);
            new_pt.push(enc.passthrough[idx]);
        } else if op == OP_KEEP {
            new_eslp.push(b);
            new_pt.push(None);
        } else if op == OP_DEL {
            // deleted
        } else if op < OP_REP2_OFFSET {
            let sub = SUB_TARGETS[(op - OP_SUB_OFFSET) as usize];
            new_eslp.push(sub);
            new_pt.push(None);
        } else {
            let pair = REP2_TARGETS[(op - OP_REP2_OFFSET) as usize].as_bytes();
            new_eslp.push(pair[0]);
            new_pt.push(None);
            new_eslp.push(pair[1]);
            new_pt.push(None);
        }
    }
    decode_eslp_with_passthrough(&new_eslp, &new_pt)
}

/// Weighted phonetic aligner from `mangled` Extended-SLP1 to `clean` Extended-SLP1.
///
/// Finds a minimum-cost sequence of legal `EditOp`s (one per byte of `mangled`) such that
/// `apply_ops(mangled, ops) == clean`. Returns `None` if no exact legal edit path exists.
pub fn align_eslp_exact(mangled: &[u8], clean: &[u8]) -> Option<Vec<u16>> {
    let n = mangled.len();
    let m = clean.len();
    // Guard against huge quadratic DP on abnormally long strings
    if n == 0 {
        return if m == 0 { Some(Vec::new()) } else { None };
    }
    let inf: i32 = 1_000_000_000;
    // Banded DP around length difference for O(n * band) speed!
    let diff = (n as isize - m as isize).unsigned_abs();
    let band = (diff + 24).max(32);

    let mut dp = vec![vec![inf; m + 1]; n + 1];
    // backptr: (prev_i, prev_j, op_id)
    let mut bp = vec![vec![(0usize, 0usize, OP_KEEP); m + 1]; n + 1];
    dp[0][0] = 0;

    for i in 0..n {
        let b = mangled[i];
        let mask = legal_ops_mask(b);
        let j_min = i.saturating_sub(band);
        let j_max = (i + band).min(m);

        for j in j_min..=j_max {
            let cur = dp[i][j];
            if cur >= inf {
                continue;
            }
            // 1. DEL (consumes mangled[i], emits nothing)
            if mask[OP_DEL as usize] {
                // Deleting epenthetic vowel i/u/a or doubled stop has low cost
                let cost = match b {
                    b'i' | b'u' | b'a' => 12,
                    b'k' | b't' | b'p' | b'c' | b'd' | b'g' => 14,
                    _ => 22,
                };
                if cur + cost < dp[i + 1][j] {
                    dp[i + 1][j] = cur + cost;
                    bp[i + 1][j] = (i, j, OP_DEL);
                }
            }
            // 2. KEEP or SUB (consumes mangled[i], emits clean[j])
            if j < m {
                let target = clean[j];
                if b == target {
                    if cur < dp[i + 1][j + 1] {
                        dp[i + 1][j + 1] = cur;
                        bp[i + 1][j + 1] = (i, j, OP_KEEP);
                    }
                } else if let Some(op) = sub_op_for_char(target) {
                    if mask[op as usize] {
                        let cost = if same_varga(b, target) { 8 } else { 15 };
                        if cur + cost < dp[i + 1][j + 1] {
                            dp[i + 1][j + 1] = cur + cost;
                            bp[i + 1][j + 1] = (i, j, op);
                        }
                    }
                }
            }
            // 3. REP2 (consumes mangled[i], emits clean[j..j+2])
            if j + 1 < m {
                if let Some(op) = rep2_op_for_pair(clean[j], clean[j + 1]) {
                    if mask[op as usize] {
                        let cost = 14;
                        if cur + cost < dp[i + 1][j + 2] {
                            dp[i + 1][j + 2] = cur + cost;
                            bp[i + 1][j + 2] = (i, j, op);
                        }
                    }
                }
            }
        }
    }

    if dp[n][m] >= inf {
        return None;
    }

    let mut ops = vec![OP_KEEP; n];
    let mut ci = n;
    let mut cj = m;
    while ci > 0 {
        let (pi, pj, op) = bp[ci][cj];
        ops[pi] = op;
        ci = pi;
        cj = pj;
    }
    debug_assert_eq!(cj, 0);
    Some(ops)
}

#[inline]
fn same_varga(a: u8, b: u8) -> bool {
    let v = |x: u8| match x {
        b'k' | b'K' | b'g' | b'G' | b'h' => 1,
        b'c' | b'C' | b'j' | b'J' | b'S' | b'z' | b's' => 2,
        b'w' | b'W' | b'q' | b'Q' => 3,
        b't' | b'T' | b'd' | b'D' => 4,
        b'p' | b'P' | b'b' | b'B' => 5,
        b'n' | b'V' | b'R' | b'N' | b'Y' | b'm' | b'M' => 6,
        b'r' | b'f' | b'F' => 7,
        _ => 0,
    };
    let va = v(a);
    va != 0 && va == v(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roundtrip_manipravala() {
        let samples = [
            "वेदार्त्तमऱुदियिडुवदु स्म्रुदीदिहासबुराणङ्गळाले।",
            "इऩि ग्रन्थत्तै उपक्रमिक्कप् पोगिऱवराय् आदरातिशयत्ताले अन्द गुरुपङ्क्तियै यथास्थापनं पुनरपि वणङ्गि।",
            "“वेदे कर्त्राद्यभावात् फलवति हि नयैस् त्वन्मुखे नीयमाने” ऎऩ्गिऱबडिये [[P२१]]",
            "पॊरुळ्गळैक् काट्टिलुम् अऴगुळ्ळवऩे! ऎप्पॊऴुदुम् ऒरु वेळै पुजिक्कवुम्.",
            "तत्र धर्मार्थ-कामानां कारण-विशेषे निश्चिते सति ईक्षणादयः प्रवर्तन्ते ॥ १ ॥",
        ];
        for s in samples {
            let enc = encode_devanagari(s);
            let dec = decode_eslp_with_passthrough(&enc.eslp, &enc.passthrough);
            assert_eq!(dec, s, "roundtrip mismatch on {s}");
        }
    }

    #[test]
    fn test_align_real_manipravala_cases() {
        let pairs = [
            ("तर्म अर्त्त", "धर्म अर्थ"),
            ("मात्रु पित", "मातृ पित"),
            ("त्र्यम्बग", "त्र्यम्बक"),
            ("वेदार्त्तमऱुदियिडुवदु स्म्रुदीदिहासबुराणङ्गळाले।", "वेदार्थमऱुदियिडुवदु स्मृतीतिहासपुराणङ्गळाले।"),
            ("पाह्यगुत्रुष्टिगळैप्", "बाह्यकुदृष्टिगळैप्"),
            ("पिरचित्त", "प्रसिद्ध"),
            ("ञाऩम्", "ज्ञानम्"),
            ("सौसासार", "शौचाचार"),
            ("पिरगिरुदि", "प्रकृति"),
            ("समस्किरुद", "संस्कृत"),
            ("वियाक्कियाऩ", "व्याख्यान"),
            ("प्रम्हसर्य", "ब्रह्मचर्य"),
            ("क्रुच्रम्", "कृच्छ्रम्"),
            ("उबप्रुम्हणङ्गळ्", "उपबृंहणङ्गळ्"),
            ("अऱ्पुद", "अद्भुत"),
            ("पट्च", "पक्ष"),
            ("वेदे कर्त्रात्यबावात् पलवदि हि नयैस् त्वन्मुगे नीयमाने तन्मूलत्वेन मानम् तदिदरदगिलम् जायदे",
             "वेदे कर्त्राद्यभावात् फलवति हि नयैस् त्वन्मुखे नीयमाने तन्मूलत्वेन मानम् तदितरदखिलम् जायते"),
        ];
        for (mangled, clean) in pairs {
            let em = encode_devanagari(mangled);
            let ec = encode_devanagari(clean);
            let ops = align_eslp_exact(&em.eslp, &ec.eslp)
                .unwrap_or_else(|| panic!("failed to align {mangled:?} -> {clean:?}"));
            let rebuilt = apply_ops_to_encoded(&em, &ops);
            assert_eq!(rebuilt, clean, "reconstruction mismatch for {mangled:?}");
        }
    }
}
