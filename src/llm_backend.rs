//! Optional OpenAI-compatible LLM backend wrapped with our strict Phonetic-Equivalence Guard.
//!
//! Works with vLLM, Ollama, OpenRouter, Gemini OpenAI-compatible endpoints, etc.
//! Every word returned by the LLM is verified via `phonetic_guard::guard_candidate_output`
//! so hallucinations, dropped clauses, and Tamil prose corruptions are automatically rejected.

use serde_json::{json, Value};
use std::time::Duration;

use crate::phonetic_guard::{guard_candidate_output, mask_markdown_spans, restore_markdown_spans};

pub const MANIPRAVAALA_SYSTEM_PROMPT: &str = r#"You are an expert scholar of Sanskrit and Tamil Maṇipravāḷa (Śrīvaiṣṇava Vedānta & Dharmaśāstra).

The input is Maṇipravāḷa text originally written in the deficient Tamil script and transliterated to Devanāgarī. Because Tamil script lacks aspirated/voiced stops, vocalic ऋ, distinct श/च/स, and ज्ञ, the Sanskrit words and Sanskrit stems inside Tamil-inflected hybrid words are mangled (e.g. `तर्म`→`धर्म`, `अर्त्त`→`अर्थ`, `स्म्रुदीदिहासबुराणङ्गळाले`→`स्मृतीतिहासपुराणङ्गळाले`, `पाह्यगुत्रुष्टिगळैप्`→`बाह्यकुदृष्टिगळैप्`, `सौसासार`→`शौचाचार`, `पिरचित्त`→`प्रसिद्ध`, `ञाऩम्`→`ज्ञानम्`, `अक्नि`→`अग्नि`).

RULES:
1. Restore ONLY the mangled Sanskrit words and Sanskrit portions of hybrid words to proper Sanskrit Devanāgarī spelling.
2. NEVER alter native Tamil words, Tamil suffixes, or Tamil grammar (`अऱुदियिडुवदु`, `सॊल्लुगिऱार्`, `ऎऩ्गिऱबडिये`, `पडुत्ताल्`, `पॊरुळ्गळ्`, `पल` meaning "many", `उलगम्`, etc.).
3. Keep Tamil inflectional suffixes intact on hybrid words (`वेदार्थमऱुदियिडुवदु`, `बाह्यकुदृष्टिगळैप्`, `स्वर्गत्तिनिण्ड्रुम्`, `पतिव्रतैगळिन्`).
4. Preserve EVERY word, punctuation mark, quote, page marker, and line break verbatim. Never translate, summarize, add notes, or rephrase.
5. Output ONLY the restored text, with no markdown fences or commentary."#;

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout_secs: u64,
    pub enforce_phonetic_guard: bool,
}

impl LlmConfig {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            model: model.into(),
            api_key: std::env::var("OPENAI_API_KEY").ok(),
            timeout_secs: 90,
            enforce_phonetic_guard: true,
        }
    }
}

pub fn llm_manipravaalify(text: &str, cfg: &LlmConfig) -> Result<String, String> {
    let endpoint = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
    let payload = json!({
        "model": cfg.model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": MANIPRAVAALA_SYSTEM_PROMPT},
            {"role": "user", "content": text}
        ]
    });

    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(cfg.timeout_secs))
        .build();
    let mut req = agent
        .post(&endpoint)
        .set("Content-Type", "application/json");
    if let Some(key) = &cfg.api_key {
        if !key.is_empty() {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
    }

    let resp = req
        .send_json(payload)
        .map_err(|e| format!("LLM HTTP error ({endpoint}): {e}"))?;
    let val: Value = resp
        .into_json()
        .map_err(|e| format!("LLM JSON parse error: {e}"))?;

    let raw = val["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| format!("LLM response missing choices[0].message.content: {val}"))?
        .trim()
        .to_string();

    if cfg.enforce_phonetic_guard {
        let (guarded, _reverted) = guard_candidate_output(text, &raw);
        Ok(guarded)
    } else {
        Ok(raw)
    }
}

pub fn llm_manipravaalify_markdown(md: &str, cfg: &LlmConfig) -> Result<String, String> {
    let masked = mask_markdown_spans(md);
    let mut out_paras = Vec::new();
    for para in masked.masked.split("\n\n") {
        if para.trim().is_empty()
            || !para
                .chars()
                .any(|c| ('\u{0900}'..='\u{097F}').contains(&c))
        {
            out_paras.push(para.to_string());
        } else {
            out_paras.push(llm_manipravaalify(para, cfg)?);
        }
    }
    let joined = out_paras.join("\n\n");
    Ok(restore_markdown_spans(&joined, &masked.slots))
}
