//! `manipravaalifier`: Neural + Phonetic-Constrained Maṇipravāḷifier in Rust.
//!
//! Restores Sanskrit words (and Sanskrit stems inside Tamil-inflected hybrid words)
//! that were mangled by being written in the deficient Tamil script and converted to
//! Devanāgarī via `sanscript::tamil::transliterate_tamil`, while preserving Tamil
//! words and suffixes untouched.

pub mod codec;
pub mod data_builder;
pub mod degrade;
pub mod dict_builder;
pub mod eval;
pub mod lexicon;
pub mod llm_backend;
pub mod neural;
pub mod phonetic_guard;

use std::path::PathBuf;

use crate::lexicon::SanskritLexicon;
use crate::llm_backend::{llm_manipravaalify, llm_manipravaalify_markdown, LlmConfig};
use crate::neural::{
    is_neural_available, neural_manipravaalify, neural_manipravaalify_markdown, NeuralConfig,
};

/// High-level Maṇipravāḷifier handle holding optional loaded FST lexicon & neural/LLM config.
pub struct Manipravaalifier {
    pub neural_cfg: NeuralConfig,
    pub llm_cfg: Option<LlmConfig>,
    pub lexicon: Option<SanskritLexicon>,
}

impl Manipravaalifier {
    /// Create a default local neural Maṇipravāḷifier (auto-discovers ONNX model & Sanskrit FSTs).
    pub fn new() -> Self {
        Self {
            neural_cfg: NeuralConfig::default(),
            llm_cfg: None,
            lexicon: SanskritLexicon::auto_discover(),
        }
    }

    pub fn with_model_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.neural_cfg.model_dir = Some(dir.into());
        self
    }

    pub fn with_passes(mut self, passes: usize) -> Self {
        self.neural_cfg.passes = passes.max(1);
        self
    }

    pub fn with_lexicon_rerank(mut self, enabled: bool) -> Self {
        self.neural_cfg.use_lexicon_rerank = enabled;
        self
    }

    pub fn with_llm(mut self, cfg: LlmConfig) -> Self {
        self.llm_cfg = Some(cfg);
        self
    }

    /// Restore mangled Sanskrit in a Maṇipravāḷa Devanāgarī string.
    /// Uses LLM backend if configured, else local ONNX neural model, falling back to
    /// `sanscript::tamil::manipravaalify` only if no ONNX weights are installed yet.
    pub fn restore(&self, text: &str) -> Result<String, String> {
        if let Some(llm) = &self.llm_cfg {
            return llm_manipravaalify(text, llm);
        }
        if is_neural_available(self.neural_cfg.model_dir.as_deref()) {
            neural_manipravaalify(text, &self.neural_cfg, self.lexicon.as_ref())
        } else {
            Ok(sanscript::tamil::manipravaalify(text))
        }
    }

    /// Restore mangled Sanskrit in a Hugo Markdown document while byte-protecting
    /// frontmatter, `<details>`, `<summary>`, `[[P...]]`, `[[OLD|NEW]]`, `+++(...)+++`,
    /// code spans, and URLs.
    pub fn restore_markdown(&self, md: &str) -> Result<String, String> {
        if let Some(llm) = &self.llm_cfg {
            return llm_manipravaalify_markdown(md, llm);
        }
        if is_neural_available(self.neural_cfg.model_dir.as_deref()) {
            neural_manipravaalify_markdown(md, &self.neural_cfg, self.lexicon.as_ref())
        } else {
            let masked = phonetic_guard::mask_markdown_spans(md);
            let out = sanscript::tamil::manipravaalify(&masked.masked);
            Ok(phonetic_guard::restore_markdown_spans(&out, &masked.slots))
        }
    }
}

impl Default for Manipravaalifier {
    fn default() -> Self {
        Self::new()
    }
}

/// Convenience function matching the classic `manipravaalify("तर्म अर्त्त") -> "धर्म अर्थ"` API.
pub fn manipravaalify(text: &str) -> String {
    let mp = Manipravaalifier::new();
    mp.restore(text)
        .unwrap_or_else(|_| sanscript::tamil::manipravaalify(text))
}
