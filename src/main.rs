use clap::{Parser, Subcommand};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;

use manipravaalifier::codec::{all_op_names, NUM_EDIT_OPS, NUM_PHON_CATS, VOCAB_CHARS, VOCAB_SIZE};
use manipravaalifier::data_builder::{build_datasets, BuildDataConfig};
use manipravaalifier::degrade::{degrade_text, DegradeProfile};
use manipravaalifier::eval::{evaluate_engine, load_benchmark_suite};
use manipravaalifier::lexicon::SanskritLexicon;
use manipravaalifier::llm_backend::LlmConfig;
use manipravaalifier::neural::{is_neural_available, neural_manipravaalify, NeuralConfig};
use manipravaalifier::Manipravaalifier;

#[derive(Parser)]
#[command(
    name = "manipravaalifier",
    about = "Neural + phonetic-constrained Maṇipravāḷifier (Sanskrit-in-Tamil restoration)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Restore mangled Sanskrit in Maṇipravāḷa text (stdin, --text, or --in-file).
    Run {
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        in_file: Option<PathBuf>,
        #[arg(long)]
        out_file: Option<PathBuf>,
        #[arg(long)]
        markdown: bool,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        passes: usize,
        #[arg(long, default_value_t = 0.50)]
        edit_threshold: f32,
        #[arg(long)]
        no_lexicon: bool,
        #[arg(long)]
        int8: bool,
        /// Optional OpenAI-compatible LLM base URL (uses LLM + phonetic guard instead of ONNX).
        #[arg(long)]
        llm_base_url: Option<String>,
        #[arg(long)]
        llm_model: Option<String>,
    },
    /// Simulate realistic deficient-Tamil mangling on clean Maṇipravāḷa text.
    Degrade {
        #[arg(long)]
        text: String,
        #[arg(long, default_value = "scribal")]
        profile: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Build parallel Extended-SLP1 training & held-out validation JSONL shards from vishvAsa corpora.
    BuildData {
        #[arg(long)]
        vishvasa_root: Option<PathBuf>,
        #[arg(long, default_value = "data_staged")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 480)]
        max_seq_eslp: usize,
        #[arg(long, default_value_t = 18000)]
        max_sanskrit: usize,
        #[arg(long, default_value_t = 10000)]
        max_tamil: usize,
        #[arg(long, default_value_t = 12000)]
        max_silver: usize,
    },
    /// Export codec metadata JSON (vocab, edit ops, legal masks) for Python training scripts.
    ExportCodec {
        #[arg(long, default_value = "training/codec_spec.json")]
        out: PathBuf,
    },
    /// Evaluate engines (no-op, legacy manual.tsv, neural ONNX, neural+FST, optional LLM) on a TOML benchmark.
    Eval {
        #[arg(long, default_value = "eval/gold_benchmark.toml")]
        suite: PathBuf,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        json_out: Option<PathBuf>,
        #[arg(long)]
        llm_base_url: Option<String>,
        #[arg(long)]
        llm_model: Option<String>,
    },
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::Run {
            text,
            in_file,
            out_file,
            markdown,
            model_dir,
            passes,
            edit_threshold,
            no_lexicon,
            int8,
            llm_base_url,
            llm_model,
        } => {
            let input = if let Some(t) = text {
                t
            } else if let Some(p) = in_file {
                fs::read_to_string(&p).expect("read in_file")
            } else {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf).expect("read stdin");
                buf
            };
            let mut mp = Manipravaalifier::new()
                .with_passes(passes)
                .with_lexicon_rerank(!no_lexicon);
            mp.neural_cfg.edit_threshold = edit_threshold;
            mp.neural_cfg.prefer_int8 = int8;
            if let Some(d) = model_dir {
                mp = mp.with_model_dir(d);
            }
            if let (Some(url), Some(model)) = (llm_base_url, llm_model) {
                mp = mp.with_llm(LlmConfig::new(url, model));
            }
            let out = if markdown {
                mp.restore_markdown(&input)
            } else {
                mp.restore(&input)
            };
            match out {
                Ok(s) => {
                    if let Some(op) = out_file {
                        fs::write(&op, &s).map_err(|e| e.to_string())
                    } else {
                        print!("{s}");
                        Ok(())
                    }
                }
                Err(e) => Err(e),
            }
        }
        Cmd::Degrade { text, profile, seed } => {
            let prof = match profile.as_str() {
                "standard" => DegradeProfile::Standard,
                "no_alveolar" => DegradeProfile::NoAlveolar,
                "heavy" => DegradeProfile::HeavyScribal,
                "partial" => DegradeProfile::Partial,
                _ => DegradeProfile::Scribal,
            };
            let mut rng = StdRng::seed_from_u64(seed);
            println!("{}", degrade_text(&text, prof, &mut rng));
            Ok(())
        }
        Cmd::BuildData {
            vishvasa_root,
            out_dir,
            max_seq_eslp,
            max_sanskrit,
            max_tamil,
            max_silver,
        } => {
            let mut cfg = BuildDataConfig::default();
            if let Some(r) = vishvasa_root {
                cfg.vishvasa_root = r;
            }
            cfg.out_dir = out_dir;
            cfg.max_seq_eslp = max_seq_eslp;
            cfg.max_sanskrit_chunks = max_sanskrit;
            cfg.max_tamil_chunks = max_tamil;
            cfg.max_silver_chunks = max_silver;
            build_datasets(&cfg).map(|stats| {
                println!(
                    "Built train={} val={} (skipped={})",
                    stats.train_examples, stats.val_examples, stats.skipped_unalignable
                );
                for (k, v) in stats.by_source {
                    println!("  {k:28}: {v}");
                }
            })
        }
        Cmd::ExportCodec { out } => {
            let vocab_str: String = VOCAB_CHARS.iter().map(|&b| b as char).collect();
            let mut legal_masks: Vec<Vec<u8>> = Vec::with_capacity(VOCAB_SIZE);
            // PAD (0) and UNK (1): KEEP only
            let mut keep_only = vec![0u8; NUM_EDIT_OPS];
            keep_only[0] = 1;
            legal_masks.push(keep_only.clone());
            legal_masks.push(keep_only);
            for &b in VOCAB_CHARS {
                let m = manipravaalifier::codec::legal_ops_mask(b);
                legal_masks.push(m.iter().map(|&x| u8::from(x)).collect());
            }
            let spec = serde_json::json!({
                "vocab_size": VOCAB_SIZE,
                "vocab_chars": vocab_str,
                "num_phon_cats": NUM_PHON_CATS,
                "num_edit_ops": NUM_EDIT_OPS,
                "op_names": all_op_names(),
                "legal_masks": legal_masks,
            });
            if let Some(parent) = out.parent() {
                let _ = fs::create_dir_all(parent);
            }
            fs::write(&out, serde_json::to_string_pretty(&spec).unwrap())
                .map_err(|e| e.to_string())
                .map(|_| println!("Wrote codec spec to {}", out.display()))
        }
        Cmd::Eval {
            suite,
            model_dir,
            json_out,
            llm_base_url,
            llm_model,
        } => {
            let bench = load_benchmark_suite(&suite).expect("load benchmark suite");
            let mut reports = Vec::new();

            reports.push(evaluate_engine("noop (raw tamil->deva)", &bench, |s| {
                s.to_string()
            }));
            reports.push(evaluate_engine("legacy (sanscript manual.tsv)", &bench, |s| {
                sanscript::tamil::manipravaalify(s)
            }));

            if is_neural_available(model_dir.as_deref()) {
                let lex = SanskritLexicon::auto_discover();
                let cfg_raw = NeuralConfig {
                    model_dir: model_dir.clone(),
                    use_lexicon_rerank: false,
                    passes: 1,
                    ..Default::default()
                };
                reports.push(evaluate_engine("neural-onnx (1-pass raw)", &bench, |s| {
                    neural_manipravaalify(s, &cfg_raw, None).unwrap_or_else(|_| s.to_string())
                }));

                let cfg_lex = NeuralConfig {
                    model_dir: model_dir.clone(),
                    use_lexicon_rerank: true,
                    passes: 1,
                    ..Default::default()
                };
                reports.push(evaluate_engine("neural-onnx + FST (1-pass)", &bench, |s| {
                    neural_manipravaalify(s, &cfg_lex, lex.as_ref())
                        .unwrap_or_else(|_| s.to_string())
                }));

                let cfg_2p = NeuralConfig {
                    model_dir: model_dir.clone(),
                    use_lexicon_rerank: true,
                    passes: 2,
                    ..Default::default()
                };
                reports.push(evaluate_engine("neural-onnx + FST (2-pass)", &bench, |s| {
                    neural_manipravaalify(s, &cfg_2p, lex.as_ref())
                        .unwrap_or_else(|_| s.to_string())
                }));
            }

            if let (Some(url), Some(model)) = (llm_base_url, llm_model) {
                let lcfg = LlmConfig::new(url, model);
                reports.push(evaluate_engine("llm + phonetic-guard", &bench, |s| {
                    manipravaalifier::llm_backend::llm_manipravaalify(s, &lcfg)
                        .unwrap_or_else(|_| s.to_string())
                }));
            }

            println!(
                "{:<32} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7} | {:>7}",
                "Engine", "CER%", "WER%", "Prec%", "Rec%", "F1%", "TamFP", "ms/case"
            );
            println!("{}", "-".repeat(98));
            for r in &reports {
                let tam_fp = r
                    .by_category
                    .get("pure_tamil")
                    .map(|m| format!("{}/{}", m.false_positive_words, m.total_unchanged_words))
                    .unwrap_or_else(|| "-".to_string());
                println!(
                    "{:<32} | {:>6.2} | {:>6.2} | {:>6.2} | {:>6.2} | {:>6.2} | {:>7} | {:>7.2}",
                    r.engine,
                    r.overall.cer_pct,
                    r.overall.wer_pct,
                    r.overall.word_edit_precision_pct,
                    r.overall.word_edit_recall_pct,
                    r.overall.word_edit_f1_pct,
                    tam_fp,
                    r.avg_ms_per_case
                );
            }
            if let Some(last) = reports.last() {
                if !last.sample_diffs.is_empty() {
                    println!("\nSample remaining diffs for {}:", last.engine);
                    for (id, _inp, pred, gold) in last.sample_diffs.iter().take(6) {
                        println!("  [{id}]\n    PRED: {pred}\n    GOLD: {gold}");
                    }
                }
            }
            if let Some(jp) = json_out {
                fs::write(&jp, serde_json::to_string_pretty(&reports).unwrap())
                    .map_err(|e| e.to_string())
            } else {
                Ok(())
            }
        }
    };

    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
