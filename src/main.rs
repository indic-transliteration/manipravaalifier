use clap::{Parser, Subcommand};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use manipravaalifier::codec::{all_op_names, NUM_EDIT_OPS, NUM_PHON_CATS, VOCAB_CHARS, VOCAB_SIZE};
use manipravaalifier::data_builder::{build_datasets, BuildDataConfig};
use manipravaalifier::degrade::{degrade_text, DegradeProfile};
use manipravaalifier::dict_builder::{build_dictionaries, BuildDictsConfig};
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
    /// Build dual Extended-SLP1 Sanskrit + Native Tamil FST dictionaries from local indic-dict Babylon files.
    BuildDicts {
        #[arg(long, default_value = "data")]
        out_dir: PathBuf,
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
    /// Download pre-trained ONNX weights and dual FST dictionaries from GitHub Releases (default) or Hugging Face.
    DownloadModel {
        /// Base download URL (defaults to GitHub Release v0.2.0; or pass e.g. `https://huggingface.co/sanskrit-coders/manipravaalifier-slp1/resolve/main`).
        #[arg(
            long,
            default_value = "https://github.com/indic-transliteration/manipravaalifier/releases/download/v0.2.0"
        )]
        base_url: String,
        #[arg(long, default_value = "models")]
        model_dir: PathBuf,
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,
        #[arg(long)]
        int8_only: bool,
    },
    /// Process matching `<details><summary>...</summary>` blocks across a Hugo Markdown file or directory.
    ProcessDetails {
        /// File or directory of `.md` files to process.
        #[arg(long)]
        path: PathBuf,
        /// Comma-separated summary prefixes to process (e.g. `मूलम्,सौम्य-जामाता` or `द्राविडम्`).
        #[arg(long)]
        keys: String,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        passes: usize,
        /// ONNX Runtime intra-op thread count (default: 1, gentle on CPU).
        #[arg(long, default_value_t = 1)]
        threads: usize,
        /// Self-renice priority for batch work on Unix (default: 19 = lowest CPU priority; 0 = disable).
        #[arg(long, default_value_t = 19)]
        nice: i32,
        #[arg(long)]
        int8: bool,
        #[arg(long)]
        dry_run: bool,
    },
    /// Batch-process plain Markdown files in a directory (reusing one ONNX session + dual FSTs),
    /// automatically skipping `_index.md` and non-Tamil/Maṇipravāḷa translations (`en`/`hi`/`te`).
    BatchDir {
        /// Directory (or single `.md` file) to process.
        #[arg(long)]
        path: PathBuf,
        /// Also process `_index.md` files (skipped by default).
        #[arg(long)]
        include_index: bool,
        /// Comma-separated filename suffixes to skip (default: `_en.md,_hi.md,_te.md,_kn.md,_ml.md`).
        #[arg(long, default_value = "_en.md,_hi.md,_te.md,_kn.md,_ml.md")]
        exclude_suffixes: String,
        /// Comma-separated relative-path prefixes or path components to skip (default: `en_,hi.,_hi/,/en/,/hi/,/te/`).
        #[arg(long, default_value = "en_,hi.,_hi/,/en/,/hi/,/te/")]
        exclude_patterns: String,
        /// Only process files whose filename matches this suffix (e.g. `_ta.md`).
        #[arg(long)]
        only_suffix: Option<String>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        passes: usize,
        /// ONNX Runtime intra-op thread count (default: 1, gentle on CPU).
        #[arg(long, default_value_t = 1)]
        threads: usize,
        /// Self-renice priority for batch work on Unix (default: 19 = lowest CPU priority; 0 = disable).
        #[arg(long, default_value_t = 19)]
        nice: i32,
        #[arg(long)]
        int8: bool,
        #[arg(long)]
        dry_run: bool,
    },
    /// Scan a Markdown directory and rank Tamil-mangled Maṇipravāḷa files by mangle density.
    ScanMangled {
        /// Root directory to scan.
        #[arg(long)]
        path: PathBuf,
        /// Minimum Tamil-extension character count (`ऩ ऱ ऴ ऎ ऒ`) required (default: 20).
        #[arg(long, default_value_t = 20)]
        min_tamil_chars: usize,
        /// Minimum mangled-Sanskrit pattern hits required (default: 5).
        #[arg(long, default_value_t = 5)]
        min_mangle_hits: usize,
        /// Maximum rows to display (default: 50; 0 = unlimited).
        #[arg(long, default_value_t = 50)]
        top: usize,
        /// Comma-separated relative-path substrings to skip (e.g. `4k-divya-prabandha/,_en.md`).
        #[arg(long, default_value = "_en.md,_hi.md,_te.md,_kn.md,_ml.md,/en/,/hi/,/te/")]
        exclude: String,
        /// Emit JSON array instead of text table.
        #[arg(long)]
        json: bool,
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
        Cmd::BuildDicts { out_dir } => {
            let cfg = BuildDictsConfig {
                out_dir,
                ..Default::default()
            };
            build_dictionaries(&cfg).map(|st| {
                println!(
                    "Built dual FST dicts: sanskrit={} entries, tamil_native={} entries, madras_etymology_pairs={}",
                    st.sanskrit_entries, st.tamil_native_entries, st.etymology_pairs
                );
            })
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
        Cmd::DownloadModel {
            base_url,
            model_dir,
            data_dir,
            int8_only,
        } => {
            fs::create_dir_all(&model_dir).map_err(|e| e.to_string()).unwrap();
            fs::create_dir_all(&data_dir).map_err(|e| e.to_string()).unwrap();
            let base = base_url.trim_end_matches('/');
            let mut targets: Vec<(&str, PathBuf)> = vec![
                ("config.json", model_dir.join("config.json")),
                ("manipravaalifier_slp1_int8.onnx", model_dir.join("manipravaalifier_slp1_int8.onnx")),
                ("sanskrit.fst", data_dir.join("sanskrit.fst")),
                ("tamil_native.fst", data_dir.join("tamil_native.fst")),
            ];
            if !int8_only {
                targets.push(("manipravaalifier_slp1.onnx", model_dir.join("manipravaalifier_slp1.onnx")));
                targets.push(("manipravaalifier_slp1.onnx.data", model_dir.join("manipravaalifier_slp1.onnx.data")));
            }
            let mut err: Result<(), String> = Ok(());
            for (fname, dst) in targets {
                let url = format!("{base}/{fname}");
                eprintln!("Downloading {url} -> {}", dst.display());
                match ureq::get(&url).call() {
                    Ok(resp) => {
                        let mut reader = resp.into_reader();
                        let mut buf = Vec::new();
                        if let Err(e) = std::io::Read::read_to_end(&mut reader, &mut buf) {
                            err = Err(format!("read {url}: {e}"));
                            break;
                        }
                        if let Err(e) = fs::write(&dst, &buf) {
                            err = Err(format!("write {}: {e}", dst.display()));
                            break;
                        }
                        eprintln!("  saved {} ({:.2} MB)", dst.display(), buf.len() as f64 / 1e6);
                    }
                    Err(e) => {
                        // Optional external `.onnx.data` may not exist if ONNX is single-file
                        if fname.ends_with(".onnx.data") {
                            eprintln!("  skipped optional {fname} ({e})");
                        } else {
                            err = Err(format!("download {url}: {e}"));
                            break;
                        }
                    }
                }
            }
            err
        }
        Cmd::ProcessDetails {
            path,
            keys,
            model_dir,
            passes,
            threads,
            nice,
            int8,
            dry_run,
        } => {
            maybe_self_renice(nice);
            let prefixes: Vec<String> = keys
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let mut mp = Manipravaalifier::new().with_passes(passes);
            mp.neural_cfg.prefer_int8 = int8;
            mp.neural_cfg.intra_threads = threads.max(1);
            if let Some(d) = model_dir {
                mp = mp.with_model_dir(d);
            }
            let files: Vec<PathBuf> = if path.is_file() {
                vec![path]
            } else {
                let mut v: Vec<PathBuf> = walkdir::WalkDir::new(&path)
                    .into_iter()
                    .flatten()
                    .filter(|e| e.file_type().is_file() && e.path().extension().and_then(|s| s.to_str()) == Some("md"))
                    .map(|e| e.into_path())
                    .collect();
                v.sort();
                v
            };
            let mut total_blocks = 0usize;
            let mut changed_files = 0usize;
            let mut res_err: Result<(), String> = Ok(());
            for f in files {
                let Ok(raw) = fs::read_to_string(&f) else { continue; };
                match process_matching_details_in_md(&raw, &prefixes, &mp) {
                    Ok((updated, n_blocks)) => {
                        total_blocks += n_blocks;
                        if updated != raw {
                            changed_files += 1;
                            if !dry_run {
                                if let Err(e) = fs::write(&f, &updated) {
                                    res_err = Err(format!("write {}: {e}", f.display()));
                                    break;
                                }
                            }
                            println!("{} ({n_blocks} blocks{})", f.display(), if dry_run { ", dry-run" } else { "" });
                        }
                    }
                    Err(e) => {
                        res_err = Err(format!("process {}: {e}", f.display()));
                        break;
                    }
                }
            }
            if res_err.is_ok() {
                println!("Processed {total_blocks} matching blocks across {changed_files} changed files.");
            }
            res_err
        }
        Cmd::BatchDir {
            path,
            include_index,
            exclude_suffixes,
            exclude_patterns,
            only_suffix,
            model_dir,
            passes,
            threads,
            nice,
            int8,
            dry_run,
        } => {
            maybe_self_renice(nice);
            let ex_sufs: Vec<String> = exclude_suffixes
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let ex_pats: Vec<String> = exclude_patterns
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let mut mp = Manipravaalifier::new().with_passes(passes);
            mp.neural_cfg.prefer_int8 = int8;
            mp.neural_cfg.intra_threads = threads.max(1);
            if let Some(d) = model_dir {
                mp = mp.with_model_dir(d);
            }
            let base_dir = if path.is_file() {
                path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
            } else {
                path.clone()
            };
            let mut files: Vec<PathBuf> = if path.is_file() {
                vec![path]
            } else {
                walkdir::WalkDir::new(&path)
                    .into_iter()
                    .flatten()
                    .filter(|e| e.file_type().is_file() && e.path().extension().and_then(|s| s.to_str()) == Some("md"))
                    .map(|e| e.into_path())
                    .collect()
            };
            files.sort();
            let mut processed = 0usize;
            let mut changed = 0usize;
            let mut skipped = 0usize;
            let mut res_err: Result<(), String> = Ok(());
            for f in files {
                let rel = f
                    .strip_prefix(&base_dir)
                    .unwrap_or(&f)
                    .to_string_lossy()
                    .replace('\\', "/");
                if should_skip_batch_relpath(&rel, include_index, &ex_sufs, &ex_pats, only_suffix.as_deref()) {
                    skipped += 1;
                    continue;
                }
                let Ok(raw) = fs::read_to_string(&f) else { continue; };
                processed += 1;
                let t0 = std::time::Instant::now();
                match mp.restore_markdown(&raw) {
                    Ok(updated) => {
                        let dt = t0.elapsed().as_secs_f32();
                        if updated != raw {
                            changed += 1;
                            if !dry_run {
                                if let Err(e) = fs::write(&f, &updated) {
                                    res_err = Err(format!("write {}: {e}", f.display()));
                                    break;
                                }
                            }
                            println!(
                                "updated {rel} ({} chars, {dt:.1}s{})",
                                raw.chars().count(),
                                if dry_run { ", dry-run" } else { "" }
                            );
                        } else {
                            println!("unchanged {rel} ({dt:.1}s)");
                        }
                    }
                    Err(e) => {
                        res_err = Err(format!("process {rel}: {e}"));
                        break;
                    }
                }
            }
            if res_err.is_ok() {
                println!("BatchDir done: {changed}/{processed} files updated ({skipped} skipped).");
            }
            res_err
        }
        Cmd::ScanMangled {
            path,
            min_tamil_chars,
            min_mangle_hits,
            top,
            exclude,
            json,
        } => {
            let ex_pats: Vec<String> = exclude
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let mut hits = scan_mangled_dir(&path, min_tamil_chars, min_mangle_hits, &ex_pats);
            let total_found = hits.len();
            if top > 0 && hits.len() > top {
                hits.truncate(top);
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&hits).unwrap());
            } else {
                println!(
                    "Found {total_found} Tamil-mangled Maṇipravāḷa files in {} (showing {}):",
                    path.display(),
                    hits.len()
                );
                for h in &hits {
                    println!(
                        "  mangle={:5}  tam={:6}  chars={:7}  {}",
                        h.mangle_hits, h.tamil_chars, h.chars, h.rel_path
                    );
                }
            }
            Ok(())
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

/// Replace only leaf `<details><summary>TITLE</summary>BODY</details>` bodies whose `TITLE`
/// starts with any prefix in `prefixes`, preserving everything else in the Markdown file byte-for-byte.
fn process_matching_details_in_md(
    md: &str,
    prefixes: &[String],
    mp: &Manipravaalifier,
) -> Result<(String, usize), String> {
    let mut out = String::with_capacity(md.len());
    let mut pos = 0usize;
    let mut last_emitted = 0usize;
    let mut count = 0usize;
    let n = md.len();

    while pos < n {
        let Some(rel_open) = md[pos..].find("<details") else {
            break;
        };
        let open_pos = pos + rel_open;
        let Some(rel_sum) = md[open_pos..].find("<summary>") else {
            pos = open_pos + 8;
            continue;
        };
        let sum_start = open_pos + rel_sum;
        if sum_start - open_pos > 64 {
            pos = open_pos + 8;
            continue;
        }
        // Tolerate minor malformed `<summary>द्राविडम्<summary>` seen in legacy files
        let sum_after = sum_start + 9;
        let close_tag = md[sum_after..].find("</summary>").map(|r| (r, 10usize))
            .or_else(|| md[sum_after..].find("<summary>").map(|r| (r, 9usize)));
        let Some((rel_se, tag_len)) = close_tag else {
            pos = sum_after;
            continue;
        };
        if rel_se > 200 {
            pos = sum_after;
            continue;
        }
        let sum_end = sum_after + rel_se;
        let title = md[sum_after..sum_end].trim();
        let body_start = sum_end + tag_len;

        let Some(rel_close) = md[body_start..].find("</details>") else {
            break;
        };
        let close_pos = body_start + rel_close;
        // Skip wrapper blocks that contain nested `<details`
        if md[body_start..close_pos].contains("<details") {
            pos = body_start;
            continue;
        }

        if prefixes.iter().any(|p| title.starts_with(p.as_str())) {
            let body = &md[body_start..close_pos];
            let restored = mp.restore_markdown(body)?;
            out.push_str(&md[last_emitted..body_start]);
            out.push_str(&restored);
            last_emitted = close_pos;
            count += 1;
        }
        pos = close_pos + 10;
    }

    out.push_str(&md[last_emitted..]);
    Ok((out, count))
}

#[cfg(unix)]
fn maybe_self_renice(level: i32) {
    if level > 0 {
        let pid = std::process::id().to_string();
        let lvl = level.min(19).to_string();
        let _ = std::process::Command::new("renice")
            .args(["-n", &lvl, "-p", &pid])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        let _ = std::process::Command::new("ionice")
            .args(["-c", "3", "-p", &pid])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
}

#[cfg(not(unix))]
fn maybe_self_renice(_level: i32) {}

fn should_skip_batch_relpath(
    rel: &str,
    include_index: bool,
    exclude_suffixes: &[String],
    exclude_patterns: &[String],
    only_suffix: Option<&str>,
) -> bool {
    let fname = rel.rsplit('/').next().unwrap_or(rel);
    if !include_index && fname == "_index.md" {
        return true;
    }
    if let Some(osuf) = only_suffix {
        if !fname.ends_with(osuf) {
            return true;
        }
    }
    if exclude_suffixes.iter().any(|s| fname.ends_with(s.as_str())) {
        return true;
    }
    let wrapped = format!("/{rel}");
    exclude_patterns
        .iter()
        .any(|p| rel.starts_with(p.as_str()) || fname.starts_with(p.as_str()) || wrapped.contains(p.as_str()))
}

#[derive(Debug, Clone, serde::Serialize)]
struct MangledScanHit {
    rel_path: String,
    mangle_hits: usize,
    tamil_chars: usize,
    chars: usize,
}

const MANGLE_MARKERS: &[&str] = &[
    "र्त्त",
    "प्रह्म",
    "स्म्रु",
    "अर्त्त",
    "उबाय",
    "प्रदिबाद",
    "अदिगार",
    "व्याक्यान",
    "तर्म",
    "क्रुत",
    "प्रगरण",
    "सिद्द",
    "निरूब",
    "लोगासार्य",
    "सम्ब्रदाय",
    "बगव",
    "मत्यम",
    "अवदारिगै",
    "ञाऩ",
    "क्रुष्ण",
    "स्वरूब",
    "उबोत्काद",
];

fn count_mangle_metrics(text: &str) -> (usize, usize) {
    let tam_chars = text
        .chars()
        .filter(|&c| matches!(c, 'ऩ' | 'ऱ' | 'ऴ' | 'ऎ' | 'ऒ' | 'ॆ' | 'ॊ'))
        .count();
    let mangle_hits: usize = MANGLE_MARKERS
        .iter()
        .map(|pat| text.matches(pat).count())
        .sum();
    (tam_chars, mangle_hits)
}

fn scan_mangled_dir(
    root: &Path,
    min_tamil_chars: usize,
    min_mangle_hits: usize,
    exclude_patterns: &[String],
) -> Vec<MangledScanHit> {
    let mut hits = Vec::new();
    for entry in walkdir::WalkDir::new(root).into_iter().flatten() {
        if !entry.file_type().is_file() {
            continue;
        }
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("md") {
            continue;
        }
        if p.file_name().and_then(|s| s.to_str()) == Some("_index.md") {
            continue;
        }
        let rel = p
            .strip_prefix(root)
            .unwrap_or(p)
            .to_string_lossy()
            .replace('\\', "/");
        let wrapped = format!("/{rel}");
        if exclude_patterns
            .iter()
            .any(|pat| rel.contains(pat.as_str()) || wrapped.contains(pat.as_str()))
        {
            continue;
        }
        let Ok(raw) = fs::read_to_string(p) else {
            continue;
        };
        let chars = raw.chars().count();
        if chars < 300 {
            continue;
        }
        let (tamil_chars, mangle_hits) = count_mangle_metrics(&raw);
        if tamil_chars >= min_tamil_chars && mangle_hits >= min_mangle_hits {
            hits.push(MangledScanHit {
                rel_path: rel,
                mangle_hits,
                tamil_chars,
                chars,
            });
        }
    }
    hits.sort_by(|a, b| {
        b.mangle_hits
            .cmp(&a.mangle_hits)
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });
    hits
}

#[cfg(test)]
mod tests {
    use super::{count_mangle_metrics, should_skip_batch_relpath};

    #[test]
    fn test_count_mangle_metrics() {
        let mangled = "प्रदम रहस्यमाऩ तिरुमन्दिरत्तिऩुडैय अर्त्तत्तै अरुळिच्चॆय्द अनन्दरम् मत्यम पदत्तालुम् प्रदिबादिक्कप्पट्ट उबायोबेयङ्गळ्";
        let (tam, mh) = count_mangle_metrics(mangled);
        assert!(tam >= 3, "expected Tamil extension chars, got {tam}");
        assert!(mh >= 4, "expected mangle hits, got {mh}");
        let clean = "वेदार्थमऱुदियिडुवदु स्मृतीतिहासपुराणङ्गळाले।";
        let (_, mh_clean) = count_mangle_metrics(clean);
        assert_eq!(mh_clean, 0);
    }

    #[test]
    fn test_batch_dir_exclusion_rules() {
        let sufs: Vec<String> = ["_en.md", "_hi.md", "_te.md"]
            .into_iter()
            .map(String::from)
            .collect();
        let pats: Vec<String> = ["en_", "hi.", "_hi/", "/en/", "/hi/", "/te/"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(should_skip_batch_relpath("_index.md", false, &sufs, &pats, None));
        assert!(!should_skip_batch_relpath("_index.md", true, &sufs, &pats, None));
        assert!(should_skip_batch_relpath("en_satyamUrti.md", false, &sufs, &pats, None));
        assert!(should_skip_batch_relpath("hi.md", false, &sufs, &pats, None));
        assert!(should_skip_batch_relpath("shiva-prasAda_hi/01.md", false, &sufs, &pats, None));
        assert!(should_skip_batch_relpath("mUlam_te.md", false, &sufs, &pats, None));
        assert!(!should_skip_batch_relpath("01_tiru-mantram.md", false, &sufs, &pats, None));
        assert!(!should_skip_batch_relpath("foo_ta.md", false, &sufs, &pats, Some("_ta.md")));
        assert!(should_skip_batch_relpath("01_tiru-mantram.md", false, &sufs, &pats, Some("_ta.md")));
    }
}
