//! nanollama — Ultra-small, zero-dependency, bare-metal Rust LLM inference server.

#[cfg(target_os = "macos")]
mod neutrino;
mod decision;
mod gemm;
mod gguf;
mod glimmer;
#[cfg(target_os = "macos")]
mod glimmer_metal;
mod inkling;
#[cfg(target_os = "macos")]
mod inkling_metal;
mod iq1s_grid;
mod iq_grids;
mod json;
#[cfg(target_os = "macos")]
mod metal;
mod model;
mod music;
mod nemochonk;
#[cfg(target_os = "macos")]
mod nemochonk_metal;
mod pool;
mod quant;
mod qwen4_cpu;
mod registry;
mod sampler;
mod server;
mod simd;
mod sys;
mod tekken;
mod tokenizer;
#[cfg(target_os = "macos")]
mod universal_metal;
#[cfg(target_os = "macos")]
mod vision;

use crate::decision::{
    decode_answer, prepare_reads, write_decision_answer, DecisionAttentionLayout, DecisionConfig,
    DecisionQuestion, DecisionRequest, QuestionKind,
};
use crate::gguf::GgufFile;
use crate::json::{JsonValue, JsonWriter};
use crate::model::{AdapterMode, KvQuant, Model};
use crate::pool::ThreadPool;
use crate::registry::{
    default_models_dir, discover_models, format_param_size, pull_model, resolve_model_path,
};
use crate::sampler::{Sampler, SamplingParams, StopDetector};
use crate::server::{run_server, ServerConfig};
use crate::sys::{
    current_rss_bytes, default_thread_count, format_bytes, install_signal_handlers,
    simd_backend_name,
};
use crate::tokenizer::{ChatFormat, ChatFormatOptions, ChatMessage, StreamDecoder};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    install_signal_handlers();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return;
    }

    let res = match args[0].as_str() {
        "music" => music::run(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        "run" => cmd_run(&args[1..]),
        "list" | "ls" => cmd_list(&args[1..]),
        "show" => cmd_show(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "pull" => cmd_pull(&args[1..]),
        "-v" | "--version" | "version" => {
            println!(
                "nanollama v{} ({}, {} default threads)",
                env!("CARGO_PKG_VERSION"),
                simd_backend_name(),
                default_thread_count()
            );
            Ok(())
        }
        other => Err(format!("unknown command '{other}'. Run `nanollama --help`.")),
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn print_usage() {
    println!(
        r#"nanollama v{} — Ultra-small zero-dependency bare-metal Rust LLM server
SIMD backend: {} | Default threads: {}

USAGE:
  nanollama music <caption> -o song.flac    ACE Music on Apple silicon (https://acemusic.ai)
  nanollama serve --voice [--port PORT]  Start local Sophon voice WebSocket server (default 8096)
  nanollama serve [OPTIONS]              Start Ollama & OpenAI HTTP server (default 127.0.0.1:11434)
  nanollama run <model> [prompt] [OPTS]  Interactive chat REPL or single-shot prompt
  nanollama list [--models-dir DIR]      List local GGUF & Ollama models
  nanollama show <model>                 Inspect GGUF architecture, quantization & memory estimate
  nanollama bench <model> [OPTIONS]      Benchmark prefill/decode tok/s and RSS memory
  nanollama pull <url|hf:repo:file>      Download a GGUF model via system curl

COMMON OPTIONS:
  --host <addr>         Bind host for serve (default: 127.0.0.1)
  --port <port>         Bind port for serve (default: 11434)
  --model <path|name>   Preload model on startup
  --parallel <N>        Concurrent generation slots for a fixed --model (1-32, default 1)
  --models-dir <dir>    Directory to scan/store GGUF models
  --draft <path>        Muse Glimmer DFlash-2 GGUF (default auto-discover)
  --no-dflash           Disable Muse Glimmer speculative decoding
  --lora <dir|file>     Qwen4-35B-A3B PEFT or NemoChonk Nano v2 edit (Metal, run/serve/bench)
  --lora-scale <float>  Multiplier (default 1). Use 0 for stock, including NemoChonk defaults
  --ctx <tokens>        Context window length (default: min(model_ctx, 4096))
  --threads <n>         Worker threads (default: P-cores / physical cores)
  --kv-q8               Use Q8_0 quantized KV cache (~3.5x smaller than F32)
  --mlock               Lock mmapped weights in RAM
  --temp <f32>          Sampling temperature (default: 0.7; 0 = greedy)
  --top-k <n>           Top-k sampling (default: 40)
  --top-p <f32>         Nucleus top-p sampling (default: 0.9)
  --min-p <f32>         Min-p sampling (default: 0.05)
  --max-tokens <n>      Max tokens to generate (default: 512)
  --seed <u64>          Deterministic RNG seed
  --system <text>       System prompt for `run`
  --reasoning-effort <E> Reasoning effort for thinking models (low, high, max, none)
  --raw                 Send raw prompt without chat template in `run`
  --decision            Enable bidirectional Decision / System One mode (serve/run/bench)
  --decision-layout <L> Decision attention layout: own (default), no (packed), or all
  --request <json|@f|-> System One JSON request (inline, @file, or - for stdin) in `run`
  --state <text>        State string (or JSON) for quick `run --decision`
  --question <text>     Question instructions for quick `run --decision`
  --option <k=desc>     Choice option (repeatable) for quick `run --decision`
  --noul                Ask a yes/no probability (`noul`) question in `run --decision`
  --score <desc>        Ordered score level (repeatable) for quick `run --decision`
"#,
        env!("CARGO_PKG_VERSION"),
        simd_backend_name(),
        default_thread_count()
    );
}

#[derive(Default)]
struct LoraArgs {
    path: Option<PathBuf>,
    strength: Option<f32>,
}

impl LoraArgs {
    fn parse(&mut self, args: &[String], i: &mut usize) -> Result<(), String> {
        if args[*i] == "--lora" {
            if self.path.is_some() { return Err("only one --lora is supported".into()); }
            self.path = Some(PathBuf::from(next_arg(args, i, "--lora")?));
        } else {
            let value: f32 = next_arg(args, i, "--lora-scale")?.parse().map_err(|_| "invalid --lora-scale")?;
            if !value.is_finite() { return Err("expected finite --lora-scale".into()); }
            self.strength = Some(value);
        }
        Ok(())
    }

    fn finish(self) -> Result<AdapterMode, String> {
        match (self.path, self.strength) {
            (_, Some(0.0)) => Ok(AdapterMode::Disabled),
            (None, None) => Ok(AdapterMode::Auto),
            (None, Some(_)) => Err("nonzero --lora-scale requires --lora".into()),
            (Some(path), scale) => Ok(AdapterMode::Explicit(path, scale.unwrap_or(1.0))),
        }
    }
}

#[test]
fn adapter_defaults_and_overrides() {
    assert_eq!(LoraArgs::default().finish().unwrap(), AdapterMode::Auto);
    for path in [None, Some(PathBuf::from("edit"))] {
        let mode = LoraArgs { path, strength: Some(0.0) }.finish().unwrap();
        assert_eq!(mode, AdapterMode::Disabled);
        assert!(!mode.pinned());
    }
    let path = PathBuf::from("custom");
    let mode = LoraArgs { path: Some(path.clone()), strength: None }.finish().unwrap();
    assert!(mode.pinned());
    assert_eq!(mode, AdapterMode::Explicit(path, 1.0));
    assert!(LoraArgs { path: None, strength: Some(1.0) }.finish().is_err());
}

#[cfg(unix)]
fn serve_voice(args: &[String]) -> Result<(), String> {
    use std::os::unix::process::CommandExt;

    let exe = std::env::current_exe()
        .and_then(|p| p.canonicalize())
        .map_err(|e| e.to_string())?;
    let engines = exe
        .ancestors()
        .find(|p| p.ends_with("engines"))
        .ok_or("voice mode requires the LOCAL/engines installation")?;
    let entry = exe
        .ancestors()
        .take_while(|p| *p != engines)
        .map(|p| p.join("voice/serve.py"))
        .find(|p| p.is_file())
        .ok_or("missing voice/serve.py beside the Nanollama sources")?;
    let err = std::process::Command::new(engines.join("sophon-runtime/.venv/bin/python"))
        .arg("-I")
        .arg(entry)
        .args(args.iter().filter(|a| *a != "--voice"))
        .exec();
    Err(format!(
        "voice runtime unavailable ({err}). Run voice/setup.sh"
    ))
}

#[cfg(not(unix))]
fn serve_voice(_args: &[String]) -> Result<(), String> {
    Err("voice mode requires macOS".into())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    if neutrino::selected(args) {
        return neutrino::serve(args);
    }
    if args.iter().any(|arg| arg == "--voice") {
        return serve_voice(args);
    }
    let mut cfg = ServerConfig {
        parallel: 1,
        host: "127.0.0.1".into(),
        port: 11434,
        models_dir: None,
        preload_model: None,
        lora: AdapterMode::Auto,
        alias: None,
        ctx_override: None,
        kv_quant: KvQuant::F16,
        threads: default_thread_count(),
        lock_memory: false,
        use_gpu: std::env::var("NANOLLAMA_CPU").is_err(),
        decision_mode: false,
        decision_layout: None,
    };

    let mut lora = LoraArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                cfg.host = next_arg(args, &mut i, "--host")?;
            }
            "--port" | "-p" => {
                cfg.port = next_arg(args, &mut i, "--port")?
                    .parse()
                    .map_err(|_| "invalid --port")?;
            }
            "--model" | "-m" => {
                cfg.preload_model = Some(next_arg(args, &mut i, "--model")?);
            }
            "--parallel" => {
                cfg.parallel = next_arg(args, &mut i, "--parallel")?.parse()
                    .map_err(|_| "invalid --parallel")?;
            }
            "--alias" => {
                cfg.alias = Some(next_arg(args, &mut i, "--alias")?);
            }
            "--models-dir" => {
                cfg.models_dir = Some(PathBuf::from(next_arg(args, &mut i, "--models-dir")?));
            }
            "--no-dflash" => std::env::set_var("NANOLLAMA_NO_DFLASH", "1"),
            "--draft" => std::env::set_var("NANOLLAMA_DRAFT", next_arg(args, &mut i, "--draft")?),
            "--lora" | "--lora-scale" => lora.parse(args, &mut i)?,
            "--ctx" | "-c" => {
                cfg.ctx_override = Some(
                    next_arg(args, &mut i, "--ctx")?
                        .parse()
                        .map_err(|_| "invalid --ctx")?,
                );
            }
            "--threads" | "-t" => {
                cfg.threads = next_arg(args, &mut i, "--threads")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
            }
            "--kv-q8" => cfg.kv_quant = KvQuant::Q8_0,
            "--kv-f16" => cfg.kv_quant = KvQuant::F16,
            "--mlock" => cfg.lock_memory = true,
            "--gpu" => cfg.use_gpu = true,
            "--cpu" | "--no-gpu" => cfg.use_gpu = false,
            "--decision" => cfg.decision_mode = true,
            "--decision-layout" => {
                cfg.decision_mode = true;
                cfg.decision_layout = Some(DecisionAttentionLayout::parse(&next_arg(
                    args,
                    &mut i,
                    "--decision-layout",
                )?)?);
            }
            other => return Err(format!("unknown flag for serve: {other}")),
        }
        i += 1;
    }

    cfg.lora = lora.finish()?;
    if cfg.lora.pinned() && (cfg.preload_model.is_none() || cfg.models_dir.is_some()) {
        return Err("--lora requires a pinned --model without --models-dir".into());
    }
    if !(1..=32).contains(&cfg.parallel) {
        return Err("--parallel must be between 1 and 32".into());
    }
    if cfg.parallel > 1 && (cfg.preload_model.is_none() || cfg.models_dir.is_some()) {
        return Err("--parallel requires a fixed --model without --models-dir".into());
    }
    run_server(cfg)
}

fn cmd_list(args: &[String]) -> Result<(), String> {
    let mut models_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--models-dir" {
            models_dir = Some(PathBuf::from(next_arg(args, &mut i, "--models-dir")?));
        }
        i += 1;
    }
    let models = discover_models(models_dir.as_deref());
    if models.is_empty() {
        println!("No GGUF models found.");
        println!("Place .gguf files in ./models or {}, or run:", default_models_dir().display());
        println!("  nanollama pull hf:bartowski/SmolLM2-135M-Instruct-GGUF:SmolLM2-135M-Instruct-Q4_K_M.gguf");
        return Ok(());
    }
    println!(
        "{:<36} {:<9} {:<7} {:<8} {:<10} {}",
        "NAME", "ARCH", "PARAMS", "QUANT", "SIZE", "SOURCE"
    );
    for m in models {
        println!(
            "{:<36} {:<9} {:<7} {:<8} {:<10} {}",
            m.name,
            m.arch,
            format_param_size(m.params),
            m.quant,
            format_bytes(m.size_bytes),
            m.source
        );
    }
    Ok(())
}

fn cmd_show(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nanollama show <model>".into());
    }
    let path = resolve_model_path(&args[0], None)?;
    if let Some(dir) = crate::nemochonk::resolve_nemochonk_dir(&path) {
        let cfg = crate::nemochonk::NemoChonkConfig::from_params_json(
            &dir.join("params.json"),
            None,
            KvQuant::F16,
        )?;
        let store = crate::nemochonk::SafetensorsStore::open_dir(&dir, false)?;
        let ctx = cfg.max_position_embeddings;
        let def_ctx = cfg.max_seq_len;
        let kv_4k = (cfg.n_dsa_layers
            * def_ctx
            * ((cfg.n_kv_heads * cfg.head_dim * 2 * 2) + (cfg.dsa_head_dim * 2)))
            as u64;
        let gdp_state = (cfg.n_gdp_layers
            * (cfg.gdp_n_v_heads * cfg.gdp_qk_head_dim * cfg.gdp_v_head_dim * 4
                + cfg.gdp_conv_dim() * cfg.gdp_conv_kernel * 4)) as u64;
        println!("Path:           {}", dir.display());
        println!("Format:         Mistral Safetensors (MXFP4 routed MoE + BF16 dense/GDP/DSA)");
        println!(
            "Name:           {}",
            dir.file_name().and_then(|s| s.to_str()).unwrap_or("nemochonk")
        );
        println!("Architecture:   nemochonk (Mistral 5 hybrid GDP + DSA + Shortcut Latent MoE)");
        println!(
            "Parameters:     {} ({})",
            format_param_size(store.total_params),
            store.total_params
        );
        println!("Quantization:   MXFP4");
        println!(
            "File Size:      {} (zero-copy mmap, {} shard{})",
            format_bytes(store.total_bytes),
            store.shards.len(),
            if store.shards.len() == 1 { "" } else { "s" }
        );
        println!("Tensors:        {}", store.tensors.len());
        println!(
            "Blocks:         {} total ({} GDP linear + {} DSA sparse MQA; {} MoE + {} dense)",
            cfg.blocks.len(),
            cfg.n_gdp_layers,
            cfg.n_dsa_layers,
            cfg.n_moe_layers,
            cfg.n_dense_layers
        );
        println!(
            "Dimensions:     dim={} streams={} vocab={} | GDP(qk={}x{}, v={}x{}, H={}) | DSA(Q={}, KV={}, d={}, topk={})",
            cfg.dim,
            cfg.num_residual_streams,
            cfg.vocab_size,
            cfg.gdp_n_qk_heads,
            cfg.gdp_qk_head_dim,
            cfg.gdp_n_v_heads,
            cfg.gdp_v_head_dim,
            cfg.gdp_num_householder,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.dsa_topk,
        );
        println!(
            "MoE:            {} experts (top-{}, scale={:.2}), latent={}, hidden={}",
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.routed_scale,
            cfg.expert_latent_dim,
            cfg.expert_hidden_dim,
        );
        println!("Context Len:    {ctx} (default runtime cap: {def_ctx})");
        println!("Tokenizer:      Tekken v15 (n4-v6, {} tokens)", cfg.vocab_size);
        println!(
            "Est. State:     {} DSA KV (@ {} ctx) + {} GDP recurrent state",
            format_bytes(kv_4k),
            def_ctx,
            format_bytes(gdp_state),
        );
        return Ok(());
    }
    let gguf = GgufFile::open(&path, false)?;
    let arch = gguf.architecture();
    let n_layer = gguf.meta_usize(&format!("{arch}.block_count")).unwrap_or(0);
    let n_embd = gguf
        .meta_usize(&format!("{arch}.embedding_length"))
        .unwrap_or(0);
    let n_head = gguf
        .meta_usize(&format!("{arch}.attention.head_count"))
        .unwrap_or(0);
    let n_kv = gguf
        .meta_usize(&format!("{arch}.attention.head_count_kv"))
        .unwrap_or(n_head);
    let head_dim = gguf
        .meta_usize(&format!("{arch}.attention.key_length"))
        .unwrap_or_else(|| if n_head > 0 { n_embd / n_head } else { 0 });
    let ctx = gguf
        .meta_usize(&format!("{arch}.context_length"))
        .unwrap_or(2048);
    let kv_f16_4k = (n_layer * ctx.min(4096) * n_kv * head_dim * 2 * 2) as u64;
    let kv_q8_4k = (n_layer * ctx.min(4096) * n_kv * head_dim * 2 * 9 / 8) as u64;

    println!("Path:           {}", path.display());
    println!("GGUF Version:   v{}", gguf.version);
    println!("Name:           {}", gguf.meta_str("general.name").unwrap_or("-"));
    println!("Architecture:   {arch}");
    println!("Parameters:     {} ({})", format_param_size(gguf.total_params()), gguf.total_params());
    println!("Quantization:   {}", gguf.dominant_quant());
    println!("File Size:      {} (zero-copy mmap, {} shard{})", format_bytes(gguf.total_bytes()), gguf.shard_count(), if gguf.shard_count() == 1 { "" } else { "s" });
    println!("Tensors:        {}", gguf.tensors.len());
    println!("Dimensions:     n_embd={n_embd} n_layer={n_layer} n_head={n_head} n_head_kv={n_kv} head_dim={head_dim}");
    let decision_cfg = DecisionConfig::from_gguf(&gguf);
    let default_cap = if decision_cfg.as_ref().is_some_and(|d| !d.is_causal) {
        ctx.min(131072)
    } else {
        ctx.min(4096)
    };
    println!("Context Len:    {ctx} (default runtime cap: {default_cap})");
    println!("Tokenizer:      {}", gguf.meta_str("tokenizer.ggml.model").unwrap_or("llama"));
    if let Some(dcfg) = decision_cfg {
        if !dcfg.is_causal {
            println!("Attention:      Bidirectional (non-causal)");
        }
        println!(
            "Decision:       {} (readout={}, state_end={:?}, {} labels, temps={}/{}/{})",
            dcfg.decision_type,
            dcfg.readout_token_id,
            dcfg.state_end_token_id,
            dcfg.labels.len(),
            dcfg.temp_choice,
            dcfg.temp_score,
            dcfg.temp_noul,
        );
        if !dcfg.is_causal {
            println!("Est. KV Cache:  0 B (stateless single-pass bidirectional)");
            return Ok(());
        }
    }
    if arch == "muse-glimmer" {
        let bytes = glimmer::metal_kv_bytes(&gguf, default_cap)?;
        println!("Est. KV Cache:  {} (Metal F16 target @ {} ctx) | {} (CPU F32)", format_bytes(bytes), default_cap, format_bytes(kv_f16_4k * 2));
        return Ok(());
    }
    println!("Est. KV Cache:  {} (F16 @ {} ctx) | {} (Q8_0 @ {} ctx)", format_bytes(kv_f16_4k), ctx.min(4096), format_bytes(kv_q8_4k), ctx.min(4096));
    Ok(())
}

fn cmd_pull(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nanollama pull <https://...|hf:owner/repo:file.gguf> [--models-dir DIR]".into());
    }
    let spec = &args[0];
    let mut dest = default_models_dir();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--models-dir" {
            dest = PathBuf::from(next_arg(args, &mut i, "--models-dir")?);
        }
        i += 1;
    }
    let path = pull_model(spec, &dest)?;
    println!("Saved model to {}", path.display());
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nanollama run <model> [prompt] [OPTIONS]".into());
    }
    let model_spec = &args[0];
    let mut prompt_parts: Vec<String> = Vec::new();
    let mut ctx_override = None;
    let mut kv_quant = KvQuant::F16;
    let mut threads = default_thread_count();
    let mut lock_memory = false;
    let mut use_gpu = std::env::var("NANOLLAMA_CPU").is_err();
    let mut raw = false;
    let mut system: Option<String> = None;
    let mut reasoning_effort: Option<String> = None;
    let mut params = SamplingParams::default();
    let mut decision_mode = false;
    let mut decision_layout: Option<DecisionAttentionLayout> = None;
    let mut decision_request: Option<String> = None;
    let mut decision_state: Option<String> = None;
    let mut decision_question: Option<String> = None;
    let mut decision_options: Vec<String> = Vec::new();
    let mut decision_scores: Vec<String> = Vec::new();
    let mut decision_noul = false;

    let mut lora = LoraArgs::default();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--no-dflash" => std::env::set_var("NANOLLAMA_NO_DFLASH", "1"),
            "--draft" => std::env::set_var("NANOLLAMA_DRAFT", next_arg(args, &mut i, "--draft")?),
            "--lora" | "--lora-scale" => lora.parse(args, &mut i)?,
            "--ctx" | "-c" => {
                ctx_override = Some(
                    next_arg(args, &mut i, "--ctx")?
                        .parse()
                        .map_err(|_| "invalid --ctx")?,
                );
            }
            "--threads" | "-t" => {
                threads = next_arg(args, &mut i, "--threads")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
            }
            "--temp" => {
                params.temperature = next_arg(args, &mut i, "--temp")?
                    .parse()
                    .map_err(|_| "invalid --temp")?;
            }
            "--top-k" => {
                params.top_k = next_arg(args, &mut i, "--top-k")?
                    .parse()
                    .map_err(|_| "invalid --top-k")?;
            }
            "--top-p" => {
                params.top_p = next_arg(args, &mut i, "--top-p")?
                    .parse()
                    .map_err(|_| "invalid --top-p")?;
            }
            "--min-p" => {
                params.min_p = next_arg(args, &mut i, "--min-p")?
                    .parse()
                    .map_err(|_| "invalid --min-p")?;
            }
            "--max-tokens" | "-n" => {
                params.max_tokens = next_arg(args, &mut i, "--max-tokens")?
                    .parse()
                    .map_err(|_| "invalid --max-tokens")?;
            }
            "--seed" => {
                params.seed = Some(
                    next_arg(args, &mut i, "--seed")?
                        .parse()
                        .map_err(|_| "invalid --seed")?,
                );
            }
            "--system" => {
                system = Some(next_arg(args, &mut i, "--system")?);
            }
            "--reasoning-effort" => {
                reasoning_effort = Some(next_arg(args, &mut i, "--reasoning-effort")?);
            }
            "--kv-q8" => kv_quant = KvQuant::Q8_0,
            "--mlock" => lock_memory = true,
            "--gpu" => use_gpu = true,
            "--cpu" | "--no-gpu" => use_gpu = false,
            "--raw" => raw = true,
            "--decision" => decision_mode = true,
            "--decision-layout" => {
                decision_mode = true;
                decision_layout = Some(DecisionAttentionLayout::parse(&next_arg(
                    args,
                    &mut i,
                    "--decision-layout",
                )?)?);
            }
            "--request" => {
                decision_mode = true;
                decision_request = Some(next_arg(args, &mut i, "--request")?);
            }
            "--state" => {
                decision_mode = true;
                decision_state = Some(next_arg(args, &mut i, "--state")?);
            }
            "--question" => {
                decision_mode = true;
                decision_question = Some(next_arg(args, &mut i, "--question")?);
            }
            "--option" => {
                decision_mode = true;
                decision_options.push(next_arg(args, &mut i, "--option")?);
            }
            "--score" => {
                decision_mode = true;
                decision_scores.push(next_arg(args, &mut i, "--score")?);
            }
            "--noul" => {
                decision_mode = true;
                decision_noul = true;
            }
            arg if !arg.starts_with('-') => prompt_parts.push(arg.to_string()),
            other => return Err(format!("unknown flag for run: {other}")),
        }
        i += 1;
    }

    let path = resolve_model_path(model_spec, None)?;
    let t0 = Instant::now();
    let lora = lora.finish()?;
    let mut model = Model::load_with_gpu(&path, ctx_override, kv_quant, lock_memory, use_gpu)?;
    model.apply_adapter(&lora)?;
    if model.cfg.arch == "muse-glimmer" {
        let unset = |name| !args.iter().any(|arg| arg == name);
        if unset("--temp") { params.temperature = 1.0; }
        if unset("--top-k") { params.top_k = 64; }
        if unset("--top-p") { params.top_p = 0.95; }
        if unset("--min-p") { params.min_p = 0.0; }
        params.repeat_penalty = 1.0;
    }
    let mut state = model.new_state();
    let pool = ThreadPool::new(threads);
    eprintln!(
        "Loaded {} ({}, {}, ctx={}, kv={} {}) in {:.1} ms | {} | {} threads | RSS {}",
        model.cfg.name,
        model.cfg.arch,
        model.gguf.dominant_quant(),
        model.cfg.max_seq_len,
        model.kv_label(),
        format_bytes(state.kv_cache_bytes() as u64),
        t0.elapsed().as_secs_f64() * 1e3,
        model.backend_label(),
        threads,
        format_bytes(current_rss_bytes()),
    );

    if decision_mode || model.is_decision() {
        return run_decision_cli(
            &model,
            &mut state,
            &pool,
            decision_layout,
            decision_request.as_deref(),
            decision_state.as_deref(),
            decision_question.as_deref(),
            &decision_options,
            &decision_scores,
            decision_noul,
            &prompt_parts,
        );
    }

    if !prompt_parts.is_empty() {
        let user_prompt = prompt_parts.join(" ");
        let formatted = if raw {
            user_prompt
        } else {
            let mut msgs = Vec::new();
            if let Some(sys) = system {
                msgs.push(ChatMessage::simple("system", sys));
            }
            msgs.push(ChatMessage::simple("user", user_prompt));
            if reasoning_effort.is_some()
                || model.tokenizer.chat_format == ChatFormat::Mistral5
            {
                let opts = ChatFormatOptions {
                    tools: &[],
                    reasoning_effort: reasoning_effort.as_deref(),
                    open_assistant_turn: true,
                };
                model.tokenizer.format_chat_with_options(&msgs, &opts)
            } else {
                model.tokenizer.format_chat(&msgs)
            }
        };
        let _ = generate_to_stdout(&model, &mut state, &pool, &formatted, &params)?;
        return Ok(());
    }

    // Interactive chat REPL with persistent multi-turn KV prefix reuse
    let mut history: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = system {
        history.push(ChatMessage::simple("system", sys));
    }
    eprintln!("Interactive chat ready. Type /clear to reset context, /quit to exit.");
    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("\n>>> ");
        let _ = io::stdout().flush();
        line.clear();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/quit" | "/exit" | "/bye") {
            break;
        }
        if trimmed == "/clear" {
            history.retain(|m| m.role == "system");
            state.clear_cache();
            eprintln!("[context cleared]");
            continue;
        }
        history.push(ChatMessage::simple("user", trimmed));
        let formatted = if reasoning_effort.is_some()
            || model.tokenizer.chat_format == ChatFormat::Mistral5
        {
            let opts = ChatFormatOptions {
                tools: &[],
                reasoning_effort: reasoning_effort.as_deref(),
                open_assistant_turn: true,
            };
            model.tokenizer.format_chat_with_options(&history, &opts)
        } else {
            model.tokenizer.format_chat(&history)
        };
        let reply = generate_to_stdout(&model, &mut state, &pool, &formatted, &params)?;
        history.push(ChatMessage::simple("assistant", reply));
    }
    Ok(())
}

fn generate_to_stdout(
    model: &Model,
    state: &mut crate::model::RunState,
    pool: &ThreadPool,
    prompt: &str,
    params: &SamplingParams,
) -> Result<String, String> {
    let tokens = model.tokenizer.encode(prompt, true);
    let debug = std::env::var("NANOLLAMA_DEBUG").is_ok();
    if debug {
        eprintln!("[debug] prompt_tokens ({}): {:?}", tokens.len(), &tokens[..tokens.len().min(32)]);
    }
    let t_pre = Instant::now();
    // Use the same on-device repetition window and greedy selection as the
    // server. Keep CPU logits for debug, seeded sampling and unsupported penalties.
    #[cfg(target_os = "macos")]
    let mut pending = None;
    #[cfg(target_os = "macos")]
    let (total_p, eval_p, mut pos) = if !debug
        && model.has_metal_sample()
        && (params.temperature <= 1e-5 || params.top_k == 1)
        && params.repeat_last_n <= 64
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0
        && params.max_tokens > 0
        && tokens.len() < model.cfg.max_seq_len
    {
        let sp = model.make_gpu_sample_params(params, 0, 1);
        let (total, eval, pos, first) = model.submit_prefill_metal_sample_ckpt(
            state, &tokens, prompt.as_bytes(), 0, 0, 0, 0, sp,
        )?;
        pending = Some(first);
        (total, eval, pos)
    } else {
        model.prefill(state, pool, &tokens)?
    };
    #[cfg(not(target_os = "macos"))]
    let (total_p, eval_p, mut pos) = model.prefill(state, pool, &tokens)?;
    let mut pre_secs = t_pre.elapsed().as_secs_f64();
    if debug {
        let mut nan_cnt = 0usize;
        let mut top: Vec<(usize, f32)> = Vec::new();
        for (idx, &v) in state.logits.iter().enumerate() {
            if !v.is_finite() { nan_cnt += 1; }
            else if top.len() < 5 || v > top.last().unwrap().1 {
                top.push((idx, v));
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                top.truncate(5);
            }
        }
        eprintln!("[debug] logits[0..5]={:?} nan_cnt={nan_cnt} top5={:?}", &state.logits[..5.min(state.logits.len())], top);
    }

    let mut sampler = Sampler::new(params.seed);
    let mut decoder = StreamDecoder::new(model.tokenizer.kind);
    let mut stop_det = StopDetector::new(&params.stop);
    let mut recent = tokens;
    let mut reply = String::new();
    let mut n_gen = 0usize;

    let mut t_gen = Instant::now();
    let max_steps = params
        .max_tokens
        .min(model.cfg.max_seq_len.saturating_sub(pos));
    let mut stdout = io::stdout();
    let glimmer_chat = model.tokenizer.chat_format == ChatFormat::Glimmer
        && prompt.ends_with("<|start|>assistant");
    let mut glimmer_header = glimmer_chat;
    let mut recipient = String::new();
    let tok_m5_think_open = if model.tokenizer.chat_format == ChatFormat::Mistral5 {
        model.tokenizer.token_id("[THINK]")
    } else {
        None
    };
    let tok_m5_think_close = if model.tokenizer.chat_format == ChatFormat::Mistral5 {
        model.tokenizer.token_id("[/THINK]")
    } else {
        None
    };

    // Keep the regular pipelined path for other weights, sampling and debug mode.
    #[cfg(target_os = "macos")]
    let mut lookup = if pending.is_some() && params.temperature <= 1e-5 {
        model::Lookup::new(model, &recent)
    } else {
        None
    };
    #[cfg(target_os = "macos")]
    let greedy_mtp = pending.is_some() && params.temperature <= 1e-5 && model.greedy_k().is_some();
    let mut verified = std::collections::VecDeque::new();
    let mut ready = None;
    for step in 0..max_steps {
        #[cfg(target_os = "macos")]
        let next = if let Some(token) = ready.take().or_else(|| verified.pop_front()) {
            token
        } else if let Some(current) = pending.take() {
            // Queue the next pass before waiting for this token. Even on an
            // early stop, the queued pass has consumed this token into KV.
            let queued = if !greedy_mtp && lookup.is_none() && step + 1 < max_steps {
                let sp = model.make_gpu_sample_params(params, step + 1, 1);
                Some(model.submit_chained_metal_sample(state, current.out_slot(), pos, sp))
            } else {
                None
            };
            let token = model.finish_metal_greedy(state, current)?;
            if step == 0 {
                pre_secs = t_pre.elapsed().as_secs_f64();
                t_gen = Instant::now();
            }
            pending = queued.transpose()?;
            if pending.is_some() {
                state.cached_tokens.push(token);
                pos += 1;
                state.note_kv_written(pos);
            }
            token
        } else {
            sampler.sample(&mut state.logits, &recent, params)
        };
        #[cfg(not(target_os = "macos"))]
        let next = ready
            .take()
            .or_else(|| verified.pop_front())
            .unwrap_or_else(|| sampler.sample(&mut state.logits, &recent, params));
        if debug && step < 12 {
            let raw = model.tokenizer.vocab.get(next as usize).map(|s| s.as_str()).unwrap_or("?");
            eprintln!("[debug] step={step} tok={next} piece={raw:?} is_ctrl={} is_stop={}", model.tokenizer.is_control_token(next), model.tokenizer.is_stop_token(next));
        }
        n_gen += 1;
        if model.tokenizer.is_stop_token(next) {
            break;
        }
        if glimmer_chat {
            match model.tokenizer.vocab[next as usize].as_str() {
                "<|start|>" | "<|eom|>" => {
                    glimmer_header = true;
                    recipient.clear();
                }
                "<|message|>" => glimmer_header = false,
                _ if glimmer_header => recipient.push_str(&decoder.push_token(&model.tokenizer, next)),
                _ if recipient.ends_with("to=user") || recipient.ends_with("to=commentary") => {
                    let piece = decoder.push_token(&model.tokenizer, next);
                    print!("{piece}");
                    let _ = stdout.flush();
                    reply.push_str(&piece);
                }
                _ => {}
            }
        } else if Some(next) == tok_m5_think_open {
            let flush = decoder.flush();
            if !flush.is_empty() {
                print!("{flush}");
                reply.push_str(&flush);
            }
            print!("[THINK]\n");
            let _ = stdout.flush();
        } else if Some(next) == tok_m5_think_close {
            let flush = decoder.flush();
            if !flush.is_empty() {
                print!("{flush}");
                reply.push_str(&flush);
            }
            print!("\n[/THINK]\n\n");
            let _ = stdout.flush();
        } else {
            let piece = decoder.push_token(&model.tokenizer, next);
            if !piece.is_empty() {
                let (safe, stopped) = stop_det.push(&piece);
                if !safe.is_empty() {
                    print!("{safe}");
                    let _ = stdout.flush();
                    reply.push_str(&safe);
                }
                if stopped {
                    break;
                }
            }
        }
        #[cfg(target_os = "macos")]
        if pending.is_some() || !verified.is_empty() {
            continue;
        }
        recent.push(next);
        if step + 1 < max_steps && pos < model.cfg.max_seq_len {
            #[cfg(target_os = "macos")]
            if let Some(pl) = lookup.as_mut() {
                let (accepted, bonus) = pl.step(
                    model, state, next, pos, max_steps - step - 1, &mut sampler, &mut recent, params,
                )?;
                pos += 1 + accepted.len();
                state.cached_tokens.push(next);
                state.cached_tokens.extend_from_slice(&accepted);
                state.note_kv_written(pos);
                verified.extend(accepted);
                verified.push_back(bonus);
                continue;
            }
            #[cfg(target_os = "macos")]
            if greedy_mtp {
                let k = model.mtp_k_default().min(max_steps - step - 2);
                if k > 0 {
                    // The sampler records accepted drafts in recent. Only the bonus
                    // token needs to be appended when the queue drains.
                    let (accepted, bonus) = model.mtp_draft_and_verify(
                        state, next, pos, k, &mut sampler, &mut recent, params,
                    )?;
                    pos += 1 + accepted.len();
                    state.cached_tokens.push(next);
                    state.cached_tokens.extend_from_slice(&accepted);
                    verified.extend(accepted);
                    verified.push_back(bonus);
                } else {
                    // One token left. Restore the on-device repetition window.
                    model.seed_metal_recent_ring(state, &recent);
                    let sp = model.make_gpu_sample_params(params, step + 1, 1);
                    pending = Some(model.submit_token_metal_sample(state, next, pos, sp)?);
                    state.cached_tokens.push(next);
                    pos += 1;
                }
                state.note_kv_written(pos);
                continue;
            }
            #[cfg(not(target_os = "macos"))]
            if model.has_mtp() && verified.is_empty() {
                let rem_ctx = model.cfg.max_seq_len.saturating_sub(pos + 1);
                let k = model
                    .mtp_k_default()
                    .min(max_steps.saturating_sub(step + 2))
                    .min(rem_ctx);
                if k > 0 {
                    let mut recent_tmp = recent.clone();
                    let (accepted, bonus) = model.mtp_draft_and_verify_cpu(
                        state, pool, next, pos, k, &mut sampler, &mut recent_tmp, params,
                    )?;
                    pos += 1 + accepted.len();
                    state.cached_tokens.push(next);
                    state.cached_tokens.extend_from_slice(&accepted);
                    verified.extend(accepted);
                    verified.push_back(bonus);
                    state.note_kv_written(pos);
                    continue;
                }
            }
            if !verified.is_empty() {
                continue;
            }
            ready = model.advance_generation(state, pool, next, pos, max_steps - step - 1,
                &mut sampler, &recent, params)?;
            state.cached_tokens.push(next);
            pos += 1;
        }
    }

    model.report_glimmer(state);
    // An early EOS or stop string can leave verified but unseen tokens in KV.
    #[cfg(target_os = "macos")]
    if !verified.is_empty() {
        state.clear_cache();
    }
    // Drain speculative work before the next interactive prompt can reuse the buffers.
    #[cfg(target_os = "macos")]
    if let Some(last) = pending {
        model.finish_metal_greedy(state, last)?;
    }
    let tail = format!("{}{}", decoder.flush(), stop_det.flush());
    if !tail.is_empty() {
        print!("{tail}");
        reply.push_str(&tail);
    }
    println!();

    let gen_secs = t_gen.elapsed().as_secs_f64();
    let pre_tps = if pre_secs > 0.0 {
        eval_p as f64 / pre_secs
    } else {
        0.0
    };
    let gen_tps = if gen_secs > 0.0 {
        n_gen as f64 / gen_secs
    } else {
        0.0
    };
    eprintln!(
        "[stats] prompt={total_p} (eval={eval_p}, {:.1} tok/s) | gen={n_gen} ({:.1} tok/s) | RSS {}",
        pre_tps,
        gen_tps,
        format_bytes(current_rss_bytes()),
    );
    Ok(reply)
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nanollama bench <model> [--prompt-len N] [--gen-len N] [--threads N] [--kv-q8]".into());
    }
    let model_spec = &args[0];
    let mut prompt_len = 64usize;
    let mut gen_len = 128usize;
    let mut threads = default_thread_count();
    let mut kv_quant = KvQuant::F16;
    let mut ctx_override = None;
    let mut lock_memory = false;
    let mut use_gpu = std::env::var("NANOLLAMA_CPU").is_err();
    let mut decision_mode = false;
    let mut decision_layout: Option<DecisionAttentionLayout> = None;
    let mut decision_questions = 3usize;
    let mut decision_iters = 5usize;
    let mut prompt_len_set = false;

    let mut lora = LoraArgs::default();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt-len" | "-p" => {
                prompt_len_set = true;
                prompt_len = next_arg(args, &mut i, "--prompt-len")?
                    .parse()
                    .map_err(|_| "invalid --prompt-len")?;
            }
            "--gen-len" | "-n" => {
                gen_len = next_arg(args, &mut i, "--gen-len")?
                    .parse()
                    .map_err(|_| "invalid --gen-len")?;
            }
            "--threads" | "-t" => {
                threads = next_arg(args, &mut i, "--threads")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
            }
            "--no-dflash" => std::env::set_var("NANOLLAMA_NO_DFLASH", "1"),
            "--draft" => std::env::set_var("NANOLLAMA_DRAFT", next_arg(args, &mut i, "--draft")?),
            "--lora" | "--lora-scale" => lora.parse(args, &mut i)?,
            "--ctx" | "-c" => {
                ctx_override = Some(
                    next_arg(args, &mut i, "--ctx")?
                        .parse()
                        .map_err(|_| "invalid --ctx")?,
                );
            }
            "--kv-q8" => kv_quant = KvQuant::Q8_0,
            "--mlock" => lock_memory = true,
            "--gpu" => use_gpu = true,
            "--cpu" | "--no-gpu" => use_gpu = false,
            "--decision" => decision_mode = true,
            "--decision-layout" => {
                decision_mode = true;
                decision_layout = Some(DecisionAttentionLayout::parse(&next_arg(
                    args,
                    &mut i,
                    "--decision-layout",
                )?)?);
            }
            "--questions" => {
                decision_mode = true;
                decision_questions = next_arg(args, &mut i, "--questions")?
                    .parse()
                    .map_err(|_| "invalid --questions")?;
            }
            "--iters" => {
                decision_iters = next_arg(args, &mut i, "--iters")?
                    .parse()
                    .map_err(|_| "invalid --iters")?;
            }
            other => return Err(format!("unknown flag for bench: {other}")),
        }
        i += 1;
    }

    let path = resolve_model_path(model_spec, None)?;
    let bin_size = std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .unwrap_or(0);

    let t_load = Instant::now();
    let lora = lora.finish()?;
    let mut model = Model::load_with_gpu(&path, ctx_override, kv_quant, lock_memory, use_gpu)?;
    model.apply_adapter(&lora)?;
    let mut state = model.new_state();
    let pool = ThreadPool::new(threads);
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    if decision_mode || model.is_decision() {
        let target_len = if prompt_len_set { prompt_len } else { 256 };
        return bench_decision(
            &model,
            &mut state,
            &pool,
            bin_size,
            threads,
            load_ms,
            target_len,
            decision_questions.max(1),
            decision_iters.max(1),
            decision_layout,
        );
    }

    let seed_tok = model.tokenizer.bos_id.unwrap_or(1);
    let prompt_tokens: Vec<u32> = (0..prompt_len)
        .map(|k| ((seed_tok as usize + k * 13) % model.cfg.vocab_size.max(1)) as u32)
        .collect();

    // Warmup 1 token to fault pages
    let _ = model.forward(&mut state, &pool, seed_tok, 0, true)?;
    state.clear_cache();

    let (pre_s, steps, gen_s) = {
        #[cfg(target_os = "macos")]
        let use_metal_chain = model.has_metal_greedy();
        #[cfg(not(target_os = "macos"))]
        let use_metal_chain = false;

        if use_metal_chain {
            #[cfg(target_os = "macos")]
            {
                let t_pre = Instant::now();
                let (_, _, mut next_pos, p0) =
                    model.submit_prefill_metal_greedy(&mut state, &prompt_tokens, 0)?;
                let steps = gen_len.min(model.cfg.max_seq_len.saturating_sub(next_pos));
                let use_mtp = model.has_mtp();
                let mut cur_tok = model.finish_metal_greedy(&state, p0)?;
                let pre_s = t_pre.elapsed().as_secs_f64();

                let t_gen = Instant::now();
                let mut lookup = model::Lookup::new(&model, &prompt_tokens);
                let mut pending = if !use_mtp && lookup.is_none() && steps > 1 && next_pos < model.cfg.max_seq_len {
                    let p1 = model.submit_chained_metal_greedy(&mut state, 0, next_pos, 1)?;
                    next_pos += 1;
                    Some(p1)
                } else {
                    None
                };
                if use_mtp || lookup.is_some() {
                    let mut sampler = Sampler::new(Some(42));
                    let sp = SamplingParams {
                        temperature: 0.0,
                        repeat_penalty: 1.0,
                        ..SamplingParams::default()
                    };
                    let mut recent = Vec::new();
                    let mut produced = 1usize; // cur_tok from prefill
                    while produced < steps && next_pos < model.cfg.max_seq_len {
                        let rem_steps = steps - produced;
                        let rem_ctx = model.cfg.max_seq_len.saturating_sub(next_pos + 1);
                        let k = model
                            .mtp_k_default()
                            .min(rem_steps.saturating_sub(1))
                            .min(rem_ctx);
                        if let Some(pl) = lookup.as_mut() {
                            let (acc, bonus) = pl.step(
                                &model, &mut state, cur_tok, next_pos, rem_steps,
                                &mut sampler, &mut recent, &sp,
                            )?;
                            next_pos += 1 + acc.len();
                            produced += 1 + acc.len();
                            cur_tok = bonus;
                        } else if k >= 1 {
                            let (acc, bonus) = model.mtp_draft_and_verify(
                                &mut state,
                                cur_tok,
                                next_pos,
                                k,
                                &mut sampler,
                                &mut recent,
                                &sp,
                            )?;
                            next_pos += 1 + acc.len();
                            produced += 1 + acc.len();
                            cur_tok = bonus;
                        } else {
                            let p = model.submit_token_metal_sample(
                                &mut state,
                                cur_tok,
                                next_pos,
                                model.make_gpu_sample_params(&sp, 0, 1),
                            )?;
                            next_pos += 1;
                            produced += 1;
                            cur_tok = model.finish_metal_greedy(&state, p)?;
                        }
                    }
                } else {
                    let mut out_slot = 2usize;
                    for step in 0..steps {
                        let pending_after = if let Some(ref pn) = pending {
                            if step + 2 < steps && next_pos < model.cfg.max_seq_len {
                                let s = out_slot;
                                out_slot += 1;
                                let pa = model.submit_chained_metal_greedy(
                                    &mut state,
                                    pn.out_slot(),
                                    next_pos,
                                    s,
                                )?;
                                next_pos += 1;
                                Some(pa)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(pn) = pending.take() {
                            let _ = model.finish_metal_greedy(&state, pn)?;
                            pending = pending_after;
                        }
                    }
                }
                let gen_s = t_gen.elapsed().as_secs_f64();
                (pre_s, steps, gen_s)
            }
            #[cfg(not(target_os = "macos"))]
            unreachable!()
        } else {
            let t_pre = Instant::now();
            let (_, _, mut pos) = model.prefill(&mut state, &pool, &prompt_tokens)?;
            let mut sampler = Sampler::new(Some(42));
            let params = SamplingParams {
                temperature: 0.0,
                repeat_penalty: 1.0,
                ..SamplingParams::default()
            };

            let steps = gen_len.min(model.cfg.max_seq_len.saturating_sub(pos));
            let mut tok = sampler.sample(&mut state.logits, &[], &params);
            let pre_s = t_pre.elapsed().as_secs_f64();
            let t_gen = Instant::now();
            #[cfg(not(target_os = "macos"))]
            if model.has_mtp() {
                let mut recent = Vec::new();
                let mut produced = 1usize;
                while produced < steps && pos < model.cfg.max_seq_len {
                    let rem_steps = steps - produced;
                    let rem_ctx = model.cfg.max_seq_len.saturating_sub(pos + 1);
                    let k = model
                        .mtp_k_default()
                        .min(rem_steps.saturating_sub(1))
                        .min(rem_ctx);
                    if k >= 1 {
                        let (acc, bonus) = model.mtp_draft_and_verify_cpu(
                            &mut state,
                            &pool,
                            tok,
                            pos,
                            k,
                            &mut sampler,
                            &mut recent,
                            &params,
                        )?;
                        pos += 1 + acc.len();
                        produced += 1 + acc.len();
                        tok = bonus;
                    } else {
                        tok = model.advance_generation(
                            &mut state, &pool, tok, pos, rem_steps, &mut sampler, &[], &params,
                        )?.unwrap_or_else(|| sampler.sample(&mut state.logits, &[], &params));
                        pos += 1;
                        produced += 1;
                    }
                }
                if let Some((acc, drafts, rounds)) = model.mtp_stats(&state) {
                    eprintln!(
                        "[mtp-cpu] accepted {acc}/{drafts} ({:.1}%) over {rounds} rounds (avg {:.2} tok/step)",
                        if drafts > 0 { 100.0 * acc as f64 / drafts as f64 } else { 0.0 },
                        (acc + rounds) as f64 / rounds as f64
                    );
                }
            } else {
                for step in 1..steps {
                    tok = model.advance_generation(&mut state, &pool, tok, pos, steps - step,
                        &mut sampler, &[], &params)?.unwrap_or_else(|| sampler.sample(&mut state.logits, &[], &params));
                    pos += 1;
                }
            }
            #[cfg(target_os = "macos")]
            for step in 1..steps {
                tok = model.advance_generation(&mut state, &pool, tok, pos, steps - step,
                    &mut sampler, &[], &params)?.unwrap_or_else(|| sampler.sample(&mut state.logits, &[], &params));
                pos += 1;
            }
            let gen_s = t_gen.elapsed().as_secs_f64();
            (pre_s, steps, gen_s)
        }
    };

    model.report_glimmer(&state);
    println!("=== nanollama Bare-Metal Benchmark ===");
    println!("Binary Size:    {}", format_bytes(bin_size));
    println!("Backend:        {} ({} threads)", model.backend_label(), threads);
    println!(
        "Model:          {} ({}, {}, {} params, file {})",
        model.cfg.name,
        model.cfg.arch,
        model.gguf.dominant_quant(),
        format_param_size(model.gguf.total_params()),
        format_bytes(model.gguf.total_bytes())
    );
    println!(
        "Memory:         RSS {} | KV cache ({}, ctx={}) {} | Scratch {}",
        format_bytes(current_rss_bytes()),
        model.kv_label(),
        model.cfg.max_seq_len,
        format_bytes(state.kv_cache_bytes() as u64),
        format_bytes(state.scratch_bytes() as u64),
    );
    println!("Load Time:      {:.2} ms", load_ms);
    println!(
        "Prefill ({prompt_len}t):  {:.1} tok/s ({:.1} ms)",
        prompt_len as f64 / pre_s,
        pre_s * 1e3
    );
    // The first sampled token belongs to prefill on both backends.
    let decoded = steps.saturating_sub(1);
    if decoded == 0 || gen_s == 0.0 {
        println!("Decode  ({decoded}t): 0.0 tok/s (no timed decode steps)");
    } else {
        println!(
            "Decode  ({decoded}t): {:.1} tok/s ({:.2} ms/tok)",
            decoded as f64 / gen_s,
            (gen_s * 1e3) / decoded as f64
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_decision_cli(
    model: &Model,
    state: &mut crate::model::RunState,
    pool: &ThreadPool,
    layout_override: Option<DecisionAttentionLayout>,
    request_arg: Option<&str>,
    state_arg: Option<&str>,
    question_arg: Option<&str>,
    options_arg: &[String],
    scores_arg: &[String],
    noul_flag: bool,
    prompt_parts: &[String],
) -> Result<(), String> {
    let dcfg = model.decision.as_ref().ok_or_else(|| {
        format!(
            "model '{}' is not a bidirectional decision model (missing *.decision.type / *.attention.causal=false)",
            model.cfg.name
        )
    })?;

    let body: JsonValue = if let Some(req_spec) = request_arg {
        let raw_json = if req_spec == "-" {
            let mut s = String::new();
            io::Read::read_to_string(&mut io::stdin(), &mut s)
                .map_err(|e| format!("failed reading stdin: {e}"))?;
            s
        } else if let Some(file_path) = req_spec.strip_prefix('@') {
            std::fs::read_to_string(file_path)
                .map_err(|e| format!("failed reading '{file_path}': {e}"))?
        } else {
            req_spec.to_string()
        };
        JsonValue::parse(&raw_json)?
    } else if state_arg.is_some()
        || question_arg.is_some()
        || !options_arg.is_empty()
        || !scores_arg.is_empty()
        || noul_flag
    {
        let st_str = state_arg.ok_or("--state is required when using CLI decision flags")?;
        let st_val = match JsonValue::parse(st_str) {
            Ok(v @ (JsonValue::Object(_) | JsonValue::Array(_))) => v,
            _ => JsonValue::Str(st_str.to_string()),
        };
        let q_inst = question_arg.unwrap_or("Evaluate the state and select the best option.");
        let q_obj = if noul_flag {
            JsonValue::Object(vec![
                ("type".into(), JsonValue::Str("noul".into())),
                ("instructions".into(), JsonValue::Str(q_inst.into())),
            ])
        } else if !scores_arg.is_empty() {
            JsonValue::Object(vec![
                ("type".into(), JsonValue::Str("score".into())),
                ("instructions".into(), JsonValue::Str(q_inst.into())),
                (
                    "criteria".into(),
                    JsonValue::Array(
                        scores_arg
                            .iter()
                            .map(|s| JsonValue::Str(s.clone()))
                            .collect(),
                    ),
                ),
            ])
        } else if !options_arg.is_empty() {
            let mut entries = Vec::with_capacity(options_arg.len());
            for opt in options_arg {
                if let Some((k, v)) = opt.split_once('=') {
                    entries.push((k.trim().to_string(), JsonValue::Str(v.trim().to_string())));
                } else {
                    entries.push((opt.trim().to_string(), JsonValue::Str(opt.trim().to_string())));
                }
            }
            JsonValue::Object(vec![
                ("type".into(), JsonValue::Str("choice".into())),
                ("instructions".into(), JsonValue::Str(q_inst.into())),
                ("criteria".into(), JsonValue::Object(entries)),
            ])
        } else {
            return Err("specify --option k=desc (2+), --noul, or --score desc (2+)".into());
        };
        JsonValue::Object(vec![
            ("state".into(), st_val),
            (
                "questions".into(),
                JsonValue::Object(vec![("decision".into(), q_obj)]),
            ),
        ])
    } else if !prompt_parts.is_empty() {
        let joined = prompt_parts.join(" ");
        JsonValue::parse(&joined).map_err(|_| {
            "decision model expects a JSON request (--request @file.json / '{...}') or --state + --question + --option/--noul/--score".to_string()
        })?
    } else {
        return Err(
            "usage: nanollama run <decision-model> --decision (--request @req.json | --state TEXT --question TEXT --option a=DescA --option b=DescB | --noul | --score Low --score High)"
                .into(),
        );
    };

    let dreq = DecisionRequest::from_json(&body, dcfg)?;
    let eff_layout = dreq
        .layout
        .or(layout_override)
        .unwrap_or(dcfg.default_layout);
    let reads = prepare_reads(
        &dreq,
        &model.tokenizer,
        dcfg,
        model.cfg.max_seq_len,
        layout_override,
    )?;

    let debug = std::env::var("NANOLLAMA_DEBUG").is_ok();
    let t0 = Instant::now();
    let mut answers = Vec::with_capacity(dreq.questions.len());
    let mut total_tokens = 0usize;
    for (ri, read) in reads.iter().enumerate() {
        total_tokens += read.input_ids.len();
        let raw_logits = model.forward_decision(state, pool, read)?;
        if debug {
            let mut djw = JsonWriter::with_capacity(512);
            djw.begin_obj();
            djw.kv_u64("read_index", ri as u64);
            djw.kv_bool("is_packed", read.is_packed);
            djw.kv_bool("state_reads_questions", read.state_reads_questions);
            djw.key("input_ids");
            djw.begin_arr();
            for &id in &read.input_ids {
                djw.u64(id as u64);
            }
            djw.end_arr();
            djw.key("position_ids");
            djw.begin_arr();
            for &p in &read.position_ids {
                djw.u64(p as u64);
            }
            djw.end_arr();
            djw.key("marks");
            djw.begin_arr();
            for &m in &read.marks {
                djw.u64(m as u64);
            }
            djw.end_arr();
            djw.key("candidate_ids");
            djw.begin_arr();
            for cands in &read.candidate_ids {
                djw.begin_arr();
                for &c in cands {
                    djw.u64(c as u64);
                }
                djw.end_arr();
            }
            djw.end_arr();
            djw.key("raw_logits");
            djw.begin_arr();
            for row in &raw_logits {
                djw.begin_arr();
                for &v in row {
                    djw.f32(v);
                }
                djw.end_arr();
            }
            djw.end_arr();
            djw.end_obj();
            eprintln!("[decision-debug] {}", djw.finish());
        }
        for (q, logits) in read.questions.iter().zip(raw_logits.iter()) {
            let ans = decode_answer(q, logits, dcfg.temperature_for(q.kind))?;
            answers.push((q.name.clone(), ans));
        }
    }
    let eval_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut jw = JsonWriter::with_capacity(1024);
    jw.begin_obj();
    jw.kv_str("model", &model.cfg.name);
    jw.kv_str("layout", eff_layout.as_str());
    jw.key("answers");
    jw.begin_obj();
    for (name, ans) in &answers {
        jw.key(name);
        write_decision_answer(&mut jw, ans);
    }
    jw.end_obj();
    jw.key("usage");
    jw.begin_obj();
    jw.kv_u64("input_tokens", total_tokens as u64);
    jw.kv_u64("output_tokens", 0);
    jw.end_obj();
    jw.key("timings");
    jw.begin_obj();
    jw.kv_f64("eval_ms", eval_ms);
    jw.kv_u64("reads", reads.len() as u64);
    jw.end_obj();
    jw.end_obj();
    println!("{}", jw.finish());
    eprintln!(
        "[decision] layout={} reads={} tokens={} eval={:.2} ms ({:.0} tok/s) | RSS {}",
        eff_layout.as_str(),
        reads.len(),
        total_tokens,
        eval_ms,
        if eval_ms > 0.0 {
            (total_tokens as f64) / (eval_ms * 1e-3)
        } else {
            0.0
        },
        format_bytes(current_rss_bytes()),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bench_decision(
    model: &Model,
    state: &mut crate::model::RunState,
    pool: &ThreadPool,
    bin_size: u64,
    threads: usize,
    load_ms: f64,
    target_state_tokens: usize,
    n_questions: usize,
    iters: usize,
    layout_override: Option<DecisionAttentionLayout>,
) -> Result<(), String> {
    let dcfg = model.decision.as_ref().ok_or_else(|| {
        format!(
            "model '{}' is not a bidirectional decision model",
            model.cfg.name
        )
    })?;
    let eff_layout = layout_override.unwrap_or(dcfg.default_layout);

    // Build a deterministic state payload calibrated to roughly `target_state_tokens` tokens.
    let chunk = "Incident log: service=checkout-api region=us-west-2 p99_latency_ms=4280 error_rate=0.14 db_pool_wait=912ms retries=34. ";
    let mut state_text = String::with_capacity(target_state_tokens * 5);
    while model.tokenizer.encode_plain_no_special(&state_text).len() + 32 < target_state_tokens {
        state_text.push_str(chunk);
    }
    if state_text.is_empty() {
        state_text.push_str(chunk);
    }

    let mut questions = Vec::with_capacity(n_questions);
    for qi in 0..n_questions {
        questions.push(DecisionQuestion {
            name: format!("q{}", qi + 1),
            kind: QuestionKind::Choice,
            instructions: JsonValue::Str(format!(
                "Decision check #{}: choose the best immediate remediation action.",
                qi + 1
            )),
            options: vec![
                "rollback".into(),
                "scale_up".into(),
                "failover".into(),
                "observe".into(),
            ],
            descriptions: vec![
                JsonValue::Str("Rollback the latest deployment immediately.".into()),
                JsonValue::Str("Add replicas and increase database connection pool.".into()),
                JsonValue::Str("Fail over traffic to secondary region.".into()),
                JsonValue::Str("Continue monitoring without intervention.".into()),
            ],
            labels: dcfg.labels[..4.min(dcfg.labels.len())].to_vec(),
        });
    }
    let req = DecisionRequest {
        state: JsonValue::Str(state_text),
        questions,
        layout: Some(eff_layout),
    };
    let reads = prepare_reads(
        &req,
        &model.tokenizer,
        dcfg,
        model.cfg.max_seq_len,
        Some(eff_layout),
    )?;
    let total_tokens: usize = reads.iter().map(|r| r.input_ids.len()).sum();

    // Warmup pass
    for read in &reads {
        let _ = model.forward_decision(state, pool, read)?;
    }

    let mut hash: u64 = 14695981039346656037;
    let t0 = Instant::now();
    for iter in 0..iters {
        for read in &reads {
            let logits = model.forward_decision(state, pool, read)?;
            if iter == 0 {
                for row in &logits {
                    for &v in row {
                        // Quantize to 1e-3 for readable cross-run determinism hash
                        let q = (v * 1000.0).round() as i64 as u64;
                        hash ^= q;
                        hash = hash.wrapping_mul(1099511628211);
                    }
                }
            }
        }
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    let ms_per_req = (elapsed_s * 1e3) / (iters as f64);
    let reqs_per_s = (iters as f64) / elapsed_s;
    let tok_per_s = ((total_tokens * iters) as f64) / elapsed_s;

    println!("=== nanollama Bare-Metal Decision Benchmark ===");
    println!("Binary Size:    {}", format_bytes(bin_size));
    println!("Backend:        {} ({} threads)", model.backend_label(), threads);
    println!(
        "Model:          {} ({}, {}, {} params, file {})",
        model.cfg.name,
        model.cfg.arch,
        model.gguf.dominant_quant(),
        format_param_size(model.gguf.total_params()),
        format_bytes(model.gguf.total_bytes())
    );
    println!(
        "Decision Cfg:   layout={} | questions={} | reads={} | total_tokens={}",
        eff_layout.as_str(),
        n_questions,
        reads.len(),
        total_tokens,
    );
    println!(
        "Memory:         RSS {} | KV cache {} | Scratch {}",
        format_bytes(current_rss_bytes()),
        format_bytes(state.kv_cache_bytes() as u64),
        format_bytes(state.scratch_bytes() as u64),
    );
    println!("Load Time:      {:.2} ms", load_ms);
    println!(
        "Decision ({iters}x):  {:.2} ms/req ({:.1} req/s, {:.1} input tok/s)",
        ms_per_req, reqs_per_s, tok_per_s
    );
    println!("Logits Hash:    {hash:016x}");
    Ok(())
}

fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    if *idx + 1 >= args.len() {
        return Err(format!("missing value for {flag}"));
    }
    *idx += 1;
    Ok(args[*idx].clone())
}
