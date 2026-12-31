use std::io::{BufWriter, stdin, stdout};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use axum::serve::ListenerExt;
use clap::Parser;
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};

use duplex_infer::backend::Backend;
use duplex_infer::chat::ChatFormat;
use duplex_infer::config::ModelConfig;
use duplex_infer::engine::{Config, Engine};
use duplex_infer::gpu::Cuda;
use duplex_infer::http::{Server, app};
use duplex_infer::reference::Reference;
use duplex_infer::service::Client;
use duplex_infer::{bench, check, trace};

const USAGE: &str = "usage:
  duplex-infer trace MODEL_DIR [ENGINE_CONFIG_JSON] < COMMANDS      run an engine from a list of commands, on the CPU
  duplex-infer trace-gpu MODEL_DIR [ENGINE_CONFIG_JSON] < COMMANDS  the same on a GPU
  duplex-infer trace-talk MODEL_DIR [ENGINE_CONFIG_JSON] < TURNS     follow conversations, on the CPU
  duplex-infer trace-text MODEL_DIR < TEXTS                         write conversations as tokens; needs no weights
  duplex-infer check MODEL_DIR TOKENS LONGEST                       compare the GPU with the CPU
  duplex-infer check-choices MODEL_DIR STEPS                        compare how they choose tokens
  duplex-infer bench MODEL_DIR                                      measure speed with random weights; needs only config.json";

/// Full-duplex LLM inference server.
#[derive(Parser)]
#[command(version)]
struct Serve {
    /// Directory with a model as Hugging Face has them: config.json, tokenizer.json and *.safetensors
    model: PathBuf,
    /// Use --api-key when exposing this
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8100)]
    port: u16,
    /// cuda, which is the default, or cpu, which is slow and there to check results
    #[arg(long, value_parser = ["cuda", "cpu"], default_value = "cuda")]
    device: String,
    /// Most tokens in a conversation
    #[arg(long, default_value_t = 8192)]
    max_len: usize,
    /// Memory for keys and values
    #[arg(long, default_value_t = 8.0)]
    kv_memory_gb: f64,
    /// Most sessions to compute at once
    #[arg(long, default_value_t = 128)]
    max_batch: usize,
    /// Tokens to read per step while others listen
    #[arg(long, default_value_t = 2048)]
    prefill_budget: usize,
    /// The same when many wait
    #[arg(long, default_value_t = 32768)]
    max_prefill: usize,
    /// In how many steps to read what many have asked at once
    #[arg(long, default_value_t = 3)]
    waves: usize,
    /// What clients have to send
    #[arg(long, env = "DUPLEX_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// For performance work
    #[arg(long)]
    random_weights: bool,
}

type Failure = Box<dyn std::error::Error>;

fn serve(args: Serve) -> Result<(), Failure> {
    let dir = args.model.canonicalize().ok().filter(|d| d.is_dir());
    let dir = dir.ok_or_else(|| format!("{} is no directory here", args.model.display()))?;
    let model = ModelConfig::read(&dir)?;
    if args.max_len > model.max_position {
        return Err(format!("--max-len {} exceeds the limit of the model, {}", args.max_len, model.max_position).into());
    }
    let (gpu, block_size) = (args.device == "cuda", Config::default().block_size);
    if !gpu && args.random_weights {
        return Err("--random-weights needs a GPU".into());
    }
    let format = Arc::new(ChatFormat::load(&dir)?);
    // The CPU computes in double precision.
    let block = Cuda::block_bytes(&model, block_size) * if gpu { 1 } else { 4 };
    let blocks = (args.kv_memory_gb * f64::from(1 << 30) / block as f64) as u32;
    if blocks < 2 {
        return Err("--kv-memory-gb is too little for this model".into());
    }
    let cfg = Config {
        max_len: args.max_len,
        block_size,
        num_blocks: blocks,
        max_batch: args.max_batch,
        prefill_budget: args.prefill_budget,
        max_prefill: args.max_prefill,
        waves: args.waves,
    };
    let name = dir.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    tokio::runtime::Runtime::new()?.block_on(async move {
        let engine = if gpu {
            let make = move || {
                let backend = Cuda::load(&dir, model, &cfg, args.random_weights).map_err(|e| e.to_string())?;
                Ok(Engine::new(cfg, backend))
            };
            Client::start(args.max_len, make).await?
        } else {
            let make = move || {
                let made = Reference::load(&dir, model, cfg.num_blocks as usize, cfg.block_size);
                Ok(Engine::new(cfg, made.map_err(|e| e.to_string())?))
            };
            Client::start(args.max_len, make).await?
        };
        let server = Server {
            engine,
            format,
            metrics: Arc::default(),
            model: name,
            max_len: args.max_len,
            api_key: args.api_key.filter(|k| !k.is_empty()),
        };
        let listener = TcpListener::bind((args.host.as_str(), args.port)).await?;
        eprintln!("listening on http://{}", listener.local_addr()?);
        let listener = listener.tap_io(|io| drop(io.set_nodelay(true)));
        let mut stop = signal(SignalKind::terminate())?;
        tokio::select! {
            ended = axum::serve(listener, app(server)).into_future() => ended?,
            _ = stop.recv() => (),
            _ = tokio::signal::ctrl_c() => (),
        }
        std::process::exit(0) // rather than wait for the engine
    })
}

fn follow(cfg: Config, backend: impl Backend) -> std::io::Result<()> {
    trace::run(&mut Engine::new(cfg, backend), stdin().lock(), BufWriter::new(stdout().lock()))
}

fn start(args: &[&str]) -> Result<(), Failure> {
    match args {
        ["check", dir, tokens, longest] => println!("{}", check::run(Path::new(dir), tokens.parse()?, longest.parse()?)?),
        ["check-choices", dir, steps] => println!("{}", check::choices(Path::new(dir), steps.parse()?)?),
        ["bench", dir] => bench::all(Path::new(dir))?,
        ["trace-text", dir] => {
            trace::text(&ChatFormat::load(Path::new(dir))?, stdin().lock(), BufWriter::new(stdout().lock()))?;
        }
        [command @ ("trace" | "trace-gpu" | "trace-talk"), dir, options @ ..] if options.len() < 2 => {
            let (dir, cfg) = (Path::new(dir), serde_json::from_str::<Config>(options.first().unwrap_or(&"{}"))?);
            let model = ModelConfig::read(dir)?;
            if cfg.max_len > model.max_position {
                return Err(format!("max_len {} exceeds model limit {}", cfg.max_len, model.max_position).into());
            }
            if cfg.block_size == 0 || cfg.num_blocks < 2 {
                return Err("block_size has to be at least 1, and num_blocks at least 2".into());
            }
            if *command == "trace" {
                let backend = Reference::load(dir, model, cfg.num_blocks as usize, cfg.block_size)?;
                follow(cfg, backend)?;
            } else if *command == "trace-talk" {
                let backend = Reference::load(dir, model, cfg.num_blocks as usize, cfg.block_size)?;
                let (mut engine, format) = (Engine::new(cfg, backend), Arc::new(ChatFormat::load(dir)?));
                trace::talk(&mut engine, &format, stdin().lock(), BufWriter::new(stdout().lock()))?;
            } else {
                let backend = Cuda::load(dir, model, &cfg, false)?;
                follow(cfg, backend)?;
            }
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let tool = args
        .first()
        .is_some_and(|a| ["trace", "trace-gpu", "trace-talk", "trace-text", "check", "check-choices", "bench"].contains(a));
    match if tool { start(&args) } else { serve(Serve::parse()) } {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
