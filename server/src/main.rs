use std::io::{BufWriter, stdin, stdout};
use std::path::Path;
use std::process::ExitCode;

use duplex_infer::backend::Backend;
use duplex_infer::config::ModelConfig;
use duplex_infer::engine::{Config, Engine};
use duplex_infer::gpu::Cuda;
use duplex_infer::reference::Reference;
use duplex_infer::{bench, check, trace};

const USAGE: &str = "usage:
  duplex-infer trace MODEL_DIR [ENGINE_CONFIG_JSON] < COMMANDS      run an engine from a list of commands, on the CPU
  duplex-infer trace-gpu MODEL_DIR [ENGINE_CONFIG_JSON] < COMMANDS  the same on a GPU
  duplex-infer check MODEL_DIR TOKENS LONGEST                       compare the GPU with the CPU
  duplex-infer bench MODEL_DIR                                      measure speed with random weights; needs only config.json";

fn follow(cfg: Config, backend: impl Backend) -> std::io::Result<()> {
    trace::run(&mut Engine::new(cfg, backend), stdin().lock(), BufWriter::new(stdout().lock()))
}

fn start(args: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    match args {
        ["check", dir, tokens, longest] => println!("{}", check::run(Path::new(dir), tokens.parse()?, longest.parse()?)?),
        ["bench", dir] => bench::all(Path::new(dir))?,
        [command @ ("trace" | "trace-gpu"), dir, options @ ..] if options.len() < 2 => {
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
    match start(&args.iter().map(String::as_str).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
