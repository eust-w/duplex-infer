use std::io::{BufWriter, stdin, stdout};
use std::path::Path;
use std::process::ExitCode;

use duplex_infer::config::ModelConfig;
use duplex_infer::engine::{Config, Engine};
use duplex_infer::reference::Reference;
use duplex_infer::trace;

const USAGE: &str = "usage: duplex-infer trace MODEL_DIR [ENGINE_CONFIG_JSON] < COMMANDS";

fn start(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let (dir, options) = match args {
        [command, dir] if command == "trace" => (dir, "{}"),
        [command, dir, options] if command == "trace" => (dir, options.as_str()),
        _ => return Err(USAGE.into()),
    };
    let (dir, cfg) = (Path::new(dir), serde_json::from_str::<Config>(options)?);
    let model = ModelConfig::read(dir)?;
    if cfg.max_len > model.max_position {
        return Err(format!("max_len {} exceeds model limit {}", cfg.max_len, model.max_position).into());
    }
    if cfg.block_size == 0 || cfg.num_blocks < 2 {
        return Err("block_size has to be at least 1, and num_blocks at least 2".into());
    }
    let backend = Reference::load(dir, model, cfg.num_blocks as usize, cfg.block_size)?;
    trace::run(&mut Engine::new(cfg, backend), stdin().lock(), BufWriter::new(stdout().lock()))?;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match start(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
