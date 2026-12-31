//! How fast steps are, on random weights. The same as bench/engine_perf.py does for the Python version.
use std::path::Path;
use std::time::Instant;

use crate::config::ModelConfig;
use crate::engine::{Config, Edit, Engine, Generate, Params};
use crate::gpu::{Cuda, Error};

/// Bytes for keys and values.
const KV: usize = 8 << 30;

fn say(engine: &mut Engine<Cuda>, sid: &str, append: Vec<u32>, generate: Generate) {
    engine.edit(sid, Edit { append, generate, ..Edit::default() }).expect("the session is open");
}

fn run(engine: &mut Engine<Cuda>, people: usize, context: usize, steps: usize, how: &Params) -> Result<(), Error> {
    let old: Vec<String> = engine.lengths().map(|(sid, ..)| sid.into()).collect();
    old.iter().for_each(|sid| engine.close(sid));
    for i in 0..people {
        engine.open(&i.to_string()).expect("no session is open");
        let words = (0..context).map(|j| ((i * 7919 + j * 31 + context) % 90000) as u32).collect();
        say(engine, &i.to_string(), words, Generate::Start(Params { max_tokens: 10_000, ..how.clone() }));
    }
    engine.backend().synchronize()?;
    let start = Instant::now();
    let mut waiting = people;
    while waiting > 0 {
        waiting -= engine.step().iter().filter(|e| e.cached.is_some()).count();
    }
    engine.backend().synchronize()?;
    let read = start.elapsed().as_secs_f64();
    for _ in 0..5 {
        engine.step();
    }
    engine.backend().synchronize()?;
    let start = Instant::now();
    for _ in 0..steps {
        engine.step();
    }
    engine.backend().synchronize()?;
    let step = start.elapsed().as_secs_f64() / steps as f64;
    println!(
        "RESULT {}",
        serde_json::json!({"B": people, "ctx": context, "step_ms": (step * 1e5).round() / 100.0,
            "tok_s": (people as f64 / step).round(), "prefill_tok_s": ((people * context) as f64 / read).round()})
    );
    Ok(())
}

pub fn all(dir: &Path) -> Result<(), Error> {
    let model = ModelConfig::read(dir)?;
    let size = Config::default().block_size;
    let num_blocks = (KV / Cuda::block_bytes(&model, size)) as u32;
    let cfg = Config { prefill_budget: 4096, num_blocks, ..Config::default() };
    let start = Instant::now();
    let backend = Cuda::load(dir, model, &cfg, true)?;
    println!("RESULT loaded in {:.1} s", start.elapsed().as_secs_f64());
    let mut engine = Engine::new(cfg, backend);
    for (people, context) in [(1, 512), (16, 512), (64, 512), (64, 2048)] {
        run(&mut engine, people, context, 60, &Params::default())?;
    }
    let chance = Params { temperature: 0.6, top_p: 0.95, ..Params::default() };
    let ways = [
        ("by chance", chance.clone()),
        ("by chance, top_k", Params { top_k: 50, ..chance.clone() }),
        ("by chance, penalties", Params { repetition_penalty: 1.1, ..chance.clone() }),
        ("by chance, logprobs", Params { logprobs: Some(5), ..chance }),
    ];
    for (name, how) in ways {
        for people in [1, 64] {
            println!("RESULT {name}:");
            run(&mut engine, people, 512, 60, &how)?;
        }
    }
    // Answering while others talk: 32 who are answered, plus new words every step.
    run(&mut engine, 32, 512, 1, &Params::default())?;
    for i in 0..64 {
        engine.open(&format!("talk{i}")).expect("no such session is open");
    }
    for words in [2, 8] {
        engine.backend().synchronize()?;
        let start = Instant::now();
        for n in 0..40 {
            for i in 0..words {
                let new = (0..27).map(|j| n as u32 * 100 + j).collect();
                say(&mut engine, &format!("talk{}", (n * words + i) % 64), new, Generate::Unchanged);
            }
            engine.step();
        }
        engine.backend().synchronize()?;
        println!("RESULT mixed step with {} new tokens: {:.2} ms", words * 27, start.elapsed().as_secs_f64() / 40.0 * 1e3);
    }
    Ok(())
}
