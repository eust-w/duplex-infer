use duplex_edge::model::{Model, BATCH};
use duplex_edge::talk::{Event, Options, Policy, Session};
use duplex_edge::{file, serve, Result};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

const HELP: &str = "duplex-edge pack MODEL_DIR OUT.dxe [--bits 4|6|8]   6 by default: some weights get 4 bits, some 8
duplex-edge chat MODEL.dxe [--system TEXT] [--queue] [--think] [--temperature 0.6]
duplex-edge serve MODEL.dxe [--host 127.0.0.1] [--port 8100] [--api-key KEY]   ws://.../v1/duplex, for one at a time
duplex-edge bench MODEL.dxe
duplex-edge logits MODEL.dxe TOKEN,TOKEN,...   what may follow each token, as f32, to standard output
All but pack: [--threads N] [--max-len 4096]";

fn main() {
    if let Err(e) = start() { eprintln!("duplex-edge: {e}"); std::process::exit(1); }
}

fn start() -> Result<()> {
    let (mut plain, mut named, mut args) = (vec![], HashMap::new(), std::env::args().skip(1));
    while let Some(a) = args.next() {
        match a.strip_prefix("--") {
            Some(k @ ("queue" | "think" | "help")) => { named.insert(k.to_string(), String::new()); }
            Some(k @ ("bits" | "system" | "temperature" | "threads" | "max-len" | "host" | "port" | "api-key")) => { named.insert(k.to_string(), args.next().ok_or(format!("--{k} needs a value"))?); }
            Some(_) => return Err(format!("unknown option {a}\n{HELP}").into()),
            None => plain.push(a),
        }
    }
    let num = |k: &str, d: usize| named.get(k).map_or(Ok(d), |v| v.parse().map_err(|_| format!("--{k} needs a number")));
    let plain: Vec<&str> = plain.iter().map(|s| &s[..]).collect();
    let open = |p: &str| Model::open(Path::new(p), num("threads", 0)?, num("max-len", 4096)?);
    match plain[..] {
        ["pack", dir, out] => {
            let bits = num("bits", 6)?;
            if ![4, 6, 8].contains(&bits) { return Err("--bits must be 4, 6 or 8".into()); }
            file::pack(Path::new(dir), Path::new(out), bits as u32)
        }
        ["chat", p] => {
            let temperature = named.get("temperature").map_or(Ok(0.6), |v| v.parse()).map_err(|_| "--temperature needs a number")?;
            chat(open(p)?, Options { system: named.get("system").cloned().unwrap_or_default(), thinking: named.contains_key("think"), temperature,
                                     policy: if named.contains_key("queue") { Policy::Queue } else { Policy::Interrupt }, ..Default::default() })
        }
        ["serve", p] => {
            let host = named.get("host").map_or("127.0.0.1", |h| h);
            let port = u16::try_from(num("port", 8100)?).map_err(|_| "--port must be below 65536")?;
            serve::run(open(p)?, (host, port), named.get("api-key").cloned())
        }
        ["bench", p] => bench(open(p)?),
        ["logits", p, ids] => {
            let ids = ids.split(',').map(|t| t.trim().parse()).collect::<std::result::Result<Vec<u32>, _>>().map_err(|_| "tokens are numbers, with commas in between")?;
            let (mut m, stop, mut out) = (open(p)?, AtomicBool::new(false), std::io::BufWriter::new(std::io::stdout().lock()));
            for t in ids {
                m.feed(&[t], true, &stop)?;
                for x in &m.logits { out.write_all(&x.to_le_bytes())?; }
            }
            Ok(out.flush()?)
        }
        _ => { println!("{HELP}"); Ok(()) }
    }
}

fn chat(model: Model, options: Options) -> Result<()> {
    eprintln!("Type and press Enter; do so during an answer to cut in. Ctrl-D ends.");
    let s = Session::new(model, options)?;
    std::thread::scope(|scope| {
        let (lines, typed) = std::sync::mpsc::channel();
        scope.spawn(move || for l in std::io::stdin().lock().lines().map_while(|l| l.ok()) { if lines.send(l).is_err() { break; } });
        let mut answering = false;
        loop {
            match typed.try_recv() {
                Ok(l) if !l.is_empty() => { s.hear(&l); s.commit(); answering = true; }
                Err(std::sync::mpsc::TryRecvError::Disconnected) if !answering => break,
                _ => {}
            }
            match s.next(Duration::from_millis(10)) {
                Some(Event::Text { text, .. }) => { print!("{text}"); std::io::stdout().flush()?; }
                Some(Event::Done { reason, .. }) => { println!("  [{reason:?}]"); answering = reason == duplex_edge::talk::Reason::Interrupted; }
                Some(Event::Failed(e)) => return Err(e.into()),
                _ => {}
            }
        }
        Ok(())
    })
}

fn middle(mut v: Vec<f64>) -> String {
    v.sort_by(f64::total_cmp);
    format!("p50 {:.1} ms, longest {:.1} ms", v[v.len() / 2], v[v.len() - 1])
}

fn bench(mut m: Model) -> Result<()> {
    let (stop, ids) = (AtomicBool::new(false), (0..512u32).map(|i| 1000 + i * 37 % 20000).collect::<Vec<_>>());
    println!("{} threads, {:?}", m.pool.size(), m.isa);
    let t = Instant::now();
    for c in ids.chunks(BATCH) { m.feed(c, false, &stop)?; }
    println!("reads   {:.0} tokens/s", 512.0 / t.elapsed().as_secs_f64());
    let t = Instant::now();
    for &i in &ids[..64] { m.feed(&[i], true, &stop)?; }
    println!("writes  {:.1} tokens/s, after 512 tokens", 64.0 / t.elapsed().as_secs_f64());
    m.keep(0);
    let s = Session::new(m, Options { temperature: 0.0, ..Default::default() })?;
    let (mut first, mut halt) = (vec![], vec![]);
    let words = ["Could you ", "tell me, ", "in some ", "detail, ", "how a ", "bicycle ", "stays ", "upright ", "while ", "it is ", "moving?"];
    for _ in 0..8 {
        for w in words { s.hear(w); std::thread::sleep(Duration::from_millis(250)); }  // about as fast as people talk
        let t = Instant::now();
        s.commit();
        loop {
            match s.next(Duration::from_secs(60)) {
                Some(Event::Text { tokens, .. }) => { if tokens == 1 { first.push(t.elapsed().as_secs_f64() * 1e3); } if tokens == 12 { break; } }
                Some(Event::Failed(e)) => return Err(e.into()),
                None => return Err("no answer within a minute".into()),
                Some(Event::Started) => {}
                _ => break,
            }
        }
        std::thread::sleep(Duration::from_millis(7));  // so that it is in the middle of a token
        let t = Instant::now();
        s.interrupt(None);
        while !matches!(s.next(Duration::from_secs(60)), Some(Event::Done { .. } | Event::Truncated { .. }) | None) {}
        halt.push(t.elapsed().as_secs_f64() * 1e3);
    }
    println!("done talking to first token  {}\ninterruption to silence      {}", middle(first), middle(halt));
    Ok(())
}
