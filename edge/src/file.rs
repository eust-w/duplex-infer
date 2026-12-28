//! The packed model: one file that is mapped into memory, so that the system can drop and reread its pages.
//!
//! ``DXEDGE01``, the length of the header, the header in JSON, then the tensors, each at a multiple of 64 bytes.
use crate::kernel::{self, block, COLS};
use crate::{fail, Result};
use memmap2::Mmap;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"DXEDGE01";

/// A quantized matrix, or a vector of f32 if ``bits`` is 32.
#[derive(Clone, Copy, Debug)]
pub struct Tensor { pub at: usize, pub rows: usize, pub cols: usize, pub bits: u32 }

impl Tensor {
    pub fn panel(&self) -> usize { self.cols.div_ceil(COLS) * block(self.bits) }
    fn size(&self) -> usize { if self.bits == 32 { self.rows * self.cols * 4 } else { self.rows.div_ceil(4) * self.panel() } }
}

pub struct File { map: Mmap, start: usize, pub head: Value, pub tensors: HashMap<String, Tensor> }

impl File {
    pub fn open(path: &Path) -> Result<File> {
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let map = unsafe { Mmap::map(&f) }?;
        if map.len() < 16 || &map[..8] != MAGIC { return fail(format!("{} is not a packed model; make one with `duplex-edge pack`", path.display())); }
        let n = u64::from_le_bytes(map[8..16].try_into().unwrap()) as usize;
        let head: Value = serde_json::from_slice(map.get(16..n.saturating_add(16)).ok_or("the file is cut short")?)?;
        let start = (16 + n).next_multiple_of(64);
        let mut tensors = HashMap::new();
        for (name, t) in head["tensors"].as_object().ok_or("the header lists no tensors")? {
            let v = |i: usize| t[i].as_u64().map(|x| x as usize).ok_or("a tensor in the header is malformed");
            let t = Tensor { at: v(0)?, rows: v(1)?, cols: v(2)?, bits: v(3)? as u32 };
            let end = t.rows.checked_mul(t.cols).filter(|n| *n < 1 << 40).and_then(|_| start.checked_add(t.at)?.checked_add(t.size()));
            if ![4, 8, 32].contains(&t.bits) || t.at % 64 != 0 || end.is_none_or(|e| e > map.len()) { return fail(format!("{name} lies outside of the file, which may be cut short")); }
            tensors.insert(name.clone(), t);
        }
        Ok(File { map, start, head, tensors })
    }

    pub fn bytes(&self, t: &Tensor) -> &[u8] { &self.map[self.start + t.at..][..t.size()] }

    pub fn floats(&self, t: &Tensor) -> Vec<f32> {
        assert_eq!(t.bits, 32);
        self.bytes(t).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }
}

/// A tensor in a safetensors file.
struct Source { file: usize, at: u64, kind: String, shape: Vec<usize> }

fn half(h: u16) -> f32 {
    let (sign, e, m) = ((h as u32 & 0x8000) << 16, (h >> 10) as u32 & 31, h as u32 & 1023);
    let v = match e { 0 => m as f32 / 16777216.0, 31 => return f32::from_bits(sign | 0x7f80_0000 | m << 13), _ => f32::from_bits((e + 112) << 23 | m << 13) };
    if sign != 0 { -v } else { v }
}

fn read(files: &mut [std::fs::File], s: &Source, from: usize, n: usize) -> Result<Vec<f32>> {
    let size = if s.kind == "F32" { 4 } else { 2 };
    let mut raw = vec![0; n * size];
    let f = &mut files[s.file];
    f.seek(SeekFrom::Start(s.at + (from * size) as u64))?;
    f.read_exact(&mut raw)?;
    Ok(match s.kind.as_str() {
        "F32" => raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
        "BF16" => raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        "F16" => raw.chunks_exact(2).map(|b| half(u16::from_le_bytes([b[0], b[1]]))).collect(),
        k => return fail(format!("weights of type {k} are not supported")),
    })
}

/// Turns a model as Hugging Face has it into one file. Attention and embeddings always get 8 bits: they are a small
/// part of it, but cause much of the error. ``bits``: 4 gives all of the MLP 4 bits, 6 only what goes into it, which
/// is most of the model, and 8 none.
pub fn pack(dir: &Path, out: &Path, bits: u32) -> Result<()> {
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let kind = config["model_type"].as_str().unwrap_or("");
    if !["qwen2", "qwen3", "llama", "mistral"].contains(&kind) { return fail(format!("models of type {kind:?} are not supported yet; qwen2, qwen3, llama and mistral are")); }
    if !config["quantization_config"].is_null() { return fail("the weights are quantized already; start from the original ones"); }
    let mut names: Vec<_> = std::fs::read_dir(dir)?.filter_map(|e| Some(e.ok()?.path())).filter(|p| p.extension().is_some_and(|e| e == "safetensors")).collect();
    names.sort();
    let (mut files, mut sources) = (vec![], HashMap::new());
    for p in &names {
        let mut f = std::fs::File::open(p)?;
        let mut n = [0; 8];
        f.read_exact(&mut n)?;
        let n = u64::from_le_bytes(n);
        if n > 1 << 28 { return fail(format!("{} is not a safetensors file", p.display())); }
        let mut head = vec![0; n as usize];
        f.read_exact(&mut head)?;
        for (name, t) in serde_json::from_slice::<Map<String, Value>>(&head)? {
            if name == "__metadata__" { continue; }
            let at = 8 + n + t["data_offsets"][0].as_u64().ok_or("a tensor without its place")?;
            let shape = t["shape"].as_array().ok_or("a tensor without its shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            sources.insert(name, Source { file: files.len(), at, kind: t["dtype"].as_str().unwrap_or("").into(), shape });
        }
        files.push(f);
    }
    let layers = config["num_hidden_layers"].as_u64().ok_or("config.json gives no num_hidden_layers")? as usize;
    let mut want = vec!["model.embed_tokens.weight".to_string(), "model.norm.weight".into()];
    if config["tie_word_embeddings"] != json!(true) && sources.contains_key("lm_head.weight") { want.push("lm_head.weight".into()); }
    let mut inner: Vec<_> = sources.keys().filter(|k| k.starts_with("model.layers.") && !k.ends_with("inv_freq")).cloned().collect();
    inner.sort();
    want.extend(inner);
    let (mut at, mut table) = (0usize, Map::new());
    for name in &want {
        let s = sources.get(name).ok_or_else(|| format!("{name} is missing"))?;
        let (rows, cols) = match s.shape[..] { [n] => (1, n), [r, c] => (r, c), _ => return fail(format!("{name} has an unexpected shape")) };
        let b = if s.shape.len() == 1 { 32 } else if bits == 8 || bits > 4 && name.contains("down_proj") || ["embed", "lm_head", "self_attn"].iter().any(|k| name.contains(k)) { 8 } else { 4 };
        table.insert(name.clone(), json!([at, rows, cols, b]));
        at = (at + Tensor { at, rows, cols, bits: b }.size()).next_multiple_of(64);
    }
    if table.keys().filter(|k| k.ends_with("mlp.down_proj.weight")).count() != layers { return fail("some layers are missing"); }
    let text = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap_or_default();
    let other = |name: &str| serde_json::from_str::<Value>(&text(name)).unwrap_or(Value::Null);
    let template = match text("chat_template.jinja") { t if t.is_empty() => other("tokenizer_config.json")["chat_template"].clone(), t => t.into() };
    let head = serde_json::to_vec(&json!({ "config": config, "generation": other("generation_config.json"), "template": template, "tokenizer": text("tokenizer.json"), "tensors": table }))?;
    let part = out.with_extension("part");
    let mut w = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(&part)?);
    w.write_all(MAGIC)?;
    w.write_all(&(head.len() as u64).to_le_bytes())?;
    w.write_all(&head)?;
    let mut pos = 16 + head.len();
    for (i, name) in want.iter().enumerate() {
        let gap = pos.next_multiple_of(64) - pos;
        w.write_all(&[0; 64][..gap])?;
        pos += gap;
        let (s, t) = (&sources[name], &table[name]);
        let (rows, cols, b) = (t[1].as_u64().unwrap() as usize, t[2].as_u64().unwrap() as usize, t[3].as_u64().unwrap() as u32);
        if b == 32 {
            for v in read(&mut files, s, 0, cols)? { w.write_all(&v.to_le_bytes())?; }
            pos += cols * 4;
            continue;
        }
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        for from in (0..rows).step_by(4096) {
            let n = 4096.min(rows - from);
            let v = read(&mut files, s, from * cols, n * cols)?;
            let each = n.div_ceil(threads).next_multiple_of(4) * cols;
            let parts: Vec<Vec<u8>> = std::thread::scope(|scope| {
                let jobs: Vec<_> = v.chunks(each).map(|v| scope.spawn(move || {
                    let mut out = vec![];
                    for four in v.chunks(4 * cols) { kernel::pack(&four.chunks(cols).collect::<Vec<_>>(), cols, b, &mut out); }
                    out
                })).collect();
                jobs.into_iter().map(|j| j.join().unwrap()).collect()
            });
            for p in parts { w.write_all(&p)?; pos += p.len(); }
        }
        eprint!("\r{}/{} tensors", i + 1, want.len());
    }
    w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    std::fs::rename(&part, out)?;
    eprintln!("\r{}: {:.2} GB", out.display(), pos as f64 / 1e9);
    Ok(())
}
