//! Qwen2, Qwen3, Llama and Mistral, for one conversation at a time.
use crate::file::{File, Tensor};
use crate::kernel::{self, add_times, dot, Ints, Isa};
use crate::pool::Pool;
use crate::{fail, Result};
use serde_json::Value;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Most tokens computed together. More would make an interruption wait longer.
pub const BATCH: usize = 32;

struct Matrix { t: Tensor, bias: Vec<f32> }
struct Layer { q: Matrix, k: Matrix, v: Matrix, o: Matrix, gate: Matrix, up: Matrix, down: Matrix, before: Vec<f32>, after: Vec<f32>, norms: Option<(Vec<f32>, Vec<f32>)> }

/// For threads that write to different parts of one slice.
#[derive(Clone, Copy)]
struct Shared(*mut f32, usize);
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}
impl Shared {
    fn of(s: &mut [f32]) -> Shared { Shared(s.as_mut_ptr(), s.len()) }
    /// Nobody else may use this part at the same time.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, at: usize, n: usize) -> &mut [f32] {
        assert!(at + n <= self.1);
        std::slice::from_raw_parts_mut(self.0.add(at), n)
    }
}

pub struct Model {
    pub file: File,
    pub pool: Pool,
    pub isa: Isa,
    pub vocab: usize,
    pub limit: usize,  // tokens in a conversation
    pub len: usize,    // of them so far
    layers: Vec<Layer>, embed: Tensor, head: Tensor, norm: Vec<f32>,
    dim: usize, heads: usize, groups: usize, each: usize, eps: f32,
    turns: Vec<f32>,   // sine and cosine for each position
    keys: Vec<f32>, values: Vec<f32>,  // layer, group, position
    ints: Vec<Ints>, x: Vec<f32>, y: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, a: Vec<f32>, g: Vec<f32>, u: Vec<f32>,
    pub logits: Vec<f32>,
    pub tokenizer: Option<std::sync::Arc<tokenizers::Tokenizer>>,  // once a conversation has needed it
}

fn normalize(x: &mut [f32], by: &[f32], eps: f32) {
    let scale = 1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt();
    for (x, b) in x.iter_mut().zip(by) { *x *= scale * b; }
}

/// ``out`` gets a row for each of the ``n`` rows of ``x``.
#[allow(clippy::too_many_arguments)]
fn times(pool: &mut Pool, isa: Isa, file: &File, m: &Tensor, bias: &[f32], ints: &mut [Ints], x: &[f32], n: usize, out: &mut [f32]) {
    let ints = &mut ints[..n];
    for (i, x) in ints.iter_mut().zip(x.chunks_exact(m.cols)) { i.set(x); }
    let (ints, data, size, rows, out) = (&*ints, file.bytes(m), m.panel(), m.rows, Shared::of(&mut out[..n * m.rows]));
    let panels = rows.div_ceil(4);
    let step = panels.div_ceil(pool.size() * 4).max(4);
    pool.run(panels.div_ceil(step), &|job| for p in job * step..panels.min((job + 1) * step) {
        kernel::panel(isa, &data[p * size..][..size], m.bits, ints, |i, four| {
            let (at, n) = (p * 4, 4.min(rows - p * 4));
            let o = unsafe { out.part(i * rows + at, n) };
            o.copy_from_slice(&four[..n]);
            if !bias.is_empty() { for (o, b) in o.iter_mut().zip(&bias[at..]) { *o += b; } }
        });
    });
}

impl Model {
    /// threads: 0 for as many as there are fast cores. limit: the most tokens a conversation can have.
    pub fn open(path: &Path, threads: usize, limit: usize) -> Result<Model> {
        let file = File::open(path)?;
        let c = &file.head["config"];
        let num = |k: &str| c[k].as_u64().map(|x| x as usize).filter(|&x| x > 0 && x < 1 << 24).ok_or_else(|| format!("config.json gives no usable {k}"));
        let (dim, heads, vocab, count, wide) = (num("hidden_size")?, num("num_attention_heads")?, num("vocab_size")?, num("num_hidden_layers")?, num("intermediate_size")?);
        let (groups, each) = (num("num_key_value_heads").unwrap_or(heads), num("head_dim").unwrap_or(dim / heads));
        if heads % groups != 0 || each % 2 != 0 { return fail("the heads of this model cannot be divided"); }
        let limit = limit.clamp(16, num("max_position_embeddings")?);
        let rope = if c["rope_parameters"].is_object() { &c["rope_parameters"] } else { &c["rope_scaling"] };
        let theta = [&c["rope_theta"], &rope["rope_theta"]].iter().find_map(|v| v.as_f64()).unwrap_or(10000.0);
        let freqs = frequencies(each, theta, rope)?;
        let tensor = |name: &str, rows: usize, cols: usize| -> Result<Tensor> {
            let t = *file.tensors.get(name).ok_or_else(|| format!("{name} is missing"))?;
            if (t.rows, t.cols) != (rows, cols) { return fail(format!("{name} has an unexpected shape")); }
            Ok(t)
        };
        let vector = |name: &str, n: usize| -> Result<Vec<f32>> {
            let t = tensor(name, 1, n)?;
            if t.bits != 32 { return fail(format!("{name} has an unexpected type")); }
            Ok(file.floats(&t))
        };
        let mut layers = vec![];
        for i in 0..count {
            let at = |s: &str| format!("model.layers.{i}.{s}");
            let matrix = |s: &str, rows, cols| -> Result<Matrix> {
                let bias = at(&format!("{s}.bias"));
                let t = tensor(&at(&format!("{s}.weight")), rows, cols)?;
                if t.bits == 32 { return fail(format!("{s} has an unexpected type")); }
                Ok(Matrix { t, bias: if file.tensors.contains_key(&bias) { vector(&bias, rows)? } else { vec![] } })
            };
            let norms = file.tensors.contains_key(&at("self_attn.q_norm.weight"));
            layers.push(Layer {
                q: matrix("self_attn.q_proj", heads * each, dim)?, k: matrix("self_attn.k_proj", groups * each, dim)?,
                v: matrix("self_attn.v_proj", groups * each, dim)?, o: matrix("self_attn.o_proj", dim, heads * each)?,
                gate: matrix("mlp.gate_proj", wide, dim)?, up: matrix("mlp.up_proj", wide, dim)?, down: matrix("mlp.down_proj", dim, wide)?,
                before: vector(&at("input_layernorm.weight"), dim)?, after: vector(&at("post_attention_layernorm.weight"), dim)?,
                norms: if norms { Some((vector(&at("self_attn.q_norm.weight"), each)?, vector(&at("self_attn.k_norm.weight"), each)?)) } else { None },
            });
        }
        let embed = tensor("model.embed_tokens.weight", vocab, dim)?;
        let head = if file.tensors.contains_key("lm_head.weight") { tensor("lm_head.weight", vocab, dim)? } else { embed };
        if embed.bits == 32 || head.bits == 32 { return fail("the embeddings have an unexpected type"); }
        let norm = vector("model.norm.weight", dim)?;
        let turns = (0..limit).flat_map(|p| freqs.iter().flat_map(move |f| { let (s, c) = (p as f64 * f).sin_cos(); [s as f32, c as f32] })).collect();
        let (eps, cache) = (c["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32, count * groups * limit * each);
        let zeros = |n: usize| vec![0.0; BATCH * n];
        let mut model = Model {
            pool: Pool::new(if threads == 0 { crate::pool::fast_cores() } else { threads }), isa: kernel::isa(), vocab, limit, len: 0, layers, embed, head, norm,
            dim, heads, groups, each, eps, turns, keys: vec![0.0; cache], values: vec![0.0; cache], ints: vec![Ints::default(); BATCH],
            x: zeros(dim), y: zeros(dim), q: zeros(heads * each), k: zeros(groups * each), v: zeros(groups * each), a: zeros(heads * each), g: zeros(wide), u: zeros(wide),
            logits: vec![0.0; vocab], tokenizer: None, file,
        };
        // Has the weights read from the disk now, rather than when somebody waits for the first answer.
        model.feed(&[0], true, &AtomicBool::new(false))?;
        model.keep(0);
        Ok(model)
    }

    /// Adds up to ``BATCH`` tokens, and works out what may follow the last one if ``want``.
    /// Returns false, having added nothing, if ``stop`` was set meanwhile.
    pub fn feed(&mut self, tokens: &[u32], want: bool, stop: &AtomicBool) -> Result<bool> {
        let (n, start, dim, each, heads, groups, limit) = (tokens.len(), self.len, self.dim, self.each, self.heads, self.groups, self.limit);
        if n == 0 || n > BATCH { return fail("between 1 and 32 tokens can be added at once"); }
        if start + n > limit { return fail("the conversation is full"); }
        let (file, isa, pool, ints) = (&self.file, self.isa, &mut self.pool, &mut self.ints);
        for (&t, x) in tokens.iter().zip(self.x.chunks_exact_mut(dim)) {
            if t as usize >= self.vocab { return fail("the model does not know this token"); }
            let size = self.embed.panel();
            kernel::unpack(&file.bytes(&self.embed)[t as usize / 4 * size..][..size], t as usize % 4, self.embed.bits, x);
        }
        let turn = |x: &mut [f32], pos: usize, turns: &[f32]| {
            let (a, b) = x.split_at_mut(each / 2);
            for ((a, b), sc) in a.iter_mut().zip(b).zip(turns[pos * each..][..each].chunks_exact(2)) {
                (*a, *b) = (*a * sc[1] - *b * sc[0], *b * sc[1] + *a * sc[0]);
            }
        };
        for (i, l) in self.layers.iter().enumerate() {
            if stop.load(Relaxed) { return Ok(false); }
            self.y[..n * dim].copy_from_slice(&self.x[..n * dim]);
            for y in self.y[..n * dim].chunks_exact_mut(dim) { normalize(y, &l.before, self.eps); }
            for (m, out) in [(&l.q, &mut self.q), (&l.k, &mut self.k), (&l.v, &mut self.v)] { times(pool, isa, file, &m.t, &m.bias, ints, &self.y, n, out); }
            for (t, q) in self.q[..n * heads * each].chunks_exact_mut(heads * each).enumerate() {
                for q in q.chunks_exact_mut(each) {
                    if let Some((by, _)) = &l.norms { normalize(q, by, self.eps); }
                    turn(q, start + t, &self.turns);
                }
            }
            let own = i * groups * limit * each;
            for t in 0..n {
                for g in 0..groups {
                    let (from, to) = ((t * groups + g) * each, own + (g * limit + start + t) * each);
                    let k = &mut self.k[from..from + each];
                    if let Some((_, by)) = &l.norms { normalize(k, by, self.eps); }
                    turn(k, start + t, &self.turns);
                    self.keys[to..to + each].copy_from_slice(k);
                    self.values[to..to + each].copy_from_slice(&self.v[from..from + each]);
                }
            }
            let (q, keys, values, a, scale) = (&self.q, &self.keys[own..], &self.values[own..], Shared::of(&mut self.a), 1.0 / (each as f32).sqrt());
            pool.run(heads, &|h| {
                let mut w = vec![0.0f32; start + n];
                let past = h * groups / heads * limit * each;
                for t in 0..n {
                    let at = (t * heads + h) * each;
                    let (q, w) = (&q[at..at + each], &mut w[..start + t + 1]);
                    for (w, k) in w.iter_mut().zip(keys[past..].chunks_exact(each)) { *w = dot(q, k) * scale; }
                    let top = w.iter().fold(f32::MIN, |a, &b| if b > a { b } else { a });
                    for w in w.iter_mut() { *w = kernel::exp(*w - top); }
                    let sum = 1.0 / w.iter().sum::<f32>();
                    let out = unsafe { a.part(at, each) };
                    out.fill(0.0);
                    for (w, v) in w.iter().zip(values[past..].chunks_exact(each)) { if *w > 1e-9 { add_times(out, v, w * sum); } }
                }
            });
            times(pool, isa, file, &l.o.t, &l.o.bias, ints, &self.a, n, &mut self.y);
            for (x, y) in self.x[..n * dim].iter_mut().zip(&self.y) { *x += y; }
            if stop.load(Relaxed) { return Ok(false); }
            self.y[..n * dim].copy_from_slice(&self.x[..n * dim]);
            for y in self.y[..n * dim].chunks_exact_mut(dim) { normalize(y, &l.after, self.eps); }
            times(pool, isa, file, &l.gate.t, &l.gate.bias, ints, &self.y, n, &mut self.g);
            times(pool, isa, file, &l.up.t, &l.up.bias, ints, &self.y, n, &mut self.u);
            let wide = l.gate.t.rows * n;
            for (g, u) in self.g[..wide].iter_mut().zip(&self.u) { *g *= u / (1.0 + kernel::exp(-*g)); }
            times(pool, isa, file, &l.down.t, &l.down.bias, ints, &self.g, n, &mut self.y);
            for (x, y) in self.x[..n * dim].iter_mut().zip(&self.y) { *x += y; }
        }
        if want {
            let x = &mut self.x[(n - 1) * dim..n * dim];
            normalize(x, &self.norm, self.eps);
            times(pool, isa, file, &self.head, &[], ints, x, 1, &mut self.logits);
        }
        self.len += n;
        Ok(true)
    }

    /// Forgets all but the first ``len`` tokens.
    pub fn keep(&mut self, len: usize) { self.len = self.len.min(len); }
}

/// How fast each pair of numbers turns from one position to the next.
fn frequencies(each: usize, theta: f64, rope: &Value) -> Result<Vec<f64>> {
    let plain = (0..each / 2).map(|i| theta.powf(-2.0 * i as f64 / each as f64));
    let num = |k: &str| rope[k].as_f64().ok_or_else(|| format!("rope_scaling gives no {k}"));
    let kind = rope["rope_type"].as_str().or(rope["type"].as_str()).unwrap_or("default");
    Ok(match kind {
        "default" => plain.collect(),
        "linear" => { let by = num("factor")?; plain.map(|f| f / by).collect() }
        "llama3" => {
            let (by, low, high, old) = (num("factor")?, num("low_freq_factor")?, num("high_freq_factor")?, num("original_max_position_embeddings")?);
            plain.map(|f| {
                let turns = old * f / std::f64::consts::TAU;  // within the length it was first trained for
                if turns >= high { f } else if turns <= low { f / by } else { let s = (turns - low) / (high - low); (1.0 - s) * f / by + s * f }
            }).collect()
        }
        k => return fail(format!("positions of type {k:?} are not supported yet")),
    })
}
