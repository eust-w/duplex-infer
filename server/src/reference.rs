//! A plain backend in double precision, which other backends are checked against. Not fast.
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use crate::backend::{Backend, Row, Token};
use crate::config::{Error, Family, ModelConfig};

/// Rows of numbers.
struct Matrix {
    data: Vec<f64>,
    cols: usize,
}

impl Matrix {
    fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..][..self.cols]
    }

    fn times(&self, x: &[f64]) -> Vec<f64> {
        self.data.chunks_exact(self.cols).map(|row| dot(row, x)).collect()
    }
}

/// A matrix that may have something added to what comes out.
struct Linear {
    weight: Matrix,
    bias: Option<Vec<f64>>,
}

impl Linear {
    fn times(&self, x: &[f64]) -> Vec<f64> {
        let mut out = self.weight.times(x);
        if let Some(bias) = &self.bias {
            add(&mut out, bias);
        }
        out
    }
}

struct Layer {
    norms: [Vec<f64>; 2],
    qkv: [Linear; 3],
    qk_norms: Option<[Vec<f64>; 2]>,
    o: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    /// Keys and values, by block and place in it.
    cache: [Vec<f64>; 2],
}

pub struct Reference {
    cfg: ModelConfig,
    block_size: usize,
    frequencies: Vec<f32>,
    embed: Matrix,
    layers: Vec<Layer>,
    norm: Vec<f64>,
    /// None if the embeddings serve as such.
    head: Option<Matrix>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn add(x: &mut [f64], y: &[f64]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

fn rms_norm(x: &[f64], weight: &[f64], eps: f64) -> Vec<f64> {
    let scale = 1.0 / (dot(x, x) / x.len() as f64 + eps).sqrt();
    x.iter().zip(weight).map(|(x, w)| x * scale * w).collect()
}

fn half(bits: u16) -> f64 {
    let (sign, exponent, rest) = (if bits >> 15 == 1 { -1.0 } else { 1.0 }, i32::from(bits >> 10 & 31), f64::from(bits & 1023));
    sign * match exponent {
        0 => rest * 2f64.powi(-24),
        31 if rest == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1.0 + rest / 1024.0) * 2f64.powi(e - 15),
    }
}

/// The tensors of a model, from all its files.
struct Weights<'a>(Vec<SafeTensors<'a>>);

impl Weights<'_> {
    fn find(&self, name: &str, expected: usize) -> Result<Option<Vec<f64>>, Error> {
        let Some(t) = self.0.iter().find_map(|f| f.tensor(name).ok()) else { return Ok(None) };
        let bytes = t.data();
        let data: Vec<f64> = match t.dtype() {
            Dtype::F64 => bytes.as_chunks().0.iter().map(|b| f64::from_le_bytes(*b)).collect(),
            Dtype::F32 => bytes.as_chunks().0.iter().map(|b| f64::from(f32::from_le_bytes(*b))).collect(),
            Dtype::BF16 => {
                bytes.as_chunks().0.iter().map(|b| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))).collect()
            }
            Dtype::F16 => bytes.as_chunks().0.iter().map(|b| half(u16::from_le_bytes(*b))).collect(),
            other => return Err(Error::Unsupported(format!("{name} of type {other:?}"))),
        };
        if data.len() != expected {
            return Err(Error::Shape { name: name.into(), found: data.len(), expected });
        }
        Ok(Some(data))
    }

    fn get(&self, name: &str, expected: usize) -> Result<Vec<f64>, Error> {
        self.find(name, expected)?.ok_or_else(|| Error::Missing(name.into()))
    }

    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix, Error> {
        Ok(Matrix { data: self.get(&format!("{name}.weight"), rows * cols)?, cols })
    }
}

fn files(dir: &Path) -> Result<Vec<Mmap>, Error> {
    let failed = |e| Error::Io(dir.display().to_string(), e);
    let entries = std::fs::read_dir(dir).map_err(failed)?;
    let mut paths: Vec<PathBuf> = entries.map(|e| e.map(|e| e.path())).collect::<Result<_, _>>().map_err(failed)?;
    paths.retain(|p| p.extension().is_some_and(|e| e == "safetensors"));
    if paths.is_empty() {
        return Err(Error::Missing(format!("in any .safetensors file in {}", dir.display())));
    }
    let open = |path: PathBuf| {
        let file = std::fs::File::open(path)?;
        // SAFETY: a checkpoint is not written to while a model is loaded from it, which is all the map is used for.
        unsafe { Mmap::map(&file) }
    };
    paths.into_iter().map(open).collect::<Result<_, _>>().map_err(failed)
}

impl Reference {
    pub fn load(dir: &Path, cfg: ModelConfig, blocks: usize, block_size: usize) -> Result<Self, Error> {
        let maps = files(dir)?;
        let w = Weights(maps.iter().map(|m| SafeTensors::deserialize(m)).collect::<Result<_, _>>()?);
        let (hidden, wide, dim) = (cfg.hidden_size, cfg.intermediate_size, cfg.head_dim);
        let layer = |i: usize| -> Result<Layer, Error> {
            let p = format!("model.layers.{i}");
            let linear = |name: &str, heads: usize| -> Result<Linear, Error> {
                let name = format!("{p}.self_attn.{name}_proj");
                let bias = w.find(&format!("{name}.bias"), heads * dim)?;
                Ok(Linear { weight: w.matrix(&name, heads * dim, hidden)?, bias })
            };
            let norm = |name: &str, n: usize| w.get(&format!("{p}.{name}norm.weight"), n);
            let cache = || vec![0.0; blocks * block_size * cfg.kv_heads * dim];
            Ok(Layer {
                norms: [norm("input_layer", hidden)?, norm("post_attention_layer", hidden)?],
                qkv: [linear("q", cfg.heads)?, linear("k", cfg.kv_heads)?, linear("v", cfg.kv_heads)?],
                qk_norms: match cfg.family {
                    Family::Qwen3 => Some([norm("self_attn.q_", dim)?, norm("self_attn.k_", dim)?]),
                    Family::Qwen2 | Family::Llama => None,
                },
                o: w.matrix(&format!("{p}.self_attn.o_proj"), hidden, cfg.heads * dim)?,
                gate: w.matrix(&format!("{p}.mlp.gate_proj"), wide, hidden)?,
                up: w.matrix(&format!("{p}.mlp.up_proj"), wide, hidden)?,
                down: w.matrix(&format!("{p}.mlp.down_proj"), hidden, wide)?,
                cache: [cache(), cache()],
            })
        };
        Ok(Self {
            block_size,
            frequencies: cfg.frequencies(),
            embed: w.matrix("model.embed_tokens", cfg.vocab_size, hidden)?,
            layers: (0..cfg.layers).map(layer).collect::<Result<_, _>>()?,
            norm: w.get("model.norm.weight", hidden)?,
            head: if cfg.tie_embeddings { None } else { Some(w.matrix("lm_head", cfg.vocab_size, hidden)?) },
            cfg,
        })
    }

    /// Computes one token, stores its keys, and returns its hidden state.
    fn token(&mut self, token: u32, pos: usize, blocks: &[u32]) -> Vec<f64> {
        let (cfg, size) = (&self.cfg, self.block_size);
        let (dim, eps, shared) = (cfg.head_dim, cfg.rms_eps, cfg.heads / cfg.kv_heads);
        let turns: Vec<(f64, f64)> =
            self.frequencies.iter().map(|f| pos as f32 * f).map(|a| (a.cos().into(), a.sin().into())).collect();
        let slot = |pos: usize| (blocks[pos / size] as usize * size + pos % size) * cfg.kv_heads * dim;
        let mut x = self.embed.row(token as usize).to_vec();
        for layer in &mut self.layers {
            let h = rms_norm(&x, &layer.norms[0], eps);
            let [mut q, mut k, v] = layer.qkv.each_ref().map(|m| m.times(&h));
            for (part, i) in [(&mut q, 0), (&mut k, 1)] {
                for head in part.chunks_exact_mut(dim) {
                    if let Some(norms) = &layer.qk_norms {
                        head.copy_from_slice(&rms_norm(head, &norms[i], eps));
                    }
                    let (a, b) = head.split_at_mut(dim / 2);
                    for ((a, b), (cos, sin)) in a.iter_mut().zip(b).zip(&turns) {
                        (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
                    }
                }
            }
            for (cache, new) in layer.cache.iter_mut().zip([&k, &v]) {
                cache[slot(pos)..][..new.len()].copy_from_slice(new);
            }
            let [keys, values] = &layer.cache;
            let mut seen = vec![0.0; cfg.heads * dim];
            for (i, (q, out)) in q.chunks_exact(dim).zip(seen.chunks_exact_mut(dim)).enumerate() {
                let at = |p: usize| slot(p) + i / shared * dim;
                let scores: Vec<f64> = (0..=pos).map(|p| dot(q, &keys[at(p)..][..dim]) / (dim as f64).sqrt()).collect();
                let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = scores.iter().map(|s| (s - best).exp()).sum();
                for (p, s) in scores.iter().enumerate() {
                    let share = (s - best).exp() / total;
                    out.iter_mut().zip(&values[at(p)..][..dim]).for_each(|(o, v)| *o += share * v);
                }
            }
            add(&mut x, &layer.o.times(&seen));
            let h = rms_norm(&x, &layer.norms[1], eps);
            let mut wide = layer.gate.times(&h);
            wide.iter_mut().zip(layer.up.times(&h)).for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u);
            add(&mut x, &layer.down.times(&wide));
        }
        x
    }

    fn choose(&self, x: &[f64]) -> u32 {
        let logits = self.head.as_ref().unwrap_or(&self.embed).times(&rms_norm(x, &self.norm, self.cfg.rms_eps));
        // The first of those that are equally likely.
        let best = logits.iter().enumerate().reduce(|a, b| if b.1 > a.1 { b } else { a });
        best.map_or(0, |(i, _)| i as u32)
    }
}

impl Backend for Reference {
    type Step = Vec<u32>;

    fn start(&mut self, batch: &[Row], before: Option<&Vec<u32>>) -> Vec<u32> {
        let mut chosen = Vec::new();
        for row in batch {
            let mut x = Vec::new();
            for (i, &token) in row.tokens.iter().enumerate() {
                let token = match token {
                    Token::Known(t) => t,
                    Token::Coming(nth) => before.expect("only a step under way has tokens to come")[nth],
                };
                x = self.token(token, row.start + i, &row.blocks);
            }
            if row.answer {
                chosen.push(self.choose(&x));
            }
        }
        chosen
    }

    fn finish(&mut self, step: Vec<u32>) -> Vec<u32> {
        step
    }
}
