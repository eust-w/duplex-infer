//! A plain backend in double precision, which other backends are checked against. Not fast.
use std::path::Path;

use crate::backend::{Backend, Row, Token};
use crate::config::{Error, Family, ModelConfig};
use crate::sampling::{self, Ask, Choice};
use crate::weights::{self, Kind, Weights};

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
        let some = |rows: &[f64]| -> Vec<f64> { rows.chunks_exact(self.cols).map(|row| dot(row, x)).collect() };
        if self.data.len() < 1 << 20 {
            return some(&self.data);
        }
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let share = (self.data.len() / self.cols).div_ceil(cores) * self.cols;
        std::thread::scope(|scope| {
            let parts: Vec<_> = self.data.chunks(share).map(|rows| scope.spawn(move || some(rows))).collect();
            parts.into_iter().flat_map(|p| p.join().expect("multiplying does not panic")).collect()
        })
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
    /// How likely each token was after each row of the last step that wanted an answer.
    pub scores: Vec<Vec<f64>>,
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

fn numbers(w: &Weights, name: &str, expected: usize) -> Result<Option<Vec<f64>>, Error> {
    let Some((kind, bytes)) = w.find(name, expected)? else { return Ok(None) };
    Ok(Some(match kind {
        Kind::F64 => bytes.as_chunks().0.iter().map(|b| f64::from_le_bytes(*b)).collect(),
        Kind::F32 => bytes.as_chunks().0.iter().map(|b| f64::from(f32::from_le_bytes(*b))).collect(),
        Kind::BF16 => {
            bytes.as_chunks().0.iter().map(|b| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))).collect()
        }
        Kind::F16 => bytes.as_chunks().0.iter().map(|b| half(u16::from_le_bytes(*b))).collect(),
    }))
}

impl Reference {
    pub fn load(dir: &Path, cfg: ModelConfig, blocks: usize, block_size: usize) -> Result<Self, Error> {
        let maps = weights::files(dir)?;
        let w = Weights::read(&maps)?;
        let get = |name: &str, n| numbers(&w, name, n)?.ok_or_else(|| Error::Missing(name.into()));
        let matrix = |name: &str, rows: usize, cols: usize| -> Result<Matrix, Error> {
            Ok(Matrix { data: get(&format!("{name}.weight"), rows * cols)?, cols })
        };
        let (hidden, wide, dim) = (cfg.hidden_size, cfg.intermediate_size, cfg.head_dim);
        let layer = |i: usize| -> Result<Layer, Error> {
            let p = format!("model.layers.{i}");
            let linear = |name: &str, heads: usize| -> Result<Linear, Error> {
                let name = format!("{p}.self_attn.{name}_proj");
                let bias = numbers(&w, &format!("{name}.bias"), heads * dim)?;
                Ok(Linear { weight: matrix(&name, heads * dim, hidden)?, bias })
            };
            let norm = |name: &str, n: usize| get(&format!("{p}.{name}norm.weight"), n);
            let cache = || vec![0.0; blocks * block_size * cfg.kv_heads * dim];
            Ok(Layer {
                norms: [norm("input_layer", hidden)?, norm("post_attention_layer", hidden)?],
                qkv: [linear("q", cfg.heads)?, linear("k", cfg.kv_heads)?, linear("v", cfg.kv_heads)?],
                qk_norms: match cfg.family {
                    Family::Qwen3 => Some([norm("self_attn.q_", dim)?, norm("self_attn.k_", dim)?]),
                    Family::Qwen2 | Family::Llama => None,
                },
                o: matrix(&format!("{p}.self_attn.o_proj"), hidden, cfg.heads * dim)?,
                gate: matrix(&format!("{p}.mlp.gate_proj"), wide, hidden)?,
                up: matrix(&format!("{p}.mlp.up_proj"), wide, hidden)?,
                down: matrix(&format!("{p}.mlp.down_proj"), hidden, wide)?,
                cache: [cache(), cache()],
            })
        };
        Ok(Self {
            block_size,
            frequencies: cfg.frequencies(),
            embed: matrix("model.embed_tokens", cfg.vocab_size, hidden)?,
            layers: (0..cfg.layers).map(layer).collect::<Result<_, _>>()?,
            norm: get("model.norm.weight", hidden)?,
            scores: Vec::new(),
            head: if cfg.tie_embeddings { None } else { Some(matrix("lm_head", cfg.vocab_size, hidden)?) },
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

    fn choose(&mut self, x: &[f64], ask: &Ask) -> Choice {
        let logits = self.head.as_ref().unwrap_or(&self.embed).times(&rms_norm(x, &self.norm, self.cfg.rms_eps));
        let choice = if ask.is_plain() {
            // The first of those that are equally likely.
            let best = logits.iter().enumerate().reduce(|a, b| if b.1 > a.1 { b } else { a });
            best.map_or(0, |(i, _)| i as u32).into()
        } else {
            sampling::choose(&logits.iter().map(|x| *x as f32).collect::<Vec<_>>(), ask)
        };
        self.scores.push(logits);
        choice
    }
}

impl Backend for Reference {
    type Step = Vec<Choice>;

    fn start(&mut self, batch: &[Row], before: Option<&Vec<Choice>>) -> Vec<Choice> {
        let mut chosen = Vec::new();
        self.scores.clear();
        for row in batch {
            let mut x = Vec::new();
            for (i, &token) in row.tokens.iter().enumerate() {
                let token = match token {
                    Token::Known(t) => t,
                    Token::Coming(nth) => before.expect("only a step under way has tokens to come")[nth].token,
                };
                x = self.token(token, row.start + i, &row.blocks);
            }
            if let Some(ask) = &row.answer {
                chosen.push(self.choose(&x, ask));
            }
        }
        chosen
    }

    fn finish(&mut self, step: Vec<Choice>) -> Vec<Choice> {
        step
    }
}
