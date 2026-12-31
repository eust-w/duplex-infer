//! A backend that computes on one NVIDIA GPU, in bfloat16, with the kernels in kernels.cu and cuBLAS.
use std::collections::HashMap;
use std::path::Path;

use crate::backend::{Backend, Row, Token};
use crate::config::{self, Family, ModelConfig};
use crate::cuda::{self, Gpu, Kernel, Mark, Memory, Pinned, Recording, Rows};
use crate::engine::Config;
use crate::sampling::{Ask, Choice, Likely, score};
use crate::weights::{self, Kind, Weights};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Cuda(#[from] cuda::Error),
    #[error(transparent)]
    Model(#[from] config::Error),
}

/// Steps that may be under way or being prepared at once.
const STEPS: usize = 3;
/// Tokens whose MLP is computed at once, as that takes much memory.
const SLICE: usize = 4096;
/// Bytes of weights uploaded at once.
const PIECE: usize = 1 << 28;
/// Queries in the tiles of the two attention kernels.
const FEW: usize = 16;
const MANY: usize = 64;
/// The most tokens in a step that is recorded, to be queued at once from then on. Larger ones take so long that it does not matter.
const RECORDED: usize = 256;
/// How many recordings to keep.
const RECORDINGS: usize = 64;
/// Scores that a block looks at to choose a token.
const SPAN: usize = 8192;
/// Bytes that the kernels need to choose for one row: ``Work`` there.
const WORK: usize = (4 << 16) + (4 << 11) + (2 << 16) + 512;
/// Into how many blocks to cut the attention of a step, if it would be fewer. Several times what a large GPU has cores (108).
const CUTS: usize = 128;

struct Kernels {
    begin: Kernel,
    add_norm: Kernel,
    place: Kernel,
    few: Kernel,
    many: Kernel,
    merge: Kernel,
    gate: Kernel,
    pick: Kernel,
    choose: Kernel,
    adjust: Kernel,
    tally: Kernel,
    draw: Kernel,
    near: Kernel,
    find: Kernel,
    leading: Kernel,
    weigh: Kernel,
    recall: Kernel,
}

struct Layer {
    norms: [Memory; 2],
    qkv: Memory,
    bias: Option<Memory>,
    qk_norms: Option<[Memory; 2]>,
    o: Memory,
    /// The gate, and next to it what is gated.
    wide: Memory,
    down: Memory,
    keys: Memory,
    values: Memory,
}

/// What a step reads and writes in host memory. It has to stay until the step is over.
struct Slot {
    words: Pinned<i32>,
    answers: Pinned<u64>,
    /// How to choose: two of these for each row that leaves it to chance, then one for each score to change.
    asks: Pinned<[u32; 4]>,
    /// How likely tokens were, for those who want to know. See the kernel ``leading``.
    told: Pinned<u64>,
    done: Mark,
}

/// Room for what is computed on the way.
struct Scratch {
    x: Memory,
    h: Memory,
    y: Memory,
    qkv: Memory,
    seen: Memory,
    wide: Memory,
    gated: Memory,
    part: Memory,
    scale: Memory,
    logits: Memory,
    // These grow when there is a need, for which everybody has to wait: what was asked for, room to choose, and what is told with a copy of the scores it is about.
    asks: Memory,
    works: Memory,
    told: Memory,
    kept: Memory,
}

pub struct Cuda {
    gpu: Gpu,
    cfg: ModelConfig,
    block_size: usize,
    kernels: Kernels,
    embed: Memory,
    layers: Vec<Layer>,
    norm: Memory,
    /// None if the embeddings serve as such.
    head: Option<Memory>,
    turns: Memory,
    slots: Vec<Slot>,
    next: usize,
    /// The inputs of a step.
    lists: Memory,
    /// What the last step chose: the tokens in the lower halves, inverted. See the kernel.
    chosen: Memory,
    /// How often there were steps of a size, when the last time was, and what they queue.
    recordings: HashMap<Size, (usize, usize, Option<Recording>)>,
    clock: usize,
    scratch: Scratch,
}

/// A step under way: which slot it has, and how many answers there will be.
pub struct Step {
    slot: usize,
    answers: usize,
    /// Of which answers to tell how likely they were, along with so many others.
    explained: Vec<(usize, usize)>,
}

/// Who computes which part of the attention of a step.
#[derive(Default)]
struct Plan {
    /// Row, tile, first key, the key after the last, and where to leave a partial result or -1.
    few: Vec<[i32; 5]>,
    many: Vec<[i32; 5]>,
    /// Row, tile, first partial result and how many.
    merges: Vec<[i32; 4]>,
    parts: usize,
}

impl Plan {
    /// For rows given as their first position and length.
    fn new(rows: &[(usize, usize)], shared: usize, kv_heads: usize) -> Self {
        let mut plan = Self::default();
        let mut tiles = Vec::new();
        for (row, &(start, n)) in rows.iter().enumerate() {
            let queries = n * shared;
            let size = if queries > 2 * FEW { MANY } else { FEW };
            for tile in 0..queries.div_ceil(size) {
                let to = start + ((tile + 1) * size - 1).min(queries - 1) / shared + 1;
                if size == MANY {
                    plan.many.push([row as i32, tile as i32, 0, to as i32, -1]);
                } else {
                    tiles.push((row, tile, to));
                }
            }
        }
        // Long sessions are cut so that the whole GPU has something to do.
        let most = CUTS.div_ceil(kv_heads);
        let keys: usize = tiles.iter().map(|t| t.2).sum();
        let longest = keys.div_ceil(most).next_multiple_of(64).max(256);
        for (row, tile, to) in tiles {
            // Rather pieces that are a bit longer than one with a few keys only.
            let pieces = (to * 4 / 5).div_ceil(longest).max(1);
            let each = to.div_ceil(pieces).next_multiple_of(64);
            let pieces = to.div_ceil(each);
            if pieces == 1 {
                plan.few.push([row as i32, tile as i32, 0, to as i32, -1]);
                continue;
            }
            plan.merges.push([row as i32, tile as i32, plan.parts as i32, pieces as i32]);
            for i in 0..pieces {
                let (from, end) = (i * each, ((i + 1) * each).min(to));
                plan.few.push([row as i32, tile as i32, from as i32, end as i32, (plan.parts + i) as i32]);
            }
            plan.parts += pieces;
        }
        plan
    }

    /// The most partial results there can be: every tile that is cut has more keys than a whole piece.
    fn most_parts(kv_heads: usize) -> usize {
        2 * CUTS.div_ceil(kv_heads)
    }
}

/// Where weights come from.
enum Source<'a> {
    Files(Weights<'a>),
    /// Small random numbers, to measure speed without the weights of a model.
    Noise(Vec<u8>),
}

struct Loader<'a> {
    gpu: Gpu,
    source: Source<'a>,
    take: Kernel,
    piece: Memory,
}

impl Loader<'_> {
    /// Puts a tensor of [rows x cols] into `out`: as it is, or turned to be the columns from `at` on of a matrix that is `across` wide.
    /// Returns whether there is such a tensor.
    fn put(&self, name: &str, (rows, cols): (usize, usize), out: &Memory, turned: Option<(usize, usize)>) -> Result<bool, Error> {
        let (kind, bytes) = match &self.source {
            Source::Files(w) => match w.find(name, rows * cols)? {
                Some((kind, bytes)) => (kind, Some(bytes)),
                None => return Ok(false),
            },
            Source::Noise(_) => (Kind::BF16, None),
        };
        let (across, at) = turned.unwrap_or((0, 0));
        assert!(cols * if across == 0 { rows } else { across } * 2 <= out.size, "{name} does not fit");
        let row = cols * kind.size();
        let each = PIECE / row;
        for first in (0..rows).step_by(each) {
            let n = each.min(rows - first);
            self.piece.write(match (&self.source, bytes) {
                (Source::Noise(noise), _) => &noise[..n * row],
                (_, bytes) => &bytes.unwrap_or_default()[first * row..][..n * row],
            })?;
            let to = if across == 0 { out.at + (first * cols * 2) as u64 } else { out.at };
            let args = [self.piece.at, to, kind as u64, n as u64, cols as u64, across as u64, (at + first) as u64];
            self.gpu.launch(self.take, ((n * cols).div_ceil(1024), 1), 128, &args);
            self.gpu.synchronize()?;
        }
        Ok(true)
    }

    fn need(&self, name: &str, shape: (usize, usize), out: &Memory, turned: Option<(usize, usize)>) -> Result<(), Error> {
        if self.put(name, shape, out, turned)? { Ok(()) } else { Err(config::Error::Missing(name.into()).into()) }
    }

    fn vector(&self, name: &str, n: usize) -> Result<Memory, Error> {
        let out = self.gpu.alloc(n * 2)?;
        self.need(name, (1, n), &out, None)?;
        Ok(out)
    }

    /// Matrices, given by name and rows, that are applied to the same input, side by side: [cols x (all rows)]. cuBLAS is a bit faster
    /// with that than with [rows x cols], as they are released.
    fn beside(&self, names: &[(String, usize)], cols: usize) -> Result<Memory, Error> {
        let across = names.iter().map(|n| n.1).sum();
        let out = self.gpu.alloc(across * cols * 2)?;
        let mut at = 0;
        for (name, rows) in names {
            self.need(&format!("{name}.weight"), (*rows, cols), &out, Some((across, at)))?;
            at += rows;
        }
        Ok(out)
    }

    /// What is added to the outputs of such matrices, unless none of them has that.
    fn biases(&self, names: &[(String, usize)]) -> Result<Option<Memory>, Error> {
        let Source::Files(_) = &self.source else { return Ok(None) };
        let all: usize = names.iter().map(|n| n.1).sum();
        let out = self.gpu.alloc(all * 2)?;
        out.write(&vec![0; all * 2])?;
        let (mut at, mut any) = (0, false);
        for (name, n) in names {
            any |= self.put(&format!("{name}.bias"), (*n, 1), &out, Some((all, at)))?;
            at += n;
        }
        Ok(any.then_some(out))
    }
}

fn noise(size: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut number = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // Evenly between -0.03 and 0.03.
        let x = ((state >> 40) as f32 / (1 << 23) as f32 - 1.0) * 0.03;
        (x.to_bits() >> 16) as u16
    };
    (0..size / 2).flat_map(|_| number().to_le_bytes()).collect()
}

impl Cuda {
    /// Loads a model from its directory, or makes one up with its shape if `random`.
    pub fn load(dir: &Path, cfg: ModelConfig, engine: &Config, random: bool) -> Result<Self, Error> {
        let (hidden, wide, dim, kv) = (cfg.hidden_size, cfg.intermediate_size, cfg.head_dim, cfg.kv_heads);
        if hidden % 2 + wide % 2 + dim % 32 + cfg.heads % kv > 0 || dim > 256 {
            return Err(config::Error::Unsupported("a model with sizes this odd".into()).into());
        }
        let gpu = Gpu::new(0)?;
        let maps = if random { Vec::new() } else { weights::files(dir)? };
        let source = if random { Source::Noise(noise(PIECE)) } else { Source::Files(Weights::read(&maps)?) };
        let biased = match &source {
            Source::Files(w) => w.find("model.layers.0.self_attn.q_proj.bias", cfg.heads * dim)?.is_some(),
            Source::Noise(_) => false,
        };
        let normed = cfg.family == Family::Qwen3;
        let numbers = [
            ("HIDDEN", hidden),
            ("WIDE", wide),
            ("HEADS", cfg.heads),
            ("KV", kv),
            ("DIM", dim),
            ("SPAN", SPAN),
            ("BS", engine.block_size),
            ("BIASED", biased.into()),
            ("NORMED", normed.into()),
        ];
        let mut macros = numbers.map(|(name, n)| (name, n.to_string())).to_vec();
        macros.push(("EPS", format!("{:e}f", cfg.rms_eps)));
        let names = [
            c"take",
            c"begin",
            c"add_norm",
            c"place",
            c"attend_few",
            c"attend_many",
            c"merge",
            c"gate",
            c"pick",
            c"choose",
            c"adjust",
            c"tally",
            c"draw",
            c"near",
            c"find",
            c"leading",
            c"weigh",
            c"recall",
        ];
        let compiled = gpu.compile(include_str!("kernels.cu"), &macros, names)?;
        let [
            take,
            begin,
            add_norm,
            place,
            few,
            many,
            merge,
            gate,
            pick,
            choose,
            adjust,
            tally,
            draw,
            near,
            find,
            leading,
            weigh,
            recall,
        ] = compiled;
        let kernels = Kernels {
            begin,
            add_norm,
            place,
            few,
            many,
            merge,
            gate,
            pick,
            choose,
            adjust,
            tally,
            draw,
            near,
            find,
            leading,
            weigh,
            recall,
        };

        let loader = Loader { gpu: gpu.clone(), source, take, piece: gpu.alloc(PIECE)? };
        let cache = engine.num_blocks as usize * engine.block_size * kv * dim * 2;
        let layer = |i: usize| -> Result<Layer, Error> {
            let p = format!("model.layers.{i}");
            let qkv = [("q", cfg.heads), ("k", kv), ("v", kv)].map(|(n, heads)| (format!("{p}.self_attn.{n}_proj"), heads * dim));
            let mlp = ["gate", "up"].map(|n| (format!("{p}.mlp.{n}_proj"), wide));
            let norm = |name: &str, n| loader.vector(&format!("{p}.{name}norm.weight"), n);
            let bias = loader.biases(&qkv)?;
            if bias.is_some() != biased {
                return Err(config::Error::Unsupported("a bias in some layers only".into()).into());
            }
            Ok(Layer {
                norms: [norm("input_layer", hidden)?, norm("post_attention_layer", hidden)?],
                bias,
                qk_norms: if normed { Some([norm("self_attn.q_", dim)?, norm("self_attn.k_", dim)?]) } else { None },
                qkv: loader.beside(&qkv, hidden)?,
                o: loader.beside(&[(format!("{p}.self_attn.o_proj"), hidden)], cfg.heads * dim)?,
                wide: loader.beside(&mlp, hidden)?,
                down: loader.beside(&[(format!("{p}.mlp.down_proj"), hidden)], wide)?,
                keys: gpu.alloc(cache)?,
                values: gpu.alloc(cache)?,
            })
        };
        let layers = (0..cfg.layers).map(layer).collect::<Result<_, _>>()?;
        let table = |name: &str| -> Result<Memory, Error> {
            let out = gpu.alloc(cfg.vocab_size * hidden * 2)?;
            loader.need(name, (cfg.vocab_size, hidden), &out, None)?;
            Ok(out)
        };

        let speeds = cfg.frequencies();
        let angles = (0..engine.max_len).flat_map(|pos| speeds.iter().map(move |f| pos as f32 * f));
        let turned: Vec<u8> = angles.flat_map(|a| [a.cos(), a.sin()]).flat_map(f32::to_le_bytes).collect();
        let turns = gpu.alloc(turned.len())?;
        turns.write(&turned)?;

        // The most that the engine puts into one step.
        let tokens = engine.max_prefill.max(engine.prefill_budget).max(RECORDED) + engine.max_batch;
        let (rows, shared, parts) = (round(2 * engine.max_batch), cfg.heads / kv, Plan::most_parts(kv));
        let tiles = round((tokens * shared).div_ceil(FEW) + rows + parts);
        let words = tokens * 3 + rows * (5 + engine.max_len.div_ceil(engine.block_size)) + tiles * 9;
        let slot = |_| -> Result<Slot, Error> {
            Ok(Slot {
                words: gpu.pinned(words)?,
                answers: gpu.pinned(rows)?,
                asks: gpu.pinned(1 << 12)?,
                told: gpu.pinned(0)?,
                done: gpu.mark()?,
            })
        };
        let some = tokens.min(SLICE);
        let scratch = Scratch {
            x: gpu.alloc(tokens * hidden * 2)?,
            h: gpu.alloc(tokens * hidden * 2)?,
            y: gpu.alloc(tokens * hidden * 2)?,
            qkv: gpu.alloc(tokens * (cfg.heads + 2 * kv) * dim * 2)?,
            seen: gpu.alloc(tokens * cfg.heads * dim * 2)?,
            wide: gpu.alloc(some * 2 * wide * 2)?,
            gated: gpu.alloc(some * wide * 2)?,
            part: gpu.alloc(parts * kv * FEW * dim * 4)?,
            scale: gpu.alloc(parts * kv * FEW * 8)?,
            logits: gpu.alloc(rows * cfg.vocab_size.next_multiple_of(2) * 2)?,
            asks: gpu.alloc(1 << 16)?,
            works: gpu.alloc(engine.max_batch.next_power_of_two() * WORK)?,
            told: gpu.alloc(0)?,
            kept: gpu.alloc(0)?,
        };
        scratch.works.write(&vec![0; scratch.works.size])?;
        let mut new = Self {
            block_size: engine.block_size,
            kernels,
            embed: table("model.embed_tokens.weight")?,
            norm: loader.vector("model.norm.weight", hidden)?,
            head: if cfg.tie_embeddings { None } else { Some(table("lm_head.weight")?) },
            layers,
            turns,
            slots: (0..STEPS).map(slot).collect::<Result<_, _>>()?,
            next: 0,
            lists: gpu.alloc(words * 4)?,
            chosen: gpu.alloc(rows * 8)?,
            recordings: HashMap::new(),
            clock: 0,
            scratch,
            gpu,
            cfg,
        };
        new.warm_up(engine)?;
        Ok(new)
    }

    /// Computes steps of some sizes, as cuBLAS takes a while to get ready for each. No session has keys yet that this could harm.
    fn warm_up(&mut self, engine: &Config) -> Result<(), Error> {
        let most = engine.max_len.min(engine.num_blocks as usize * engine.block_size).min(engine.prefill_budget);
        for tokens in [1, 16, 64, 128, 256, 512, 1024, 2048, 4096].into_iter().filter(|n| *n <= most) {
            let blocks = (0..tokens.div_ceil(engine.block_size) as u32).collect();
            let row = Row { tokens: vec![Token::Known(0); tokens], start: 0, blocks, answer: Some(Ask::default()) };
            let step = self.start(&[row], None);
            self.finish(step);
        }
        self.synchronize()
    }

    /// How much memory a block of keys and values takes.
    pub fn block_bytes(cfg: &ModelConfig, block_size: usize) -> usize {
        block_size * cfg.kv_heads * cfg.head_dim * 4 * cfg.layers
    }

    /// How likely each token was after each of the first `n` rows of the last step that wanted an answer.
    pub fn scores(&self, n: usize) -> Result<Vec<Vec<f32>>, Error> {
        let pitch = self.cfg.vocab_size.next_multiple_of(2) * 2;
        let mut bytes = vec![0; n * pitch];
        self.gpu.synchronize()?;
        self.scratch.logits.read(&mut bytes)?;
        let number = |b: &[u8; 2]| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
        let row = |r: &[u8]| r.as_chunks().0[..self.cfg.vocab_size].iter().map(number).collect();
        Ok(bytes.chunks_exact(pitch).map(row).collect())
    }

    /// Waits until nothing is under way.
    pub fn synchronize(&self) -> Result<(), Error> {
        Ok(self.gpu.synchronize()?)
    }

    /// Queues all the work of a step of that size, whose lists have been written to where `at` tells.
    fn queue(&self, size: &Size, at: &Lists) {
        let (gpu, k, s, cfg) = (&self.gpu, &self.kernels, &self.scratch, &self.cfg);
        let (hidden, wide, kv, dim) = (cfg.hidden_size, cfg.intermediate_size, cfg.kv_heads, cfg.head_dim);
        let (heads, all) = (cfg.heads * dim, (cfg.heads + 2 * kv) * dim);
        let (each, flat) = ((size.tokens, 1), |x: &Memory, cols| Rows(x.at, cols));
        let norm = |i: usize| self.layers.get(i).map_or(&self.norm, |l| &l.norms[0]).at;
        gpu.launch(k.begin, each, 128, &[at.tokens, self.chosen.at, self.embed.at, norm(0), s.x.at, s.h.at]);
        for (i, l) in self.layers.iter().enumerate() {
            gpu.multiply((size.tokens, hidden, all), flat(&s.h, hidden), l.qkv.at, false, flat(&s.qkv, all));
            let bias = l.bias.as_ref().map_or(0, |b| b.at);
            let [q, key] = l.qk_norms.as_ref().map_or([0; 2], |n| n.each_ref().map(|n| n.at));
            let half = dim / 2;
            let args = [s.qkv.at, bias, q, key, self.turns.at, at.pos, at.slots, l.keys.at, l.values.at];
            gpu.launch(k.place, each, 128 / half * half, &args);
            for (kernel, items, list) in [(k.many, size.many, at.many), (k.few, size.few, at.few)] {
                let args = [s.qkv.at, l.keys.at, l.values.at, at.rows, at.blocks, list, s.seen.at, s.part.at, s.scale.at];
                gpu.launch(kernel, (items, kv), 128, &args);
            }
            let args = [at.rows, at.merges, s.part.at, s.scale.at, s.seen.at, FEW as u64];
            gpu.launch(k.merge, (size.merges, kv), 128, &args);
            gpu.multiply((size.tokens, heads, hidden), flat(&s.seen, heads), l.o.at, false, flat(&s.y, hidden));
            gpu.launch(k.add_norm, each, 128, &[s.x.at, s.y.at, l.norms[1].at, s.h.at]);
            for first in (0..size.tokens).step_by(SLICE) {
                let n = SLICE.min(size.tokens - first);
                let part = |x: &Memory| Rows(x.at + (first * hidden * 2) as u64, hidden);
                gpu.multiply((n, hidden, 2 * wide), part(&s.h), l.wide.at, false, flat(&s.wide, 2 * wide));
                let pairs = n * wide / 2;
                gpu.launch(k.gate, (pairs.div_ceil(2048), 1), 128, &[s.wide.at, s.gated.at, pairs as u64]);
                gpu.multiply((n, wide, hidden), flat(&s.gated, wide), l.down.at, false, part(&s.y));
            }
            gpu.launch(k.add_norm, each, 128, &[s.x.at, s.y.at, norm(i + 1), s.h.at]);
        }
        if size.answers > 0 {
            let (vocab, pitch) = (cfg.vocab_size, cfg.vocab_size.next_multiple_of(2));
            gpu.launch(k.pick, (size.answers, 1), 128, &[s.h.at, at.picks, s.y.at, self.chosen.at]);
            let head = self.head.as_ref().unwrap_or(&self.embed);
            gpu.multiply((size.answers, hidden, vocab), flat(&s.y, hidden), head.at, true, flat(&s.logits, pitch));
            let args = [s.logits.at, self.chosen.at, vocab as u64, pitch as u64];
            gpu.launch(k.choose, (pitch.div_ceil(SPAN), size.answers), 128, &args);
        }
    }

    /// Queues what some of the answers of a step want beyond the likeliest token. Returns those to explain later.
    fn choose(&mut self, slot: usize, asks: &[&Ask]) -> Result<Vec<(usize, usize)>, Error> {
        let (size, pitch) = (self.cfg.vocab_size, self.cfg.vocab_size.next_multiple_of(2));
        let spans = pitch.div_ceil(SPAN);
        let mut list = Vec::new();
        for (row, c) in asks.iter().enumerate().filter_map(|(row, a)| Some((row, a.chance?))) {
            let lot = c.lot.to_bits();
            list.push([row as u32, c.top_k, c.temperature.to_bits(), c.top_p.to_bits()]);
            list.push([c.min_p.to_bits(), 0, lot as u32, (lot >> 32) as u32]);
        }
        let chances = list.len() / 2;
        let explained: Vec<_> = asks.iter().enumerate().filter_map(|(row, a)| Some((row, a.logprobs?))).collect();
        list.extend(explained.iter().flat_map(|(row, _)| [[*row as u32, 0, 0, 0], [0; 4]]));
        let before = list.len();
        for (row, a) in asks.iter().enumerate() {
            list.extend(a.changes.iter().map(|c| [row as u32, c.token, c.divide.to_bits(), c.less.to_bits()]));
        }
        let changes = list.len() - before;
        let most = explained.iter().map(|e| e.1).max().unwrap_or(0);
        let wide = 2 + spans * most;

        let (gpu, k, s, slot) = (&self.gpu, &self.kernels, &mut self.scratch, &mut self.slots[slot]);
        let grow = |memory: &mut Memory, size: usize, clear: bool| -> Result<(), Error> {
            if memory.size < size {
                *memory = gpu.alloc(size)?;
                if clear {
                    memory.write(&vec![0; size])?;
                }
            }
            Ok(())
        };
        if slot.asks.len() < list.len() {
            slot.asks = gpu.pinned(list.len().next_power_of_two())?;
        }
        if slot.told.len() < explained.len() * wide {
            slot.told = gpu.pinned(explained.len().next_power_of_two() * wide)?;
        }
        grow(&mut s.asks, list.len().next_power_of_two() * 16, false)?;
        grow(&mut s.works, chances.max(explained.len()).next_power_of_two() * WORK, true)?;
        if !explained.is_empty() {
            let rows = explained.len().next_power_of_two();
            grow(&mut s.told, rows * wide * 8, false)?;
            grow(&mut s.kept, rows * pitch * 2, false)?;
        }
        slot.asks[..list.len()].copy_from_slice(&list);
        s.asks.write_later(&slot.asks, list.len());

        let (logits, best, asked, works) = (s.logits.at, self.chosen.at, s.asks.at, s.works.at);
        let (size, pitch, wide) = (size as u64, pitch as u64, wide as u64);
        let (rows, all) = (asked + chances as u64 * 32, asked + before as u64 * 16);
        if !explained.is_empty() {
            let args = [logits, rows, s.kept.at, s.told.at, wide, most as u64, size, pitch];
            gpu.launch(k.leading, (spans, explained.len()), 128, &args);
            gpu.launch(k.tally, (spans, explained.len()), 128, &[logits, rows, works, size, pitch]);
            gpu.launch(k.weigh, (explained.len(), 1), 128, &[works, s.told.at, wide]);
        }
        if changes > 0 {
            gpu.launch(k.adjust, (changes.div_ceil(128), 1), 128, &[logits, all, best, changes as u64, size, pitch]);
            gpu.launch(k.choose, (spans, asks.len()), 128, &[logits, best, size, pitch]);
        }
        gpu.launch(k.tally, (spans, chances), 128, &[logits, asked, works, size, pitch]);
        gpu.launch(k.draw, (chances, 1), 128, &[asked, works]);
        gpu.launch(k.near, (spans, chances), 128, &[logits, asked, works, size, pitch]);
        gpu.launch(k.find, (spans, chances), 128, &[logits, asked, works, best, size, pitch]);
        if !explained.is_empty() {
            gpu.launch(k.recall, (explained.len(), 1), 1, &[s.kept.at, rows, best, s.told.at, wide, pitch]);
            s.told.read_later(0, explained.len() * wide as usize, &slot.told, 0);
        }
        Ok(explained)
    }

    /// Queues a step, as a recording if there were some of that size before.
    fn compute(&mut self, size: Size, at: &Lists) -> Result<(), Error> {
        if size.tokens > RECORDED {
            self.queue(&size, at);
            return Ok(self.gpu.check()?);
        }
        self.clock += 1;
        let (times, _, recording) = self.recordings.remove(&size).unwrap_or_default();
        let recording = match recording {
            None if times >= 2 => Some(self.gpu.record(|| self.queue(&size, at))?),
            other => other,
        };
        match &recording {
            Some(r) => r.replay(),
            None => self.queue(&size, at),
        }
        self.recordings.insert(size, (times + 1, self.clock, recording));
        if self.recordings.len() > RECORDINGS {
            let oldest = self.recordings.iter().min_by_key(|(_, (_, last, _))| *last).map(|(size, _)| size.clone());
            oldest.and_then(|size| self.recordings.remove(&size));
        }
        Ok(self.gpu.check()?)
    }
}

/// How much there is to do in a step. Two of the same size queue exactly the same.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Size {
    tokens: usize,
    answers: usize,
    many: usize,
    few: usize,
    merges: usize,
}

/// The next of 0, 1, 2, 3, 4, 6, 8, 12, 16, 24...
fn round(n: usize) -> usize {
    let power = n.next_power_of_two();
    if n > 2 && n <= power / 4 * 3 { power / 4 * 3 } else { power.min(n * 2) }
}

/// Where the inputs of a step are.
struct Lists {
    tokens: u64,
    pos: u64,
    slots: u64,
    picks: u64,
    rows: u64,
    blocks: u64,
    many: u64,
    few: u64,
    merges: u64,
}

impl Backend for Cuda {
    type Step = Step;

    /// Panics if the GPU fails, as nothing that is under way can be saved then.
    fn start(&mut self, batch: &[Row], before: Option<&Step>) -> Step {
        // Tokens to come are read from where the last step leaves them.
        debug_assert!(before.is_none_or(|b| (b.slot + 1) % STEPS == self.next));
        let block = self.block_size;
        let spans: Vec<_> = batch.iter().map(|r| (r.start, r.tokens.len())).collect();
        let mut plan = Plan::new(&spans, self.cfg.heads / self.cfg.kv_heads, self.cfg.kv_heads);
        let mut lists: [Vec<i32>; 6] = Default::default();
        let [tokens, pos, slots, picks, rows, blocks] = &mut lists;
        let mut asks = Vec::new();
        for row in batch {
            rows.extend([tokens.len(), row.start, row.tokens.len(), blocks.len()].map(|n| n as i32));
            for (p, &token) in (row.start..).zip(&row.tokens) {
                tokens.push(match token {
                    Token::Known(t) => t as i32,
                    Token::Coming(nth) => -1 - nth as i32,
                });
                pos.push(p as i32);
                slots.push(row.blocks[p / block] as i32 * block as i32 + (p % block) as i32);
            }
            if let Some(ask) = &row.answer {
                asks.push(ask);
                picks.push(tokens.len() as i32 - 1);
            }
            blocks.extend(row.blocks.iter().map(|b| *b as i32));
        }
        let answers = picks.len();
        let mut size =
            Size { tokens: tokens.len(), answers, many: plan.many.len(), few: plan.few.len(), merges: plan.merges.len() };
        if round(size.tokens) <= RECORDED {
            // Some more that do nothing, so that there are few sizes. The kernels know them by what is negative.
            let Size { tokens, answers, many, few, merges } = &mut size;
            [tokens, answers, many, few, merges].into_iter().for_each(|n| *n = round(*n));
            lists[0].resize(size.tokens, 0);
            lists[1].resize(size.tokens, 0);
            lists[2].resize(size.tokens, -1);
            lists[3].resize(size.answers, 0);
            lists[4].resize(size.tokens * 4, 0);
            plan.many.resize(size.many, [-1; 5]);
            plan.few.resize(size.few, [-1; 5]);
            plan.merges.resize(size.merges, [-1; 4]);
        }

        let index = self.next;
        self.next = (index + 1) % STEPS;
        let words = &mut self.slots[index].words;
        let mut used = 0;
        let mut add = |list: &[i32]| {
            words[used..][..list.len()].copy_from_slice(list);
            used += list.len();
            self.lists.at + ((used - list.len()) * 4) as u64
        };
        // Blocks come last, as their number is not a part of the size.
        let [tokens, pos, slots, picks, rows] = [0, 1, 2, 3, 4].map(|i| add(&lists[i]));
        let (many, few, merges) = (add(plan.many.as_flattened()), add(plan.few.as_flattened()), add(plan.merges.as_flattened()));
        let at = Lists { tokens, pos, slots, picks, rows, many, few, merges, blocks: add(&lists[5]) };
        self.lists.write_later(&self.slots[index].words, used);
        let computed = self.compute(size, &at);
        let explained = match computed
            .and_then(|()| if asks.iter().all(|a| a.is_plain()) { Ok(Vec::new()) } else { self.choose(index, &asks) })
        {
            Ok(explained) => explained,
            Err(e) => panic!("the GPU failed: {e}"),
        };
        let slot = &self.slots[index];
        if answers > 0 {
            self.chosen.read_later(0, answers, &slot.answers, 0);
        }
        slot.done.set();
        Step { slot: index, answers, explained }
    }

    fn finish(&mut self, step: Step) -> Vec<Choice> {
        let slot = &self.slots[step.slot];
        if let Err(e) = slot.done.wait() {
            panic!("the GPU failed: {e}");
        }
        let mut choices: Vec<_> = slot.answers[..step.answers].iter().map(|t| Choice::from(!(*t as u32))).collect();
        let most = step.explained.iter().map(|e| e.1).max().unwrap_or(0);
        let wide = 2 + self.cfg.vocab_size.div_ceil(SPAN) * most;
        for ((row, n), told) in step.explained.into_iter().zip(slot.told.chunks_exact(wide)) {
            let [whole, chosen] = [told[0], told[1]].map(f64::from_bits);
            let mut keys: Vec<u64> = told[2..].iter().copied().filter(|&k| k > 0).collect();
            keys.sort_unstable_by(|a, b| b.cmp(a));
            let log = |x: f64| (x - whole) as f32;
            let top = keys.iter().take(n).map(|&k| (!(k as u32), log(score((k >> 32) as usize).into()))).collect();
            choices[row].likely = Some(Likely { chosen: log(chosen), top });
        }
        choices
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every query looks at all it may see, once, whatever way the work is cut.
    #[test]
    fn attention_is_complete() {
        for (shared, kv) in [(1, 12), (6, 2), (7, 2), (4, 8)] {
            let batches: [&[(usize, usize)]; 6] = [
                &[(0, 1)],
                &[(5000, 1)],
                &[(7, 1), (30000, 2), (0, 300), (129, 5)],
                &[(2047, 1); 64],
                &[(100, 1), (8000, 3)],
                &[(0, 4096), (511, 1)],
            ];
            for rows in batches {
                let plan = Plan::new(rows, shared, kv);
                assert!(plan.parts <= Plan::most_parts(kv), "{} parts", plan.parts);
                for (r, &(start, n)) in rows.iter().enumerate() {
                    for query in 0..n * shared {
                        let of = |items: &[[i32; 5]], size: usize| -> Vec<[i32; 5]> {
                            items.iter().filter(|i| i[0] as usize == r && i[1] as usize == query / size).copied().collect()
                        };
                        let (few, many) = (of(&plan.few, FEW), of(&plan.many, MANY));
                        assert!(few.is_empty() != many.is_empty());
                        let mut key = 0;
                        for item in few.iter().chain(&many) {
                            assert_eq!(item[2], key);
                            assert!(item[3] > key);
                            key = item[3];
                        }
                        assert!(key as usize > start + query / shared, "sees up to {key}");
                        assert!(key as usize <= start + n);
                        let merge = plan.merges.iter().find(|m| m[0] as usize == r && m[1] as usize == query / FEW);
                        match merge.filter(|_| many.is_empty()) {
                            Some(m) => assert!(few.iter().map(|i| i[4]).eq(m[2]..m[2] + m[3])),
                            None => assert!(few.iter().chain(&many).all(|i| i[4] == -1)),
                        }
                    }
                }
            }
        }
    }
}
