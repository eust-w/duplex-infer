//! Compares the GPU with the reference: the same random steps, and how far apart the scores of all tokens are.
use std::path::Path;

use serde_json::{Value, json};

use crate::backend::{Backend, Row, Token};
use crate::config::ModelConfig;
use crate::engine::Config;
use crate::gpu::{Cuda, Error};
use crate::reference::Reference;
use crate::sampling::{Ask, Chance, Change, choose};

struct Dice(u64);

impl Dice {
    /// A number below n.
    fn roll(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }
}

/// Sessions take turns to be read, in pieces and one by one, for so many tokens in all. Tells how many choices were the same and by how
/// much the worst other one scored less; and how far scores are apart on average and at most, next to how much they vary.
pub fn run(dir: &Path, tokens: usize, longest: usize) -> Result<Value, Error> {
    const SESSIONS: usize = 12;
    let model = ModelConfig::read(dir)?;
    let cfg = Config { max_len: longest, num_blocks: (SESSIONS * longest.div_ceil(16)) as u32, ..Config::default() };
    let mut gpu = Cuda::load(dir, model.clone(), &cfg, false)?;
    let mut reference = Reference::load(dir, model.clone(), cfg.num_blocks as usize, cfg.block_size)?;
    let mut dice = Dice(7);
    let mut blocks: Vec<u32> = (0..cfg.num_blocks).collect();
    for i in (1..blocks.len()).rev() {
        blocks.swap(i, dice.roll(i + 1));
    }
    let blocks: Vec<&[u32]> = blocks.chunks_exact(longest.div_ceil(16)).collect();
    let mut lengths = [0; SESSIONS];
    let (mut read, mut steps, mut rows, mut same) = (0, 0, 0, 0);
    let (mut worst, mut squares, mut spread, mut count, mut regret) = (0f64, 0f64, 0f64, 0usize, 0f64);
    while read < tokens {
        // Two steps: the second one starts before the first is over, and goes on with what that chooses.
        let mut first = Vec::new();
        let mut who = Vec::new();
        for (i, length) in lengths.iter_mut().enumerate() {
            let left = longest - *length;
            if left < 2 || dice.roll(3) == 0 {
                continue;
            }
            let n = [1, 1 + dice.roll(20), 1 + dice.roll(longest / 2)][dice.roll(3)].min(left - 1);
            let input = (0..n).map(|_| Token::Known(dice.roll(model.vocab_size) as u32)).collect();
            first.push(Row { tokens: input, start: *length, blocks: blocks[i].to_vec(), answer: Some(Ask::default()) });
            who.push(i);
            *length += n;
            read += n + 1;
        }
        if first.is_empty() {
            if lengths.iter().all(|l| longest - l < 2) {
                break;
            }
            continue;
        }
        let row = |(nth, i): (usize, &usize), token| Row {
            tokens: vec![token],
            start: lengths[*i],
            blocks: blocks[*i].to_vec(),
            answer: (nth % 5 != 4 || who.len() < 5).then(Ask::default),
        };
        let second: Vec<Row> = who.iter().enumerate().map(|x| row(x, Token::Coming(x.0))).collect();
        let one = gpu.start(&first, None);
        let two = gpu.start(&second, Some(&one));
        let one = gpu.finish(one);
        let two = gpu.finish(two);
        let scores = gpu.scores(two.len())?;
        let expected = reference.start(&first, None);
        same += one.iter().zip(&expected).filter(|(a, b)| a == b).count();
        for ((a, r), _) in one.iter().zip(&reference.scores).zip(&expected) {
            regret = regret.max(r.iter().copied().fold(f64::MIN, f64::max) - r[a.token as usize]);
        }
        // The reference goes on with what the GPU chose, or else they would no longer compute the same.
        let second: Vec<Row> = who.iter().enumerate().map(|x| row(x, Token::Known(one[x.0].token))).collect();
        let expected = reference.start(&second, None);
        same += two.iter().zip(&expected).filter(|(a, b)| a == b).count();
        rows += one.len() + two.len();
        steps += 2;
        for ((a, r), chosen) in scores.iter().zip(&reference.scores).zip(&two) {
            regret = regret.max(r.iter().copied().fold(f64::MIN, f64::max) - r[chosen.token as usize]);
            let mean = r.iter().sum::<f64>() / r.len() as f64;
            for (a, r) in a.iter().zip(r) {
                let off = f64::from(*a) - r;
                worst = worst.max(if off.is_nan() { f64::INFINITY } else { off.abs() });
                squares += off * off;
                spread += (r - mean) * (r - mean);
                count += 1;
            }
        }
        for i in who {
            lengths[i] += 1;
        }
    }
    let [error, spread] = [squares, spread].map(|s| (s / count as f64).sqrt());
    let longest = lengths.iter().max();
    Ok(json!({"steps": steps, "tokens": read, "longest": longest, "choices": rows, "same": same, "regret": regret,
        "error": error, "worst": worst, "spread": spread}))
}

/// Reads the same rows twice, first for the scores, then to choose in all kinds of ways, and has the CPU choose from these scores as well.
pub fn choices(dir: &Path, steps: usize) -> Result<Value, Error> {
    const ROWS: usize = 40;
    let model = ModelConfig::read(dir)?;
    let cfg = Config { max_len: 64, num_blocks: ROWS as u32 * 4, ..Config::default() };
    let mut gpu = Cuda::load(dir, model.clone(), &cfg, false)?;
    let mut dice = Dice(11);
    let (mut count, mut same, mut likely, mut off) = (0, 0, 0, 0f32);
    let mut wrong = Vec::new();
    for step in 0..steps {
        let rows = 1 + dice.roll(ROWS);
        let mut batch: Vec<Row> = (0..rows)
            .map(|i| Row {
                tokens: (0..1 + dice.roll(5)).map(|_| Token::Known(dice.roll(model.vocab_size) as u32)).collect(),
                start: 0,
                blocks: vec![i as u32],
                answer: Some(Ask::default()),
            })
            .collect();
        let plain = gpu.start(&batch, None);
        gpu.finish(plain);
        let scores = gpu.scores(rows)?;
        for (row, scores) in batch.iter_mut().zip(&scores) {
            let mut order: Vec<u32> = (0..scores.len() as u32).collect();
            order.select_nth_unstable_by(50, |a, b| scores[*b as usize].total_cmp(&scores[*a as usize]));
            let chance = Chance {
                temperature: [0.1, 0.6, 1.0, 3.0][dice.roll(4)],
                top_p: [1.0, 0.95, 0.5, 0.01][dice.roll(4)],
                top_k: [0, 0, 1, 7, 1000][dice.roll(5)],
                min_p: [0.0, 0.0, 0.05, 1.0][dice.roll(4)],
                lot: (dice.roll(1 << 30) as f64 + dice.roll(1 << 23) as f64 / f64::from(1 << 23)) / f64::from(1 << 30),
            };
            // Some of the likeliest tokens, or else it would not matter.
            order.truncate([0, 0, 1, 50][dice.roll(4)]);
            let (divide, less) = ([1.0, 1.2, 0.7][dice.roll(3)], [0.0, 0.5, -0.5][dice.roll(3)]);
            row.answer = Some(Ask {
                chance: (dice.roll(5) > 0).then_some(chance),
                changes: order.into_iter().map(|token| Change { token, divide, less }).collect(),
                logprobs: (step % 4 == 0 && dice.roll(3) == 0).then(|| dice.roll(6)),
            });
        }
        let started = gpu.start(&batch, None);
        let chosen = gpu.finish(started);
        for ((row, scores), got) in batch.iter().zip(&scores).zip(chosen) {
            let ask = row.answer.as_ref().expect("every row has one");
            let want = choose(scores, ask);
            count += 1;
            if got.token == want.token {
                same += 1;
            } else if wrong.len() < 5 {
                let [a, b] = [got.token, want.token].map(|t| scores.get(t as usize));
                wrong.push(format!(
                    "{:?} {} changes: {} ({a:?}), not {} ({b:?})",
                    ask.chance,
                    ask.changes.len(),
                    got.token,
                    want.token
                ));
            }
            if let (Some(got), Some(want)) = (&got.likely, &want.likely) {
                likely += 1;
                let tokens = |l: &crate::sampling::Likely| l.top.iter().map(|t| t.0).collect::<Vec<_>>();
                let apart = got.top.iter().zip(&want.top).map(|(a, b)| (a.1 - b.1).abs()).fold(0.0, f32::max);
                off = off.max(if tokens(got) == tokens(want) { apart } else { f32::INFINITY });
            }
        }
    }
    Ok(json!({"choices": count, "same": same, "explained": likely, "worst": off, "wrong": wrong}))
}
