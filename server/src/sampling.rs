//! Which token follows, given how likely each one is.
//!
//! The scores of a model are bfloat16, so a row of 150 thousand holds few different ones, and equal ones are equally likely.
//! A score is chosen first, then one of the tokens that have it. The GPU does the same, see kernels.cu.
use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};

use serde::Serialize;

/// How to choose by chance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chance {
    pub temperature: f32,
    /// Only the likeliest tokens that make up this much together.
    pub top_p: f32,
    /// Only so many of the likeliest; 0: all.
    pub top_k: u32,
    /// Only those at least this likely, in relation to the likeliest.
    pub min_p: f32,
    /// A random number from 0 to 1, without 1.
    pub lot: f64,
}

/// Makes a token that was there before less likely.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change {
    pub token: u32,
    /// Divides a score above 0, and multiplies one below...
    pub divide: f32,
    /// ...and then this is taken off.
    pub less: f32,
}

/// What somebody wants of the scores after a row of tokens. The default is the likeliest token.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ask {
    pub chance: Option<Chance>,
    pub changes: Vec<Change>,
    /// Also say how likely the token was, and this many of the likeliest ones.
    pub logprobs: Option<usize>,
}

impl Ask {
    pub fn is_plain(&self) -> bool {
        self.chance.is_none() && self.changes.is_empty() && self.logprobs.is_none()
    }
}

/// Logarithms of how likely the chosen token was, and the likeliest ones, before any changes.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Likely {
    pub chosen: f32,
    pub top: Vec<(u32, f32)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub token: u32,
    pub likely: Option<Likely>,
}

impl From<u32> for Choice {
    fn from(token: u32) -> Self {
        Self { token, likely: None }
    }
}

/// How many different bfloat16 numbers there are.
const LEVELS: usize = 1 << 16;

/// The place of a score among all bfloat16 numbers, in ascending order.
fn level(score: f32) -> usize {
    let bits = score.to_bits();
    let half = bits >> 16;
    let up = bits & 0xffff > 0x8000 || (bits & 0xffff == 0x8000 && half & 1 == 1); // to the nearest, or else the even one
    let bits = half + u32::from(up);
    (if bits & 0x8000 == 0 { bits | 0x8000 } else { !bits & 0xffff }) as usize
}

/// The number with that place.
pub fn score(level: usize) -> f32 {
    let bits = if level & 0x8000 == 0 { !level & 0xffff } else { level & 0x7fff };
    f32::from_bits((bits as u32) << 16)
}

/// The first of the largest.
fn best(scores: &[f32]) -> u32 {
    let best = scores.iter().enumerate().reduce(|a, b| if b.1 > a.1 { b } else { a });
    best.map_or(0, |(i, _)| i as u32)
}

fn draw(scores: &[f32], c: &Chance) -> u32 {
    let mut counts = vec![0u32; LEVELS];
    scores.iter().for_each(|s| counts[level(*s)] += 1);
    let there: Vec<usize> = (0..LEVELS).rev().filter(|&l| counts[l] > 0 && score(l).is_finite()).collect();
    let Some(&highest) = there.first() else { return best(scores) };
    let mass = |l: usize, n: u32| f64::from(n) * f64::from(((score(l) - score(highest)) / c.temperature).min(0.0).exp());
    let whole: f64 = there.iter().map(|&l| mass(l, counts[l])).sum();
    let enough = f64::from(c.top_p) * whole;
    let least = if c.min_p > 0.0 { score(highest) + c.temperature * c.min_p.ln() } else { f32::NEG_INFINITY };
    let (mut above, mut taken) = (0.0, 0);
    let mut kept: Vec<(usize, u32)> = Vec::new();
    for l in there {
        let left = if c.top_k == 0 { u32::MAX } else { c.top_k - taken };
        if left == 0 || score(l) < least || (above >= enough && !kept.is_empty()) {
            break;
        }
        let n = counts[l].min(left);
        kept.push((l, n));
        above += mass(l, counts[l]);
        taken += n;
    }
    // From the least likely one on.
    let target = c.lot * kept.iter().map(|&(l, n)| mass(l, n)).sum::<f64>();
    let mut sum = 0.0;
    let found = kept.iter().rev().find(|&&(l, n)| {
        sum += mass(l, n);
        sum > target
    });
    let &(chosen, n) = found.unwrap_or(&kept[0]);
    // The low bits of the same number, still random, choose among equally likely tokens.
    let rank = ((c.lot * f64::from(1 << 24)).fract() * f64::from(n)) as usize;
    let same = scores.iter().enumerate().filter(|(_, s)| level(**s) == chosen);
    same.map(|(i, _)| i as u32).nth(rank.min(n as usize - 1)).unwrap_or(0)
}

/// The logarithm of the sum of all exponentials.
fn total(scores: &[f32]) -> f64 {
    let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    f64::from(best) + scores.iter().map(|s| f64::from((s - best).exp())).sum::<f64>().ln()
}

fn likely(scores: &[f32], total: f64, chosen: u32, n: usize) -> Likely {
    let log = |i: u32| (f64::from(scores[i as usize]) - total) as f32;
    let order = |a: &u32, b: &u32| scores[*b as usize].total_cmp(&scores[*a as usize]).then(a.cmp(b));
    let mut top: Vec<u32> = Vec::with_capacity(n + 1);
    for i in 0..scores.len() as u32 {
        if n == 0 || (top.len() == n && order(&i, &top[n - 1]).is_gt()) {
            continue;
        }
        let at = top.partition_point(|t| order(t, &i).is_lt());
        top.insert(at, i);
        top.truncate(n);
    }
    Likely { chosen: log(chosen), top: top.into_iter().map(|i| (i, log(i))).collect() }
}

/// Chooses a token.
pub fn choose(scores: &[f32], ask: &Ask) -> Choice {
    let mut changed = Vec::new();
    if !ask.changes.is_empty() {
        changed = scores.to_vec();
        for c in &ask.changes {
            if let Some(s) = changed.get_mut(c.token as usize) {
                *s = if *s > 0.0 { *s / c.divide } else { *s * c.divide } - c.less;
            }
        }
    }
    let now = if changed.is_empty() { scores } else { &changed };
    let token = ask.chance.as_ref().map_or_else(|| best(now), |c| draw(now, c));
    Choice { token, likely: ask.logprobs.map(|n| likely(scores, total(scores), token, n)) }
}

/// Python's random numbers (MT19937), so that a seed gives the same text as it did with the Python version.
struct Twister {
    state: [u32; 624],
    at: usize,
}

impl Twister {
    fn new(seed: u64) -> Self {
        let (low, high) = (seed as u32, (seed >> 32) as u32);
        let key = if high == 0 { vec![low] } else { vec![low, high] };
        let mut s = [0u32; 624];
        s[0] = 19_650_218;
        for i in 1..624 {
            s[i] = 1_812_433_253u32.wrapping_mul(s[i - 1] ^ (s[i - 1] >> 30)).wrapping_add(i as u32);
        }
        let mix = |s: &[u32; 624], i: usize, by: u32| s[i] ^ (s[i - 1] ^ (s[i - 1] >> 30)).wrapping_mul(by);
        let mut i = 1;
        let next = |s: &mut [u32; 624], i: &mut usize| {
            *i += 1;
            if *i == 624 {
                s[0] = s[623];
                *i = 1;
            }
        };
        for j in 0..624 {
            let j = j % key.len();
            s[i] = mix(&s, i, 1_664_525).wrapping_add(key[j]).wrapping_add(j as u32);
            next(&mut s, &mut i);
        }
        for _ in 0..623 {
            s[i] = mix(&s, i, 1_566_083_941).wrapping_sub(i as u32);
            next(&mut s, &mut i);
        }
        s[0] = 1 << 31;
        Self { state: s, at: 624 }
    }

    fn word(&mut self) -> u32 {
        if self.at == 624 {
            for i in 0..624 {
                let y = (self.state[i] & 1 << 31) | (self.state[(i + 1) % 624] & !(1 << 31));
                self.state[i] = self.state[(i + 397) % 624] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.at = 0;
        }
        let mut y = self.state[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= y << 7 & 0x9d2c_5680;
        y ^= y << 15 & 0xefc6_0000;
        y ^ y >> 18
    }

    /// From 0 to 1, without 1.
    fn uniform(&mut self) -> f64 {
        let (a, b) = (self.word() >> 5, self.word() >> 6);
        (f64::from(a) * 67_108_864.0 + f64::from(b)) / 9_007_199_254_740_992.0
    }
}

/// What the choices of an answer depend on besides the scores.
pub struct State {
    random: Option<Twister>,
    seed: Option<u64>,
    /// How often each token was chosen.
    pub counts: HashMap<u32, u32>,
    /// Random numbers for tokens that are not accepted yet.
    ahead: Vec<f64>,
}

impl State {
    pub fn new(seed: Option<i64>) -> Self {
        Self { random: None, seed: seed.map(i64::unsigned_abs), counts: HashMap::new(), ahead: Vec::new() }
    }

    /// The random number for the nth token from here. It stays the same until a token is accepted.
    pub fn uniform(&mut self, nth: usize) -> f64 {
        let seed = self.seed;
        let random = self.random.get_or_insert_with(|| Twister::new(seed.unwrap_or_else(|| RandomState::new().hash_one(0))));
        while self.ahead.len() <= nth {
            self.ahead.push(random.uniform());
        }
        self.ahead[nth]
    }

    pub fn accept(&mut self, token: u32) {
        if !self.ahead.is_empty() {
            self.ahead.remove(0);
        }
        *self.counts.entry(token).or_default() += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHANCE: Chance = Chance { temperature: 1.0, top_p: 1.0, top_k: 0, min_p: 0.0, lot: 0.0 };

    fn often(probabilities: &[f32], chance: Chance, times: usize) -> Vec<usize> {
        let scores: Vec<f32> = probabilities.iter().map(|p| p.ln()).collect();
        let mut state = State::new(Some(1));
        let mut seen = vec![0; scores.len()];
        for _ in 0..times {
            let lot = state.uniform(0);
            state.accept(0);
            seen[draw(&scores, &Chance { lot, ..chance }) as usize] += 1;
        }
        seen
    }

    #[test]
    fn random_numbers_are_those_of_python() {
        // random.Random(seed).random()
        for (seed, want) in
            [(0, [0.844_421_851_525_048_1, 0.757_954_402_940_302_5]), (7, [0.323_832_764_833_162_37, 0.150_849_173_924_501_92])]
        {
            let mut t = Twister::new(seed);
            assert_eq!([t.uniform(), t.uniform()], want);
        }
    }

    #[test]
    fn only_likely_tokens() {
        let p = [0.5, 0.3, 0.15, 0.05];
        let allowed = |c: Chance| often(&p, c, 300).iter().map(|n| *n > 0).collect::<Vec<_>>();
        assert_eq!(allowed(CHANCE), [true; 4]);
        assert_eq!(allowed(Chance { top_p: 0.6, ..CHANCE }), [true, true, false, false]);
        assert_eq!(allowed(Chance { top_k: 3, ..CHANCE }), [true, true, true, false]);
        assert_eq!(allowed(Chance { top_k: 1, ..CHANCE }), [true, false, false, false]);
        assert_eq!(allowed(Chance { min_p: 0.4, ..CHANCE }), [true, true, false, false]);
        assert_eq!(allowed(Chance { temperature: 0.01, ..CHANCE }), [true, false, false, false]);
    }

    #[test]
    fn as_often_as_likely() {
        let p = [0.5, 0.3, 0.15, 0.05];
        let seen = often(&p, CHANCE, 4000);
        assert!(p.iter().zip(&seen).all(|(p, n)| (p - *n as f32 / 4000.0).abs() < 0.03), "{seen:?}");
        // Also those that are equally likely, of which only some may be taken.
        let seen = often(&[0.1; 10], CHANCE, 4000);
        assert!(seen.iter().all(|n| (300..500).contains(n)), "{seen:?}");
        assert_eq!(often(&[0.1; 10], Chance { top_k: 4, ..CHANCE }, 300).iter().filter(|n| **n > 0).count(), 4);
    }

    #[test]
    fn changes_and_logarithms() {
        let scores: Vec<f32> = [0.5f32, 0.3, 0.15, 0.05].iter().map(|p| p.ln()).collect();
        let change = |divide, less| Ask { changes: vec![Change { token: 0, divide, less }], logprobs: Some(2), ..Ask::default() };
        assert_eq!(choose(&scores, &change(1.0, 0.3)).token, 0);
        assert_eq!(choose(&scores, &change(2.0, 0.0)).token, 1);
        let got = choose(&scores, &change(1.0, 1.0));
        let found = got.likely.expect("asked for");
        assert_eq!((got.token, found.top[0].0, found.top[1].0, found.top.len()), (1, 0, 1, 2));
        assert!((found.chosen - 0.3f32.ln()).abs() < 1e-5);
    }
}
