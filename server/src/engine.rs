//! What is computed when.
//!
//! A session is a log of tokens that can be edited, and a mark, `kv_len`: tokens below it have keys, the others wait.
//! Whatever happens in a conversation is an edit of that log, made between two steps. The scheduler only moves the
//! mark towards the end of the log, whatever caused the gap: new speech, a correction, or memory taken away.
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::backend::{Backend, Row, Token};
use crate::kv::{BlockPool, Hash, chain_hash};

/// Blocks to leave free for each answer under way.
const GROW: usize = 4;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum Error {
    #[error("session {0} already open")]
    AlreadyOpen(String),
    #[error("there is no session {0}")]
    NoSession(String),
    #[error("there is no mark {0}")]
    NoMark(String),
    #[error("keep={keep} outside session log of length {len}")]
    OutsideLog { keep: i64, len: usize },
    #[error("max_tokens has to be at least 1")]
    NoTokens,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub max_len: usize,
    pub block_size: usize,
    pub num_blocks: u32,
    pub max_batch: usize,
    /// Tokens to read per step. Bounds the pause that those who listen notice...
    pub prefill_budget: usize,
    /// ...and grows up to this when many wait.
    pub max_prefill: usize,
    /// Steps in which those who came at once are read; 0: as many as `prefill_budget` for each of them takes.
    pub waves: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_len: 8192,
            block_size: 16,
            num_blocks: 4096,
            max_batch: 128,
            prefill_budget: 2048,
            max_prefill: 32768,
            waves: 3,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Params {
    pub max_tokens: usize,
    pub stop_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// Higher goes first, and may take the memory of lower ones.
    pub priority: i64,
}

impl Default for Params {
    fn default() -> Self {
        Self { max_tokens: 512, stop_ids: Vec::new(), ignore_eos: false, priority: 0 }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Keep {
    To(i64),
    /// So many tokens after a mark.
    From(String, i64),
}

#[derive(Clone, Debug, Default)]
pub enum Generate {
    /// Leave an answer running.
    #[default]
    Unchanged,
    Stop,
    Start(Params),
}

/// A change to a session, applied as a whole and in the order of the fields.
#[derive(Clone, Debug, Default)]
pub struct Edit {
    /// Cut the log off here.
    pub keep: Option<Keep>,
    /// Take the last token off if it is one of these.
    pub instead: Vec<u32>,
    /// Append this token unless the log ends with it.
    pub close: Option<u32>,
    pub append: Vec<u32>,
    /// Name the place that has been reached.
    pub mark: Option<String>,
    pub tail: Vec<u32>,
    pub generate: Generate,
    /// Attached to every event of the answer started here.
    pub tag: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Finish {
    #[serde(rename = "stop")]
    Stop,
    #[serde(rename = "length")]
    Length,
    #[serde(rename = "overloaded")]
    Overloaded,
    #[serde(rename = "error: context is full")]
    ContextFull,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Event {
    pub sid: String,
    pub tag: Option<String>,
    pub token: Option<u32>,
    /// Length of the log including this token; to keep up to here is to go back to it.
    pub end: usize,
    pub finish: Option<Finish>,
    /// With the first token of an answer: how much of the input was known already.
    pub cached: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Stats {
    pub steps: usize,
    pub decode_tokens: usize,
    pub prefill_tokens: usize,
    pub prefix_hit_tokens: usize,
    pub rewinds: usize,
    pub evictions: usize,
    pub preemptions: usize,
}

struct Session {
    sid: String,
    tokens: Vec<u32>,
    kv_len: usize,
    blocks: Vec<u32>,
    /// Of the blocks that are full.
    hashes: Vec<Hash>,
    /// Of the log, as far as they were needed.
    chain: Vec<Hash>,
    marks: HashMap<String, usize>,
    /// What was asked for, while there is an answer under way.
    answer: Option<Params>,
    /// Of the last answer, also when that is over.
    tag: Option<String>,
    produced: usize,
    last_used: u64,
    /// Tokens being chosen, which are not in the log yet.
    flying: usize,
    /// Goes up when an answer ends, which disowns its tokens under way.
    epoch: u64,
    cached: usize,
    /// Idle and evicted: stays out until the next edit.
    parked: bool,
}

/// Those who are to answer come first, by priority, then whoever has waited longest.
type Order = (bool, Reverse<i64>, u64);

impl Session {
    fn len(&self) -> usize {
        self.tokens.len() + self.flying
    }

    fn pending(&self) -> usize {
        self.len().saturating_sub(self.kv_len)
    }

    /// While idle, a lone token, such as the last of an answer, can wait and join whatever is next.
    fn runnable(&self) -> bool {
        self.answer.is_some() || (self.pending() > 1 && !self.parked)
    }

    fn order(&self) -> Order {
        match &self.answer {
            Some(a) => (false, Reverse(a.priority), self.last_used),
            None => (true, Reverse(0), self.last_used),
        }
    }

    fn end(&mut self) {
        self.answer = None;
        self.flying = 0;
        self.epoch += 1;
    }
}

/// Sessions are numbered in the order they were opened.
type Id = u64;

struct Flight<S> {
    step: S,
    /// Who gets the tokens, with the epoch.
    owners: Vec<(Id, u64)>,
}

pub struct Engine<B: Backend> {
    cfg: Config,
    backend: B,
    pool: BlockPool,
    sessions: BTreeMap<Id, Session>,
    ids: HashMap<String, Id>,
    opened: Id,
    clock: u64,
    flight: Option<Flight<B::Step>>,
    events: Vec<Event>,
    /// Tokens to read per step while many wait...
    wave: usize,
    /// ...and how many those many had left.
    crowd: usize,
    pub stats: Stats,
}

impl<B: Backend> Engine<B> {
    pub fn new(cfg: Config, backend: B) -> Self {
        Self {
            pool: BlockPool::new(cfg.num_blocks),
            cfg,
            backend,
            sessions: BTreeMap::new(),
            ids: HashMap::new(),
            opened: 0,
            clock: 0,
            flight: None,
            events: Vec::new(),
            wave: 0,
            crowd: 0,
            stats: Stats::default(),
        }
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn pool(&self) -> &BlockPool {
        &self.pool
    }

    /// Of every session in the order they were opened: its name, how many of its tokens have keys, and how many it has.
    pub fn lengths(&self) -> impl Iterator<Item = (&str, usize, usize)> {
        self.sessions.values().map(|s| (s.sid.as_str(), s.kv_len, s.tokens.len()))
    }

    pub fn has_work(&self) -> bool {
        self.flight.is_some() || self.sessions.values().any(Session::runnable)
    }

    pub fn open(&mut self, sid: &str) -> Result<(), Error> {
        if self.ids.contains_key(sid) {
            return Err(Error::AlreadyOpen(sid.into()));
        }
        self.opened += 1;
        self.ids.insert(sid.into(), self.opened);
        let last_used = self.now();
        self.sessions.insert(
            self.opened,
            Session {
                sid: sid.into(),
                tokens: Vec::new(),
                kv_len: 0,
                blocks: Vec::new(),
                hashes: Vec::new(),
                chain: Vec::new(),
                marks: HashMap::new(),
                answer: None,
                tag: None,
                produced: 0,
                last_used,
                flying: 0,
                epoch: 0,
                cached: 0,
                parked: false,
            },
        );
        Ok(())
    }

    pub fn close(&mut self, sid: &str) {
        if let Some(id) = self.ids.remove(sid) {
            self.drop_kv(id);
            self.sessions.remove(&id);
        }
    }

    pub fn edit(&mut self, sid: &str, e: Edit) -> Result<Vec<Event>, Error> {
        if matches!(&e.generate, Generate::Start(p) if p.max_tokens == 0) {
            return Err(Error::NoTokens);
        }
        let id = *self.ids.get(sid).ok_or_else(|| Error::NoSession(sid.into()))?;
        if self.sessions[&id].flying > 0 {
            self.land(); // edits see a settled log
        }
        let now = self.now();
        let s = self.session(id);
        (s.last_used, s.parked) = (now, false);
        if let Some(keep) = e.keep {
            let keep = match keep {
                Keep::To(n) => n,
                Keep::From(mark, n) => match s.marks.get(&mark) {
                    Some(&at) => at as i64 + n,
                    None => return Err(Error::NoMark(mark)),
                },
            };
            let len = s.tokens.len();
            let n = usize::try_from(keep).ok().filter(|&n| n <= len).ok_or(Error::OutsideLog { keep, len })?;
            self.truncate(id, n);
        }
        let last = self.sessions[&id].tokens.last().copied();
        if last.is_some_and(|t| e.instead.contains(&t)) {
            self.truncate(id, self.sessions[&id].tokens.len() - 1);
        }
        let max_len = self.cfg.max_len;
        let s = self.session(id);
        let base = s.tokens.len();
        if let Some(close) = e.close
            && s.tokens.last() != Some(&close)
        {
            s.tokens.push(close);
        }
        s.tokens.extend(e.append);
        if let Some(mark) = e.mark {
            s.marks.insert(mark, s.tokens.len());
        }
        s.tokens.extend(e.tail);
        match e.generate {
            Generate::Unchanged => {}
            Generate::Stop => s.end(),
            Generate::Start(params) => {
                s.tag.clone_from(&e.tag);
                s.answer = Some(params);
                s.produced = 0;
            }
        }
        if s.tokens.len() >= max_len {
            let event = Event {
                sid: sid.into(),
                tag: e.tag.filter(|t| !t.is_empty()).or_else(|| s.tag.clone()),
                token: None,
                end: base,
                finish: Some(Finish::ContextFull),
                cached: None,
            };
            self.truncate(id, base);
            self.session(id).end();
            self.events.push(event);
        }
        Ok(std::mem::take(&mut self.events))
    }

    /// Starts the next batch, then takes in the tokens of the one before.
    ///
    /// To prepare a step while another runs keeps the GPU busy. The price: that an answer is over is noticed one step
    /// late, and what was computed past its end is thrown away.
    pub fn step(&mut self) -> Vec<Event> {
        let batch = self.schedule();
        let next = (!batch.is_empty()).then(|| self.launch(&batch));
        self.land();
        self.flight = next;
        std::mem::take(&mut self.events)
    }

    /// Never the same twice, for nobody could make way among equals.
    fn now(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn session(&mut self, id: Id) -> &mut Session {
        self.sessions.get_mut(&id).expect("sessions are looked up by the ids of those that are open")
    }

    fn truncate(&mut self, id: Id, n: usize) {
        let block_size = self.cfg.block_size;
        let s = self.session(id);
        s.tokens.truncate(n);
        s.marks.retain(|_, at| *at <= n);
        s.chain.truncate(n / block_size);
        self.rewind(id, n);
    }

    /// Forgets the keys from position n on.
    fn rewind(&mut self, id: Id, mut n: usize) {
        let Self { sessions, pool, cfg, stats, .. } = self;
        let Some(s) = sessions.get_mut(&id).filter(|s| s.kv_len > n) else { return };
        let full = n / cfg.block_size;
        let mut kept = n.div_ceil(cfg.block_size);
        if kept > full && pool.users(s.blocks[full]) > 1 {
            (kept, n) = (full, full * cfg.block_size); // others use the last block: compute it again rather than write to it
        }
        for block in s.blocks.drain(kept..) {
            pool.release(block);
        }
        if kept > full {
            pool.forget(s.blocks[full]); // it will soon hold something else
        }
        s.hashes.truncate(full);
        s.kv_len = n;
        stats.rewinds += 1;
    }

    fn drop_kv(&mut self, id: Id) {
        let Self { sessions, pool, .. } = self;
        let Some(s) = sessions.get_mut(&id) else { return };
        // From the end, so that what depends on others is given away before them.
        for block in s.blocks.drain(..).rev() {
            pool.release(block);
        }
        s.hashes.clear();
        s.kv_len = 0;
    }

    /// Takes in a session without keys, with those that are still known. All of it has to fit, with some room for the
    /// answers under way to grow: a part would be pushed out again before it is of use, and push out others meanwhile.
    fn admit(&mut self, id: Id, protected: &HashSet<Id>) -> bool {
        let Self { sessions, pool, cfg, .. } = self;
        let size = cfg.block_size;
        let Some(s) = sessions.get_mut(&id) else { return false };
        let mut found = Vec::new();
        while (found.len() + 1) * size < s.tokens.len() {
            let i = found.len(); // at least one token is left to compute
            if i == s.chain.len() {
                let prev = i.checked_sub(1).map_or(&[][..], |p| &s.chain[p]);
                let hash = chain_hash(prev, &s.tokens[i * size..(i + 1) * size]);
                s.chain.push(hash);
            }
            match pool.acquire(&s.chain[i]) {
                Some(block) => found.push(block),
                None => break,
            }
        }
        let (order, need) = (s.order(), s.tokens.len().div_ceil(size) - found.len());
        let growing = sessions.values().filter(|v| v.answer.is_some() && !v.blocks.is_empty() && v.order() < order);
        let spare = GROW * growing.count();
        if !self.make_room(id, need + spare, protected) {
            for block in found.into_iter().rev() {
                self.pool.release(block);
            }
            return false;
        }
        let s = self.session(id);
        s.hashes = s.chain[..found.len()].to_vec();
        s.kv_len = found.len() * size;
        s.blocks = found;
        if s.produced == 0 {
            s.cached = s.kv_len;
        }
        self.stats.prefix_hit_tokens += self.sessions[&id].kv_len;
        true
    }

    /// Offers full blocks to other sessions, once their tokens are known.
    fn publish(&mut self, id: Id) {
        let Self { sessions, pool, cfg, .. } = self;
        let Some(s) = sessions.get_mut(&id) else { return };
        let size = cfg.block_size;
        while (s.hashes.len() + 1) * size <= s.kv_len.min(s.tokens.len()) {
            let i = s.hashes.len();
            let prev = s.hashes.last().map_or(&[][..], |h| h);
            let hash = chain_hash(prev, &s.tokens[i * size..(i + 1) * size]);
            s.hashes.push(hash);
            pool.publish(s.blocks[i], hash);
        }
    }

    /// Has a session hold up to so many tokens.
    fn reserve(&mut self, id: Id, upto: usize, protected: &HashSet<Id>) -> bool {
        let need = upto.div_ceil(self.cfg.block_size).saturating_sub(self.sessions[&id].blocks.len());
        if !self.make_room(id, need, protected) {
            return false;
        }
        for _ in 0..need {
            let block = self.pool.alloc().expect("make_room leaves as many as asked for");
            self.session(id).blocks.push(block);
        }
        true
    }

    /// Has so many blocks available, at the expense of others if need be, or else changes nothing.
    ///
    /// Answers take from whoever is idle, then from answers that come later. Input that nobody waits for takes nothing.
    fn make_room(&mut self, id: Id, need: usize, protected: &HashSet<Id>) -> bool {
        let Some(mut short) = need.checked_sub(self.pool.available()).filter(|&n| n > 0) else { return true };
        let s = &self.sessions[&id];
        let mut victims: Vec<(Order, Id)> = Vec::new();
        if s.answer.is_some() {
            let others = || {
                let others = self.sessions.iter().filter(|(v, _)| **v != id && !protected.contains(v));
                others.filter(|(_, v)| !v.blocks.is_empty()).map(|(&v, x)| (x.order(), v))
            };
            let mut idle: Vec<_> = others().filter(|(order, _)| order.0).collect();
            let mut later: Vec<_> = others().filter(|(order, _)| !order.0 && *order > s.order()).collect();
            idle.sort_unstable();
            later.sort_unstable_by(|a, b| b.cmp(a));
            victims = idle;
            victims.append(&mut later);
        }
        let mut dropped: HashMap<u32, u32> = HashMap::new();
        let mut chosen = 0;
        for (_, v) in &victims {
            if short == 0 {
                break;
            }
            chosen += 1;
            for &block in &self.sessions[v].blocks {
                let users = dropped.entry(block).or_default();
                *users += 1;
                if *users == self.pool.users(block) {
                    short = short.saturating_sub(1);
                }
            }
        }
        if short > 0 {
            let s = self.session(id);
            s.parked = s.answer.is_none();
            return false;
        }
        for &(order, v) in &victims[..chosen] {
            self.drop_kv(v);
            self.session(v).parked = order.0;
            *(if order.0 { &mut self.stats.evictions } else { &mut self.stats.preemptions }) += 1;
        }
        true
    }

    /// Who computes how many tokens in the next step, with memory reserved: whoever answers, and a limited amount of
    /// reading.
    fn schedule(&mut self) -> Vec<(Id, usize)> {
        let ids: Vec<Id> = self.sessions.keys().copied().collect();
        let mut line = Vec::new(); // who goes first, whether they have to read, and who it is
        let (mut speaking, mut waiting, mut unread) = (0, 0, 0);
        for id in ids {
            let s = &self.sessions[&id];
            if let Some(a) = &s.answer {
                if s.flying > 0 && (s.produced + s.flying >= a.max_tokens || s.len() >= self.cfg.max_len) {
                    continue; // the token under way is the last one
                }
                if s.pending() == 0 {
                    self.rewind(id, self.sessions[&id].tokens.len().saturating_sub(1));
                }
            }
            let s = &self.sessions[&id];
            if !s.runnable() {
                continue;
            }
            let reading = s.answer.is_none() || s.pending() != 1;
            if !reading {
                speaking += 1;
            } else if s.answer.is_some() {
                waiting += 1;
                unread += s.pending();
            }
            let (idle, priority, last_used) = s.order();
            line.push(((idle, priority), reading, last_used, id));
        }
        // Among equals those who speak already come first. A more important newcomer has to come before them, or else it
        // would find all memory taken by this very step, every time.
        line.sort_unstable();

        let mut budget = self.budget(speaking, waiting, unread);
        let whole = budget;
        let mut protected = HashSet::new();
        let (mut decode, mut prefill) = (Vec::new(), Vec::new());
        for (_, reading, _, id) in line {
            if reading && self.sessions[&id].kv_len == 0 && (budget == 0 || !self.admit(id, &protected)) {
                continue;
            }
            // Someone before may have taken this one's blocks, so look again.
            let s = &self.sessions[&id];
            let n = if reading { s.pending().min(budget) } else { 1 };
            let batch = if reading { &mut prefill } else { &mut decode };
            if n == 0 || batch.len() == self.cfg.max_batch || !s.runnable() || (!reading && s.pending() != 1) {
                continue;
            }
            if !self.reserve(id, s.kv_len + n, &protected) {
                continue;
            }
            protected.insert(id);
            batch.push((id, n));
            if reading {
                budget -= n;
            }
        }
        self.crowd = self.crowd.saturating_sub(whole - budget);
        decode.append(&mut prefill);
        if decode.is_empty() {
            self.give_up();
            return decode;
        }
        let lone = |&&(id, _): &&(Id, usize)| self.sessions[&id].answer.is_some() && self.sessions[&id].pending() == 1;
        let decoding = decode.iter().filter(lone).count();
        self.stats.decode_tokens += decoding;
        self.stats.prefill_tokens += decode.iter().map(|(_, n)| n).sum::<usize>() - decoding;
        decode
    }

    /// How many tokens to read. Many small steps would interrupt those who listen more often, and end no sooner.
    fn budget(&mut self, speaking: usize, waiting: usize, unread: usize) -> usize {
        let cfg = &self.cfg;
        let mut budget = cfg.prefill_budget;
        if waiting > 0 && waiting * 4 >= speaking {
            if cfg.waves > 0 {
                // Everyone who speaks pauses once per step, so there should be few. What is left shrinks from step to
                // step, but these must not, nor may the last ones to wait be read bit by bit.
                self.crowd = unread;
                let wave = self.wave.max(unread.div_ceil(cfg.waves));
                self.wave = wave.min(cfg.max_prefill).min(self.wave.max(budget * waiting));
            } else {
                budget = budget.max((budget * waiting).min(cfg.max_prefill));
            }
        } else if waiting == 0 || self.crowd == 0 {
            self.wave = 0;
        }
        budget.max(self.wave)
    }

    /// Nothing fits, even after taking back what can be: fail one request rather than spin. A step under way may free
    /// some space, so wait for that first.
    fn give_up(&mut self) {
        let answering = self.sessions.iter().filter(|(_, s)| s.answer.is_some());
        let Some((&id, _)) = answering.min_by_key(|(_, s)| s.order()).filter(|_| self.flight.is_none()) else { return };
        let s = self.session(id);
        let event = Event {
            sid: s.sid.clone(),
            tag: s.tag.clone(),
            token: None,
            end: s.tokens.len(),
            finish: Some(Finish::Overloaded),
            cached: None,
        };
        s.end();
        self.drop_kv(id);
        self.events.push(event);
    }

    fn launch(&mut self, batch: &[(Id, usize)]) -> Flight<B::Step> {
        let (mut rows, mut owners) = (Vec::with_capacity(batch.len()), Vec::new());
        for &(id, n) in batch {
            let s = &self.sessions[&id];
            let (start, end) = (s.kv_len, s.kv_len + n);
            let known = &s.tokens[start..end.min(s.tokens.len())];
            let mut tokens: Vec<Token> = known.iter().copied().map(Token::Known).collect();
            if end > s.tokens.len() {
                let nth = self.flight.as_ref().and_then(|f| f.owners.iter().position(|(owner, _)| *owner == id));
                tokens.push(Token::Coming(nth.expect("a token that is not in the log is under way")));
            }
            let answer = s.answer.is_some() && n == s.pending();
            if answer {
                owners.push((id, s.epoch));
            }
            let blocks = s.blocks[..end.div_ceil(self.cfg.block_size)].to_vec();
            rows.push(Row { tokens, start, blocks, answer });
        }
        let step = self.backend.start(&rows, self.flight.as_ref().map(|f| &f.step));
        for (&(id, n), row) in batch.iter().zip(&rows) {
            let s = self.session(id);
            s.kv_len += n;
            s.flying += usize::from(row.answer);
            self.publish(id);
        }
        self.stats.steps += 1;
        Flight { step, owners }
    }

    /// Waits for the step under way and adds its tokens to the logs.
    fn land(&mut self) {
        let Some(Flight { step, owners }) = self.flight.take() else { return };
        for ((id, epoch), token) in owners.into_iter().zip(self.backend.finish(step)) {
            if self.sessions.get(&id).is_some_and(|s| s.epoch == epoch && s.flying > 0) {
                self.accept(id, token);
            }
        }
    }

    fn accept(&mut self, id: Id, token: u32) {
        let max_len = self.cfg.max_len;
        let s = self.session(id);
        s.tokens.push(token);
        s.flying -= 1;
        s.produced += 1;
        self.publish(id);
        let s = self.session(id);
        let Some(params) = &s.answer else { return };
        let finish = if params.stop_ids.contains(&token) && !params.ignore_eos {
            Some(Finish::Stop)
        } else if s.produced >= params.max_tokens || s.tokens.len() >= max_len {
            Some(Finish::Length)
        } else {
            None
        };
        let event = Event {
            sid: s.sid.clone(),
            tag: s.tag.clone(),
            token: Some(token),
            end: s.tokens.len(),
            finish,
            cached: (s.produced == 1).then_some(s.cached),
        };
        if finish.is_some() {
            s.end();
        }
        self.events.push(event);
    }
}
