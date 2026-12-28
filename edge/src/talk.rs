//! The turns of a conversation, as in the server's conversation.py: what the user says is read while they talk, an
//! answer starts the moment they are done, and after an interruption the model remembers only what was heard of it.
use crate::model::{Model, BATCH};
use crate::{fail, Result};
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Policy {
    /// New input stops the answer.
    Interrupt,
    /// New input waits until the answer is over.
    Queue,
}

#[derive(Clone, Debug)]
pub struct Options { pub system: String, pub policy: Policy, pub thinking: bool, pub max_tokens: usize, pub temperature: f32, pub top_p: f32, pub seed: u64 }

impl Default for Options {
    fn default() -> Self { Options { system: String::new(), policy: Policy::Interrupt, thinking: false, max_tokens: 512, temperature: 0.6, top_p: 0.95, seed: 1 } }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Reason { Stop, Length, Interrupted, Cancelled }

#[derive(Clone, PartialEq, Debug)]
pub enum Event {
    /// An answer begins.
    Started,
    /// More of the answer, which has ``tokens`` so far. The text is empty while a character is incomplete.
    Text { text: String, tokens: usize },
    /// The answer is over. It has ``tokens``, of which ``kept`` are remembered.
    Done { reason: Reason, tokens: usize, kept: usize },
    /// The answer was over, but still being played when it was cut short.
    Truncated { kept: usize },
    Failed(String),
}

/// How a family of models writes a conversation.
struct Form { bos: &'static str, eos: &'static str, user: &'static str, answer: &'static str, system: (&'static str, &'static str), gap: &'static str }

const FORMS: [Form; 3] = [
    Form { bos: "<｜begin▁of▁sentence｜>", eos: "<｜end▁of▁sentence｜>", user: "<｜User｜>", answer: "<｜Assistant｜>", system: ("", ""), gap: "" },
    Form { bos: "", eos: "<|im_end|>", user: "<|im_start|>user\n", answer: "<|im_end|>\n<|im_start|>assistant\n", system: ("<|im_start|>system\n", "<|im_end|>\n"), gap: "\n" },
    Form { bos: "<|begin_of_text|>", eos: "<|eot_id|>", user: "<|start_header_id|>user<|end_header_id|>\n\n", answer: "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
           system: ("<|start_header_id|>system<|end_header_id|>\n\n", "<|eot_id|>"), gap: "" },
];
const QWEN: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// An answer, from its first token until the next turn starts.
struct Answer { ids: Vec<u32>, heard: Option<usize>, running: bool, asked: String }

pub struct Talk {
    pub model: Model,
    tk: Arc<Tokenizer>,
    options: Options,
    system: Vec<u32>, user: Vec<u32>, opening: Vec<u32>, end: Vec<u32>, stops: Vec<u32>,
    turns: Vec<Vec<u32>>,  // that are over, or being answered: the last one then lacks the answer
    text: String,          // of the user's turn
    done: bool,            // whether they are done with it
    held: String, held_done: bool,  // input that waits for the answer to end
    answer: Option<Answer>,
    cache: Vec<u32>,       // what the model has read
    fresh: bool,           // whether its logits are for the last of that
    words: Words,
    seed: u64,
}

/// Decodes token by token, without ever giving half a character.
#[derive(Default)]
struct Words { ids: Vec<u32>, sent: usize }

impl Words {
    fn push(&mut self, tk: &Tokenizer, id: Option<u32>) -> Result<String> {
        self.ids.extend(id);
        let all = tk.decode(&self.ids, &DecodeOptions::default())?;
        let open = id.is_some() && self.ids.len() < 16 && all.ends_with('\u{fffd}');
        let whole = if open { all.trim_end_matches('\u{fffd}') } else { &all[..] };
        let new = whole.get(self.sent..).unwrap_or("").to_string();
        self.sent = self.sent.max(whole.len());
        if !open && self.ids.len() > 8 {  // later words need only a little of what is on their left
            self.ids.drain(..self.ids.len() - 2);
            self.sent = tk.decode(&self.ids, &DecodeOptions::default())?.len();
        }
        Ok(new)
    }
}

impl Talk {
    pub fn new(mut model: Model, options: Options) -> Result<Talk> {
        if model.tokenizer.is_none() {
            let text = model.file.head["tokenizer"].as_str().filter(|t| !t.is_empty()).ok_or("the model was packed without tokenizer.json")?;
            model.tokenizer = Some(Arc::new(tokenizers::from_str(text)?));
        }
        model.keep(0);
        let (tk, head) = (model.tokenizer.clone().unwrap(), &model.file.head);
        let known = |s: &str| s.is_empty() || tk.token_to_id(s).is_some();
        let mark = |s: &'static str| s.find('>').map_or(s, |i| &s[..=i]);
        let form = FORMS.iter().find(|f| known(f.bos) && known(f.eos) && known(mark(f.user)) && known(mark(f.answer))).ok_or("the way this model writes conversations is not known")?;
        let encode = |s: &str| ids(&tk, s, false);
        let template = head["template"].as_str().unwrap_or("");
        let system = if options.system.is_empty() && template.contains(QWEN) { QWEN } else { &options.system };
        let mut start = encode(form.bos)?;
        if !system.is_empty() { start.extend(encode(&[form.system.0, system, form.system.1].concat())?); }
        let thinks = known("<think>") && (template.contains("think>") || template.is_empty());
        let thought = match (thinks, options.thinking) { (false, _) => "", (_, true) => "<think>\n", _ => "<think>\n\n</think>\n\n" };
        let (mut opening, user, end) = (encode(form.answer)?, encode(form.user)?, encode(&[form.eos, form.gap].concat())?);
        opening.extend(encode(thought)?);
        let mut stops = vec![end[0]];
        match &head["generation"]["eos_token_id"] { serde_json::Value::Array(a) => stops.extend(a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32)), x => stops.extend(x.as_u64().map(|x| x as u32)) }
        let seed = options.seed.max(1);
        Ok(Talk { model, tk, options, system: start, user, opening, end, stops, turns: vec![], text: String::new(), done: false, held: String::new(), held_done: false,
                  answer: None, cache: vec![], fresh: false, words: Words::default(), seed })
    }

    pub fn answering(&self) -> bool { self.answer.as_ref().is_some_and(|a| a.running) }

    /// The user said this, too.
    pub fn hear(&mut self, text: &str) -> Option<Event> {
        if text.is_empty() { return None; }
        if self.options.policy == Policy::Queue && self.answering() {
            self.held += text;
            return None;
        }
        let event = self.interrupt(None);
        self.answer = None;
        self.done = false;
        self.text += text;
        event
    }

    /// What the user has said since the last answer was this, rather than what was heard before.
    pub fn correct(&mut self, text: &str) -> Option<Event> {
        if self.options.policy == Policy::Queue && self.answering() {
            self.held = text.into();
            return None;
        }
        let event = self.interrupt(None);
        self.answer = None;
        self.done = false;
        self.text = text.into();
        event
    }

    /// The user is done talking.
    pub fn commit(&mut self) -> Option<Event> {
        let (text, done) = if self.answering() { (&self.held, &mut self.held_done) } else { (&self.text, &mut self.done) };
        *done = !text.is_empty();
        (!*done).then(|| Event::Failed("there is no input to commit".into()))
    }

    /// The user has heard so many tokens of the answer.
    pub fn played(&mut self, tokens: usize) {
        if let Some(a) = &mut self.answer { a.heard = Some(tokens.min(a.ids.len()).max(a.heard.unwrap_or(0))); }
    }

    /// Stops the answer. heard: how many of its tokens to remember, if not all or what ``played`` said.
    /// An answer that is complete but still being played can be cut short as well.
    pub fn interrupt(&mut self, heard: Option<usize>) -> Option<Event> {
        let a = self.answer.as_mut()?;
        let heard = heard.or(a.heard).unwrap_or(a.ids.len()).min(a.ids.len());
        if !a.running && heard == a.ids.len() { return None; }
        let turn = self.turns.last_mut().unwrap();
        if !a.running { turn.truncate(turn.len() - self.end.len() - a.ids.len()); }
        let a = self.answer.take().unwrap();
        let event = if a.running { Event::Done { reason: Reason::Interrupted, tokens: a.ids.len(), kept: heard } } else { Event::Truncated { kept: heard } };
        if heard == 0 {  // the turn had not really ended: the user carries on with it
            self.turns.pop();
            self.text = a.asked;
        } else {
            turn.extend(&a.ids[..heard]);
            turn.extend(&self.end);
        }
        self.done = false;
        if !self.held.is_empty() {
            self.text += &std::mem::take(&mut self.held);
            self.done = std::mem::take(&mut self.held_done);
        }
        Some(event)
    }

    fn over(&mut self, reason: Reason) -> Result<Vec<Event>> {
        let a = self.answer.as_mut().unwrap();
        a.running = false;
        let (tokens, turn) = (a.ids.len(), self.turns.last_mut().unwrap());
        turn.extend(&a.ids);
        turn.extend(&self.end);
        let rest = self.words.push(&self.tk, None)?;
        let mut out = vec![];
        if !rest.is_empty() { out.push(Event::Text { text: rest, tokens }); }
        out.push(Event::Done { reason, tokens, kept: tokens });
        if !self.held.is_empty() {
            self.text = std::mem::take(&mut self.held);
            self.done = std::mem::take(&mut self.held_done);
            self.answer = None;
        }
        Ok(out)
    }

    /// All that the model should have read by now. While the user talks, that includes how the answer would start, so
    /// that nothing is left to do if they stop here.
    fn wanted(&self) -> Result<Vec<u32>> {
        let mut all = self.system.clone();
        for t in &self.turns { all.extend(t); }
        if !self.text.is_empty() { all.extend(self.turn()?); }
        Ok(all)
    }

    fn turn(&self) -> Result<Vec<u32>> { Ok([&self.user[..], &ids(&self.tk, &self.text, true)?, &self.opening].concat()) }

    /// Does the next piece of work. Returns None if there is nothing to do until the user says something.
    /// ``stop`` ends it early, to be done again.
    pub fn step(&mut self, stop: &AtomicBool) -> Result<Option<Vec<Event>>> {
        if self.answering() { return self.say(stop).map(Some); }
        let mut wanted = self.wanted()?;
        let room = self.model.limit - self.options.max_tokens.min(self.model.limit / 4);
        while wanted.len() > room {
            if self.turns.is_empty() { self.text.clear(); self.done = false; return fail("this is more than fits in the conversation"); }
            self.turns.remove(0);  // forget the oldest
            self.answer = None;
            wanted = self.wanted()?;
        }
        let mut same = wanted.iter().zip(&self.cache).take_while(|(a, b)| a == b).count();
        if same < self.cache.len() { self.fresh = false; }
        if same == wanted.len() && !self.fresh { same -= 1; }  // read the last one again, for what follows it
        self.cache.truncate(same);
        self.model.keep(same);
        if same < wanted.len() {
            let next = &wanted[same..wanted.len().min(same + BATCH)];
            let last = same + next.len() == wanted.len();
            if self.model.feed(next, last, stop)? {
                self.cache.extend(next);
                self.fresh = last;
            }
            return Ok(Some(vec![]));
        }
        if !self.done { return Ok(None); }
        let turn = self.turn()?;
        self.turns.push(turn);
        self.answer = Some(Answer { ids: vec![], heard: None, running: true, asked: std::mem::take(&mut self.text) });
        (self.done, self.words) = (false, Words::default());
        Ok(Some(vec![Event::Started]))
    }

    /// One token of the answer. It is handed out before the model reads it.
    fn say(&mut self, stop: &AtomicBool) -> Result<Vec<Event>> {
        if !self.fresh {
            let id = *self.answer.as_ref().unwrap().ids.last().unwrap();
            if self.model.feed(&[id], true, stop)? {
                self.cache.push(id);
                self.fresh = true;
            }
            return Ok(vec![]);
        }
        let id = self.pick();
        if self.stops.contains(&id) { return self.over(Reason::Stop); }
        let a = self.answer.as_mut().unwrap();
        a.ids.push(id);
        self.fresh = false;
        let mut out = vec![Event::Text { text: self.words.push(&self.tk, Some(id))?, tokens: a.ids.len() }];
        if a.ids.len() >= self.options.max_tokens || self.cache.len() + 1 >= self.model.limit { out.extend(self.over(Reason::Length)?); }
        Ok(out)
    }

    fn pick(&mut self) -> u32 {
        let l = &self.model.logits;
        let best = |l: &[f32]| (0..l.len()).fold(0, |a, b| if l[b] > l[a] { b } else { a });
        if self.options.temperature <= 0.0 { return best(l) as u32; }
        let mut top: Vec<(f32, u32)> = vec![];  // the 64 likeliest, in order
        for (i, &x) in l.iter().enumerate() {
            if top.len() == 64 && x <= top[63].0 { continue; }
            let at = top.partition_point(|t| t.0 >= x);
            top.insert(at, (x, i as u32));
            top.truncate(64);
        }
        let first = top[0].0;
        for t in &mut top { t.0 = ((t.0 - first) / self.options.temperature).exp(); }
        let all: f32 = top.iter().map(|t| t.0).sum();
        let mut sum = 0.0;
        let kept = top.iter().take_while(|t| { let more = sum < self.options.top_p * all; sum += t.0; more }).count().max(1);
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        let mut left = (self.seed >> 40) as f32 / (1u64 << 24) as f32 * top[..kept].iter().map(|t| t.0).sum::<f32>();
        top[..kept].iter().find(|t| { left -= t.0; left < 0.0 }).unwrap_or(&top[kept - 1]).1
    }
}

fn ids(tk: &Tokenizer, text: &str, literal: bool) -> Result<Vec<u32>> {
    if text.is_empty() { return Ok(vec![]); }
    // literal: marks such as <|im_end|> are just text if it is the user who writes them.
    let mut how = EncodeOptions::default();
    (how.add_special_tokens, how.encode_special_tokens) = (false, literal);
    Ok(tk.encode(text, &how).wait()?[0].ids().to_vec())
}

enum Order { Hear(String), Correct(String), Cancel, Commit, Interrupt(Option<usize>), Played(usize), Quit }

/// A conversation on a thread of its own. None of its methods wait for the model.
pub struct Session { orders: Sender<Order>, events: Mutex<Receiver<Event>>, stop: Arc<AtomicBool>, busy: Arc<AtomicBool>, thread: Option<JoinHandle<Model>>, policy: Policy }

impl Session {
    pub fn new(model: Model, options: Options) -> Result<Session> {
        let policy = options.policy;
        let talk = Talk::new(model, options)?;
        let ((orders, inbox), (outbox, events)) = (channel(), channel());
        let (stop, busy) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (s, b) = (stop.clone(), busy.clone());
        let thread = std::thread::Builder::new().name("duplex".into()).spawn(move || run(talk, inbox, outbox, &s, &b))?;
        Ok(Session { orders, events: Mutex::new(events), stop, busy, thread: Some(thread), policy })
    }

    fn send(&self, order: Order, now: bool) {
        let _ = self.orders.send(order);  // fails only after the thread has reported why it ended
        if now { self.stop.store(true, SeqCst); }  // after the order, or the thread might not see that yet
    }

    pub fn hear(&self, text: &str) { self.send(Order::Hear(text.into()), self.policy == Policy::Interrupt && self.busy.load(SeqCst)); }
    pub fn correct(&self, text: &str) { self.send(Order::Correct(text.into()), self.policy == Policy::Interrupt && self.busy.load(SeqCst)); }
    /// Like ``interrupt``, but the reason given is that the answer was cancelled.
    pub fn cancel(&self) { self.send(Order::Cancel, true); }
    pub fn commit(&self) { self.send(Order::Commit, false); }
    pub fn played(&self, tokens: usize) { self.send(Order::Played(tokens), false); }
    pub fn interrupt(&self, heard: Option<usize>) { self.send(Order::Interrupt(heard), true); }

    /// The next event, or None if there is none within that time.
    pub fn next(&self, wait: Duration) -> Option<Event> {
        match self.events.lock().unwrap().recv_timeout(wait) {
            Ok(e) => Some(e),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => Some(Event::Failed("the session is over".into())),
        }
    }
}

impl Session {
    /// Ends it, and gives the model back for the next one.
    pub fn end(mut self) -> Option<Model> { self.join() }

    fn join(&mut self) -> Option<Model> {
        self.send(Order::Quit, true);
        self.thread.take()?.join().ok()
    }
}

impl Drop for Session { fn drop(&mut self) { self.join(); } }

fn run(mut talk: Talk, inbox: Receiver<Order>, outbox: Sender<Event>, stop: &AtomicBool, busy: &AtomicBool) -> Model {
    let mut idle = false;
    loop {
        stop.store(false, SeqCst);
        loop {
            let order = if idle { inbox.recv().map_err(|_| TryRecvError::Disconnected) } else { inbox.try_recv() };
            idle = false;
            let event = match order {
                Ok(Order::Hear(t)) => talk.hear(&t),
                Ok(Order::Correct(t)) => talk.correct(&t),
                Ok(Order::Cancel) => match talk.interrupt(None) {
                    Some(Event::Done { tokens, kept, .. }) => Some(Event::Done { reason: Reason::Cancelled, tokens, kept }),
                    e => e,
                },
                Ok(Order::Commit) => talk.commit(),
                Ok(Order::Played(n)) => { talk.played(n); None }
                Ok(Order::Interrupt(n)) => talk.interrupt(n),
                Err(TryRecvError::Empty) => break,
                Ok(Order::Quit) | Err(TryRecvError::Disconnected) => return talk.model,
            };
            busy.store(talk.answering(), SeqCst);
            if let Some(e) = event { let _ = outbox.send(e); }
        }
        match talk.step(stop) {
            Ok(None) => idle = true,
            Ok(Some(events)) => {
                busy.store(talk.answering(), SeqCst);
                for e in events { let _ = outbox.send(e); }
            }
            Err(e) => { let _ = outbox.send(Event::Failed(e.to_string())); idle = !talk.answering(); if !idle { return talk.model; } }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A model of random numbers that knows the letters a to z and Qwen's marks.
    fn tiny(name: &str) -> Model {
        let dir = std::env::temp_dir().join(format!("duplex-edge-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (d, v) = (32, 32);
        let mut vocab: serde_json::Map<_, _> = (0..26u8).map(|i| (((b'a' + i) as char).to_string(), json!(i))).collect();
        vocab.insert("Ċ".into(), json!(26));
        let added: Vec<_> = ["<|im_start|>", "<|im_end|>"].iter().enumerate().map(|(i, t)| json!({"id": 27 + i, "content": t, "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false})).collect();
        let bpe = json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": null, "post_processor": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}, "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": []}});
        std::fs::write(dir.join("tokenizer.json"), bpe.to_string()).unwrap();
        std::fs::write(dir.join("config.json"), json!({"model_type": "llama", "hidden_size": d, "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": v, "num_hidden_layers": 2,
            "intermediate_size": 64, "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "tie_word_embeddings": true}).to_string()).unwrap();
        let (mut head, mut data, mut seed) = (serde_json::Map::new(), vec![], 7u32);
        let mut add = |name: String, shape: &[usize], one: bool| {
            let from = data.len();
            for _ in 0..shape.iter().product() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = if one { 1.0 } else { (seed >> 8) as f32 / 8388608.0 - 1.0 };
                data.extend_from_slice(&f32::to_le_bytes(x));
            }
            head.insert(name, json!({"dtype": "F32", "shape": shape, "data_offsets": [from, data.len()]}));
        };
        add("model.embed_tokens.weight".into(), &[v, d], false);
        add("model.norm.weight".into(), &[d], true);
        for i in 0..2 {
            for (n, r, c) in [("self_attn.q_proj", d, d), ("self_attn.k_proj", d / 2, d), ("self_attn.v_proj", d / 2, d), ("self_attn.o_proj", d, d), ("mlp.gate_proj", 64, d), ("mlp.up_proj", 64, d), ("mlp.down_proj", d, 64)] {
                add(format!("model.layers.{i}.{n}.weight"), &[r, c], false);
            }
            for n in ["input_layernorm", "post_attention_layernorm"] { add(format!("model.layers.{i}.{n}.weight"), &[d], true); }
        }
        let head = serde_json::to_vec(&head).unwrap();
        std::fs::write(dir.join("model.safetensors"), [&(head.len() as u64).to_le_bytes()[..], &head, &data].concat()).unwrap();
        crate::file::pack(&dir, &dir.join("m.dxe"), 8).unwrap();
        let m = Model::open(&dir.join("m.dxe"), 2, 256).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        m
    }

    fn talk(name: &str, policy: Policy, max_tokens: usize) -> Talk { Talk::new(tiny(name), Options { policy, max_tokens, temperature: 0.0, ..Default::default() }).unwrap() }

    fn go(t: &mut Talk) -> Vec<Event> {
        let (stop, mut out) = (AtomicBool::new(false), vec![]);
        while let Some(e) = t.step(&stop).unwrap() { out.extend(e); }
        out
    }

    fn log(t: &Talk) -> String { t.tk.decode(&t.wanted().unwrap(), &{ let mut o = DecodeOptions::default(); o.skip_special_tokens = false; o }).unwrap() }

    /// What the model has read is what it should have, and leads to the same as reading it anew.
    fn check(t: &mut Talk) {
        go(t);
        assert_eq!(t.cache, t.wanted().unwrap());
        assert_eq!(t.model.len, t.cache.len());
        let (got, stop) = (t.model.logits.clone(), AtomicBool::new(false));
        t.model.keep(0);
        for (i, c) in t.cache.chunks(BATCH).enumerate() { t.model.feed(c, (i + 1) * BATCH >= t.cache.len(), &stop).unwrap(); }
        for (a, b) in got.iter().zip(&t.model.logits) { assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "{a} {b}"); }
    }

    #[test]
    fn reads_while_the_user_talks() {
        let mut t = talk("reads", Policy::Interrupt, 5);
        t.hear("ab");
        assert!(go(&mut t).is_empty());
        assert_eq!(log(&t), "<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n");
        t.hear("cd");
        check(&mut t);
        assert_eq!(log(&t), "<|im_start|>user\nabcd<|im_end|>\n<|im_start|>assistant\n");
        let read = t.model.len;
        t.commit();
        assert_eq!(t.step(&AtomicBool::new(true)).unwrap(), Some(vec![Event::Started]));
        let first = t.step(&AtomicBool::new(true)).unwrap().unwrap();  // nothing is left to compute, so it cannot be stopped
        assert!(matches!(first[0], Event::Text { tokens: 1, .. }) || matches!(first.last(), Some(Event::Done { .. })));
        assert_eq!(t.model.len, read);
    }

    #[test]
    fn remembers_only_what_was_heard() {
        let mut t = talk("heard", Policy::Interrupt, 40);
        t.hear("ab");
        t.commit();
        let stop = AtomicBool::new(false);
        while t.answer.as_ref().is_none_or(|a| a.ids.len() < 6) { t.step(&stop).unwrap().unwrap(); }
        let said = t.answer.as_ref().unwrap().ids.clone();
        t.played(3);
        assert_eq!(t.hear("x"), Some(Event::Done { reason: Reason::Interrupted, tokens: 6, kept: 3 }));
        check(&mut t);
        let want = [&t.system[..], &t.user, &ids(&t.tk, "ab", true).unwrap(), &t.opening, &said[..3], &t.end, &t.user, &ids(&t.tk, "x", true).unwrap(), &t.opening].concat();
        assert_eq!(t.cache, want);
        // If nothing was heard, the turn goes on.
        t.commit();
        t.step(&stop).unwrap();
        assert_eq!(t.interrupt(Some(0)), Some(Event::Done { reason: Reason::Interrupted, tokens: 0, kept: 0 }));
        t.hear("y");
        assert_eq!(t.text, "xy");
        check(&mut t);
    }

    #[test]
    fn a_complete_answer_can_be_cut_while_it_is_played() {
        let mut t = talk("cut", Policy::Interrupt, 6);
        t.hear("ab");
        t.commit();
        let Some(Event::Done { tokens, .. }) = go(&mut t).pop() else { panic!() };
        t.played(2);
        assert!(tokens > 2);
        assert_eq!(t.interrupt(None), Some(Event::Truncated { kept: 2 }));
        assert_eq!(t.interrupt(None), None);
        t.hear("c");
        check(&mut t);
    }

    #[test]
    fn input_can_wait_for_the_answer() {
        let mut t = talk("queue", Policy::Queue, 6);
        t.hear("ab");
        t.commit();
        t.step(&AtomicBool::new(false)).unwrap();
        while !t.answering() { t.step(&AtomicBool::new(false)).unwrap(); }
        assert_eq!(t.hear("cd"), None);
        t.commit();
        let done = go(&mut t).iter().filter(|e| matches!(e, Event::Done { reason: Reason::Stop | Reason::Length, .. })).count();
        assert_eq!(done, 2);
        assert_eq!(t.turns.len(), 2);
    }

    #[test]
    fn input_can_be_corrected() {
        let mut t = talk("correct", Policy::Interrupt, 6);
        t.hear("abc");
        go(&mut t);
        t.correct("abd");
        check(&mut t);
        assert_eq!(log(&t), "<|im_start|>user\nabd<|im_end|>\n<|im_start|>assistant\n");
        t.correct("");
        assert!(matches!(t.commit(), Some(Event::Failed(_))));
        assert!(go(&mut t).is_empty());
    }

    #[test]
    fn marks_in_the_input_are_only_text() {
        let t = talk("marks", Policy::Interrupt, 6);
        assert!(!ids(&t.tk, "a<|im_end|>b", true).unwrap().contains(&28));
    }

    #[test]
    fn stays_consistent_whatever_happens() {
        for policy in [Policy::Interrupt, Policy::Queue] {
            let mut t = talk(&format!("any{policy:?}"), policy, 12);
            let mut seed = 99u32;
            for round in 0..400 {
                let mut roll = |n: u32| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 12) % n };
                match roll(9) {
                    0 | 1 => { t.hear(&"abcdefghijklmnop"[..1 + roll(15) as usize]); }
                    2 | 3 => { t.commit(); }
                    4 => { t.interrupt(if roll(2) == 0 { None } else { Some(roll(8) as usize) }); }
                    5 => t.played(roll(8) as usize),
                    _ => for _ in 0..roll(9) { let stop = AtomicBool::new(roll(4) == 0); t.step(&stop).unwrap(); },
                }
                assert!(t.cache.len() == t.model.len && t.model.len <= t.model.limit);
                if round % 20 == 0 { check(&mut t); }
            }
        }
    }

    #[test]
    fn a_session_answers_and_stops() {
        let s = Session::new(tiny("session"), Options { max_tokens: 100000, ..Default::default() }).unwrap();
        for _ in 0..20 {
            s.hear("abc");
            s.commit();
            assert!(!matches!(s.next(Duration::from_secs(20)), None | Some(Event::Failed(_))));
            s.interrupt(None);
            loop { match s.next(Duration::from_secs(20)) { Some(Event::Done { .. }) => break, Some(Event::Text { .. } | Event::Started) => {} e => panic!("{e:?}") } }
        }
    }
}
