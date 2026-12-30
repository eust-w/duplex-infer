//! Who speaks when, for chat models that were trained on turns.
//!
//! What clients say and the tokens of the engine go in, edits for the engine and messages to the client come out. Nothing
//! here waits for anything, so every race can be tested step by step.
use std::sync::Arc;

use serde_json::{Map, Value, json};

use crate::chat::{ChatFormat, Error, Words};
use crate::engine::{Edit, Event, Finish, Generate, Keep, Params};
use crate::fields::Fields;

/// What happens if the user says something while the model speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Policy {
    /// The model stops.
    Interrupt,
    /// The model goes on, and once the user is done, takes up in the middle of its answer what they said.
    Inject,
    /// The model finishes its answer first.
    Queue,
}

#[derive(Clone)]
struct Response {
    id: String,
    words: Words,
    said: Vec<u32>,
    /// How long the log was after each token.
    ends: Vec<usize>,
    /// How many tokens the client reports as played.
    heard: Option<usize>,
    running: bool,
}

impl Response {
    fn new(id: String) -> Self {
        Self { id, words: Words::default(), said: Vec::new(), ends: Vec::new(), heard: None, running: true }
    }

    /// Ends it, and says so.
    fn done(&mut self, reason: &str, kept: Option<usize>) -> Value {
        self.running = false;
        let mut out = json!({"type": "response.done", "response_id": self.id, "reason": reason, "tokens": self.ends.len(),
            "kept_tokens": kept.unwrap_or(self.ends.len())});
        if let Some(first) = self.ends.first() {
            out["input_tokens"] = json!(first - 1);
        }
        out
    }

    /// The text that a token adds.
    fn hear(&mut self, format: &ChatFormat, token: u32, last: bool) -> String {
        self.said.push(token);
        self.words.push(format, token, last)
    }
}

/// Edits for the engine, and messages to the client.
pub type Outcome = (Vec<Edit>, Vec<Value>);

pub struct Conversation {
    format: Arc<ChatFormat>,
    policy: Policy,
    thinking: bool,
    params: Params,
    /// Goes before the first thing that the user says.
    first: Vec<u32>,
    /// Whether something goes before the turn of the user in the log.
    led: bool,
    /// The user's turn in the log, unless it is answered.
    text: Option<String>,
    /// Its tokens, which are kept after that, so that the turn can be opened again.
    ids: Vec<u32>,
    /// The last turn that was answered.
    asked: String,
    response: Option<Response>,
    /// Put into the answer under way, and waiting for its first token.
    next: Option<Response>,
    /// What the user says while the model keeps talking.
    buffer: String,
    buffer_committed: bool,
    /// The answer that new input has interrupted, and what it answers.
    cut: Option<(Response, String)>,
    failed: Option<&'static str>,
    answers: usize,
}

fn refused<T>(why: impl Into<String>) -> Result<T, Error> {
    Err(Error::Refused(why.into()))
}

impl Conversation {
    /// options: those of session.create. Also returns what the log starts with.
    pub fn new(format: Arc<ChatFormat>, options: &Map<String, Value>) -> Result<(Self, Edit), Error> {
        const KNOWN: [&str; 9] =
            ["instructions", "policy", "thinking", "max_tokens", "temperature", "top_p", "priority", "tools", "respond"];
        if let Some(name) = options.keys().find(|k| !KNOWN.contains(&k.as_str())) {
            return refused(format!("unknown option {name:?}"));
        }
        let o = Fields(options);
        if o.is_set("tools") {
            return refused("calls of functions are not supported yet");
        }
        let policy = match o.text("policy")? {
            None | Some("interrupt") => Policy::Interrupt,
            Some("inject") => Policy::Inject,
            Some("queue") => Policy::Queue,
            Some(_) => return refused("policy has to be interrupt, inject or queue"),
        };
        let params = Params {
            max_tokens: o.count("max_tokens")?.unwrap_or(512),
            temperature: o.float("temperature")?.unwrap_or(0.6) as f32,
            top_p: o.float("top_p")?.unwrap_or(0.95) as f32,
            priority: o.int("priority")?.unwrap_or(0),
            stop_ids: format.stops.clone(),
            ..Params::default()
        };
        params.check().map_err(|e| Error::Refused(e.to_string()))?;
        let (start, first) = format.begin(o.text("instructions")?.unwrap_or_default())?;
        let new = Self {
            format,
            policy,
            thinking: o.is_set("thinking"),
            params,
            first,
            led: false,
            text: None,
            ids: Vec::new(),
            asked: String::new(),
            response: None,
            next: None,
            buffer: String::new(),
            buffer_committed: false,
            cut: None,
            failed: None,
            answers: 0,
        };
        Ok((new, Edit { append: start, ..Edit::default() }))
    }

    /// Ends answers at these tokens rather than at those of the model, to be able to follow made-up models.
    pub fn stop_at(&mut self, tokens: Vec<u32>) {
        self.params.stop_ids = tokens;
    }

    /// What the client says.
    pub fn handle(&mut self, message: &Map<String, Value>) -> Result<Outcome, Error> {
        if let Some(why) = self.failed {
            return refused(format!("session is unusable: {why}"));
        }
        let m = Fields(message);
        match m.text("type")?.unwrap_or_default() {
            kind @ ("input.append" | "input.update") => {
                let Some(text) = m.text("text")? else { return refused(format!("{kind} needs a string 'text'")) };
                Ok(self.input(text, kind == "input.update"))
            }
            "input.commit" => self.commit(),
            "response.resume" => self.resume(),
            "response.cancel" => {
                if !self.speaking() {
                    return Ok(Outcome::default());
                }
                let (mut edits, mut out, _) = self.interrupt("cancelled");
                let (more, created) = self.flush()?;
                edits.extend(more);
                out.extend(created);
                Ok((edits, out))
            }
            "playback" => {
                let id = m.get("response_id").and_then(Value::as_str);
                if let Some(r) = self.response.as_mut().filter(|r| Some(r.id.as_str()) == id) {
                    let Some(tokens) = m.int("tokens")? else { return refused("playback needs a number of tokens") };
                    let tokens = usize::try_from(tokens).unwrap_or(0).min(r.ends.len());
                    r.heard = Some(tokens.max(r.heard.unwrap_or(0)));
                }
                Ok(Outcome::default())
            }
            other => refused(format!("unknown message type {other:?}")),
        }
    }

    fn generating(&self) -> bool {
        self.next.is_some() || self.response.as_ref().is_some_and(|r| r.running)
    }

    /// Generating, or generated but by the client's account still being played out.
    fn speaking(&self) -> bool {
        self.generating() || self.response.as_ref().is_some_and(|r| r.heard.is_some_and(|h| h < r.ends.len()))
    }

    fn input(&mut self, text: &str, replace: bool) -> Outcome {
        if self.policy != Policy::Interrupt && self.generating() {
            if replace {
                self.buffer.clear();
            }
            self.buffer += text;
            return Outcome::default();
        }
        let (mut edits, mut out) = Outcome::default();
        if self.policy == Policy::Interrupt && self.speaking() {
            let stopped;
            (edits, out, stopped) = self.interrupt("interrupted");
            self.cut = Some((stopped, self.asked.clone()));
        }
        let before = if replace { "" } else { self.text.as_deref().unwrap_or_default() };
        let text = [before, text].concat();
        edits.push(self.write_user(text));
        (edits, out)
    }

    /// Makes the open turn of the user read `text`, with every token kept that did not change.
    ///
    /// To cut the whole turn into tokens again keeps the log the same as if all had been said at once, and makes words that are
    /// corrected the same thing as words that are added.
    fn write_user(&mut self, text: String) -> Edit {
        let follows = self.response.is_some();
        let edit;
        if self.text.is_none() {
            let header = if follows { &self.format.next_user } else { &self.first };
            self.led = !header.is_empty();
            let ids = self.format.words(&text, self.led);
            edit = Edit {
                close: follows.then_some(self.format.eos),
                append: header.clone(),
                mark: Some("user".into()),
                tail: ids.clone(),
                ..Edit::default()
            };
            self.response = None;
            self.ids = ids;
        } else {
            let ids = self.format.words(&text, self.led);
            let same = ids.iter().zip(&self.ids).take_while(|(a, b)| a == b).count();
            let keep = Some(Keep::From("user".into(), same as i64));
            edit = Edit { keep, append: ids[same..].to_vec(), ..Edit::default() };
            self.ids = ids;
        }
        self.text = Some(text);
        edit
    }

    /// What interrupted the answer was noise, or no more than an "uh-huh": forget it, and carry on from the last token that
    /// was heard.
    fn resume(&mut self) -> Result<Outcome, Error> {
        let Some((mut r, asked)) = self.cut.take() else {
            return refused("no answer was interrupted, or new input has been committed since");
        };
        let Some(&end) = r.ends.last() else {
            let write = self.write_user(asked); // nothing had been heard: answer again
            let (mut edits, out) = self.commit()?;
            edits.insert(0, write);
            return Ok((edits, out));
        };
        self.text = None;
        let heard = r.ends.len();
        let mut out = vec![json!({"type": "response.resumed", "response_id": r.id, "tokens": heard})];
        r.words = Words::default();
        for token in std::mem::take(&mut r.said).into_iter().take(heard) {
            r.hear(&self.format, token, false);
        }
        let mut edit = Edit { keep: Some(Keep::To(end as i64)), ..Edit::default() };
        match self.params.max_tokens.saturating_sub(heard) {
            0 => out.push(r.done("length", None)),
            left => {
                (r.running, r.heard) = (true, Some(heard));
                edit.generate = Generate::Start(Params { max_tokens: left, ..self.params.clone() });
                edit.tag = Some(r.id.clone());
            }
        }
        self.response = Some(r);
        Ok((vec![edit], out))
    }

    /// Has the user's turn answered.
    fn start(&mut self) -> (Edit, Response) {
        self.cut = None;
        self.first.clone_from(&self.format.user);
        self.answers += 1;
        let r = Response::new(format!("resp_{}", self.answers));
        self.asked = self.text.take().unwrap_or_default();
        let edit = Edit {
            append: self.format.opening(self.thinking),
            generate: Generate::Start(self.params.clone()),
            tag: Some(r.id.clone()),
            ..Edit::default()
        };
        (edit, r)
    }

    fn commit(&mut self) -> Result<Outcome, Error> {
        if self.generating() {
            if self.buffer.is_empty() {
                return refused("nothing to commit");
            }
            if self.policy == Policy::Queue || self.next.is_some() {
                self.buffer_committed = true;
                return Ok(Outcome::default());
            }
            // The answer under way stays in the context, and the output goes on without a stop.
            let speaking = self.response.clone();
            let buffer = std::mem::take(&mut self.buffer);
            let write = self.write_user(buffer);
            let (start, next) = self.start();
            (self.next, self.response) = (Some(next), speaking); // which drains until the first token of the new one shows up
            return Ok((vec![write, start], Vec::new()));
        }
        if self.text.as_ref().is_none_or(String::is_empty) {
            return refused("nothing to commit");
        }
        let (start, r) = self.start();
        let created = json!({"type": "response.created", "response_id": r.id});
        self.response = Some(r);
        Ok((vec![start], vec![created]))
    }

    /// Moves input that was held back into the log, once the model has stopped talking.
    fn flush(&mut self) -> Result<Outcome, Error> {
        if self.buffer.is_empty() {
            return Ok(Outcome::default());
        }
        let text = self.text.clone().unwrap_or_default() + &std::mem::take(&mut self.buffer);
        let write = self.write_user(text);
        if !std::mem::take(&mut self.buffer_committed) {
            return Ok((vec![write], Vec::new()));
        }
        let (mut edits, out) = self.commit()?;
        edits.insert(0, write);
        Ok((edits, out))
    }

    /// Stops the answer, and also returns what is left of it.
    fn interrupt(&mut self, reason: &str) -> (Vec<Edit>, Vec<Value>, Response) {
        let mut out = Vec::new();
        if let Some(next) = self.next.take() {
            // It has not said anything so far, and it is the one that is stopped.
            if let Some(r) = self.response.as_mut().filter(|r| r.running) {
                out.push(r.done("spliced", None));
            }
            out.push(json!({"type": "response.created", "response_id": next.id}));
            self.response = Some(next);
        }
        let mut r = self.response.take().expect("only what speaks is interrupted");
        let heard = r.heard.unwrap_or(r.ends.len());
        out.push(if r.running {
            r.done(reason, Some(heard))
        } else {
            json!({"type": "response.truncated", "response_id": r.id, "kept_tokens": heard})
        });
        r.ends.truncate(heard);
        let keep = match r.ends.last() {
            Some(&end) => {
                self.response = Some(r.clone());
                Keep::To(end as i64)
            }
            None => {
                // Nothing was heard, so the turn had not really ended: let the user carry on with it.
                self.text = Some(self.asked.clone());
                Keep::From("user".into(), self.ids.len() as i64)
            }
        };
        (vec![Edit { keep: Some(keep), generate: Generate::Stop, ..Edit::default() }], out, r)
    }

    /// What the engine says.
    pub fn on_event(&mut self, e: &Event) -> Outcome {
        let mut out = Vec::new();
        if self.next.as_ref().is_some_and(|n| e.tag.as_ref() == Some(&n.id)) {
            if let Some(r) = self.response.as_mut().filter(|r| r.running) {
                out.push(r.done("spliced", None));
            }
            self.response = self.next.take();
            out.extend(self.response.iter().map(|r| json!({"type": "response.created", "response_id": r.id})));
        }
        let Some(token) = e.token else {
            if self.failed.is_some() {
                return (Vec::new(), out); // said already; stopping, below, fails as well if the log is full
            }
            let why = e.finish.map_or("", Finish::name);
            out.push(json!({"type": "error", "message": why}));
            if let Some(r) = self.response.as_mut().filter(|r| r.running) {
                out.push(r.done("error", None));
            }
            if e.finish == Some(Finish::Overloaded) {
                return (Vec::new(), out); // the log is as it was, only this answer was given up
            }
            self.failed = Some(why);
            return (vec![Edit { generate: Generate::Stop, ..Edit::default() }], out);
        };
        let Some(r) = self.response.as_mut().filter(|r| r.running && e.tag.as_ref() == Some(&r.id)) else {
            return (Vec::new(), out); // made before an interruption took effect, and taken back already
        };
        if e.finish != Some(Finish::Stop) {
            r.ends.push(e.end); // the token that ends an answer is never played
        }
        let text = r.hear(&self.format, token, e.finish.is_some());
        if !text.is_empty() {
            out.push(json!({"type": "response.delta", "response_id": r.id, "text": text, "tokens": r.ends.len()}));
        }
        let mut edits = Vec::new();
        if let Some(finish) = e.finish {
            out.push(r.done(finish.name(), None));
            if self.next.is_none()
                && let Ok((more, created)) = self.flush()
            {
                edits = more;
                out.extend(created);
            }
        } else if self.policy == Policy::Inject && self.buffer_committed && self.next.is_none() {
            self.buffer_committed = false;
            edits = self.commit().unwrap_or_default().0;
        }
        (edits, out)
    }
}
