//! /v1/completions and /v1/chat/completions as OpenAI has them: one request, one response.
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::chat::{ChatFormat, Error, Reasoning, StopStrings, Words};
use crate::engine::{Edit, Event, Finish, Generate, Params};
use crate::fields::Fields;
use crate::metrics::{Metrics, Timer};
use crate::sampling::Likely;
use crate::service::{Client, Listener};

/// Most answers to one request.
const MOST: usize = 64;

/// How a request wants to be answered.
struct Plan {
    prompt: Vec<u32>,
    params: Params,
    stops: Vec<String>,
    /// How many answers.
    n: usize,
    chat: bool,
    /// Whether to tell the reasoning from the answer, and if so, whether the prompt has started it.
    reasoning: Option<bool>,
    /// Whether to repeat the prompt, and if so, whether that is all.
    echo: Option<bool>,
}

fn refused<T>(why: impl Into<String>) -> Result<T, Error> {
    Err(Error::Refused(why.into()))
}

/// What this version cannot do yet, which would otherwise go unnoticed.
fn missing(body: &Map<String, Value>, chat: bool) -> Result<(), Error> {
    let o = Fields(body);
    if chat && o.is_set("tools") {
        return refused("tools are not supported yet");
    }
    let kind = o.get("response_format").and_then(|f| f["type"].as_str());
    if let Some(kind) = kind.filter(|k| *k != "text") {
        return refused(format!("response_format {kind:?} is not supported yet"));
    }
    if let Some(name) = ["regex", "ebnf"].into_iter().find(|name| o.is_set(name)) {
        return refused(format!("{name} is not supported yet"));
    }
    if !chat && o.is_set("echo") && o.get("logprobs").is_some() {
        return refused("echo along with logprobs is not supported yet");
    }
    Ok(())
}

impl Plan {
    fn new(body: &Map<String, Value>, chat: bool, format: &ChatFormat, max_len: usize) -> Result<Self, Error> {
        missing(body, chat)?;
        let o = Fields(body);
        let (prompt, reasoning) =
            if chat { Self::messages(body, format)? } else { (Self::prompt(o.get("prompt"), format)?, None) };
        let room = max_len.saturating_sub(prompt.len());
        if room == 0 {
            return refused(format!("the prompt has {} tokens, and {max_len} is the limit", prompt.len()));
        }
        let want = o.count("max_tokens")?.or(o.count("max_completion_tokens")?).unwrap_or(room);
        let echo = (!chat && o.is_set("echo")).then_some(want == 0);
        let logprobs = match chat {
            true if o.is_set("logprobs") => Some(o.count("top_logprobs")?.unwrap_or(0)),
            true => None,
            false => o.count("logprobs")?,
        };
        let float = |name, usual: f32| Ok::<_, Error>(o.float(name)?.map_or(usual, |x| x as f32));
        let penalty = o.float("repetition_penalty")?.filter(|&x| x != 0.0).unwrap_or(1.0);
        let params = Params {
            max_tokens: (want + usize::from(echo == Some(true))).min(room),
            temperature: float("temperature", 0.6)?,
            top_p: float("top_p", 0.95)?,
            top_k: u32::try_from(o.int("top_k")?.unwrap_or(0).max(0)).unwrap_or(u32::MAX),
            min_p: float("min_p", 0.0)?,
            repetition_penalty: penalty as f32,
            presence_penalty: float("presence_penalty", 0.0)?,
            frequency_penalty: float("frequency_penalty", 0.0)?,
            seed: o.int("seed")?,
            logprobs,
            stop_ids: format.stops.clone(),
            ignore_eos: o.is_set("ignore_eos"),
            priority: o.int("priority")?.unwrap_or(0),
        };
        params.check().map_err(|e| Error::Refused(e.to_string()))?;
        let n = o.count("n")?.unwrap_or(1);
        if !(1..=MOST).contains(&n) {
            return refused(format!("n has to be between 1 and {MOST}"));
        }
        Ok(Self { prompt, params, stops: Self::stops(o.get("stop"))?, n, chat, reasoning, echo })
    }

    fn stops(stop: Option<&Value>) -> Result<Vec<String>, Error> {
        let texts = match stop {
            None => Some(Vec::new()),
            Some(Value::Array(all)) => all.iter().map(|s| s.as_str().map(String::from)).collect(),
            Some(one) => one.as_str().map(|s| Vec::from_iter((!s.is_empty()).then(|| s.into()))),
        };
        match texts.filter(|t| t.iter().all(|s| !s.is_empty())) {
            Some(texts) => Ok(texts),
            None => refused("stop has to be a text or a list of texts that are not empty"),
        }
    }

    fn prompt(prompt: Option<&Value>, format: &ChatFormat) -> Result<Vec<u32>, Error> {
        if let Some(Value::String(text)) = prompt {
            return Ok([&format.bos[..], &format.encode(text)].concat());
        }
        let size = format.tk.get_vocab_size(true) as u64;
        let id = |v: &Value| v.as_u64().filter(|&i| i < size).map(|i| i as u32);
        let ids = prompt.and_then(Value::as_array).and_then(|ids| ids.iter().map(id).collect::<Option<Vec<_>>>());
        match ids.filter(|ids| !ids.is_empty()) {
            Some(ids) => Ok(ids),
            None => refused("prompt has to be text or a list of valid token ids that is not empty"),
        }
    }

    /// The prompt for a chat, and how to take the answer apart.
    fn messages(body: &Map<String, Value>, format: &ChatFormat) -> Result<(Vec<u32>, Option<bool>), Error> {
        let o = Fields(body);
        let Some(messages) = o.get("messages").and_then(Value::as_array) else {
            return refused("messages has to be a list");
        };
        let mut options = match o.get("chat_template_kwargs") {
            None => Map::new(),
            Some(Value::Object(options)) => options.clone(),
            Some(_) => return refused("chat_template_kwargs has to be an object"),
        };
        let mut thinking = [body.get("thinking"), options.get("enable_thinking"), options.get("thinking")]
            .into_iter()
            .flatten()
            .find_map(Value::as_bool)
            .unwrap_or(true);
        options.retain(|name, _| name != "enable_thinking" && name != "thinking");
        match o.text("reasoning_effort")? {
            Some("none") => thinking = false,
            Some(effort) if !effort.is_empty() => drop(options.insert("reasoning_effort".into(), effort.into())),
            _ => (),
        }
        let ids = format.render(messages, thinking, &options)?;
        let apart = format.reasons && (body.get("separate_reasoning").is_none() || o.is_set("separate_reasoning"));
        let end = || Reasoning::begins(&format.decode(&ids[ids.len().saturating_sub(8)..], true));
        let reasoning = apart.then(end);
        Ok((ids, reasoning))
    }
}

/// What is new about an answer.
struct Piece {
    index: usize,
    /// Text, or for a chat, what is new in each field of the message.
    parts: Map<String, Value>,
    logprobs: Option<Value>,
    finish: Option<&'static str>,
}

/// One answer of a request.
struct Choice {
    sid: String,
    index: usize,
    chat: bool,
    words: Words,
    stopper: Option<StopStrings>,
    reasoning: Option<Reasoning>,
    /// The prompt, to be repeated, and whether that is all.
    echo: Option<(String, bool)>,
    timer: Timer,
    open: bool,
    /// Tokens so far...
    count: usize,
    /// ...of which these belong to the reasoning.
    thought: usize,
    /// Tokens of the prompt that were known.
    cached: usize,
}

impl Choice {
    fn hear(&mut self, format: &ChatFormat, e: &Event, out: &mut Vec<Piece>) -> Result<(), Finish> {
        self.timer.hear(e);
        let Some(token) = e.token else { return Err(e.finish.unwrap_or(Finish::Refused)) };
        self.cached = e.cached.unwrap_or(self.cached);
        if let Some((prompt, only)) = self.echo.take() {
            let parts = Map::from_iter([("text".into(), prompt.into())]);
            out.push(Piece { index: self.index, parts, logprobs: None, finish: only.then_some("length") });
            if only {
                return Ok(());
            }
        }
        self.count += 1;
        let mut finish = e.finish.map(Finish::name);
        let mut text = self.words.push(format, token, finish.is_some());
        if let Some(stopper) = &mut self.stopper {
            text = stopper.push(&text, finish.is_some());
            if stopper.hit {
                finish = Some("stop");
            }
        }
        let parts = self.parts(text, finish.is_some());
        let logprobs = e.likely.as_ref().map(|l| self.logprobs(format, token, l));
        if finish.is_some() || logprobs.is_some() || !parts.is_empty() {
            out.push(Piece { index: self.index, parts, logprobs, finish });
        }
        Ok(())
    }

    fn parts(&mut self, text: String, last: bool) -> Map<String, Value> {
        let mut parts = Map::new();
        let mut put = |name: &str, text: String| {
            if !text.is_empty() {
                parts.insert(name.into(), text.into());
            }
        };
        match &mut self.reasoning {
            _ if !self.chat => put("text", text),
            None => put("content", text),
            Some(reasoning) => {
                let (thought, text) = reasoning.push(&text, last);
                if reasoning.thinking() {
                    self.thought = self.count;
                }
                put("reasoning_content", thought);
                put("content", text);
            }
        }
        parts
    }

    fn logprobs(&self, format: &ChatFormat, token: u32, likely: &Likely) -> Value {
        let name = |token: u32| format.decode(&[token], true);
        if !self.chat {
            let top: Map<String, Value> = likely.top.iter().map(|&(t, v)| (name(t), v.into())).collect();
            return json!({"tokens": [name(token)], "token_logprobs": [likely.chosen], "top_logprobs": [top]});
        }
        let entry = |token: u32, v: f32| {
            let name = name(token);
            json!({"token": name, "logprob": v, "bytes": name.as_bytes()})
        };
        let mut chosen = entry(token, likely.chosen);
        chosen["top_logprobs"] = likely.top.iter().map(|&(t, v)| entry(t, v)).collect();
        json!({"content": [chosen]})
    }
}

/// A request being answered. Dropping it ends its answers.
pub struct Request {
    engine: Client,
    format: Arc<ChatFormat>,
    choices: Vec<Choice>,
    events: UnboundedReceiver<(usize, Event)>,
    prompt: usize,
    chat: bool,
    id: String,
    model: String,
    created: u64,
    left: usize,
    /// Whether the client has been told how answers start.
    greeted: bool,
}

/// Why a request failed after it was accepted.
pub struct Failed(pub Finish);

impl Request {
    pub fn new(
        body: &Map<String, Value>,
        chat: bool,
        (engine, format, metrics): (&Client, &Arc<ChatFormat>, &Arc<Mutex<Metrics>>),
        (id, model, max_len): (String, String, usize),
    ) -> Result<Self, Error> {
        let plan = Plan::new(body, chat, format, max_len)?;
        let (sender, events) = unbounded_channel();
        let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_secs());
        let mut new = Self {
            engine: engine.clone(),
            format: Arc::clone(format),
            choices: Vec::new(),
            events,
            prompt: plan.prompt.len(),
            chat,
            id,
            model,
            created,
            left: plan.n,
            greeted: !chat,
        };
        for index in 0..plan.n {
            let timer = Timer::new(Arc::clone(metrics), "completions");
            new.begin(index, &plan, timer, &sender);
        }
        Ok(new)
    }

    fn begin(&mut self, index: usize, plan: &Plan, mut timer: Timer, sender: &UnboundedSender<(usize, Event)>) {
        let mut params = plan.params.clone();
        // Other answers get other numbers, but the same ones next time.
        params.seed = params.seed.map(|s| if s == 0 { 0 } else { s.wrapping_add(index as i64) });
        timer.start();
        let sid = format!("{}-{index}", self.id);
        let listener: Listener = (index, sender.clone());
        let edit = Edit { append: plan.prompt.clone(), generate: Generate::Start(params), ..Edit::default() };
        self.engine.open(&sid, listener, edit);
        self.choices.push(Choice {
            sid,
            index,
            chat: plan.chat,
            words: Words::default(),
            stopper: (!plan.stops.is_empty()).then(|| StopStrings::new(plan.stops.clone())),
            reasoning: plan.reasoning.map(Reasoning::new),
            echo: plan.echo.map(|only| (self.format.decode(&plan.prompt, false), only)),
            timer,
            open: true,
            count: 0,
            thought: 0,
            cached: 0,
        });
    }

    /// What is new, once anything is.
    async fn next(&mut self) -> Result<Vec<Piece>, Failed> {
        let (mut batch, mut out) = (Vec::new(), Vec::new());
        while out.is_empty() && self.left > 0 {
            if self.events.recv_many(&mut batch, 1024).await == 0 {
                return Err(Failed(Finish::Refused)); // the engine is gone
            }
            for (index, e) in batch.drain(..) {
                let choice = &mut self.choices[index];
                if !choice.open {
                    continue; // made before it was closed
                }
                let before = out.len();
                choice.hear(&self.format, &e, &mut out).map_err(Failed)?;
                if out[before..].iter().any(|p| p.finish.is_some()) {
                    choice.open = false;
                    self.engine.close(&choice.sid);
                    self.left -= 1;
                }
            }
        }
        Ok(out)
    }

    fn usage(&self) -> Value {
        let sum = |of: fn(&Choice) -> usize| self.choices.iter().map(of).sum::<usize>();
        let out = sum(|c| c.count);
        json!({"prompt_tokens": self.prompt, "completion_tokens": out, "total_tokens": self.prompt + out,
               "prompt_tokens_details": {"cached_tokens": self.choices.iter().map(|c| c.cached).max()},
               "completion_tokens_details": {"reasoning_tokens": sum(|c| c.thought)}})
    }

    fn head(&self, stream: bool) -> Value {
        let kind = match (self.chat, stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            _ => "text_completion",
        };
        json!({"id": self.id, "object": kind, "created": self.created, "model": self.model})
    }

    /// The response as a whole.
    pub async fn collect(mut self) -> Result<Value, Failed> {
        struct Whole {
            parts: Map<String, Value>,
            logprobs: Option<Value>,
            finish: Option<&'static str>,
        }
        let empty = || Whole { parts: Map::new(), logprobs: None, finish: None };
        let mut wholes: Vec<Whole> = self.choices.iter().map(|_| empty()).collect();
        while self.left > 0 {
            for piece in self.next().await? {
                let whole = &mut wholes[piece.index];
                for (name, new) in piece.parts {
                    match whole.parts.get_mut(&name) {
                        Some(Value::String(text)) => text.push_str(new.as_str().unwrap_or_default()),
                        _ => drop(whole.parts.insert(name, new)),
                    }
                }
                match (&mut whole.logprobs, piece.logprobs) {
                    (Some(Value::Object(old)), Some(Value::Object(new))) => {
                        for (old, new) in old.values_mut().zip(new).filter_map(|(o, (_, n))| Some((o.as_array_mut()?, n))) {
                            old.extend(new.as_array().into_iter().flatten().cloned());
                        }
                    }
                    (old, Some(new)) => *old = Some(new),
                    _ => (),
                }
                whole.finish = piece.finish;
            }
        }
        let choice = |(index, mut whole): (usize, Whole)| {
            let mut take = |name| whole.parts.remove(name);
            let mut out = json!({"index": index});
            if self.chat {
                let content = take("content").unwrap_or_else(|| "".into());
                out["message"] = json!({"role": "assistant", "content": content});
                if let Some(thought) = take("reasoning_content") {
                    out["message"]["reasoning_content"] = thought;
                }
            } else {
                out["text"] = take("text").unwrap_or_else(|| "".into());
            }
            out["logprobs"] = whole.logprobs.into();
            out["finish_reason"] = whole.finish.into();
            out
        };
        let mut out = self.head(false);
        out["usage"] = self.usage();
        out["choices"] = wholes.into_iter().enumerate().map(choice).collect();
        Ok(out)
    }

    /// The next part of the response as a stream of events, None after the last one.
    pub async fn chunk(&mut self) -> Option<String> {
        let mut out = String::new();
        let mut put = |event: &Value| out.extend(["data: ", &event.to_string(), "\n\n"]);
        let head = self.head(true);
        let with = |choices: Value| {
            let mut event = head.clone();
            event["choices"] = choices;
            event
        };
        if !self.greeted {
            self.greeted = true;
            for index in 0..self.choices.len() {
                let delta = json!({"role": "assistant", "content": ""});
                put(&with(json!([{"index": index, "delta": delta, "logprobs": null, "finish_reason": null}])));
            }
            return Some(out);
        }
        if self.left == 0 {
            return None;
        }
        match self.next().await {
            Ok(pieces) => {
                for piece in pieces {
                    let mut choice = json!({"index": piece.index});
                    if self.chat {
                        choice["delta"] = piece.parts.into();
                    } else {
                        choice["text"] = piece.parts.get("text").cloned().unwrap_or_else(|| "".into());
                    }
                    choice["logprobs"] = piece.logprobs.into();
                    choice["finish_reason"] = piece.finish.into();
                    put(&with(json!([choice])));
                }
                if self.left == 0 {
                    let mut end = with(json!([]));
                    end["usage"] = self.usage();
                    put(&end);
                }
            }
            Err(Failed(why)) => {
                self.left = 0;
                put(&json!({"error": {"message": why.name()}}));
            }
        }
        if self.left == 0 {
            out.push_str("data: [DONE]\n\n");
        }
        Some(out)
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        for c in self.choices.iter().filter(|c| c.open) {
            self.engine.close(&c.sid);
        }
    }
}
