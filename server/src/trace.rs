//! Runs parts of the server from a list of commands, one JSON object per line, and says after each what came of it. This is
//! how they are compared with the Python version, see tests/test_rust.py.
use std::io::{BufRead, Write};
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::backend::Backend;
use crate::chat::{self, ChatFormat, Words};
use crate::conversation::{Conversation, Outcome};
use crate::engine::{Edit, Engine, Error, Event, Generate, Keep, Params};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
enum Command {
    Open { sid: String },
    Close { sid: String },
    Edit(Box<Change>),
    Step { n: usize },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Answer {
    Start(Params),
    Stop(bool),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Change {
    sid: String,
    keep: Option<Keep>,
    #[serde(default)]
    instead: Vec<u32>,
    close: Option<u32>,
    #[serde(default)]
    append: Vec<u32>,
    mark: Option<String>,
    #[serde(default)]
    tail: Vec<u32>,
    generate: Option<Answer>,
    tag: Option<String>,
}

fn obey<B: Backend>(engine: &mut Engine<B>, command: Command) -> Result<Vec<Event>, Error> {
    match command {
        Command::Open { sid } => engine.open(&sid).map(|()| Vec::new()),
        Command::Close { sid } => {
            engine.close(&sid);
            Ok(Vec::new())
        }
        Command::Step { n } => Ok((0..n).flat_map(|_| engine.step()).collect()),
        Command::Edit(c) => {
            let generate = match c.generate {
                None | Some(Answer::Stop(true)) => Generate::Unchanged,
                Some(Answer::Stop(false)) => Generate::Stop,
                Some(Answer::Start(p)) => Generate::Start(p),
            };
            let edit = Edit {
                keep: c.keep,
                instead: c.instead,
                close: c.close,
                append: c.append,
                mark: c.mark,
                tail: c.tail,
                generate,
                tag: c.tag,
            };
            engine.edit(&c.sid, edit)
        }
    }
}

/// What a caller of the Python version would have to catch.
fn class(e: &Error) -> &'static str {
    match e {
        Error::AlreadyOpen(_) | Error::NoSession(_) | Error::NoMark(_) => "KeyError",
        Error::OutsideLog { .. } | Error::OutOfRange => "ValueError",
    }
}

pub fn run<B: Backend>(engine: &mut Engine<B>, input: impl BufRead, mut output: impl Write) -> std::io::Result<()> {
    for line in input.lines() {
        let mut said: Value = match obey(engine, serde_json::from_str(&line?)?) {
            Ok(events) => json!({ "events": events }),
            Err(e) => json!({ "error": class(&e) }),
        };
        said["sessions"] = json!(engine.lengths().collect::<Vec<_>>());
        said["blocks"] = json!([engine.pool().available(), engine.pool().cached()]);
        said["work"] = json!(engine.has_work());
        writeln!(output, "{said}")?;
    }
    writeln!(output, "{}", json!({ "stats": engine.stats }))
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
enum Turn {
    /// A new conversation, with the options of session.create, and the tokens that end its answers.
    Begin(Map<String, Value>, Vec<u32>),
    /// The client says something.
    Say(Map<String, Value>),
    /// Runs until so many events are out, or nothing is left to do.
    Step(usize),
}

/// A conversation with an engine that is run by hand.
struct Talk<'a, B: Backend> {
    engine: &'a mut Engine<B>,
    conversation: Option<Conversation>,
    said: Vec<Value>,
}

impl<B: Backend> Talk<'_, B> {
    const SID: &'static str = "s";

    fn apply(&mut self, (edits, out): Outcome) {
        self.said.extend(out);
        let mut landed = Vec::new();
        for e in edits {
            landed.extend(self.engine.edit(Self::SID, e).expect("conversations make no mistakes"));
        }
        self.hear(&landed); // these reach the client after the message that caused the edit
    }

    fn hear(&mut self, events: &[Event]) {
        for e in events {
            let outcome = self.conversation.as_mut().map(|c| c.on_event(e));
            self.apply(outcome.unwrap_or_default());
        }
    }

    fn obey(&mut self, turn: Turn, format: &Arc<ChatFormat>) -> Result<(), chat::Error> {
        match turn {
            Turn::Begin(options, stops) => {
                let (mut new, start) = Conversation::new(format.clone(), &options)?;
                new.stop_at(stops);
                self.conversation = Some(new);
                self.engine.close(Self::SID);
                self.engine.open(Self::SID).expect("it was closed just now");
                self.apply((vec![start], Vec::new()));
            }
            Turn::Say(message) => {
                let outcome = self.conversation.as_mut().map(|c| c.handle(&message)).transpose()?;
                self.apply(outcome.unwrap_or_default());
            }
            Turn::Step(n) => {
                for _ in 0..n {
                    let mut events = Vec::new();
                    while events.is_empty() && self.engine.has_work() {
                        events = self.engine.step();
                    }
                    self.hear(&events);
                }
            }
        }
        Ok(())
    }
}

/// Follows conversations.
pub fn talk<B: Backend>(
    engine: &mut Engine<B>,
    format: &Arc<ChatFormat>,
    input: impl BufRead,
    mut output: impl Write,
) -> std::io::Result<()> {
    let mut talk = Talk { engine, conversation: None, said: Vec::new() };
    for line in input.lines() {
        let failed = talk.obey(serde_json::from_str(&line?)?, format).is_err();
        let said = std::mem::take(&mut talk.said);
        writeln!(output, "{}", json!({"said": said, "failed": failed, "log": talk.engine.log(Talk::<B>::SID)}))?;
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
enum Text {
    /// Messages, whether to think, and what else the template knows of.
    Render(Vec<Value>, bool, Map<String, Value>),
    /// What a conversation with these instructions starts with.
    Begin(String),
    /// Text as tokens, and what comes out if these come one by one.
    Encode(String),
    /// What comes out if these tokens come one by one.
    Decode(Vec<u32>),
}

/// Writes conversations as tokens, for which no weights are needed.
pub fn text(format: &ChatFormat, input: impl BufRead, mut output: impl Write) -> std::io::Result<()> {
    let pieces = |ids: &[u32]| -> Vec<String> {
        let mut words = Words::default();
        ids.iter().enumerate().map(|(i, t)| words.push(format, *t, i + 1 == ids.len())).collect()
    };
    let about = json!({"eos": format.eos, "bos": format.bos, "user": format.user, "next_user": format.next_user, "stops": format.stops,
        "reasons": format.reasons, "opening": [format.opening(true), format.opening(false)]});
    writeln!(output, "{about}")?;
    for line in input.lines() {
        let said = match serde_json::from_str(&line?)? {
            Text::Render(messages, thinking, options) => {
                format.render(&messages, thinking, &options).map(|ids| json!({"ids": ids}))
            }
            Text::Begin(told) => format.begin(&told).map(|(start, first)| json!({"ids": start, "first": first})),
            Text::Encode(text) => {
                let ids = format.encode(&text);
                Ok(json!({"pieces": pieces(&ids), "ids": ids}))
            }
            Text::Decode(ids) => Ok(json!({"pieces": pieces(&ids)})),
        };
        writeln!(output, "{}", said.unwrap_or_else(|e| json!({"error": e.to_string()})))?;
    }
    Ok(())
}
