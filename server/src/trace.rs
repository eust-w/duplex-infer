//! Runs an engine from a list of commands, one JSON object per line, and says after each what came of it. This is how the
//! engine is compared with the Python version, see tests/test_rust.py.
use std::io::{BufRead, Write};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::backend::Backend;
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
        Error::OutsideLog { .. } | Error::NoTokens => "ValueError",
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
