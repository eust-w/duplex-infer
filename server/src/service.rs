//! The engine on a thread of its own, so that tokenizing and sockets never hold up a step, and a way to talk to it.
use std::collections::HashMap;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use serde_json::{Map, Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::oneshot;

use crate::backend::Backend;
use crate::engine::{Edit, Engine, Event, Finish, Generate, Params};

enum Command {
    Open(String),
    Edit(String, Box<Edit>),
    Close(String),
    Stats(oneshot::Sender<Map<String, Value>>),
}

/// Where the events of a session go, along with a number to tell it from others that send there.
pub type Listener = (usize, UnboundedSender<(usize, Event)>);

/// What is sent in one call applies as a whole, before the same step.
#[derive(Clone)]
pub struct Client {
    commands: Sender<Vec<Command>>,
    listeners: Arc<Mutex<HashMap<String, Listener>>>,
}

impl Client {
    /// Starts the engine that `make` returns, and comes back once it can serve. Has to be called within tokio.
    pub async fn start<B: Backend>(
        max_len: usize,
        make: impl FnOnce() -> Result<Engine<B>, String> + Send + 'static,
    ) -> Result<Self, String> {
        let (commands, inbox) = channel();
        let (heard, events) = unbounded_channel();
        let (ready, started) = oneshot::channel();
        std::thread::spawn(move || {
            let _guard = Guard;
            match make() {
                Ok(mut engine) => {
                    warm_up(&mut engine, max_len);
                    if ready.send(Ok(())).is_ok() {
                        run(&mut engine, &inbox, &heard);
                    }
                }
                Err(e) => drop(ready.send(Err(e))),
            }
        });
        started.await.map_err(|_| "the engine ended")??;
        let listeners = Arc::default();
        tokio::spawn(hand_out(events, Arc::clone(&listeners)));
        Ok(Self { commands, listeners })
    }

    fn send(&self, commands: Vec<Command>) {
        // It only fails once the engine has ended, and the process with it.
        let _ = self.commands.send(commands);
    }

    pub fn open(&self, sid: &str, listener: Listener, edit: Edit) {
        lock(&self.listeners).insert(sid.into(), listener);
        self.send(vec![Command::Open(sid.into()), Command::Edit(sid.into(), Box::new(edit))]);
    }

    pub fn edit(&self, sid: &str, edits: Vec<Edit>) {
        if !edits.is_empty() {
            self.send(edits.into_iter().map(|e| Command::Edit(sid.into(), Box::new(e))).collect());
        }
    }

    pub fn close(&self, sid: &str) {
        lock(&self.listeners).remove(sid);
        self.send(vec![Command::Close(sid.into())]);
    }

    pub async fn stats(&self) -> Map<String, Value> {
        let (reply, stats) = oneshot::channel();
        self.send(vec![Command::Stats(reply)]);
        stats.await.unwrap_or_default()
    }
}

/// What a lock protects here is whole between any two statements, so a panic elsewhere does no harm.
pub fn lock<T>(what: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    what.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Without its engine a server is of no use. Whoever started it will notice, and may start it again.
struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("the engine failed; exiting");
            std::process::exit(1);
        }
    }
}

async fn hand_out(mut events: UnboundedReceiver<Vec<Event>>, listeners: Arc<Mutex<HashMap<String, Listener>>>) {
    while let Some(events) = events.recv().await {
        let listeners = lock(&listeners);
        for e in events {
            if let Some((number, to)) = listeners.get(&e.sid) {
                let _ = to.send((*number, e)); // fails if they have just left
            }
        }
    }
}

/// So that the first user need not wait for what is made on first use.
fn warm_up<B: Backend>(engine: &mut Engine<B>, max_len: usize) {
    for n in [64, 600] {
        let append = vec![1; n.min(max_len.saturating_sub(16)).max(1)];
        let generate = Generate::Start(Params { max_tokens: 8, ..Params::default() });
        let made = engine.open("").and_then(|()| engine.edit("", Edit { append, generate, ..Edit::default() }));
        made.expect("nothing else is open");
        while engine.has_work() {
            engine.step();
        }
        engine.close("");
    }
}

fn stats<B: Backend>(engine: &Engine<B>) -> Map<String, Value> {
    let Ok(Value::Object(mut out)) = serde_json::to_value(engine.stats) else { return Map::new() };
    let pool = engine.pool();
    out.insert("sessions".into(), engine.lengths().count().into());
    for (name, n) in [("total", pool.total()), ("in_use", pool.total() - pool.available()), ("cached", pool.cached())] {
        out.insert(format!("kv_blocks_{name}"), json!(n));
    }
    out
}

fn obey<B: Backend>(engine: &mut Engine<B>, command: Command) -> Vec<Event> {
    let (sid, done) = match command {
        Command::Open(sid) => {
            let done = engine.open(&sid).map(|()| Vec::new());
            (sid, done)
        }
        Command::Edit(sid, e) => {
            let done = engine.edit(&sid, *e);
            (sid, done)
        }
        Command::Close(sid) => {
            engine.close(&sid);
            return Vec::new();
        }
        Command::Stats(reply) => {
            let _ = reply.send(stats(engine));
            return Vec::new();
        }
    };
    done.unwrap_or_else(|_| {
        vec![Event { sid, tag: None, token: None, end: 0, finish: Some(Finish::Refused), cached: None, likely: None }]
    })
}

/// Serves until nobody can send commands any more.
fn run<B: Backend>(engine: &mut Engine<B>, inbox: &Receiver<Vec<Command>>, heard: &UnboundedSender<Vec<Event>>) {
    loop {
        // While a step runs, wait a little for those who come late.
        let wait = engine.slack().saturating_sub(Duration::from_millis(1));
        let first = if !engine.has_work() {
            inbox.recv().map_err(|_| RecvTimeoutError::Disconnected)
        } else if wait.is_zero() {
            inbox.try_recv().map_err(|e| match e {
                TryRecvError::Empty => RecvTimeoutError::Timeout,
                TryRecvError::Disconnected => RecvTimeoutError::Disconnected,
            })
        } else {
            inbox.recv_timeout(wait)
        };
        if matches!(first, Err(RecvTimeoutError::Disconnected)) {
            return;
        }
        let mut events = Vec::new();
        for command in first.into_iter().chain(inbox.try_iter()).flatten() {
            events.extend(obey(engine, command));
        }
        if engine.has_work() && engine.slack() < Duration::from_millis(2) {
            events.extend(engine.step());
        }
        if !events.is_empty() && heard.send(events).is_err() {
            return;
        }
    }
}
