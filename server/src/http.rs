//! What clients talk to: HTTP, and WebSockets for conversations.
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Request as Incoming, State};
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{SplitSink, unfold};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::task::block_in_place;

use crate::chat::{ChatFormat, Error};
use crate::completions::{Failed, Request};
use crate::conversation::{Conversation, Outcome};
use crate::engine::{Event, Finish};
use crate::fields::Fields;
use crate::metrics::{Metrics, Timer};
use crate::service::{Client, lock};

const PAGE: &str = include_str!("../../duplex_infer/page.html");
/// Largest request, in bytes.
const LARGEST: usize = 64 << 20;
/// Largest message in a conversation.
const LARGEST_MESSAGE: usize = 4 << 20;
/// How often to look whether a client is still there.
const HEARTBEAT: Duration = Duration::from_secs(30);

pub struct Server {
    pub engine: Client,
    pub format: Arc<ChatFormat>,
    pub metrics: Arc<Mutex<Metrics>>,
    pub model: String,
    pub max_len: usize,
    pub api_key: Option<String>,
}

type Shared = State<Arc<Server>>;

pub fn app(server: Server) -> Router {
    let server = Arc::new(server);
    Router::new()
        .route("/", get(page))
        .route("/health", get(async || Json(json!({"status": "ok"}))))
        .route("/v1/models", get(models))
        .route("/stats", get(async |State(s): Shared| Json(s.engine.stats().await)))
        .route("/metrics", get(prometheus))
        .route("/v1/duplex", get(duplex))
        .route("/v1/completions", post(complete))
        .route("/v1/chat/completions", post(complete))
        .layer(DefaultBodyLimit::max(LARGEST))
        .layer(from_fn_with_state(Arc::clone(&server), admit))
        .with_state(server)
}

fn problem(status: StatusCode, why: &str) -> Response {
    (status, Json(json!({"error": {"message": why}}))).into_response()
}

fn new_id(prefix: &str) -> String {
    let mut bytes = [0; 16];
    getrandom::fill(&mut bytes).expect("the system has random numbers");
    format!("{prefix}{:032x}", u128::from_ne_bytes(bytes))
}

/// The API key that came along.
fn given(headers: &HeaderMap) -> &str {
    const OFFER: &str = "openai-insecure-api-key.";
    let text = |name: &str| headers.get(name).and_then(|v| v.to_str().ok()).unwrap_or_default();
    let bearer = text("authorization");
    let key = bearer.strip_prefix("Bearer ").unwrap_or(bearer);
    // Browsers can only send it along with the names of protocols.
    let offered = || text("sec-websocket-protocol").split(',').find_map(|x| x.trim().strip_prefix(OFFER));
    [key, text("x-api-key")].into_iter().find(|k| !k.is_empty()).or_else(offered).unwrap_or_default()
}

/// Takes as long whatever the difference is, so that nobody can find a key bit by bit.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && std::hint::black_box(a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y))) == 0
}

async fn admit(State(server): Shared, request: Incoming, next: Next) -> Response {
    let open = matches!(request.uri().path(), "/" | "/health");
    if let Some(key) = server.api_key.as_ref().filter(|_| !open)
        && !same(given(request.headers()).as_bytes(), key.as_bytes())
    {
        return problem(StatusCode::UNAUTHORIZED, "invalid API key");
    }
    next.run(request).await
}

/// Open to everybody, as it holds nothing about the server; it asks for the API key itself.
async fn page() -> impl IntoResponse {
    let headers = [(header::X_FRAME_OPTIONS, "DENY"), (header::CACHE_CONTROL, "no-cache")];
    (headers, Html(PAGE.replace("{{kind}}", "chat")))
}

async fn models(State(server): Shared) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": server.model, "object": "model"}]}))
}

async fn prometheus(State(server): Shared) -> String {
    let stats = server.engine.stats().await;
    lock(&server.metrics).render(&stats)
}

async fn complete(State(server): Shared, uri: Uri, body: Bytes) -> Response {
    let read = || {
        let body: Map<String, Value> = serde_json::from_slice(&body).map_err(|e| Error::Refused(e.to_string()))?;
        let whose = (&server.engine, &server.format, &server.metrics);
        let about = (new_id("cmpl-"), server.model.clone(), server.max_len);
        Ok((Request::new(&body, uri.path().contains("chat"), whose, about)?, Fields(&body).is_set("stream")))
    };
    // Turning a long text into tokens takes a while.
    let (request, stream) = match block_in_place(read) {
        Ok(read) => read,
        Err(e) => return bad_request(&e),
    };
    if stream {
        let chunks = unfold(request, async |mut request| {
            let chunk = request.chunk().await?;
            Some((Ok::<_, std::convert::Infallible>(chunk), request))
        });
        let headers = [(header::CONTENT_TYPE, "text/event-stream"), (header::CACHE_CONTROL, "no-cache")];
        return (headers, Body::from_stream(chunks)).into_response();
    }
    match request.collect().await {
        Ok(whole) => Json(whole).into_response(),
        Err(Failed(why)) => {
            let busy = why == Finish::Overloaded;
            problem(if busy { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::BAD_REQUEST }, why.name())
        }
    }
}

fn bad_request(e: &Error) -> Response {
    problem(StatusCode::BAD_REQUEST, &format!("bad request: {e}"))
}

async fn duplex(State(server): Shared, upgrade: WebSocketUpgrade) -> Response {
    // Browsers give up unless a protocol that they offered is chosen.
    let upgrade = upgrade.protocols(["realtime"]).max_message_size(LARGEST_MESSAGE).max_frame_size(LARGEST_MESSAGE);
    upgrade.on_upgrade(async move |socket| converse(&server, socket).await)
}

/// A client of /v1/duplex.
struct Talk<'a> {
    server: &'a Server,
    sid: String,
    conversation: Option<Conversation>,
    timer: Timer,
    heard: UnboundedSender<(usize, Event)>,
    out: UnboundedSender<Say>,
}

enum Say {
    Json(Value),
    /// Are you still there?
    Ping,
}

impl Talk<'_> {
    fn say(&self, what: Value) {
        let _ = self.out.send(Say::Json(what)); // fails once the client has left, which is noticed elsewhere
    }

    fn apply(&self, (edits, out): Outcome) {
        self.server.engine.edit(&self.sid, edits);
        out.into_iter().for_each(|m| self.say(m));
    }

    fn receive(&mut self, text: &str) -> Result<(), Error> {
        let refused = |why: &str| Err(Error::Refused(why.into()));
        let mut m: Map<String, Value> = serde_json::from_str(text).map_err(|e| Error::Refused(e.to_string()))?;
        let kind = m.get("type").and_then(Value::as_str);
        if kind == Some("session.create") {
            if self.conversation.is_some() {
                return refused("session already created");
            }
            m.retain(|name, _| name != "type" && name != "model"); // there is only one model
            let (new, start) = Conversation::new(Arc::clone(&self.server.format), &m)?;
            self.conversation = Some(new);
            self.server.engine.open(&self.sid, (0, self.heard.clone()), start);
            self.say(json!({"type": "session.created", "session_id": self.sid}));
            return Ok(());
        }
        let Some(conversation) = &mut self.conversation else {
            return refused("send session.create first");
        };
        if ["images", "videos", "audios"].iter().any(|name| Fields(&m).is_set(name)) {
            return refused("this model only takes text");
        }
        if kind == Some("input.commit") {
            self.timer.start();
        }
        let outcome = conversation.handle(&m)?;
        self.apply(outcome);
        Ok(())
    }

    fn hear(&mut self, e: &Event) {
        self.timer.hear(e);
        if let Some(conversation) = &mut self.conversation {
            let outcome = conversation.on_event(e);
            self.apply(outcome);
        }
    }
}

impl Drop for Talk<'_> {
    fn drop(&mut self) {
        if self.conversation.is_some() {
            self.server.engine.close(&self.sid);
        }
    }
}

/// Reading never waits for writing: that is the duplex part.
async fn converse(server: &Server, socket: WebSocket) {
    let (sink, mut incoming) = socket.split();
    let (out, outbox) = unbounded_channel();
    let (heard, mut events) = unbounded_channel();
    let writing = tokio::spawn(write(sink, outbox));
    let timer = Timer::new(Arc::clone(&server.metrics), "duplex");
    let mut talk = Talk { server, sid: new_id("dx_"), conversation: None, timer, heard, out };
    let mut beat = tokio::time::interval(HEARTBEAT);
    let (mut there, mut batch) = (true, Vec::new());
    loop {
        tokio::select! {
            message = incoming.next() => {
                let Some(Ok(message)) = message else { break };
                there = true;
                if let Message::Text(text) = message
                    && let Err(e) = block_in_place(|| talk.receive(&text))
                {
                    talk.say(json!({"type": "error", "message": e.to_string()}));
                }
            }
            _ = events.recv_many(&mut batch, 256) => batch.drain(..).for_each(|(_, e)| talk.hear(&e)),
            _ = beat.tick() => {
                if !there {
                    break;
                }
                there = false;
                let _ = talk.out.send(Say::Ping);
            }
        }
    }
    writing.abort();
}

async fn write(mut sink: SplitSink<WebSocket, Message>, mut outbox: UnboundedReceiver<Say>) {
    let mut batch = Vec::new();
    while outbox.recv_many(&mut batch, 1024).await > 0 {
        for m in merge(batch.drain(..)) {
            let m = match m {
                Say::Json(m) => Message::Text(m.to_string().into()),
                Say::Ping => Message::Ping(Bytes::new()),
            };
            if sink.feed(m).await.is_err() {
                return;
            }
        }
        if sink.flush().await.is_err() {
            return;
        }
    }
}

/// Joins texts of the same answer, which only pile up when the client or the server falls behind.
fn merge(messages: impl Iterator<Item = Say>) -> Vec<Say> {
    let mut out: Vec<Say> = Vec::new();
    for m in messages {
        if let (Some(Say::Json(last)), Say::Json(new)) = (out.last_mut(), &m)
            && last["type"] == "response.delta"
            && last["type"] == new["type"]
            && last["response_id"] == new["response_id"]
        {
            let text = [last["text"].as_str(), new["text"].as_str()].map(Option::unwrap_or_default).concat();
            last.clone_from(new);
            last["text"] = text.into();
        } else {
            out.push(m);
        }
    }
    out
}
