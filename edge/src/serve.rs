//! The server's protocol /v1/duplex on a WebSocket, so that its clients can talk to a board. One of them at a time.
use crate::model::Model;
use crate::talk::{Event, Options, Policy, Reason, Session, Talk};
use crate::{fail, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const LONGEST: usize = 1 << 20;  // bytes in a message
const BEAT: Duration = Duration::from_secs(15);  // between pings; whoever answers none of three is gone
const WAITING: usize = 16;  // connections that have not said yet what they want, and the one that talks

pub fn run(model: Model, at: impl ToSocketAddrs, key: Option<String>) -> Result<()> {
    let model = Talk::new(model, Options::default())?.model;  // finds out now if it cannot hold a conversation
    let listener = TcpListener::bind(at)?;
    println!("ws://{}/v1/duplex", listener.local_addr()?);
    let (model, open) = (Mutex::new(Some(model)), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { std::thread::sleep(Duration::from_millis(100)); continue };
            if open.fetch_add(1, SeqCst) >= WAITING { open.fetch_sub(1, SeqCst); continue; }
            let (model, open, key) = (&model, &open, key.as_deref());
            scope.spawn(move || {
                if let Err(e) = greet(stream, model, key) { eprintln!("connection ended: {e}"); }
                open.fetch_sub(1, SeqCst);
            });
        }
    });
    Ok(())
}

fn greet(mut stream: TcpStream, model: &Mutex<Option<Model>>, key: Option<&str>) -> Result<()> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;
    let mut from = BufReader::new(stream.try_clone()?);
    let mut lines = vec![];
    let mut head = (&mut from).take(16384);
    loop {
        let mut line = String::new();
        if head.read_line(&mut line)? == 0 { return Ok(()); }
        if line.trim().is_empty() { break; }
        lines.push(line.trim_end().to_string());
    }
    let path = lines.first().and_then(|l| l.strip_prefix("GET ")).and_then(|l| l.split([' ', '?']).next()).unwrap_or("");
    let field = |name: &str| lines[1..].iter().filter_map(|l| l.split_once(':')).find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.trim());
    let mut refuse = |status: &str, why: &str| -> Result<()> {
        Ok(write!(stream, "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{why}", why.len())?)
    };
    if path == "/health" { return refuse("200 OK", "ok"); }
    if path != "/v1/duplex" { return refuse("404 Not Found", "only /v1/duplex and /health are here"); }
    let known = key.is_some_and(|k| field("authorization").and_then(|a| a.strip_prefix("Bearer ")).is_some_and(|a| same(a, k)));
    if key.is_some() && !known { return refuse("401 Unauthorized", "send the API key as a bearer token"); }
    // Any page in a browser may try to connect to this computer.
    let local = |o: &str| o.split_once("://").is_some_and(|(_, h)| { let h = h.rsplit_once(':').map_or(h, |(h, p)| if p.ends_with(']') { h.trim() } else { h }); ["localhost", "127.0.0.1", "[::1]"].contains(&h) });
    if !known && field("origin").is_some_and(|o| !local(o)) { return refuse("403 Forbidden", "pages from elsewhere need an API key"); }
    let Some(nonce) = field("sec-websocket-key").filter(|_| field("upgrade").is_some_and(|u| u.eq_ignore_ascii_case("websocket"))) else { return refuse("426 Upgrade Required", "this is a WebSocket"); };
    let accept = base64(&sha1(format!("{nonce}258EAFA5-E914-47DA-95CA-C5AB0DC85B11").as_bytes()));
    let Some(m) = model.lock().unwrap().take() else { return refuse("503 Service Unavailable", "somebody else is talking"); };
    let options = write!(stream, "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n").map_err(|e| e.into())
        .and_then(|_| Ok(stream.set_read_timeout(Some(BEAT * 3))?))
        .and_then(|_| begin(&mut from, &stream));
    let (m, said) = match options {
        Ok(Some(options)) => {
            let ran = Session::new(m, options).and_then(|s| { let said = talk(&mut from, &stream, &s); Ok((s.end().ok_or("the conversation crashed")?, said)) });
            match ran { Ok(r) => r, Err(e) => { eprintln!("duplex-edge: {e}"); std::process::exit(1) } }  // the model is lost
        }
        Ok(None) => (m, Ok(())),
        Err(e) => (m, Err(e)),
    };
    *model.lock().unwrap() = Some(m);
    let _ = frame(&stream, 8, &1000u16.to_be_bytes());
    said
}

fn same(a: &str, b: &str) -> bool { a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0 }

/// Waits for session.create.
fn begin(from: &mut impl Read, to: &TcpStream) -> Result<Option<Options>> {
    while let Some(text) = receive(from, to)? {
        let made = serde_json::from_str::<Value>(&text).map_err(|e| e.into()).and_then(|m| if m["type"] == "session.create" { options(&m) } else { fail("send session.create first") });
        match made { Ok(o) => return Ok(Some(o)), Err(e) => send(to, &json!({"type": "error", "message": e.to_string()}))? }
    }
    Ok(None)
}

fn options(m: &Value) -> Result<Options> {
    let mut o = Options { seed: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |t| t.as_nanos() as u64), ..Default::default() };
    for (k, v) in m.as_object().ok_or("a message is an object")? {
        let wrong = || format!("{k} has an unsuitable value");
        match k.as_str() {
            "type" | "priority" => {}
            "model" | "tools" if v.is_null() || v == &json!([]) => {}
            "instructions" => o.system = v.as_str().ok_or_else(wrong)?.into(),
            "thinking" => o.thinking = v.as_bool().ok_or_else(wrong)?,
            "max_tokens" => o.max_tokens = v.as_u64().filter(|&n| n > 0).ok_or_else(wrong)? as usize,
            "temperature" => o.temperature = v.as_f64().filter(|&t| t >= 0.0).ok_or_else(wrong)? as f32,
            "top_p" => o.top_p = v.as_f64().filter(|&p| p > 0.0 && p <= 1.0).ok_or_else(wrong)? as f32,
            "policy" => o.policy = match v.as_str() { Some("interrupt") => Policy::Interrupt, Some("queue") => Policy::Queue, _ => return fail("policy must be interrupt or queue on a device") },
            _ => return fail(format!("{k} is not supported on a device")),
        }
    }
    Ok(o)
}

fn talk(from: &mut impl Read, to: &TcpStream, s: &Session) -> Result<()> {
    let (over, count) = (AtomicBool::new(false), AtomicUsize::new(0));
    send(to, &json!({"type": "session.created", "session_id": "edge"}))?;
    std::thread::scope(|scope| {
        scope.spawn(|| {  // sending never waits for receiving, nor the other way round
            let mut beat = Instant::now();
            while !over.load(SeqCst) {
                let sent = match s.next(Duration::from_millis(50)) {
                    Some(e) => send(to, &message(e, &count)),
                    None if beat.elapsed() >= BEAT => { beat = Instant::now(); frame(to, 9, b"") }
                    None => Ok(()),
                };
                if sent.is_err() { let _ = to.shutdown(std::net::Shutdown::Both); return; }
            }
        });
        let ended = (|| {
            while let Some(text) = receive(from, to)? {
                if let Err(e) = order(s, &text, &count) { send(to, &json!({"type": "error", "message": e.to_string()}))?; }
            }
            Ok(())
        })();
        over.store(true, SeqCst);
        ended
    })
}

fn message(e: Event, count: &AtomicUsize) -> Value {
    if e == Event::Started { count.fetch_add(1, SeqCst); }
    let id = format!("resp_{}", count.load(SeqCst));
    match e {
        Event::Started => json!({"type": "response.created", "response_id": id}),
        Event::Text { text, tokens } => json!({"type": "response.delta", "response_id": id, "text": text, "tokens": tokens}),
        Event::Done { reason, tokens, kept } => {
            let reason = match reason { Reason::Stop => "stop", Reason::Length => "length", Reason::Interrupted => "interrupted", Reason::Cancelled => "cancelled" };
            json!({"type": "response.done", "response_id": id, "reason": reason, "tokens": tokens, "kept_tokens": kept})
        }
        Event::Truncated { kept } => json!({"type": "response.truncated", "response_id": id, "kept_tokens": kept}),
        Event::Failed(why) => json!({"type": "error", "message": why}),
    }
}

fn order(s: &Session, text: &str, count: &AtomicUsize) -> Result<()> {
    let m: Value = serde_json::from_str(text)?;
    let kind = m["type"].as_str().unwrap_or("");
    if ["images", "videos", "audios"].iter().any(|k| m[k].as_array().is_some_and(|a| !a.is_empty())) { return fail("only text is supported on a device"); }
    let said = || m["text"].as_str().ok_or_else(|| format!("{kind} needs a string 'text'"));
    match kind {
        "input.append" => s.hear(said()?),
        "input.update" => s.correct(said()?),
        "input.commit" => s.commit(),
        "response.cancel" => s.cancel(),
        "playback" => {
            let tokens = m["tokens"].as_u64().ok_or("playback needs a number 'tokens'")?;
            if m["response_id"] == json!(format!("resp_{}", count.load(SeqCst))) { s.played(tokens as usize); }
        }
        "session.create" => return fail("session already created"),
        "response.resume" | "tool.result" => return fail(format!("{kind} is not supported on a device")),
        _ => return fail(format!("unknown message type {kind:?}")),
    }
    Ok(())
}

fn send(to: &TcpStream, m: &Value) -> Result<()> { frame(to, 1, m.to_string().as_bytes()) }

/// In one write, so that those of two threads do not mix.
fn frame(mut to: &TcpStream, kind: u8, data: &[u8]) -> Result<()> {
    static ONE: Mutex<()> = Mutex::new(());
    let mut out = vec![0x80 | kind];
    match data.len() {
        n if n < 126 => out.push(n as u8),
        n if n < 65536 => { out.push(126); out.extend((n as u16).to_be_bytes()); }
        n => { out.push(127); out.extend((n as u64).to_be_bytes()); }
    }
    out.extend(data);
    let _one = ONE.lock().unwrap();
    Ok(to.write_all(&out)?)
}

/// The next text, or None once the other side has closed the connection.
fn receive(from: &mut impl Read, to: &TcpStream) -> Result<Option<String>> {
    let (mut whole, mut begun) = (vec![], false);
    loop {
        let mut head = [0u8; 2];
        match from.read_exact(&mut head) {
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof && !begun => return Ok(None),
            r => r?,
        }
        let (last, kind) = (head[0] & 0x80 != 0, head[0] & 15);
        if head[0] & 0x70 != 0 || head[1] & 0x80 == 0 { return fail("a malformed frame"); }
        let n = match head[1] & 127 {
            126 => { let mut b = [0; 2]; from.read_exact(&mut b)?; u16::from_be_bytes(b) as u64 }
            127 => { let mut b = [0; 8]; from.read_exact(&mut b)?; u64::from_be_bytes(b) }
            n => n as u64,
        };
        if n > (LONGEST - whole.len()) as u64 || kind >= 8 && (n > 125 || !last) { return fail("a message is too long"); }
        let mut mask = [0; 4];
        from.read_exact(&mut mask)?;
        let mut data = vec![0; n as usize];
        from.read_exact(&mut data)?;
        for (i, b) in data.iter_mut().enumerate() { *b ^= mask[i % 4]; }
        match kind {
            0 if begun => {}
            1 if !begun => begun = true,
            2 => return fail("only text messages are understood"),
            8 => return Ok(None),
            9 => { frame(to, 10, &data)?; continue; }
            10 => continue,
            _ => return fail("an unexpected frame"),
        }
        whole.extend(data);
        if last { return Ok(Some(String::from_utf8(whole)?)); }
    }
}

/// Which WebSockets need to say hello, and nothing else here should use.
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h = [0x67452301u32, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let mut all = data.to_vec();
    all.push(0x80);
    all.resize((all.len() + 8).next_multiple_of(64) - 8, 0);
    all.extend((data.len() as u64 * 8).to_be_bytes());
    for block in all.chunks(64) {
        let mut w = [0u32; 80];
        for (w, b) in w.iter_mut().zip(block.chunks(4)) { *w = u32::from_be_bytes([b[0], b[1], b[2], b[3]]); }
        for i in 16..80 { w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1); }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, w) in w.iter().enumerate() {
            let (f, k) = match i / 20 { 0 => (b & c | !b & d, 0x5A827999), 1 => (b ^ c ^ d, 0x6ED9EBA1), 2 => (b & c | b & d | c & d, 0x8F1BBCDC), _ => (b ^ c ^ d, 0xCA62C1D6u32) };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*w);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        for (h, x) in h.iter_mut().zip([a, b, c, d, e]) { *h = h.wrapping_add(x); }
    }
    let mut out = [0; 20];
    for (o, h) in out.chunks_mut(4).zip(h) { o.copy_from_slice(&h.to_be_bytes()); }
    out
}

fn base64(data: &[u8]) -> String {
    const ALL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    data.chunks(3).flat_map(|c| {
        let n = c.iter().fold(0u32, |n, &b| n << 8 | b as u32) << (8 * (3 - c.len()));
        (0..4).map(move |i| if i > c.len() { '=' } else { ALL[(n >> (18 - 6 * i)) as usize & 63] as char })
    }).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn hello_is_as_in_the_standard() {
        assert_eq!(super::base64(&super::sha1(b"dGhlIHNhbXBsZSBub25jZQ==258EAFA5-E914-47DA-95CA-C5AB0DC85B11")), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    }
}
