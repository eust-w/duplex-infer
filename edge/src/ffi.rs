//! What include/duplex_edge.h declares, for Swift, Kotlin (through JNI), C and C++.
use crate::model::Model;
use crate::talk::{Event, Options, Policy, Reason, Session};
use std::ffi::{c_char, c_int, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr::null_mut;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub struct Handle { session: Session, left: Mutex<Left> }

/// Of a text that did not fit.
#[derive(Default)]
struct Left { rest: Vec<u8>, tokens: c_int }

unsafe fn text<'a>(s: *const c_char) -> Option<std::borrow::Cow<'a, str>> { (!s.is_null()).then(|| CStr::from_ptr(s).to_string_lossy()) }

/// As many whole characters as fit, and a zero.
unsafe fn put(from: &[u8], to: *mut c_char, size: usize) -> usize {
    if to.is_null() || size == 0 { return 0; }
    let mut n = from.len().min(size - 1);
    while n < from.len() && n > 0 && from[n] & 0xC0 == 0x80 { n -= 1; }
    std::ptr::copy_nonoverlapping(from.as_ptr() as *const c_char, to, n);
    *to.add(n) = 0;
    n
}

/// # Safety
/// ``path`` and ``system`` are strings that end in a zero, or null. ``error`` has room for ``size`` bytes, or is null.
#[no_mangle]
pub unsafe extern "C" fn dx_open(path: *const c_char, system: *const c_char, threads: c_int, max_len: c_int, queue: c_int, error: *mut c_char, size: usize) -> *mut Handle {
    let made = catch_unwind(AssertUnwindSafe(|| {
        let model = Model::open(Path::new(&*text(path).ok_or("no path was given")?), threads.max(0) as usize, max_len.max(0) as usize)?;
        let options = Options { system: text(system).unwrap_or_default().into(), policy: if queue != 0 { Policy::Queue } else { Policy::Interrupt }, ..Default::default() };
        Session::new(model, options)
    })).unwrap_or_else(|_| crate::fail("an internal error"));
    match made {
        Ok(session) => Box::into_raw(Box::new(Handle { session, left: Mutex::default() })),
        Err(e) => { put(e.to_string().as_bytes(), error, size); null_mut() }
    }
}

/// # Safety
/// ``h`` comes from ``dx_open``, and ``s`` ends in a zero.
#[no_mangle]
pub unsafe extern "C" fn dx_hear(h: *const Handle, s: *const c_char) { if let (Some(h), Some(s)) = (h.as_ref(), text(s)) { h.session.hear(&s); } }

/// # Safety
/// ``h`` comes from ``dx_open``.
#[no_mangle]
pub unsafe extern "C" fn dx_commit(h: *const Handle) { if let Some(h) = h.as_ref() { h.session.commit(); } }

/// # Safety
/// ``h`` comes from ``dx_open``.
#[no_mangle]
pub unsafe extern "C" fn dx_played(h: *const Handle, tokens: c_int) { if let Some(h) = h.as_ref() { h.session.played(tokens.max(0) as usize); } }

/// # Safety
/// ``h`` comes from ``dx_open``.
#[no_mangle]
pub unsafe extern "C" fn dx_interrupt(h: *const Handle, heard: c_int) { if let Some(h) = h.as_ref() { h.session.interrupt(usize::try_from(heard).ok()); } }

/// # Safety
/// ``h`` comes from ``dx_open`` and is used by no other ``dx_next``. ``out`` has room for ``size`` bytes.
#[no_mangle]
pub unsafe extern "C" fn dx_next(h: *const Handle, out: *mut c_char, size: usize, tokens: *mut c_int, wait_ms: c_int) -> c_int {
    let Some(h) = h.as_ref() else { return -1 };
    let mut left = h.left.lock().unwrap();
    let until = Instant::now() + Duration::from_millis(wait_ms.max(0) as u64);
    put(b"", out, size);
    let mut kind = 1;
    if left.rest.is_empty() {
        let mut event = h.session.next(until - Instant::now());
        while event == Some(Event::Started) { event = h.session.next(until - Instant::now()); }
        let (k, n) = match event {
            None | Some(Event::Started) => return 0,
            Some(Event::Text { text, tokens }) => { left.rest = text.into_bytes(); (1, tokens) }
            Some(Event::Done { reason, kept, .. }) => (match reason { Reason::Stop => 2, Reason::Length => 3, Reason::Interrupted | Reason::Cancelled => 4 }, kept),
            Some(Event::Truncated { kept }) => (4, kept),
            Some(Event::Failed(why)) => { put(why.as_bytes(), out, size); (-1, 0) }
        };
        (kind, left.tokens) = (k, n as c_int);
    }
    if !tokens.is_null() { *tokens = left.tokens; }
    let n = put(&left.rest, out, size);
    if n == 0 { left.rest.clear(); } else { left.rest.drain(..n); }
    kind
}

/// # Safety
/// ``h`` comes from ``dx_open`` and is not used any more.
#[no_mangle]
pub unsafe extern "C" fn dx_close(h: *mut Handle) { if !h.is_null() { drop(Box::from_raw(h)); } }
