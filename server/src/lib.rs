//! Full-duplex inference: people and the model may speak at the same time.
//!
//! [`engine`] decides what is computed when, [`kv`] who has which memory, and a [`backend::Backend`] computes.
//! [`service`] runs an engine for others, [`http`] is what clients talk to, and [`conversation`] and [`completions`]
//! turn what they say into edits.
pub mod backend;
pub mod bench;
pub mod chat;
pub mod check;
pub mod completions;
pub mod config;
pub mod conversation;
pub mod cuda;
pub mod engine;
pub mod fields;
pub mod gpu;
pub mod http;
pub mod kv;
pub mod metrics;
pub mod reference;
pub mod sampling;
pub mod service;
pub mod template;
pub mod trace;
pub mod weights;
