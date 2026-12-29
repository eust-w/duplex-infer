//! Full-duplex inference: people and the model may speak at the same time.
//!
//! [`engine`] decides what is computed when, [`kv`] who has which memory, and a [`backend::Backend`] computes.
pub mod backend;
pub mod config;
pub mod engine;
pub mod kv;
pub mod reference;
pub mod trace;
