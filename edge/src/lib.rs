//! Full-duplex inference on a phone or a board: the model reads while the user is still talking, and stops as soon as
//! they cut in. One conversation, on the processor, without anything else to install.
pub mod file;
pub mod kernel;
pub mod model;
pub mod pool;
pub mod serve;
pub mod talk;
pub mod ffi;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;
pub(crate) fn fail<T>(why: impl Into<String>) -> Result<T> { Err(why.into().into()) }
