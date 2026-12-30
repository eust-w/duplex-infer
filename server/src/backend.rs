//! What the engine needs of whatever computes.
use crate::sampling::{Ask, Choice};

/// A token to be computed. That of a step still under way is known only to the backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Token {
    Known(u32),
    /// The nth token that the previous step chooses.
    Coming(usize),
}

/// Consecutive tokens of one session.
#[derive(Debug)]
pub struct Row {
    pub tokens: Vec<Token>,
    /// Where the first of them is in the session.
    pub start: usize,
    /// The blocks with the keys of the session, including those for these tokens.
    pub blocks: Vec<u32>,
    /// How to choose the token that follows, if at all.
    pub answer: Option<Ask>,
}

pub trait Backend {
    /// A step under way.
    type Step;

    /// Starts to compute a batch. `before` is the step before it, if that is still under way.
    fn start(&mut self, batch: &[Row], before: Option<&Self::Step>) -> Self::Step;

    /// Waits for the tokens chosen, one for each row that wants an answer.
    fn finish(&mut self, step: Self::Step) -> Vec<Choice>;
}
