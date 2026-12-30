//! Reference-counted KV blocks with a prefix cache that finds them by content.
use std::collections::{BTreeMap, HashMap};

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};

pub type Hash = [u8; 16];

/// The name of a block's content: its tokens, and through `prev` all that come before them.
pub fn chain_hash(prev: &[u8], tokens: &[u32]) -> Hash {
    let mut h = Blake2b::<U16>::new();
    h.update(prev);
    for &t in tokens {
        h.update(i64::from(t).to_le_bytes());
    }
    h.finalize().into()
}

/// Block 0 is reserved as the target for padding.
///
/// A released block with a hash keeps its content and can be found until the space is needed, so to evict an idle
/// session is just to release its blocks.
pub struct BlockPool {
    free: Vec<u32>,
    refs: Vec<u32>,
    hash_of: HashMap<u32, Hash>,
    by_hash: HashMap<Hash, u32>,
    /// Blocks that nobody uses but that can still be found, by when they were released.
    idle: BTreeMap<u64, u32>,
    idle_since: HashMap<u32, u64>,
    clock: u64,
}

impl BlockPool {
    pub fn new(blocks: u32) -> Self {
        Self {
            free: (1..blocks).rev().collect(),
            refs: vec![0; blocks as usize],
            hash_of: HashMap::new(),
            by_hash: HashMap::new(),
            idle: BTreeMap::new(),
            idle_since: HashMap::new(),
            clock: 0,
        }
    }

    /// How many blocks there are to use.
    pub fn total(&self) -> usize {
        self.refs.len() - 1
    }

    pub fn available(&self) -> usize {
        self.free.len() + self.idle.len()
    }

    pub fn cached(&self) -> usize {
        self.idle.len()
    }

    pub fn users(&self, block: u32) -> u32 {
        self.refs[block as usize]
    }

    /// An unused block, or else the one that has been idle for longest.
    pub fn alloc(&mut self) -> Option<u32> {
        let block = match self.free.pop() {
            Some(block) => block,
            None => {
                let (_, block) = self.idle.pop_first()?;
                self.idle_since.remove(&block);
                self.forget(block);
                block
            }
        };
        self.refs[block as usize] = 1;
        Some(block)
    }

    pub fn release(&mut self, block: u32) {
        let users = &mut self.refs[block as usize];
        *users -= 1;
        if *users > 0 {
            return;
        }
        if self.hash_of.contains_key(&block) {
            self.clock += 1;
            self.idle.insert(self.clock, block);
            self.idle_since.insert(block, self.clock);
        } else {
            self.free.push(block);
        }
    }

    /// The content is about to change, so nobody shall find it any more.
    pub fn forget(&mut self, block: u32) {
        if let Some(hash) = self.hash_of.remove(&block) {
            self.by_hash.remove(&hash);
        }
    }

    pub fn publish(&mut self, block: u32, hash: Hash) {
        if !self.by_hash.contains_key(&hash) && !self.hash_of.contains_key(&block) {
            self.by_hash.insert(hash, block);
            self.hash_of.insert(block, hash);
        }
    }

    /// The block with this content, which then has one more user.
    pub fn acquire(&mut self, hash: &Hash) -> Option<u32> {
        let block = *self.by_hash.get(hash)?;
        if let Some(since) = self.idle_since.remove(&block) {
            self.idle.remove(&since);
        }
        self.refs[block as usize] += 1;
        Some(block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn released_blocks_are_found_until_the_space_is_needed() {
        let mut pool = BlockPool::new(3);
        let (a, b) = (pool.alloc().unwrap(), pool.alloc().unwrap());
        assert_eq!((a, b, pool.alloc()), (1, 2, None));
        let (x, y) = (chain_hash(b"", &[1]), chain_hash(b"", &[2]));
        pool.publish(a, x);
        pool.publish(b, y);
        pool.release(b);
        pool.release(a);
        assert_eq!((pool.available(), pool.cached()), (2, 2));
        assert_eq!(pool.acquire(&y), Some(b));
        assert_eq!(pool.alloc(), Some(a)); // the only one that is idle
        assert_eq!(pool.acquire(&x), None);
    }

    #[test]
    fn names_are_those_of_the_python_version() {
        // blake2b(b"ab" + array("q", [1, 70000]).tobytes(), digest_size=16)
        let hex: String = chain_hash(b"ab", &[1, 70000]).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "a9000490b095a3e2deb31af8234ff8ca");
    }
}
