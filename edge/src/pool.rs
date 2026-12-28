//! A few threads that share out the parts of one job at a time.
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::thread::{self, JoinHandle, Thread};

const OPEN: u64 = 1 << 32;  // whether threads may join; how many have is below, the number of the job above
const JOB: u64 = 1 << 33;
const SPINS: u32 = 4000;  // before going to sleep, which costs far more than the gap between two layers

type Job = *const (dyn Fn(usize) + Sync);

struct Shared { state: AtomicU64, job: UnsafeCell<Option<(Job, usize)>>, next: AtomicUsize, asleep: Vec<AtomicBool>, quit: AtomicBool, failed: AtomicBool }
// ``job`` is written only while the state is closed and nobody has joined.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

impl Shared {
    fn work(&self) {
        let (job, parts) = unsafe { (*self.job.get()).unwrap() };
        loop {
            let i = self.next.fetch_add(1, Relaxed);
            if i >= parts { return; }
            unsafe { (*job)(i) }
        }
    }
}

pub struct Pool { shared: Arc<Shared>, threads: Vec<(Thread, Option<JoinHandle<()>>)> }

impl Pool {
    /// threads: how many work, including the one that calls ``run``.
    pub fn new(threads: usize) -> Pool {
        let n = threads.max(1) - 1;
        let shared = Arc::new(Shared { state: AtomicU64::new(0), job: UnsafeCell::new(None), next: AtomicUsize::new(0),
                                       asleep: (0..n).map(|_| AtomicBool::new(false)).collect(), quit: AtomicBool::new(false), failed: AtomicBool::new(false) });
        let threads = (0..n).map(|me| {
            let s = shared.clone();
            let h = thread::Builder::new().name(format!("duplex-{me}")).spawn(move || serve(&s, me)).expect("cannot start a thread");
            (h.thread().clone(), Some(h))
        }).collect();
        Pool { shared, threads }
    }

    pub fn size(&self) -> usize { self.threads.len() + 1 }

    /// Calls ``f`` with each number below ``parts``. Takes ``&mut`` since there is one job at a time.
    pub fn run(&mut self, parts: usize, f: &(dyn Fn(usize) + Sync)) {
        if parts <= 1 || self.threads.is_empty() { return (0..parts).for_each(f); }
        let s = &*self.shared;
        // The threads are done with it when this returns.
        unsafe { *s.job.get() = Some((std::mem::transmute::<*const (dyn Fn(usize) + Sync), Job>(f), parts)) };
        s.next.store(0, Relaxed);
        s.state.store((s.state.load(Relaxed) & !(JOB - 1)).wrapping_add(JOB) | OPEN, SeqCst);
        for ((t, _), asleep) in self.threads.iter().zip(&s.asleep) { if asleep.swap(false, SeqCst) { t.unpark(); } }
        struct Close<'a>(&'a Shared);  // also if ``f`` panics
        impl Drop for Close<'_> {
            fn drop(&mut self) {
                self.0.next.store(usize::MAX / 2, Relaxed);
                self.0.state.fetch_and(!OPEN, SeqCst);
                while self.0.state.load(Acquire) & (OPEN - 1) != 0 { std::hint::spin_loop(); }
            }
        }
        let close = Close(s);
        s.work();
        drop(close);
        assert!(!s.failed.load(Relaxed), "a worker thread failed");
    }
}

fn serve(s: &Shared, me: usize) {
    let (mut seen, mut idle) = (0, 0);
    loop {
        let now = s.state.load(Acquire);
        if now & OPEN != 0 && now / JOB != seen {
            if s.state.compare_exchange(now, now + 1, AcqRel, Relaxed).is_err() { continue; }
            seen = now / JOB;
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.work())).is_err() { s.failed.store(true, Relaxed); }
            s.state.fetch_sub(1, AcqRel);
            idle = 0;
        } else if s.quit.load(Relaxed) {
            return;
        } else if idle < SPINS {
            idle += 1;
            std::hint::spin_loop();
        } else {
            s.asleep[me].store(true, SeqCst);
            let now = s.state.load(SeqCst);
            if !(now & OPEN != 0 && now / JOB != seen) && !s.quit.load(SeqCst) { thread::park(); }
            s.asleep[me].store(false, SeqCst);
            idle = 0;
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, SeqCst);
        for (t, h) in &mut self.threads { t.unpark(); let _ = h.take().unwrap().join(); }
    }
}

/// The number of fast cores: waiting for the slow ones takes longer than doing without.
pub fn fast_cores() -> usize {
    let all = thread::available_parallelism().map_or(1, |n| n.get());
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        extern "C" { fn sysctlbyname(name: *const u8, old: *mut i32, len: *mut usize, new: *const u8, n: usize) -> i32; }
        let (mut n, mut len) = (0i32, 4usize);
        if unsafe { sysctlbyname(c"hw.perflevel0.physicalcpu".as_ptr() as _, &mut n, &mut len, std::ptr::null(), 0) } == 0 && n > 0 { return all.min(n as usize); }
    }
    let speeds: Vec<u64> = (0..all).filter_map(|i| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq")).ok()?.trim().parse().ok()).collect();
    let top = speeds.iter().max().copied().unwrap_or(0);
    match speeds.iter().filter(|&&s| s * 10 >= top * 7).count() { 0 => all, n => n }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_part_runs_once() {
        let mut pool = Pool::new(4);
        for round in 0..20000 {
            let hits: Vec<_> = (0..round % 40).map(|_| AtomicUsize::new(0)).collect();
            pool.run(hits.len(), &|i| { hits[i].fetch_add(1, Relaxed); });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
            if round % 5000 == 0 { thread::sleep(std::time::Duration::from_millis(5)); }  // so that they fall asleep
        }
    }
}
