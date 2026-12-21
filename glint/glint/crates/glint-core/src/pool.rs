//! A tiny persistent thread pool tuned for many short parallel-for jobs
//! (one per matmul). Workers spin briefly, then park.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle, Thread};

struct Job {
    f: *const (dyn Fn(usize) + Sync),
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
}
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                break;
            }
            unsafe { (*self.f)(i) };
            self.done.fetch_add(1, Ordering::Release);
        }
    }
}

struct Shared {
    gen: AtomicU64,
    job: Mutex<Option<Arc<Job>>>,
    stop: AtomicBool,
}

pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<Thread>,
    handles: Vec<JoinHandle<()>>,
}

impl Pool {
    /// `n` total threads including the caller.
    pub fn new(n: usize) -> Pool {
        let shared = Arc::new(Shared { gen: AtomicU64::new(0), job: Mutex::new(None), stop: AtomicBool::new(false) });
        let mut handles = Vec::new();
        // Each thread gets its own core: the caller runs on the best core
        // (X4), workers on the next best ones (A720s, then A520s). Two threads
        // never share a core while there are free cores left.
        let order = crate::cpu::scheduling_order();
        for i in 1..n.max(1) {
            let s = shared.clone();
            let cpu = order.get(i).copied();
            handles.push(thread::spawn(move || worker(s, cpu)));
        }
        let threads = handles.iter().map(|h| h.thread().clone()).collect();
        Pool { shared, threads, handles }
    }
    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }
    /// Run `f(i)` for i in 0..n across the pool; returns when all are done.
    pub fn run<F: Fn(usize) + Sync>(&self, n: usize, f: F) {
        if n == 0 {
            return;
        }
        // The caller does its share of the work, on the best core.
        crate::cpu::pin_caller_best();
        if n == 1 || self.threads.is_empty() {
            for i in 0..n {
                f(i);
            }
            return;
        }
        let fref: &(dyn Fn(usize) + Sync) = &f;
        // SAFETY: we do not return until every task has finished.
        let fptr: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(fref) };
        let job = Arc::new(Job { f: fptr, n, next: AtomicUsize::new(0), done: AtomicUsize::new(0) });
        *self.shared.job.lock().unwrap() = Some(job.clone());
        self.shared.gen.fetch_add(1, Ordering::Release);
        for t in &self.threads {
            t.unpark();
        }
        job.work();
        let mut spins = 0u32;
        while job.done.load(Ordering::Acquire) < n {
            spins += 1;
            if spins < 1 << 16 {
                std::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
    }
}

fn worker(s: Arc<Shared>, cpu: Option<usize>) {
    if let Some(c) = cpu {
        crate::cpu::pin_current_to_cpu(c);
    }
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        loop {
            if s.stop.load(Ordering::Relaxed) {
                return;
            }
            let g = s.gen.load(Ordering::Acquire);
            if g != seen {
                seen = g;
                break;
            }
            spins += 1;
            if spins < 20_000 {
                std::hint::spin_loop();
            } else {
                thread::park_timeout(std::time::Duration::from_millis(2));
            }
        }
        let job = s.job.lock().unwrap().clone();
        if let Some(j) = job {
            j.work();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        for t in &self.threads {
            t.unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
