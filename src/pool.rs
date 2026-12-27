//! Bare-metal persistent spin-wait thread pool with zero per-dispatch allocations.
//!
//! During active token generation, worker threads spin briefly (~15 us) on an
//! atomic generation counter so consecutive matmuls dispatch in < 1 us with zero
//! mutex locks or kernel futex transitions. When idle, workers park on a Condvar
//! so idle server CPU usage is 0%.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

const SPIN_ITERS: u32 = 4096;

#[derive(Clone, Copy)]
struct Job {
    func: unsafe fn(*const u8, usize, usize),
    ctx: *const u8,
    total_workers: usize,
}

impl Default for Job {
    fn default() -> Self {
        unsafe fn noop(_: *const u8, _: usize, _: usize) {}
        Self {
            func: noop,
            ctx: std::ptr::null(),
            total_workers: 1,
        }
    }
}

struct PoolInner {
    generation: AtomicU64,
    remaining: AtomicUsize,
    parked: AtomicUsize,
    shutdown: AtomicBool,
    job: UnsafeCell<Job>,
    mu: Mutex<()>,
    cvar: Condvar,
}

// SAFETY: Access to `job` is strictly synchronized via `generation` (Acquire/Release)
// and `remaining` completion barrier before the caller returns.
unsafe impl Sync for PoolInner {}
unsafe impl Send for PoolInner {}

pub struct ThreadPool {
    n_threads: usize,
    inner: Arc<PoolInner>,
    handles: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    pub fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.max(1);
        let inner = Arc::new(PoolInner {
            generation: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job: UnsafeCell::new(Job::default()),
            mu: Mutex::new(()),
            cvar: Condvar::new(),
        });

        let mut handles = Vec::with_capacity(n_threads.saturating_sub(1));
        for worker_id in 1..n_threads {
            let shared = Arc::clone(&inner);
            let h = thread::Builder::new()
                .name(format!("nano-w{worker_id}"))
                .spawn(move || worker_loop(shared, worker_id))
                .expect("failed to spawn worker thread");
            handles.push(h);
        }

        Self {
            n_threads,
            inner,
            handles,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Execute `f(worker_id, n_workers)` across all threads (calling thread runs worker 0).
    pub fn parallel_workers<F>(&self, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if self.n_threads <= 1 {
            f(0, 1);
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const u8,
            worker_id: usize,
            total_workers: usize,
        ) {
            let func = &*(ctx as *const F);
            func(worker_id, total_workers);
        }

        let n_bg = self.n_threads - 1;
        unsafe {
            *self.inner.job.get() = Job {
                func: trampoline::<F>,
                ctx: (&f as *const F).cast::<u8>(),
                total_workers: self.n_threads,
            };
        }

        self.inner.remaining.store(n_bg, Ordering::Release);
        self.inner.generation.fetch_add(1, Ordering::SeqCst);

        if self.inner.parked.load(Ordering::SeqCst) > 0 {
            let _g = self.inner.mu.lock().unwrap();
            self.inner.cvar.notify_all();
        }

        // Calling thread executes slice 0 directly
        f(0, self.n_threads);

        // Spin-wait until all background workers complete
        while self.inner.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }

    /// Partition `[0..total]` evenly across all threads and invoke `f(start, end)`.
    #[inline]
    pub fn parallel_for<F>(&self, total: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        if self.n_threads <= 1 || total < 4 {
            f(0, total);
            return;
        }
        self.parallel_workers(|tid, n_workers| {
            let base = total / n_workers;
            let rem = total % n_workers;
            let start = tid * base + tid.min(rem);
            let len = base + usize::from(tid < rem);
            if len > 0 {
                f(start, start + len);
            }
        });
    }
}

fn worker_loop(shared: Arc<PoolInner>, worker_id: usize) {
    let mut seen_gen = 0u64;
    loop {
        let mut spins = 0u32;
        let next_gen = loop {
            let g = shared.generation.load(Ordering::Acquire);
            if g != seen_gen {
                break g;
            }
            if shared.shutdown.load(Ordering::Relaxed) {
                return;
            }
            if spins < SPIN_ITERS {
                spins += 1;
                std::hint::spin_loop();
            } else {
                // Park on Condvar with Dekker SeqCst check to prevent lost wakeups.
                shared.parked.fetch_add(1, Ordering::SeqCst);
                let mut guard = shared.mu.lock().unwrap();
                while shared.generation.load(Ordering::SeqCst) == seen_gen
                    && !shared.shutdown.load(Ordering::SeqCst)
                {
                    guard = shared.cvar.wait(guard).unwrap();
                }
                drop(guard);
                shared.parked.fetch_sub(1, Ordering::SeqCst);
                spins = 0;
            }
        };

        seen_gen = next_gen;
        let job = unsafe { *shared.job.get() };
        unsafe {
            (job.func)(job.ctx, worker_id, job.total_workers);
        }
        shared.remaining.fetch_sub(1, Ordering::Release);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self.inner.mu.lock().unwrap();
            self.inner.cvar.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn parallel_sum_stress() {
        let pool = ThreadPool::new(4);
        for round in 0..50 {
            let n = 1000 + round;
            let sum = AtomicUsize::new(0);
            pool.parallel_for(n, |start, end| {
                let mut local = 0;
                for i in start..end {
                    local += i;
                }
                sum.fetch_add(local, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), n * (n - 1) / 2);
        }
    }
}
