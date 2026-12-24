//! Batches of evaluations that run at the same time (the images of a chain, the states of a
//! crossing), and calculations of many steps that do (the jobs of the mapper, the relaxations of
//! conformers). A calculator that starts from what it found before must not start one evaluation of
//! a batch from another of the same batch, nor one of a job from one of another job: which of
//! them is ready first changes from run to run, and the last digits of the results with it. The
//! drivers run every evaluation of a batch through [`Batch::run`] and every job through [`apart`];
//! [`current`] and [`Origin`] tell the calculator where it is, and [`PerJob`] keeps one value for
//! each job.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

static NEXT: AtomicU64 = AtomicU64::new(1);

/// Where a thread is: the job (`None` outside of jobs) and the batch.
#[derive(Debug, Clone, Default)]
struct Place {
    job: Option<Arc<()>>,
    batch: Option<u64>,
}

thread_local! {
    static CURRENT: RefCell<Place> = const { RefCell::new(Place { job: None, batch: None }) };
}

/// `work` at `place`; the place of the thread is put back, also after a panic: a thread that
/// waits for its own parts may take over an evaluation of another batch.
fn at<T>(place: Place, work: impl FnOnce() -> T) -> T {
    struct Back(Place);
    impl Drop for Back {
        fn drop(&mut self) {
            let before = std::mem::take(&mut self.0);
            CURRENT.with(|c| c.replace(before));
        }
    }
    let _back = Back(CURRENT.with(|c| c.replace(place)));
    work()
}

/// A number no batch has had.
pub fn next_number() -> u64 {
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A batch of evaluations.
#[derive(Debug, Clone)]
pub struct Batch(Place);

impl Batch {
    /// A new batch, in the job of this thread.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self(Place {
            job: CURRENT.with(|c| c.borrow().job.clone()),
            batch: Some(next_number()),
        })
    }

    /// `work` as an evaluation of the batch.
    pub fn run<T>(&self, work: impl FnOnce() -> T) -> T {
        at(self.0.clone(), work)
    }
}

/// The batch of the evaluation that runs on this thread (`None` outside of batches).
pub fn current() -> Option<u64> {
    CURRENT.with(|c| c.borrow().batch)
}

/// `work` as a job of its own: its evaluations start from nothing that was found outside of it.
pub fn apart<T>(work: impl FnOnce() -> T) -> T {
    let place = Place {
        job: Some(Arc::new(())),
        batch: None,
    };
    at(place, work)
}

/// The job something was found in.
#[derive(Debug, Clone)]
pub struct Origin(Option<Weak<()>>);

impl Origin {
    /// That of this thread.
    pub fn here() -> Self {
        Self(CURRENT.with(|c| c.borrow().job.as_ref().map(Arc::downgrade)))
    }

    /// Whether this thread is in the same job (or as well outside of jobs).
    pub fn is_here(&self) -> bool {
        CURRENT.with(|c| match (&self.0, &c.borrow().job) {
            (None, None) => true,
            (Some(a), Some(b)) => std::ptr::eq(a.as_ptr(), Arc::as_ptr(b)),
            _ => false,
        })
    }

    /// Whether the job has ended.
    pub fn is_over(&self) -> bool {
        self.0.as_ref().is_some_and(|job| job.strong_count() == 0)
    }
}

/// One value for each job (and one outside of jobs), which goes when the job ends.
#[derive(Debug)]
pub struct PerJob<T>(Mutex<Vec<(Origin, T)>>);

impl<T> Default for PerJob<T> {
    fn default() -> Self {
        Self(Mutex::new(Vec::new()))
    }
}

impl<T: Clone> PerJob<T> {
    /// The value of the job of this thread.
    pub fn get(&self) -> Option<T> {
        let all = self.0.lock().ok()?;
        all.iter()
            .find(|(o, _)| o.is_here())
            .map(|(_, v)| v.clone())
    }

    /// Put `value` in the place of that of the job of this thread.
    pub fn set(&self, value: Option<T>) {
        if let Ok(mut all) = self.0.lock() {
            all.retain(|(o, _)| !o.is_here() && !o.is_over());
            all.extend(value.map(|v| (Origin::here(), v)));
        }
    }

    /// Forget the values of all jobs.
    pub fn clear(&self) {
        if let Ok(mut all) = self.0.lock() {
            all.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_ends_with_its_work() {
        assert_eq!(current(), None);
        let (a, b) = (Batch::new(), Batch::new());
        let (na, nb) = (a.0.batch, b.0.batch);
        assert!(na.is_some() && nb.is_some() && na != nb);
        let inside = a.run(|| (current(), b.run(current), current()));
        assert_eq!(inside, (na, nb, na));
        assert_eq!(current(), None);
    }

    /// The batches of a job are in the job on every thread; what a job kept is not seen by
    /// another one, and goes with it.
    #[test]
    fn a_job_keeps_its_own() {
        let kept = PerJob::default();
        kept.set(Some(0));
        let origin = apart(|| {
            assert_eq!((current(), kept.get()), (None, None));
            kept.set(Some(1));
            let batch = Batch::new();
            std::thread::scope(|s| {
                let inside = s.spawn(|| batch.run(|| (kept.get(), current().is_some())));
                assert_eq!(inside.join().unwrap(), (Some(1), true));
                assert_eq!(s.spawn(|| kept.get()).join().unwrap(), Some(0));
            });
            apart(|| assert_eq!(kept.get(), None));
            assert_eq!(kept.get(), Some(1));
            assert!(Origin::here().is_here() && !Origin::here().is_over());
            Origin::here()
        });
        assert!(origin.is_over() && !origin.is_here());
        assert_eq!(kept.get(), Some(0));
        kept.set(Some(2));
        assert_eq!(kept.0.lock().unwrap().len(), 1);
        kept.set(None);
        assert_eq!(kept.get(), None);
    }
}
