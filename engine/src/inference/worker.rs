use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::error::InferenceError;
use crate::graph::value::TrackedSubject;
use crate::inference::{HandInferParams, InferenceBackend, MaskOutput};

enum JobKind {
    Mask,
    Hand(HandInferParams),
}

/// Result of one worker job. Matte uses `Mask`, tracking uses `Tracks`.
#[derive(Clone, Debug)]
pub enum WorkerOutput {
    Mask(MaskOutput),
    Tracks(Vec<TrackedSubject>),
}

struct PendingJob {
    id: u64,
    input: Vec<f32>,
    width: u32,
    height: u32,
    kind: JobKind,
}

struct WorkerState {
    pending: Option<PendingJob>,
    result: Option<Result<(u64, WorkerOutput), InferenceError>>,
    dropped_jobs: u64,
    failed_id: Option<u64>,
    stop: bool,
}

pub struct InferenceWorker {
    shared: Arc<(Mutex<WorkerState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl InferenceWorker {
    pub fn spawn(mut backend: Box<dyn InferenceBackend>) -> Self {
        let shared = Arc::new((
            Mutex::new(WorkerState {
                pending: None,
                result: None,
                dropped_jobs: 0,
                failed_id: None,
                stop: false,
            }),
            Condvar::new(),
        ));
        let thread_shared = shared.clone();
        let handle = thread::spawn(move || {
            loop {
                let job = {
                    let (m, cv) = &*thread_shared;
                    let mut st = m.lock().unwrap_or_else(|e| e.into_inner());
                    while st.pending.is_none() && !st.stop {
                        st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    if st.stop {
                        break;
                    }
                    st.pending.take()
                };
                let Some(job) = job else { break };
                let inferred = catch_unwind(AssertUnwindSafe(|| match &job.kind {
                    JobKind::Mask => backend
                        .infer(&job.input, job.width, job.height)
                        .map(WorkerOutput::Mask),
                    JobKind::Hand(params) => backend
                        .infer_hand(&job.input, job.width, job.height, params)
                        .map(WorkerOutput::Tracks),
                }))
                .unwrap_or_else(|_| Err(InferenceError::Run("inference backend panicked".into())));
                let mut st = thread_shared.0.lock().unwrap_or_else(|e| e.into_inner());
                match inferred {
                    Ok(output) => st.result = Some(Ok((job.id, output))),
                    Err(e) => {
                        st.failed_id = Some(job.id);
                        st.result = Some(Err(e));
                    }
                }
            }
        });

        Self {
            shared,
            handle: Some(handle),
        }
    }

    pub fn submit_latest(
        &self,
        source_frame_id: u64,
        input: Vec<f32>,
        width: u32,
        height: u32,
    ) -> u64 {
        self.submit_job(source_frame_id, input, width, height, JobKind::Mask)
    }

    pub fn submit_latest_hand(
        &self,
        source_frame_id: u64,
        input: Vec<f32>,
        width: u32,
        height: u32,
        params: HandInferParams,
    ) -> u64 {
        self.submit_job(source_frame_id, input, width, height, JobKind::Hand(params))
    }

    fn submit_job(
        &self,
        source_frame_id: u64,
        input: Vec<f32>,
        width: u32,
        height: u32,
        kind: JobKind,
    ) -> u64 {
        let (m, cv) = &*self.shared;
        let mut st = m.lock().unwrap_or_else(|e| e.into_inner());
        let replaced = st
            .pending
            .replace(PendingJob {
                id: source_frame_id,
                input,
                width,
                height,
                kind,
            })
            .is_some();
        let dropped_now = if replaced {
            st.dropped_jobs += 1;
            1
        } else {
            0
        };
        cv.notify_one();
        dropped_now
    }

    pub fn try_recv_output(&self) -> Option<Result<(u64, WorkerOutput), InferenceError>> {
        let mut st = self.shared.0.lock().unwrap_or_else(|e| e.into_inner());
        st.result.take()
    }

    /// Mask-only receive used by matte nodes.
    pub fn try_recv(&self) -> Option<Result<(u64, MaskOutput), InferenceError>> {
        self.try_recv_output().map(|r| match r {
            Ok((id, WorkerOutput::Mask(m))) => Ok((id, m)),
            Ok(_) => Err(InferenceError::Run(
                "unexpected non-mask result from worker".into(),
            )),
            Err(e) => Err(e),
        })
    }

    pub fn take_failed_id(&self) -> Option<u64> {
        self.shared
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .failed_id
            .take()
    }

    pub fn dropped_jobs(&self) -> u64 {
        self.shared
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dropped_jobs
    }
}

impl Drop for InferenceWorker {
    fn drop(&mut self) {
        {
            let (m, cv) = &*self.shared;
            let mut st = m.lock().unwrap_or_else(|e| e.into_inner());
            st.stop = true;
            st.pending = None;
            cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::MaskOutput;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    struct MarkerBackend {
        delay: Duration,
    }

    impl InferenceBackend for MarkerBackend {
        fn infer(
            &mut self,
            input_rgb_f32: &[f32],
            width: u32,
            height: u32,
        ) -> Result<MaskOutput, InferenceError> {
            thread::sleep(self.delay);
            Ok(MaskOutput {
                width,
                height,
                data: vec![input_rgb_f32[0]],
            })
        }
    }

    #[test]
    fn submit_latest_drops_pending_and_tags_results() {
        let worker = InferenceWorker::spawn(Box::new(MarkerBackend {
            delay: Duration::from_millis(40),
        }));
        worker.submit_latest(1, vec![1.0, 1.0, 1.0], 1, 1);
        // Give the worker time to pick up job 1 and block in infer.
        thread::sleep(Duration::from_millis(10));
        for id in 2..=5u64 {
            worker.submit_latest(id, vec![id as f32; 3], 1, 1);
        }
        assert!(worker.dropped_jobs() >= 3, "dropped={}", worker.dropped_jobs());

        let deadline = Instant::now() + Duration::from_secs(3);
        let mut seen_ids = Vec::new();
        while Instant::now() < deadline && !seen_ids.contains(&5) {
            if let Some(res) = worker.try_recv() {
                let (id, mask) = res.expect("marker backend succeeds");
                assert_eq!(mask.data[0] as u64, id, "result tag must match its own job input");
                seen_ids.push(id);
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(seen_ids.contains(&1), "first in-flight job should complete");
        assert!(seen_ids.contains(&5), "latest pending job should complete");
    }

    struct BlockingBackend {
        entered: Arc<AtomicBool>,
        gate: Arc<(Mutex<bool>, Condvar)>,
    }

    impl InferenceBackend for BlockingBackend {
        fn infer(
            &mut self,
            _input: &[f32],
            width: u32,
            height: u32,
        ) -> Result<MaskOutput, InferenceError> {
            self.entered.store(true, Ordering::SeqCst);
            let (m, cv) = &*self.gate;
            let mut guard = m.lock().unwrap();
            while !*guard {
                guard = cv.wait(guard).unwrap();
            }
            Ok(MaskOutput {
                width,
                height,
                data: vec![0.5],
            })
        }
    }

    #[test]
    fn submit_never_blocks_while_backend_blocked_and_drop_joins() {
        let entered = Arc::new(AtomicBool::new(false));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let worker = InferenceWorker::spawn(Box::new(BlockingBackend {
            entered: entered.clone(),
            gate: gate.clone(),
        }));
        worker.submit_latest(100, vec![1.0; 3], 1, 1);
        let start = Instant::now();
        while !entered.load(Ordering::SeqCst) && start.elapsed() < Duration::from_secs(2) {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(entered.load(Ordering::SeqCst));

        let t0 = Instant::now();
        for i in 0..50u64 {
            worker.submit_latest(1000 + i, vec![0.25; 3], 1, 1);
        }
        assert!(t0.elapsed() < Duration::from_millis(50), "submit blocked: {:?}", t0.elapsed());
        assert!(worker.dropped_jobs() >= 49);

        {
            let (m, cv) = &*gate;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
        let drop_start = Instant::now();
        drop(worker);
        assert!(drop_start.elapsed() < Duration::from_millis(500), "worker did not join promptly");
    }
}
