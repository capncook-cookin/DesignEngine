use serde::Serialize;

#[derive(Default, Clone, Debug, Serialize)]
pub struct FrameStats {
    pub frame_id: u64,
    pub cpu_prepare_us: u64,
    pub cpu_submit_us: u64,
    pub cpu_wait_us: u64,
    pub gpu_execution_us: Option<u64>,
    pub cook_count: u64,
    pub cooked_this_frame: u64,
    pub texture_bytes: u64,
    pub cached_texture_bytes: u64,
    pub upload_bytes: u64,
    pub readback_bytes: u64,
    pub inference_latency_frames: Option<u64>,
    pub dropped_frames: u64,
    pub last_frame_id: u64,
}

impl FrameStats {
    pub fn to_json_line(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}

#[derive(Default, Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProfileSummary {
    pub frames: usize,
    pub cpu_prepare_p50_us: u64,
    pub cpu_prepare_p95_us: u64,
    pub cpu_submit_p50_us: u64,
    pub cpu_submit_p95_us: u64,
    pub cpu_wait_p50_us: u64,
    pub cpu_wait_p95_us: u64,
    pub gpu_p50_us: Option<u64>,
    pub gpu_p95_us: Option<u64>,
    pub total_p50_us: u64,
    pub total_p95_us: u64,
}

#[derive(Default)]
pub struct ProfileRecorder {
    frames: Vec<FrameStats>,
}

impl ProfileRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, stats: &FrameStats) {
        self.frames.push(stats.clone());
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn summary(&self) -> ProfileSummary {
        let prep: Vec<u64> = self.frames.iter().map(|f| f.cpu_prepare_us).collect();
        let submit: Vec<u64> = self.frames.iter().map(|f| f.cpu_submit_us).collect();
        let wait: Vec<u64> = self.frames.iter().map(|f| f.cpu_wait_us).collect();
        let gpu: Vec<u64> = self
            .frames
            .iter()
            .filter_map(|f| f.gpu_execution_us)
            .collect();
        let total: Vec<u64> = self
            .frames
            .iter()
            .map(|f| {
                f.cpu_prepare_us + f.cpu_submit_us + f.cpu_wait_us + f.gpu_execution_us.unwrap_or(0)
            })
            .collect();
        ProfileSummary {
            frames: self.frames.len(),
            cpu_prepare_p50_us: percentile(&prep, 50.0),
            cpu_prepare_p95_us: percentile(&prep, 95.0),
            cpu_submit_p50_us: percentile(&submit, 50.0),
            cpu_submit_p95_us: percentile(&submit, 95.0),
            cpu_wait_p50_us: percentile(&wait, 50.0),
            cpu_wait_p95_us: percentile(&wait, 95.0),
            gpu_p50_us: (!gpu.is_empty()).then(|| percentile(&gpu, 50.0)),
            gpu_p95_us: (!gpu.is_empty()).then(|| percentile(&gpu, 95.0)),
            total_p50_us: percentile(&total, 50.0),
            total_p95_us: percentile(&total, 95.0),
        }
    }
}

fn percentile(values: &[u64], p: f64) -> u64 {
    if values.is_empty() {
        return 0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let idx = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[idx.saturating_sub(1).min(sorted.len() - 1)]
}
