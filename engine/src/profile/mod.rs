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
