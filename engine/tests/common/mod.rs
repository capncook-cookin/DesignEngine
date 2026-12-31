#![allow(dead_code)]

use design_engine::gpu::context::GpuContext;

pub fn gpu_or_skip() -> Option<GpuContext> {
    match GpuContext::new_headless() {
        Ok(gpu) => Some(gpu),
        Err(_) => {
            eprintln!("skipping GPU test: no adapter");
            None
        }
    }
}
