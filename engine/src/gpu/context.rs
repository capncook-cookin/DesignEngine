use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct GpuConfig {
    pub texture_budget_bytes: u64,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            texture_budget_bytes: 512 * 1024 * 1024,
        }
    }
}

pub struct GpuContext {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub info: wgpu::AdapterInfo,
    pub config: GpuConfig,
}

impl GpuContext {
    pub fn from_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        info: wgpu::AdapterInfo,
        config: GpuConfig,
    ) -> Self {
        Self {
            device,
            queue,
            info,
            config,
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    pub fn config(&self) -> &GpuConfig {
        &self.config
    }
}
