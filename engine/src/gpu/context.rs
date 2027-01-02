use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use crate::error::GpuError;
use crate::gpu::pool::TexturePool;
use crate::gpu::readback;
use crate::gpu::texture::{TextureDesc, TextureHandle};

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
    pub(crate) device: Arc<wgpu::Device>,
    pub(crate) queue: Arc<wgpu::Queue>,
    pub info: wgpu::AdapterInfo,
    pub config: GpuConfig,
    pub(crate) pool: TexturePool,
    io_counters: Mutex<(u64, u64)>,
    phase_micros: Mutex<(u64, u64)>,
    pub(crate) pipelines: crate::gpu::pipeline::PipelineCache,
    pub(crate) blit_cache: Mutex<Option<crate::gpu::pass::BlitResources>>,
    pub(crate) timer: std::cell::RefCell<Option<crate::gpu::timer::GpuTimer>>,
}

impl GpuContext {
    pub fn from_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        info: wgpu::AdapterInfo,
        config: GpuConfig,
    ) -> Self {
        Self::from_device_sharing_budget(
            device,
            queue,
            info,
            config,
            Arc::new(AtomicU64::new(0)),
        )
    }

    /// Creates a context whose texture pool counts allocations against
    /// `shared_allocated`, so two contexts (editor viewer + graph runtime)
    /// enforce one combined `texture_budget_bytes`.
    pub fn from_device_sharing_budget(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        info: wgpu::AdapterInfo,
        config: GpuConfig,
        shared_allocated: Arc<AtomicU64>,
    ) -> Self {
        let timer = crate::gpu::timer::GpuTimer::new(&device, &queue);
        let pool = TexturePool::with_shared_budget(
            config.texture_budget_bytes,
            shared_allocated,
        );
        Self {
            device,
            queue,
            info,
            pool,
            config,
            io_counters: Mutex::new((0, 0)),
            phase_micros: Mutex::new((0, 0)),
            pipelines: crate::gpu::pipeline::PipelineCache::new(),
            blit_cache: Mutex::new(None),
            timer: std::cell::RefCell::new(timer),
        }
    }

    pub fn new_headless() -> Result<Self, GpuError> {
        Self::new_headless_with_config(GpuConfig::default())
    }

    pub fn new_headless_with_config(config: GpuConfig) -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|_| GpuError::NoAdapter)?;

        let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("design-engine device"),
            required_features: features,
            ..Default::default()
        }))
        .map_err(|e| GpuError::Other(format!("request device failed: {e}")))?;
        let info = adapter.get_info();
        Ok(Self::from_device(
            Arc::new(device),
            Arc::new(queue),
            info,
            config,
        ))
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn device_arc(&self) -> Arc<wgpu::Device> {
        self.device.clone()
    }

    pub fn queue_arc(&self) -> Arc<wgpu::Queue> {
        self.queue.clone()
    }

    pub fn info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    pub fn config(&self) -> &GpuConfig {
        &self.config
    }

    pub fn pool(&self) -> &TexturePool {
        &self.pool
    }

    pub fn bytes_used(&self) -> u64 {
        self.pool.used_bytes()
    }

    /// Bytes allocated across all contexts sharing this context's budget.
    pub fn shared_allocated_bytes(&self) -> u64 {
        self.pool.shared_allocated()
    }

    /// Handle to this context's budget counter for `from_device_sharing_budget`.
    pub fn shared_budget_counter(&self) -> Arc<AtomicU64> {
        self.pool.shared_counter()
    }

    pub fn poll(&self) {
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    pub fn wait_all(&self) {
        let t0 = std::time::Instant::now();
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        self.add_wait_micros(t0.elapsed().as_micros() as u64);
        self.pool.collect(&self.device);
    }

    pub(crate) fn add_submit_micros(&self, us: u64) {
        let mut c = self.phase_micros.lock().unwrap_or_else(|e| e.into_inner());
        c.0 += us;
    }

    pub(crate) fn add_wait_micros(&self, us: u64) {
        let mut c = self.phase_micros.lock().unwrap_or_else(|e| e.into_inner());
        c.1 += us;
    }

    pub fn take_phase_micros(&self) -> (u64, u64) {
        let mut c = self.phase_micros.lock().unwrap_or_else(|e| e.into_inner());
        let out = *c;
        *c = (0, 0);
        out
    }

    pub(crate) fn add_upload_bytes(&self, n: u64) {
        let mut c = self.io_counters.lock().unwrap_or_else(|e| e.into_inner());
        c.0 += n;
    }

    pub(crate) fn add_readback_bytes(&self, n: u64) {
        let mut c = self.io_counters.lock().unwrap_or_else(|e| e.into_inner());
        c.1 += n;
    }

    pub fn upload_rgba8(&self, desc: TextureDesc, data: &[u8]) -> Result<TextureHandle, GpuError> {
        readback::upload_bytes(self, desc, data, 4)
    }

    pub fn upload_rgba8_mirrored(
        &self,
        desc: TextureDesc,
        data: &[u8],
    ) -> Result<TextureHandle, GpuError> {
        readback::upload_bytes_ex(self, desc, data, 4, true)
    }

    pub fn upload_r8(&self, desc: TextureDesc, data: &[u8]) -> Result<TextureHandle, GpuError> {
        readback::upload_bytes(self, desc, data, 1)
    }

    pub fn readback_rgba8(&self, handle: &TextureHandle) -> Result<Vec<u8>, GpuError> {
        readback::readback_bytes(self, handle, 4)
    }

    pub fn readback_r8(&self, handle: &TextureHandle) -> Result<Vec<u8>, GpuError> {
        readback::readback_bytes(self, handle, 1)
    }

    pub fn take_io_counters(&self) -> (u64, u64) {
        let mut c = self.io_counters.lock().unwrap_or_else(|e| e.into_inner());
        let out = *c;
        *c = (0, 0);
        out
    }
}

impl std::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuContext")
            .field("info", &self.info)
            .field("config", &self.config)
            .finish()
    }
}
