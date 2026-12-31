use design_engine::error::GpuError;
use design_engine::gpu::context::GpuContext;
use design_engine::gpu::texture::{OwnerTag, TextureDesc, TextureHandle};
use design_engine::graph::node::PresentTarget;

pub const VIEWER_WIDTH: u32 = 1280;
pub const VIEWER_HEIGHT: u32 = 720;

pub struct Viewer {
    pub handle: TextureHandle,
    pub view: wgpu::TextureView,
    pub format: wgpu::TextureFormat,
    texture_id: Option<egui::TextureId>,
}

impl Viewer {
    pub fn new(gpu: &GpuContext) -> Result<Self, GpuError> {
        let desc = TextureDesc {
            width: VIEWER_WIDTH,
            height: VIEWER_HEIGHT,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            mip_levels: 1,
            sample_count: 1,
        };
        let handle = gpu
            .pool()
            .allocate(gpu.device(), gpu.queue(), desc, OwnerTag::Viewer)?;
        let view = handle
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Self {
            handle,
            view,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            texture_id: None,
        })
    }

    pub fn present_target(&self) -> PresentTarget {
        PresentTarget {
            view: self.view.clone(),
            format: self.format,
        }
    }

    pub fn texture_id(
        &mut self,
        renderer: &mut egui_wgpu::Renderer,
        device: &wgpu::Device,
    ) -> egui::TextureId {
        if let Some(id) = self.texture_id {
            return id;
        }
        let id = renderer.register_native_texture(device, &self.view, wgpu::FilterMode::Linear);
        self.texture_id = Some(id);
        id
    }
}
