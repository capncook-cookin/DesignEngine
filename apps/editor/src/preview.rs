//! Inspector layer thumbnail: renders one engine preview texture (image, mask,
//! or alpha layer) onto a black 256x144 target shown under the node params.

use design_engine::error::GpuError;
use design_engine::gpu::context::GpuContext;
use design_engine::gpu::pass::FragmentPass;
use design_engine::gpu::pipeline::{BindGroupLayoutDesc, BindingDesc};
use design_engine::gpu::texture::{OwnerTag, TextureDesc, TextureHandle};
use design_engine::preview::PreviewLayerMode;

pub const PREVIEW_WIDTH: u32 = 256;
pub const PREVIEW_HEIGHT: u32 = 144;

pub struct PreviewView {
    handle: TextureHandle,
    view: wgpu::TextureView,
    format: wgpu::TextureFormat,
    texture_id: Option<egui::TextureId>,
    pass: FragmentPass,
    uniform: wgpu::Buffer,
}

impl PreviewView {
    pub fn new(gpu: &GpuContext) -> Result<Self, GpuError> {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let desc = TextureDesc {
            width: PREVIEW_WIDTH,
            height: PREVIEW_HEIGHT,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            mip_levels: 1,
            sample_count: 1,
        };
        let handle = gpu
            .pool()
            .allocate(gpu.device(), gpu.queue(), desc, OwnerTag::Viewer)?;
        let view = handle
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let pass = FragmentPass::builtin(
            gpu.device(),
            gpu.pipelines(),
            "preview",
            include_str!("../../../engine/shaders/preview.wgsl"),
            BindGroupLayoutDesc::new(vec![
                BindingDesc::texture(0),
                BindingDesc::sampler(1),
                BindingDesc::uniform(2),
            ]),
            wgpu::FilterMode::Linear,
        )?;
        let uniform = gpu.create_uniform_buffer("preview layer params", &[0u8; 16]);
        Ok(Self {
            handle,
            view,
            format,
            texture_id: None,
            pass,
            uniform,
        })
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

    pub fn render(
        &mut self,
        gpu: &GpuContext,
        src: &TextureHandle,
        mode: PreviewLayerMode,
    ) -> Result<(), String> {
        let mode_u32 = match mode {
            PreviewLayerMode::RgbOverBlack => 0u32,
            PreviewLayerMode::Mask => 1,
            PreviewLayerMode::AlphaOverBlack => 2,
        };
        let mut bytes = [0u8; 16];
        bytes[..4].copy_from_slice(&mode_u32.to_le_bytes());
        gpu.write_uniform(&self.uniform, &bytes);
        let pipeline = self
            .pass
            .pipeline(gpu.device(), gpu.pipelines(), self.format, None)
            .map_err(|e| e.to_string())?;
        let src_view = src
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("preview layer bg"),
            layout: &self.pass.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.pass.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.uniform.as_entire_binding(),
                },
            ],
        });
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview layer encoder"),
            });
        gpu.run_fullscreen_to_texture(&mut encoder, &pipeline, &bg, &self.handle);
        gpu.submit_marked(encoder, &[src, &self.handle]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use design_engine::gpu::texture::TextureDesc;

    fn headless_gpu() -> Option<GpuContext> {
        GpuContext::new_headless().ok()
    }

    #[test]
    fn mask_mode_shows_r8_white_on_black() {
        let Some(gpu) = headless_gpu() else { return };
        let mut view = PreviewView::new(&gpu).unwrap();
        let desc = TextureDesc {
            width: 4,
            height: 4,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            mip_levels: 1,
            sample_count: 1,
        };
        let mut data = vec![0u8; 16];
        data[0] = 200; // top-left pixel
        data[15] = 0;
        let src = gpu.upload_r8(desc, &data).unwrap();
        view.render(&gpu, &src, PreviewLayerMode::Mask).unwrap();
        let px = gpu.readback_rgba8(&view.handle).unwrap();
        let w = PREVIEW_WIDTH as usize;
        // Top-left of target samples the mask: white, not red-only.
        let p0 = &px[..4];
        assert!(p0[0] > 150 && p0[1] > 150 && p0[2] > 150, "mask pixel {p0:?}");
        // Bottom-right should be black.
        let last = &px[(PREVIEW_HEIGHT as usize - 1) * w * 4 + (w - 1) * 4..];
        assert!(last[0] < 20 && last[1] < 20 && last[2] < 20, "bg {last:?}");
    }

    #[test]
    fn alpha_mode_composites_over_black() {
        let Some(gpu) = headless_gpu() else { return };
        let mut view = PreviewView::new(&gpu).unwrap();
        let desc = TextureDesc {
            width: 2,
            height: 2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            mip_levels: 1,
            sample_count: 1,
        };
        let src = gpu
            .upload_rgba8(desc, &[255, 200, 100, 0, 255, 200, 100, 0, 255, 200, 100, 0, 255, 200, 100, 0])
            .unwrap();
        view.render(&gpu, &src, PreviewLayerMode::AlphaOverBlack).unwrap();
        let px = gpu.readback_rgba8(&view.handle).unwrap();
        assert!(px[0] < 20 && px[1] < 20 && px[2] < 20, "alpha 0 over black: {px:?}");
    }
}
