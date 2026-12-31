use crate::error::GpuError;
use crate::gpu::context::GpuContext;
use crate::gpu::pipeline::{BindGroupLayoutDesc, BindingDesc, PipelineDesc, layout_entries};
use crate::gpu::shader::compile_wgsl;
use crate::gpu::texture::TextureHandle;

pub struct BlitResources {
    pub module: wgpu::ShaderModule,
    pub bgl_desc: BindGroupLayoutDesc,
    pub bgl: wgpu::BindGroupLayout,
    pub sampler: wgpu::Sampler,
}

impl BlitResources {
    pub fn new(device: &wgpu::Device) -> Result<Self, GpuError> {
        let source = include_str!("../../shaders/blit.wgsl");
        let module = compile_wgsl(device, "blit.wgsl", source).map_err(GpuError::Other)?;
        let bgl_desc = BindGroupLayoutDesc::new(vec![
            BindingDesc::texture(0),
            BindingDesc::sampler(1),
        ]);
        let entries = layout_entries(&bgl_desc);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit bgl"),
            entries: &entries,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blit sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        Ok(Self {
            module,
            bgl_desc,
            bgl,
            sampler,
        })
    }
}

impl GpuContext {
    pub fn pipelines(&self) -> &crate::gpu::pipeline::PipelineCache {
        &self.pipelines
    }

    pub fn create_uniform_buffer(&self, label: &str, data: &[u8]) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: data.len().max(16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn write_uniform(&self, buffer: &wgpu::Buffer, data: &[u8]) {
        self.queue.write_buffer(buffer, 0, data);
    }

    pub fn run_fullscreen_to_view(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        bind_group: &wgpu::BindGroup,
        target_view: &wgpu::TextureView,
    ) {
        self.run_fullscreen_to_view_timed(encoder, pipeline, bind_group, target_view, None);
    }

    pub fn run_fullscreen_to_view_timed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        bind_group: &wgpu::BindGroup,
        target_view: &wgpu::TextureView,
        timer_token: Option<&crate::gpu::timer::GpuTimerToken>,
    ) {
        let color_attachments = [Some(wgpu::RenderPassColorAttachment {
            view: target_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                    a: 0.0,
                }),
                store: wgpu::StoreOp::Store,
            },
        })];
        let timestamp_writes = timer_token.map(|t| t.timestamp_writes());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fullscreen pass"),
            color_attachments: &color_attachments,
            depth_stencil_attachment: None,
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, Some(bind_group), &[]);
        pass.draw(0..3, 0..1);
    }

    pub fn run_fullscreen_to_texture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        bind_group: &wgpu::BindGroup,
        target: &TextureHandle,
    ) {
        let view = target
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.run_fullscreen_to_view(encoder, pipeline, bind_group, &view);
    }

    pub fn submit_marked(
        &self,
        encoder: wgpu::CommandEncoder,
        textures: &[&TextureHandle],
    ) -> Option<wgpu::SubmissionIndex> {
        let sub = self.queue.submit([encoder.finish()]);
        if let Some(idx) = &sub {
            for t in textures {
                t.mark_submission(idx.clone());
            }
        }
        sub
    }

    pub fn blit(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &TextureHandle,
        dst: &TextureHandle,
    ) -> Result<(), GpuError> {
        self.blit_timed(encoder, src, dst, None)
    }

    pub fn blit_timed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &TextureHandle,
        dst: &TextureHandle,
        timer_token: Option<&crate::gpu::timer::GpuTimerToken>,
    ) -> Result<(), GpuError> {
        if src.desc().width != dst.desc().width || src.desc().height != dst.desc().height {
            return Err(GpuError::Other(format!(
                "blit size mismatch: src {}x{} dst {}x{}",
                src.desc().width,
                src.desc().height,
                dst.desc().width,
                dst.desc().height
            )));
        }
        if !dst
            .desc()
            .usage
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            return Err(GpuError::Other(
                "blit destination requires RENDER_ATTACHMENT usage".into(),
            ));
        }

        let mut guard = self
            .blit_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(BlitResources::new(&self.device)?);
        }
        let res = guard.as_ref().unwrap();

        let pipeline = self.pipelines.render_pipeline(
            &self.device,
            PipelineDesc {
                shader_name: "blit".into(),
                shader_hash: 1,
                shader: res.module.clone(),
                entry_point: "fs_main".into(),
                target_format: dst.desc().format,
                blend: None,
                bind_group_layouts: vec![res.bgl_desc.clone()],
            },
        )?;

        let src_view = src
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let dst_view = dst
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit bind group"),
            layout: &res.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&res.sampler),
                },
            ],
        });
        drop(guard);

        self.run_fullscreen_to_view_timed(encoder, &pipeline, &bind_group, &dst_view, timer_token);
        Ok(())
    }
}
