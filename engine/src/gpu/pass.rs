use std::collections::HashMap;
use std::path::PathBuf;
use std::time::SystemTime;

use crate::error::{CookError, GpuError};
use crate::gpu::pipeline::PipelineCache;
use crate::gpu::shader::{compile_wgsl, hash_source};
use crate::gpu::texture::{OwnerTag, TextureDesc, TextureHandle};
use crate::gpu::context::GpuContext;
use crate::gpu::pipeline::{BindGroupLayoutDesc, BindingDesc, PipelineDesc, layout_entries};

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

pub struct FragmentPass {
    pub name: String,
    pub path: PathBuf,
    pub bgl_desc: BindGroupLayoutDesc,
    pub bgl: wgpu::BindGroupLayout,
    pub sampler: wgpu::Sampler,
    module: wgpu::ShaderModule,
    hash: u64,
    mtime: Option<SystemTime>,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    error: Option<String>,
}

impl FragmentPass {
    pub fn builtin(
        device: &wgpu::Device,
        pipelines_cache: &PipelineCache,
        name: &str,
        source: &str,
        bgl_desc: BindGroupLayoutDesc,
        filter: wgpu::FilterMode,
    ) -> Result<Self, GpuError> {
        let module = compile_wgsl(device, &format!("{name}.wgsl"), source).map_err(GpuError::Other)?;
        let hash = hash_source(source);
        let bgl = pipelines_cache.bind_group_layout(device, &bgl_desc);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(&format!("{name} sampler")),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: filter,
            min_filter: filter,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("shaders")
            .join(format!("{name}.wgsl"));
        let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        Ok(Self {
            name: name.to_string(),
            path,
            bgl_desc,
            bgl,
            sampler,
            module,
            hash,
            mtime,
            pipelines: HashMap::new(),
            error: None,
        })
    }

    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    pub fn pipeline(
        &mut self,
        device: &wgpu::Device,
        pipelines_cache: &PipelineCache,
        target_format: wgpu::TextureFormat,
        blend: Option<wgpu::BlendState>,
    ) -> Result<wgpu::RenderPipeline, CookError> {
        let cur_mtime = std::fs::metadata(&self.path).and_then(|m| m.modified()).ok();
        if cur_mtime.is_some() && cur_mtime != self.mtime {
            self.mtime = cur_mtime;
            match std::fs::read_to_string(&self.path)
                .map_err(|e| e.to_string())
                .and_then(|src| {
                    compile_wgsl(device, &self.name, &src).map(|m| (m, hash_source(&src)))
                }) {
                Ok((new_module, new_hash)) => {
                    let built = pipelines_cache.render_pipeline(
                        device,
                        PipelineDesc {
                            shader_name: self.name.clone(),
                            shader_hash: new_hash,
                            shader: new_module.clone(),
                            entry_point: "fs_main".into(),
                            target_format,
                            blend,
                            bind_group_layouts: vec![self.bgl_desc.clone()],
                        },
                    );
                    match built {
                        Ok(p) => {
                            self.module = new_module;
                            self.hash = new_hash;
                            self.pipelines.insert(target_format, p.clone());
                            self.error = None;
                            return Ok(p);
                        }
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
                Err(msg) => {
                    self.error = Some(msg);
                }
            }
        }

        if let Some(p) = self.pipelines.get(&target_format) {
            return Ok(p.clone());
        }
        let p = pipelines_cache
            .render_pipeline(
                device,
                PipelineDesc {
                    shader_name: self.name.clone(),
                    shader_hash: self.hash,
                    shader: self.module.clone(),
                    entry_point: "fs_main".into(),
                    target_format,
                    blend,
                    bind_group_layouts: vec![self.bgl_desc.clone()],
                },
            )
            .map_err(|e| CookError::Error(e.to_string()))?;
        self.pipelines.insert(target_format, p.clone());
        Ok(p)
    }
}

impl GpuContext {
    pub fn create_render_target(
        &self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Result<TextureHandle, GpuError> {
        let desc = TextureDesc {
            width,
            height,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            mip_levels: 1,
            sample_count: 1,
        };
        self.pool
            .allocate(&self.device, &self.queue, desc, OwnerTag::Transient)
            .map_err(GpuError::from)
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
        let t0 = std::time::Instant::now();
        let sub = self.queue.submit([encoder.finish()]);
        self.add_submit_micros(t0.elapsed().as_micros() as u64);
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
        let dst_view = dst
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.blit_timed_to_view(
            encoder,
            src,
            &dst_view,
            dst.desc().format,
            timer_token,
        )
    }

    pub fn blit_to_view(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &TextureHandle,
        dst_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
    ) -> Result<(), GpuError> {
        self.blit_timed_to_view(encoder, src, dst_view, target_format, None)
    }

    pub fn blit_timed_to_view(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &TextureHandle,
        dst_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        timer_token: Option<&crate::gpu::timer::GpuTimerToken>,
    ) -> Result<(), GpuError> {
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
                target_format,
                blend: None,
                bind_group_layouts: vec![res.bgl_desc.clone()],
            },
        )?;

        let src_view = src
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

        self.run_fullscreen_to_view_timed(encoder, &pipeline, &bind_group, dst_view, timer_token);
        Ok(())
    }
}
