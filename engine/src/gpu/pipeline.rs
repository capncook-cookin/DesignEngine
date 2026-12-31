use std::collections::HashMap;
use std::sync::Mutex;

use crate::error::GpuError;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindingKind {
    Uniform,
    FloatTexture,
    FilteringSampler,
    NonFilteringSampler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BindingDesc {
    pub binding: u32,
    pub ty: BindingKind,
    pub visibility: wgpu::ShaderStages,
}

impl BindingDesc {
    pub fn uniform(binding: u32) -> Self {
        Self {
            binding,
            ty: BindingKind::Uniform,
            visibility: wgpu::ShaderStages::FRAGMENT,
        }
    }

    pub fn texture(binding: u32) -> Self {
        Self {
            binding,
            ty: BindingKind::FloatTexture,
            visibility: wgpu::ShaderStages::FRAGMENT,
        }
    }

    pub fn sampler(binding: u32) -> Self {
        Self {
            binding,
            ty: BindingKind::FilteringSampler,
            visibility: wgpu::ShaderStages::FRAGMENT,
        }
    }

    pub fn with_visibility(mut self, visibility: wgpu::ShaderStages) -> Self {
        self.visibility = visibility;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BindGroupLayoutDesc {
    pub entries: Vec<BindingDesc>,
}

impl BindGroupLayoutDesc {
    pub fn new(entries: Vec<BindingDesc>) -> Self {
        Self { entries }
    }
}

pub fn layout_entries(desc: &BindGroupLayoutDesc) -> Vec<wgpu::BindGroupLayoutEntry> {
    desc.entries
        .iter()
        .map(|e| {
            let ty = match e.ty {
                BindingKind::Uniform => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::FloatTexture => wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                BindingKind::FilteringSampler => {
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
                }
                BindingKind::NonFilteringSampler => {
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering)
                }
            };
            wgpu::BindGroupLayoutEntry {
                binding: e.binding,
                visibility: e.visibility,
                ty,
                count: None,
            }
        })
        .collect()
}

#[derive(Clone)]
pub struct PipelineDesc {
    pub shader_name: String,
    pub shader_hash: u64,
    pub shader: wgpu::ShaderModule,
    pub entry_point: String,
    pub target_format: wgpu::TextureFormat,
    pub blend: Option<wgpu::BlendState>,
    pub bind_group_layouts: Vec<BindGroupLayoutDesc>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct RenderKey {
    shader_name: String,
    shader_hash: u64,
    entry_point: String,
    target_format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
    bind_group_layouts: Vec<BindGroupLayoutDesc>,
}

#[derive(Default)]
struct CacheInner {
    bgls: HashMap<BindGroupLayoutDesc, wgpu::BindGroupLayout>,
    render: HashMap<RenderKey, wgpu::RenderPipeline>,
}

#[derive(Default)]
pub struct PipelineCache {
    inner: Mutex<CacheInner>,
}

impl PipelineCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind_group_layout(
        &self,
        device: &wgpu::Device,
        desc: &BindGroupLayoutDesc,
    ) -> wgpu::BindGroupLayout {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        bgl_for_inner(device, &mut inner.bgls, desc)
    }

    pub fn render_pipeline(
        &self,
        device: &wgpu::Device,
        desc: PipelineDesc,
    ) -> Result<wgpu::RenderPipeline, GpuError> {
        let key = RenderKey {
            shader_name: desc.shader_name.clone(),
            shader_hash: desc.shader_hash,
            entry_point: desc.entry_point.clone(),
            target_format: desc.target_format,
            blend: desc.blend,
            bind_group_layouts: desc.bind_group_layouts.clone(),
        };
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = inner.render.get(&key) {
            return Ok(p.clone());
        }

        let bgls: Vec<wgpu::BindGroupLayout> = desc
            .bind_group_layouts
            .iter()
            .map(|d| bgl_for_inner(device, &mut inner.bgls, d))
            .collect();
        drop(inner);

        let bgl_refs: Vec<Option<&wgpu::BindGroupLayout>> =
            bgls.iter().map(|b| Some(b)).collect();
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("render pipeline layout"),
            bind_group_layouts: &bgl_refs,
            immediate_size: 0,
        });
        let targets = [Some(wgpu::ColorTargetState {
            format: desc.target_format,
            blend: desc.blend,
            write_mask: wgpu::ColorWrites::ALL,
        })];

        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&format!("{} pipeline", desc.shader_name)),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &desc.shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &desc.shader,
                entry_point: Some(&desc.entry_point),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(GpuError::Other(format!(
                "render pipeline '{}' validation failed: {err}",
                desc.shader_name
            )));
        }

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.render.insert(key, pipeline.clone());
        Ok(pipeline)
    }
}

fn bgl_for_inner(
    device: &wgpu::Device,
    map: &mut HashMap<BindGroupLayoutDesc, wgpu::BindGroupLayout>,
    desc: &BindGroupLayoutDesc,
) -> wgpu::BindGroupLayout {
    if let Some(b) = map.get(desc) {
        return b.clone();
    }
    let entries = layout_entries(desc);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("cached bgl"),
        entries: &entries,
    });
    map.insert(desc.clone(), bgl.clone());
    bgl
}
