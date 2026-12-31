use bytemuck::{Pod, Zeroable};

use crate::error::CookError;
use crate::gpu::pass::FragmentPass;
use crate::gpu::pipeline::{BindGroupLayoutDesc, BindingDesc};
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::ParamSchema;
use crate::graph::value::{PortType, Value};
use crate::ops::{color_value, float_param, input_texture, require_gpu};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlurUniform {
    radius: f32,
    texel_w: f32,
    texel_h: f32,
    pad: f32,
}

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.blur".into(),
        version: 1,
        display_name: "Blur".into(),
        inputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![float_param("radius", 4.0, 0.0, 32.0, 0.25)]),
        time_dependent: false,
        factory: |_| Box::new(BlurNode::default()),
    }
}

pub struct BlurNode {
    pass_h: Option<FragmentPass>,
    pass_v: Option<FragmentPass>,
    uniform: Option<wgpu::Buffer>,
}

impl Default for BlurNode {
    fn default() -> Self {
        Self {
            pass_h: None,
            pass_v: None,
            uniform: None,
        }
    }
}

fn bind_blur(
    device: &wgpu::Device,
    pass: &FragmentPass,
    view: &wgpu::TextureView,
    uniform: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("blur bind group"),
        layout: &pass.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&pass.sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: uniform,
                    offset: 0,
                    size: None,
                }),
            },
        ],
    })
}

impl Node for BlurNode {
    fn reset(&mut self) {}

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let src = input_texture(ctx.inputs, 0, "image")?.clone();
        let radius = ctx
            .params
            .float("radius")
            .map_err(|e| CookError::Error(format!("blur: {e}")))? as f32;
        if radius <= 0.0 {
            return Ok(vec![Value::Texture(src)]);
        }
        let gpu = require_gpu(ctx)?;
        let bgl_desc = BindGroupLayoutDesc::new(vec![
            BindingDesc::texture(0),
            BindingDesc::sampler(1),
            BindingDesc::uniform(2),
        ]);
        if self.pass_h.is_none() {
            self.pass_h = Some(
                FragmentPass::builtin(
                    gpu.device(),
                    gpu.pipelines(),
                    "blur_h",
                    include_str!("../../shaders/blur_h.wgsl"),
                    bgl_desc.clone(),
                    wgpu::FilterMode::Linear,
                )
                .map_err(|e| CookError::Error(format!("blur_h shader: {e}")))?,
            );
        }
        if self.pass_v.is_none() {
            self.pass_v = Some(
                FragmentPass::builtin(
                    gpu.device(),
                    gpu.pipelines(),
                    "blur_v",
                    include_str!("../../shaders/blur_v.wgsl"),
                    bgl_desc,
                    wgpu::FilterMode::Linear,
                )
                .map_err(|e| CookError::Error(format!("blur_v shader: {e}")))?,
            );
        }

        let w = src.handle.desc().width;
        let h = src.handle.desc().height;
        let u = BlurUniform {
            radius,
            texel_w: 1.0 / w.max(1) as f32,
            texel_h: 1.0 / h.max(1) as f32,
            pad: 0.0,
        };
        if self.uniform.is_none() {
            self.uniform = Some(gpu.create_uniform_buffer(
                "blur uniform",
                bytemuck::bytes_of(&u),
            ));
        }
        gpu.write_uniform(self.uniform.as_ref().unwrap(), bytemuck::bytes_of(&u));
        let uniform = self.uniform.as_ref().unwrap().clone();

        let tmp = gpu
            .create_render_target(w, h, wgpu::TextureFormat::Rgba8UnormSrgb)
            .map_err(|e| CookError::Error(format!("blur alloc: {e}")))?;
        let dst = gpu
            .create_render_target(w, h, wgpu::TextureFormat::Rgba8UnormSrgb)
            .map_err(|e| CookError::Error(format!("blur alloc: {e}")))?;

        let pipe_h = self
            .pass_h
            .as_mut()
            .unwrap()
            .pipeline(gpu.device(), gpu.pipelines(), dst.desc().format, None)?;
        let pipe_v = self
            .pass_v
            .as_mut()
            .unwrap()
            .pipeline(gpu.device(), gpu.pipelines(), dst.desc().format, None)?;

        let src_view = src
            .handle
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let tmp_view = tmp
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bg_h = bind_blur(gpu.device(), self.pass_h.as_ref().unwrap(), &src_view, &uniform);
        let bg_v = bind_blur(gpu.device(), self.pass_v.as_ref().unwrap(), &tmp_view, &uniform);

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("blur encoder"),
            });
        gpu.run_fullscreen_to_texture(&mut encoder, &pipe_h, &bg_h, &tmp);
        gpu.run_fullscreen_to_texture(&mut encoder, &pipe_v, &bg_v, &dst);
        gpu.submit_marked(encoder, &[&src.handle, &tmp, &dst]);
        Ok(vec![color_value(dst, src.source_frame_id)])
    }
}
