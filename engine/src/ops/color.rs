use bytemuck::{Pod, Zeroable};

use crate::error::CookError;
use crate::gpu::pass::FragmentPass;
use crate::gpu::pipeline::{BindGroupLayoutDesc, BindingDesc};
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::ParamSchema;
use crate::graph::value::PortType;
use crate::ops::{color_value, float_param, input_texture, require_gpu};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorUniform {
    exposure: f32,
    gamma: f32,
    contrast: f32,
    saturation: f32,
    tint_r: f32,
    tint_g: f32,
    tint_b: f32,
    pad: f32,
}

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.color".into(),
        version: 1,
        display_name: "Color".into(),
        inputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![
            float_param("exposure", 0.0, -4.0, 4.0, 0.05),
            float_param("gamma", 1.0, 0.1, 4.0, 0.05),
            float_param("contrast", 1.0, 0.0, 4.0, 0.05),
            float_param("saturation", 1.0, 0.0, 4.0, 0.05),
            float_param("tint_r", 1.0, 0.0, 4.0, 0.05),
            float_param("tint_g", 1.0, 0.0, 4.0, 0.05),
            float_param("tint_b", 1.0, 0.0, 4.0, 0.05),
        ]),
        time_dependent: false,
        factory: |_| Box::new(ColorNode::default()),
    }
}

#[derive(Default)]
pub struct ColorNode {
    pass: Option<FragmentPass>,
    uniform: Option<wgpu::Buffer>,
}

impl Node for ColorNode {
    fn reset(&mut self) {}

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let src = input_texture(ctx.inputs, 0, "image")?.clone();
        let u = ColorUniform {
            exposure: ctx
                .params
                .float("exposure")
                .map_err(|e| CookError::Error(format!("color: {e}")))? as f32,
            gamma: ctx
                .params
                .float("gamma")
                .map_err(|e| CookError::Error(format!("color: {e}")))? as f32,
            contrast: ctx
                .params
                .float("contrast")
                .map_err(|e| CookError::Error(format!("color: {e}")))? as f32,
            saturation: ctx
                .params
                .float("saturation")
                .map_err(|e| CookError::Error(format!("color: {e}")))? as f32,
            tint_r: ctx
                .params
                .float("tint_r")
                .map_err(|e| CookError::Error(format!("color: {e}")))? as f32,
            tint_g: ctx
                .params
                .float("tint_g")
                .map_err(|e| CookError::Error(format!("color: {e}")))? as f32,
            tint_b: ctx
                .params
                .float("tint_b")
                .map_err(|e| CookError::Error(format!("color: {e}")))? as f32,
            pad: 0.0,
        };
        let gpu = require_gpu(ctx)?;

        if self.pass.is_none() {
            let bgl_desc = BindGroupLayoutDesc::new(vec![
                BindingDesc::texture(0),
                BindingDesc::sampler(1),
                BindingDesc::uniform(2),
            ]);
            self.pass = Some(
                FragmentPass::builtin(
                    gpu.device(),
                    gpu.pipelines(),
                    "color",
                    include_str!("../../shaders/color.wgsl"),
                    bgl_desc,
                    wgpu::FilterMode::Nearest,
                )
                .map_err(|e| CookError::Error(format!("color shader: {e}")))?,
            );
        }
        if self.uniform.is_none() {
            self.uniform = Some(gpu.create_uniform_buffer(
                "color uniform",
                bytemuck::bytes_of(&u),
            ));
        }
        gpu.write_uniform(self.uniform.as_ref().unwrap(), bytemuck::bytes_of(&u));

        let w = src.handle.desc().width;
        let h = src.handle.desc().height;
        let dst = gpu
            .create_render_target(w, h, wgpu::TextureFormat::Rgba8UnormSrgb)
            .map_err(|e| CookError::Error(format!("color alloc: {e}")))?;
        let pipeline = {
            let pass = self.pass.as_mut().unwrap();
            pass.pipeline(gpu.device(), gpu.pipelines(), dst.desc().format, None)?
        };
        let src_view = src
            .handle
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = {
            let pass = self.pass.as_ref().unwrap();
            gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("color bind group"),
                layout: &pass.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&pass.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.uniform.as_ref().unwrap(),
                            offset: 0,
                            size: None,
                        }),
                    },
                ],
            })
        };

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("color encoder"),
            });
        gpu.run_fullscreen_to_texture(&mut encoder, &pipeline, &bind_group, &dst);
        gpu.submit_marked(encoder, &[&src.handle, &dst]);
        Ok(vec![color_value(dst, src.source_frame_id)])
    }
}
