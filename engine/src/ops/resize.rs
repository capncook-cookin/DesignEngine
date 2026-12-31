use crate::error::CookError;
use crate::gpu::pass::FragmentPass;
use crate::gpu::pipeline::{BindGroupLayoutDesc, BindingDesc};
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::ParamSchema;
use crate::graph::value::PortType;
use crate::ops::{color_value, input_texture, int_param, require_gpu};

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.resize".into(),
        version: 1,
        display_name: "Resize".into(),
        inputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![
            int_param("width", 1280, 1, 8192),
            int_param("height", 720, 1, 8192),
        ]),
        time_dependent: false,
        factory: |_| Box::new(ResizeNode::default()),
    }
}

#[derive(Default)]
pub struct ResizeNode {
    pass: Option<FragmentPass>,
}

impl Node for ResizeNode {
    fn reset(&mut self) {}

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let src = input_texture(ctx.inputs, 0, "image")?.clone();
        let width = ctx
            .params
            .int("width")
            .map_err(|e| CookError::Error(format!("resize: {e}")))? as u32;
        let height = ctx
            .params
            .int("height")
            .map_err(|e| CookError::Error(format!("resize: {e}")))? as u32;
        let gpu = require_gpu(ctx)?;

        if self.pass.is_none() {
            let bgl_desc = BindGroupLayoutDesc::new(vec![
                BindingDesc::texture(0),
                BindingDesc::sampler(1),
            ]);
            self.pass = Some(
                FragmentPass::builtin(
                    gpu.device(),
                    gpu.pipelines(),
                    "resize",
                    include_str!("../../shaders/resize.wgsl"),
                    bgl_desc,
                    wgpu::FilterMode::Linear,
                )
                .map_err(|e| CookError::Error(format!("resize shader: {e}")))?,
            );
        }

        let dst = gpu
            .create_render_target(width, height, wgpu::TextureFormat::Rgba8UnormSrgb)
            .map_err(|e| CookError::Error(format!("resize alloc: {e}")))?;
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
                label: Some("resize bind group"),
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
                ],
            })
        };

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resize encoder"),
            });
        gpu.run_fullscreen_to_texture(&mut encoder, &pipeline, &bind_group, &dst);
        gpu.submit_marked(encoder, &[&src.handle, &dst]);
        Ok(vec![color_value(dst, src.source_frame_id)])
    }
}
