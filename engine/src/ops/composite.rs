use crate::error::CookError;
use crate::gpu::pass::FragmentPass;
use crate::gpu::pipeline::{BindGroupLayoutDesc, BindingDesc};
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::ParamSchema;
use crate::graph::value::PortType;
use crate::ops::{color_value, input_texture, require_gpu};

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.composite".into(),
        version: 1,
        display_name: "Composite".into(),
        inputs: vec![
            PortSpec {
                name: "foreground".into(),
                ty: PortType::Texture,
            },
            PortSpec {
                name: "background".into(),
                ty: PortType::Texture,
            },
        ],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![]),
        time_dependent: false,
        factory: |_| Box::new(CompositeNode::default()),
    }
}

#[derive(Default)]
pub struct CompositeNode {
    pass: Option<FragmentPass>,
}

impl Node for CompositeNode {
    fn reset(&mut self) {}

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let fg = input_texture(ctx.inputs, 0, "foreground")?.clone();
        let bg = input_texture(ctx.inputs, 1, "background")?.clone();

        let fw = fg.handle.desc().width;
        let fh = fg.handle.desc().height;
        if fw != bg.handle.desc().width || fh != bg.handle.desc().height {
            return Err(CookError::Error(format!(
                "composite: size mismatch foreground {}x{} vs background {}x{}",
                fw,
                fh,
                bg.handle.desc().width,
                bg.handle.desc().height
            )));
        }
        if let (Some(f_id), Some(b_id)) = (fg.source_frame_id, bg.source_frame_id) {
            if f_id != b_id {
                return Err(CookError::Error(format!(
                    "composite: source_frame_id mismatch foreground {f_id} vs background {b_id}"
                )));
            }
        }
        let out_sid = fg.source_frame_id.or(bg.source_frame_id);
        let gpu = require_gpu(ctx)?;

        if self.pass.is_none() {
            let bgl_desc = BindGroupLayoutDesc::new(vec![
                BindingDesc::texture(0),
                BindingDesc::texture(1),
                BindingDesc::sampler(2),
            ]);
            self.pass = Some(
                FragmentPass::builtin(
                    gpu.device(),
                    gpu.pipelines(),
                    "composite",
                    include_str!("../../shaders/composite.wgsl"),
                    bgl_desc,
                    wgpu::FilterMode::Nearest,
                )
                .map_err(|e| CookError::Error(format!("composite shader: {e}")))?,
            );
        }

        let dst = gpu
            .create_render_target(fw, fh, wgpu::TextureFormat::Rgba8UnormSrgb)
            .map_err(|e| CookError::Error(format!("composite alloc: {e}")))?;
        let pipeline = {
            let pass = self.pass.as_mut().unwrap();
            pass.pipeline(gpu.device(), gpu.pipelines(), dst.desc().format, None)?
        };
        let fg_view = fg
            .handle
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bg_view = bg
            .handle
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = {
            let pass = self.pass.as_ref().unwrap();
            gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("composite bind group"),
                layout: &pass.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&fg_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&bg_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&pass.sampler),
                    },
                ],
            })
        };

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("composite encoder"),
            });
        gpu.run_fullscreen_to_texture(&mut encoder, &pipeline, &bind_group, &dst);
        gpu.submit_marked(encoder, &[&fg.handle, &bg.handle, &dst]);
        Ok(vec![color_value(dst, out_sid)])
    }
}
