use crate::error::CookError;
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::ParamSchema;
use crate::graph::value::PortType;
use crate::ops::{input_texture, require_gpu};

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.output".into(),
        version: 1,
        display_name: "Output".into(),
        inputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        outputs: vec![],
        params: ParamSchema::new(vec![]),
        time_dependent: false,
        factory: |_| Box::new(OutputNode),
    }
}

pub struct OutputNode;

impl Node for OutputNode {
    fn reset(&mut self) {}

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let input = input_texture(ctx.inputs, 0, "image")?.clone();
        let (view, format) = match ctx.sink.as_ref().and_then(|s| s.present.as_ref()) {
            Some(target) => (target.view.clone(), target.format),
            None => return Err(CookError::Error("output: no presentation target".into())),
        };
        if input.handle.desc().format != wgpu::TextureFormat::Rgba8UnormSrgb {
            return Err(CookError::Error(format!(
                "output: expected Rgba8UnormSrgb input, got {:?}",
                input.handle.desc().format
            )));
        }

        let gpu = require_gpu(ctx)?;
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("core.output encoder"),
            });
        gpu.blit_to_view(&mut encoder, &input.handle, &view, format)
            .map_err(|e| CookError::Error(format!("output: blit failed: {e}")))?;
        gpu.submit_marked(encoder, &[&input.handle]);
        Ok(vec![])
    }
}
