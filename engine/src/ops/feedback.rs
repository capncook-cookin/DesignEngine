use crate::error::CookError;
use crate::gpu::texture::TextureHandle;
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::{ParamSchema, ParamSpec, ParamType, ParamValue};
use crate::graph::value::PortType;
use crate::ops::{color_value, input_texture};

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.feedback".into(),
        version: 1,
        display_name: "Feedback".into(),
        inputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![ParamSpec {
            key: "reset".into(),
            label: "Reset".into(),
            ty: ParamType::Bool,
            default: ParamValue::Bool(false),
        }]),
        time_dependent: true,
        factory: |_| Box::new(FeedbackNode::default()),
    }
}

#[derive(Default)]
pub struct FeedbackNode {
    stored: Option<TextureHandle>,
}

impl Node for FeedbackNode {
    fn reset(&mut self) {
        self.stored = None;
    }

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let src = input_texture(ctx.inputs, 0, "image")?;
        let reset = ctx
            .params
            .bool("reset")
            .map_err(|e| CookError::Error(format!("feedback: {e}")))?;
        let w = src.handle.desc().width;
        let h = src.handle.desc().height;
        let dims_changed = self
            .stored
            .as_ref()
            .is_some_and(|prev| prev.desc().width != w || prev.desc().height != h);

        if reset || self.stored.is_none() || dims_changed {
            self.stored = Some(src.handle.clone());
            return Ok(vec![color_value(src.handle.clone(), None)]);
        }

        let previous = self.stored.replace(src.handle.clone()).unwrap();
        Ok(vec![color_value(previous, None)])
    }
}
