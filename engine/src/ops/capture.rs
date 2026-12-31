use std::path::PathBuf;

use crate::error::CookError;
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::{ParamSchema, ParamSpec, ParamType, ParamValue};
use crate::graph::value::PortType;
use crate::io::capture::save_png_rgba8;
use crate::ops::{input_texture, require_gpu};

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.capture".into(),
        version: 1,
        display_name: "Capture".into(),
        inputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        outputs: vec![],
        params: ParamSchema::new(vec![ParamSpec {
            key: "path".into(),
            label: "Path".into(),
            ty: ParamType::Str,
            default: ParamValue::Str("capture.png".into()),
        }]),
        time_dependent: false,
        factory: |_| Box::new(CaptureNode),
    }
}

pub struct CaptureNode;

impl Node for CaptureNode {
    fn reset(&mut self) {}

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        if !ctx.capture_triggered {
            return Ok(vec![]);
        }
        let input = input_texture(ctx.inputs, 0, "image")?.clone();
        let path_str = ctx
            .params
            .str("path")
            .map_err(|e| CookError::Error(format!("capture: {e}")))?;
        let path = PathBuf::from(&path_str);
        if path_str.trim().is_empty() {
            return Err(CookError::Error("capture: empty path".into()));
        }
        let gpu = require_gpu(ctx)?;
        let bytes = gpu
            .readback_rgba8(&input.handle)
            .map_err(|e| CookError::Error(format!("capture: readback failed for '{}': {e}", path_str)))?;
        let w = input.handle.desc().width;
        let h = input.handle.desc().height;
        save_png_rgba8(&path, w, h, &bytes)
            .map_err(|e| CookError::Error(format!("capture: '{}' failed: {e}", path_str)))?;
        Ok(vec![])
    }
}
