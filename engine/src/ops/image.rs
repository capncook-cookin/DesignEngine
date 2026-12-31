use std::path::Path;

use crate::error::CookError;
use crate::gpu::texture::{TextureDesc, TextureHandle};
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::{ParamSchema, ParamSpec, ParamType, ParamValue, ParamValues};
use crate::graph::value::PortType;
use crate::ops::{color_value, require_gpu};

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.image".into(),
        version: 1,
        display_name: "Image".into(),
        inputs: vec![],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![ParamSpec {
            key: "path".into(),
            label: "Path".into(),
            ty: ParamType::Str,
            default: ParamValue::Str(String::new()),
        }]),
        time_dependent: false,
        factory: |_| Box::new(ImageNode::default()),
    }
}

#[derive(Default)]
pub struct ImageNode {
    loaded_path: Option<String>,
    cached: Option<TextureHandle>,
}

impl Node for ImageNode {
    fn reset(&mut self) {
        self.loaded_path = None;
        self.cached = None;
    }

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let params: &ParamValues = ctx.params;
        let path = params
            .str("path")
            .map_err(|e| CookError::Error(format!("image: {e}")))?;
        if path.trim().is_empty() {
            return Err(CookError::Error("image: empty path".into()));
        }
        if self.loaded_path.as_deref() == Some(path.as_str()) {
            if let Some(handle) = &self.cached {
                return Ok(vec![color_value(handle.clone(), None)]);
            }
        }

        let path_ref = Path::new(&path);
        let img = image::open(path_ref)
            .map_err(|e| CookError::Error(format!("image: failed to load '{}': {e}", path)))?;
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        if w == 0 || h == 0 {
            return Err(CookError::Error(format!(
                "image: '{}' has zero dimensions",
                path
            )));
        }
        let gpu = require_gpu(ctx)?;
        let desc = TextureDesc {
            width: w,
            height: h,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            mip_levels: 1,
            sample_count: 1,
        };
        let handle = gpu
            .upload_rgba8(desc, &rgba.into_raw())
            .map_err(|e| CookError::Error(format!("image: upload '{}': {e}", path)))?;
        self.loaded_path = Some(path);
        self.cached = Some(handle.clone());
        Ok(vec![color_value(handle, None)])
    }
}
