use std::sync::{Arc, Mutex};

use crate::error::CookError;
use crate::io::camera::{CaptureStream, FrameSource, NokhwaFrameSource};
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::{ParamSchema, ParamValues};
use crate::graph::value::{ColorSpace, PortType, TextureRef, Value};
use crate::ops::{int_param, require_gpu};

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.camera".into(),
        version: 1,
        display_name: "Camera".into(),
        inputs: vec![],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![
            int_param("device_index", 0, 0, 16),
            int_param("width", 1280, 1, 3840),
            int_param("height", 720, 1, 2160),
            crate::graph::param::ParamSpec {
                key: "mirror".into(),
                label: "Mirror".into(),
                ty: crate::graph::param::ParamType::Bool,
                default: crate::graph::param::ParamValue::Bool(false),
            },
        ]),
        time_dependent: true,
        factory: |_| Box::new(CameraNode::default()),
    }
}

#[derive(Default)]
pub struct CameraNode {
    custom_source: Option<Arc<Mutex<Box<dyn FrameSource>>>>,
    stream: Option<CaptureStream>,
    cached: Option<TextureRef>,
    last_uploaded_id: Option<u64>,
    opened_params: Option<(u32, u32, u32)>,
    id_base: u64,
    max_raw_id: u64,
}

impl CameraNode {
    pub fn with_source(source: Box<dyn FrameSource>) -> Self {
        Self {
            custom_source: Some(Arc::new(Mutex::new(source))),
            ..Default::default()
        }
    }
}

impl Node for CameraNode {
    fn reset(&mut self) {
        if let Some(mut s) = self.stream.take() {
            s.shutdown();
        }
        self.id_base = self.id_base.saturating_add(self.max_raw_id);
        self.max_raw_id = 0;
        self.cached = None;
        self.last_uploaded_id = None;
        self.opened_params = None;
    }

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let p: &ParamValues = ctx.params;
        let device_index = p
            .int("device_index")
            .map_err(|e| CookError::Error(format!("camera: {e}")))? as u32;
        let width = p
            .int("width")
            .map_err(|e| CookError::Error(format!("camera: {e}")))? as u32;
        let height = p
            .int("height")
            .map_err(|e| CookError::Error(format!("camera: {e}")))? as u32;
        let mirror = p
            .bool("mirror")
            .map_err(|e| CookError::Error(format!("camera: {e}")))?;
        let key = (device_index, width, height);

        if self.opened_params.is_some_and(|old| old != key) {
            self.reset();
        }

        if let Some(stream) = self.stream.as_ref() {
            if stream.is_closed() {
                let msg = format!(
                    "camera closed: {}",
                    stream.status_error().unwrap_or_default()
                );
                if let Some(mut s) = self.stream.take() {
                    s.shutdown();
                }
                self.cached = None;
                self.opened_params = None;
                return Err(CookError::Error(msg));
            }
        }

        if self.stream.is_none() {
            let stream = match &self.custom_source {
                Some(shared) => CaptureStream::from_shared(shared.clone()),
                None => {
                    let src = NokhwaFrameSource::open(device_index, width, height).map_err(|e| {
                        CookError::Error(format!(
                            "camera: failed to open device {device_index}: {e}"
                        ))
                    })?;
                    CaptureStream::new(Box::new(src))
                }
            };
            self.stream = Some(stream);
            self.opened_params = Some(key);
            self.cached = None;
            self.last_uploaded_id = None;
        }

        let latest = self.stream.as_ref().and_then(|s| s.try_latest());
        if let Some((id, raw)) = latest {
            if raw.width == 0
                || raw.height == 0
                || raw.rgba8.len() as u64 != raw.width as u64 * raw.height as u64 * 4
            {
                return Err(CookError::Error(format!(
                    "camera: invalid raw frame size {}x{} ({} bytes)",
                    raw.width,
                    raw.height,
                    raw.rgba8.len()
                )));
            }
            let gpu = require_gpu(ctx)?;
            let desc = crate::gpu::texture::TextureDesc {
                width: raw.width,
                height: raw.height,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                mip_levels: 1,
                sample_count: 1,
            };
            let handle = if mirror {
                gpu.upload_rgba8_mirrored(desc, &raw.rgba8)
            } else {
                gpu.upload_rgba8(desc, &raw.rgba8)
            }
            .map_err(|e| CookError::Error(format!("camera: upload failed: {e}")))?;
            let exposed_id = self.id_base + id;
            if id > self.max_raw_id {
                self.max_raw_id = id;
            }
            let tref = TextureRef {
                handle,
                source_frame_id: Some(exposed_id),
                color_space: ColorSpace::Srgb,
            };
            self.last_uploaded_id = Some(exposed_id);
            self.cached = Some(tref.clone());
            return Ok(vec![Value::Texture(tref)]);
        }

        if let Some(cached) = &self.cached {
            return Ok(vec![Value::Texture(cached.clone())]);
        }
        Err(CookError::NotReady)
    }
}
