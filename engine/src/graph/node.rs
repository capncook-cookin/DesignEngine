use crate::error::CookError;
use crate::gpu::context::GpuContext;
use crate::graph::param::{ParamSchema, ParamValues};
use crate::graph::value::{NodeId, PortType, TextureRef, Value};

pub type Outputs = Vec<Value>;

#[derive(Clone, Debug)]
pub struct FrameContext {
    pub frame_id: u64,
    pub presentation_time_sec: f64,
    pub delta_sec: f64,
}

#[derive(Debug)]
pub struct PresentTarget {
    pub view: wgpu::TextureView,
    pub format: wgpu::TextureFormat,
}

#[derive(Debug)]
pub struct SinkCtx {
    pub present: Option<PresentTarget>,
}

impl SinkCtx {
    pub fn new() -> Self {
        Self { present: None }
    }

    pub fn with_present(view: wgpu::TextureView, format: wgpu::TextureFormat) -> Self {
        Self {
            present: Some(PresentTarget { view, format }),
        }
    }
}

pub struct NodeCookCtx<'a> {
    pub frame: &'a FrameContext,
    pub inputs: &'a [Option<Value>],
    pub params: &'a ParamValues,
    pub gpu: Option<&'a mut GpuContext>,
    pub sink: Option<&'a mut SinkCtx>,
    pub capture_triggered: bool,
}

pub trait Node {
    fn reset(&mut self);
    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError>;

    /// View-only preview layer (e.g. tracking overlay on black, matte gate
    /// mask). `outputs` are the node's last cooked outputs for this frame.
    /// `Ok(None)` means the node does not expose this layer.
    fn preview_layer(
        &mut self,
        _gpu: &GpuContext,
        _layer: &str,
        _outputs: &[Value],
    ) -> Result<Option<TextureRef>, CookError> {
        Ok(None)
    }
}

#[derive(Clone, Debug)]
pub struct PortSpec {
    pub name: String,
    pub ty: PortType,
}

pub struct NodeSpec {
    pub kind: String,
    pub version: u32,
    pub display_name: String,
    pub inputs: Vec<PortSpec>,
    pub outputs: Vec<PortSpec>,
    pub params: ParamSchema,
    pub time_dependent: bool,
    pub factory: fn(NodeId) -> Box<dyn Node>,
}
