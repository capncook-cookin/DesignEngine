pub mod blur;
pub mod camera;
pub mod capture;
pub mod color;
pub mod comp;
pub mod composite;
pub mod feedback;
pub mod image;
pub mod hand_tracking;
pub mod matte;
pub mod output;
pub mod resize;
pub mod switch;
pub mod tracks_channel;
pub mod transform;

use crate::error::{CookError, GraphError};
use crate::gpu::context::GpuContext;
use crate::gpu::texture::TextureHandle;
use crate::graph::node::NodeCookCtx;
use crate::graph::param::{ParamSpec, ParamType, ParamValue};
use crate::graph::registry::NodeRegistry;
use crate::graph::value::{ColorSpace, TextureRef, Value};

pub fn register_core_ops(registry: &mut NodeRegistry) -> Result<(), GraphError> {
    registry.register(image::spec())?;
    registry.register(resize::spec())?;
    registry.register(color::spec())?;
    registry.register(transform::spec())?;
    registry.register(blur::spec())?;
    registry.register(composite::spec())?;
    registry.register(feedback::spec())?;
    registry.register(output::spec())?;
    registry.register(capture::spec())?;
    registry.register(camera::spec())?;
    registry.register(matte::spec())?;
    registry.register(hand_tracking::spec())?;
    registry.register(tracks_channel::spec())?;
    registry.register(switch::spec())?;
    registry.register(comp::comp_spec())?;
    registry.register(comp::comp_in_spec())?;
    registry.register(comp::comp_out_spec())?;
    Ok(())
}

pub(crate) fn float_param(
    key: &str,
    default: f64,
    min: f64,
    max: f64,
    step: f64,
) -> ParamSpec {
    ParamSpec {
        key: key.into(),
        label: key.into(),
        ty: ParamType::Float { min, max, step },
        default: ParamValue::Float(default),
    }
}

pub(crate) fn int_param(key: &str, default: i64, min: i64, max: i64) -> ParamSpec {
    ParamSpec {
        key: key.into(),
        label: key.into(),
        ty: ParamType::Int { min, max },
        default: ParamValue::Int(default),
    }
}

pub(crate) fn input_texture<'a>(
    inputs: &'a [Option<Value>],
    idx: usize,
    port_name: &str,
) -> Result<&'a TextureRef, CookError> {
    match inputs.get(idx).and_then(|v| v.as_ref()) {
        Some(Value::Texture(t)) => Ok(t),
        Some(other) => Err(CookError::Error(format!(
            "input '{port_name}' expected Texture, got {:?}",
            other.port_type()
        ))),
        None => Err(CookError::Error(format!(
            "input '{port_name}' not connected"
        ))),
    }
}

/// A source restart is a decreasing source frame id on a tagged stream
/// (e.g. camera restarted or a new file started at id 1). A repeated id is a
/// held frame, not a restart.
pub(crate) fn source_restarted(prev: Option<u64>, cur: Option<u64>) -> bool {
    matches!((prev, cur), (Some(p), Some(c)) if c < p)
}

pub(crate) fn resolve_tracks_spec(
    inputs: &[Option<Value>],
    idx: usize,
) -> Result<crate::graph::value::Tracks, CookError> {
    match inputs.get(idx).and_then(|v| v.as_ref()) {
        Some(Value::Tracks(t)) => Ok(t.clone()),
        Some(other) => Err(CookError::Error(format!(
            "input #{idx} expected Tracks, got {:?}",
            other.port_type()
        ))),
        None => Err(CookError::Error(format!("input #{idx} not connected"))),
    }
}

pub(crate) fn require_gpu<'a>(ctx: &'a mut NodeCookCtx<'_>) -> Result<&'a mut GpuContext, CookError> {
    ctx.gpu
        .as_deref_mut()
        .ok_or_else(|| CookError::Error("GPU context unavailable".into()))
}

pub(crate) fn color_value(
    handle: TextureHandle,
    source_frame_id: Option<u64>,
) -> Value {
    Value::Texture(TextureRef {
        handle,
        source_frame_id,
        color_space: ColorSpace::Srgb,
    })
}

#[cfg(test)]
mod tests {
    use super::source_restarted;

    #[test]
    fn source_restart_detected_only_on_non_advancing_ids() {
        assert!(source_restarted(Some(10), Some(1)));
        assert!(!source_restarted(Some(10), Some(10)));
        assert!(!source_restarted(Some(10), Some(11)));
        assert!(!source_restarted(None, Some(1)));
        assert!(!source_restarted(Some(10), None));
        assert!(!source_restarted(None, None));
    }
}
