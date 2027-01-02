use crate::error::CookError;
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::{ParamSchema, ParamSpec, ParamType, ParamValue};
use crate::graph::value::{ControlValue, PortType, TextureRef, Value};
use crate::ops::float_param;

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.switch".into(),
        version: 1,
        display_name: "Switch".into(),
        inputs: vec![
            PortSpec {
                name: "a".into(),
                ty: PortType::Texture,
            },
            PortSpec {
                name: "b".into(),
                ty: PortType::Texture,
            },
            PortSpec {
                name: "select".into(),
                ty: PortType::Control,
            },
        ],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![
            float_param("threshold", 0.5, 0.0, 1.0, 0.01),
            ParamSpec {
                key: "select_default".into(),
                label: "Select Default".into(),
                ty: ParamType::Bool,
                default: ParamValue::Bool(false),
            },
        ]),
        time_dependent: false,
        factory: |_| Box::new(SwitchNode),
    }
}

#[derive(Default)]
pub struct SwitchNode;

/// Decides whether input `b` is selected.
pub fn select_b(select: Option<&Value>, threshold: f32, default: bool) -> Result<bool, CookError> {
    match select {
        None => Ok(default),
        Some(Value::Control(ControlValue::Bool(b))) => Ok(*b),
        Some(Value::Control(ControlValue::Scalar(s))) => Ok(*s >= threshold),
        Some(Value::Control(ControlValue::Vec2(_) | ControlValue::Vec4(_))) => Err(CookError::Error(
            "core.switch: select expects Bool or Scalar, got vector".into(),
        )),
        Some(other) => Err(CookError::Error(format!(
            "core.switch: select expects Control, got {:?}",
            other.port_type()
        ))),
    }
}

pub fn selected_texture(inputs: &[Option<Value>], use_b: bool) -> Result<TextureRef, CookError> {
    let (idx, name) = if use_b { (1, "b") } else { (0, "a") };
    match inputs.get(idx).and_then(|v| v.as_ref()) {
        Some(Value::Texture(t)) => Ok(t.clone()),
        Some(other) => Err(CookError::Error(format!(
            "core.switch: input '{name}' expected Texture, got {:?}",
            other.port_type()
        ))),
        None => Err(CookError::Error(format!(
            "core.switch: selected input '{name}' is not connected"
        ))),
    }
}

impl Node for SwitchNode {
    fn reset(&mut self) {}

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let threshold = ctx
            .params
            .float("threshold")
            .map_err(|e| CookError::Error(format!("core.switch: {e}")))? as f32;
        let default = ctx
            .params
            .bool("select_default")
            .map_err(|e| CookError::Error(format!("core.switch: {e}")))?;
        let select = ctx.inputs.get(2).and_then(|v| v.as_ref());
        let use_b = select_b(select, threshold, default)?;
        let tex = selected_texture(ctx.inputs, use_b)?;
        Ok(vec![Value::Texture(tex)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_b_bool_scalar_default_and_errors() {
        let yes = Value::Control(ControlValue::Bool(true));
        let no = Value::Control(ControlValue::Bool(false));
        let hi = Value::Control(ControlValue::Scalar(0.7));
        let lo = Value::Control(ControlValue::Scalar(0.2));
        let vec = Value::Control(ControlValue::Vec2([0.5, 0.5]));
        assert_eq!(select_b(Some(&yes), 0.5, false).unwrap(), true);
        assert_eq!(select_b(Some(&no), 0.5, true).unwrap(), false);
        assert_eq!(select_b(Some(&hi), 0.5, false).unwrap(), true);
        assert_eq!(select_b(Some(&lo), 0.5, true).unwrap(), false);
        assert_eq!(select_b(None, 0.5, true).unwrap(), true);
        assert_eq!(select_b(None, 0.5, false).unwrap(), false);
        assert!(select_b(Some(&vec), 0.5, false).is_err());
    }

    #[test]
    fn selected_input_must_be_connected() {
        let err = selected_texture(&[None, None], false).unwrap_err();
        assert!(err.to_string().contains("selected input 'a'"));
        let err = selected_texture(&[None, None], true).unwrap_err();
        assert!(err.to_string().contains("selected input 'b'"));
    }
}
