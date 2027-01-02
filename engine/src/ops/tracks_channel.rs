use crate::error::CookError;
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::{ParamSchema, ParamSpec, ParamType, ParamValue};
use crate::graph::value::{ControlValue, PortType, Tracks, Value};
use crate::ops::{int_param, resolve_tracks_spec};
use crate::tracking::{parse_hand_landmark, resolve_hand_landmark, sorted_hands};

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.tracks_channel".into(),
        version: 1,
        display_name: "Tracks Channel".into(),
        inputs: vec![PortSpec {
            name: "tracks".into(),
            ty: PortType::Tracks,
        }],
        outputs: vec![PortSpec {
            name: "value".into(),
            ty: PortType::Control,
        }],
        params: ParamSchema::new(vec![
            int_param("hand", 0, 0, 1),
            ParamSpec {
                key: "landmark".into(),
                label: "Landmark".into(),
                ty: ParamType::Str,
                default: ParamValue::Str("index_tip".into()),
            },
            ParamSpec {
                key: "component".into(),
                label: "Component".into(),
                ty: ParamType::Enum {
                    choices: vec!["xy".into(), "x".into(), "y".into()],
                },
                default: ParamValue::Enum("xy".into()),
            },
        ]),
        time_dependent: false,
        factory: |_| Box::new(TracksChannelNode),
    }
}

#[derive(Default)]
pub struct TracksChannelNode;

pub fn default_value(component: &str) -> ControlValue {
    match component {
        "x" | "y" => ControlValue::Scalar(0.0),
        _ => ControlValue::Vec2([0.5, 0.5]),
    }
}

/// Extracts the requested landmark coordinate from Tracks. Missing hands
/// yield the neutral default (center / zero) rather than an error.
pub fn channel_value(
    tracks: &Tracks,
    hand_index: usize,
    landmark_raw: &str,
    component: &str,
) -> Result<ControlValue, CookError> {
    let spec = parse_hand_landmark(landmark_raw).ok_or_else(|| {
        CookError::Error(format!(
            "core.tracks_channel: unknown landmark '{landmark_raw}' (use 0..20 or wrist/palm/*_tip)"
        ))
    })?;
    let hands = sorted_hands(tracks);
    let Some(hand) = hands.get(hand_index) else {
        return Ok(default_value(component));
    };
    let Some(lm) = resolve_hand_landmark(hand, spec) else {
        return Ok(default_value(component));
    };
    Ok(match component {
        "x" => ControlValue::Scalar(lm.x),
        "y" => ControlValue::Scalar(lm.y),
        _ => ControlValue::Vec2([lm.x, lm.y]),
    })
}

impl Node for TracksChannelNode {
    fn reset(&mut self) {}

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let tracks = resolve_tracks_spec(ctx.inputs, 0)?;
        let hand = ctx
            .params
            .int("hand")
            .map_err(|e| CookError::Error(format!("core.tracks_channel: {e}")))?
            .max(0) as usize;
        let landmark = ctx
            .params
            .str("landmark")
            .map_err(|e| CookError::Error(format!("core.tracks_channel: {e}")))?;
        let component = ctx
            .params
            .enum_str("component")
            .map_err(|e| CookError::Error(format!("core.tracks_channel: {e}")))?;
        let value = channel_value(&tracks, hand, &landmark, &component)?;
        Ok(vec![Value::Control(value)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::param::ParamValues;
    use crate::graph::value::{Handedness, Landmark, SubjectKind, TrackedSubject};

    fn hand(confidence: f32, offset: f32) -> TrackedSubject {
        let landmarks = (0..21)
            .map(|i| Landmark {
                x: offset + i as f32 * 0.01,
                y: offset + 0.1,
                z: 0.0,
                visibility: None,
            })
            .collect();
        TrackedSubject {
            kind: SubjectKind::Hand,
            confidence,
            handedness: Some(Handedness::Left),
            landmarks,
        }
    }

    fn tracks() -> Tracks {
        // Put the lower-confidence hand first so sorting matters.
        Tracks {
            source_frame_id: 1,
            subjects: vec![hand(0.6, 0.2), hand(0.9, 0.5)],
        }
    }

    #[test]
    fn selects_highest_confidence_hand_and_named_landmark() {
        let t = tracks();
        let xy = channel_value(&t, 0, "index_tip", "xy").unwrap();
        assert_eq!(xy, ControlValue::Vec2([0.5 + 8.0 * 0.01, 0.6]));
        let x = channel_value(&t, 1, "8", "x").unwrap();
        assert_eq!(x, ControlValue::Scalar(0.28));
        let palm = channel_value(&t, 0, "palm", "y").unwrap();
        assert_eq!(palm, ControlValue::Scalar(0.6));
    }

    #[test]
    fn missing_hand_yields_neutral_defaults() {
        let t = Tracks {
            source_frame_id: 2,
            subjects: vec![],
        };
        assert_eq!(
            channel_value(&t, 0, "index_tip", "xy").unwrap(),
            ControlValue::Vec2([0.5, 0.5])
        );
        assert_eq!(
            channel_value(&t, 0, "wrist", "x").unwrap(),
            ControlValue::Scalar(0.0)
        );
    }

    #[test]
    fn unknown_landmark_is_an_error() {
        let t = tracks();
        assert!(channel_value(&t, 0, "nose", "xy").is_err());
        assert!(channel_value(&t, 0, "99", "xy").is_err());
    }

    #[test]
    fn cook_reads_params_and_tracks() {
        let mut node = TracksChannelNode;
        let schema = spec().params;
        let mut overrides = std::collections::BTreeMap::new();
        overrides.insert(
            "landmark".to_string(),
            ParamValue::Str("wrist".to_string()),
        );
        overrides.insert("component".to_string(), ParamValue::Enum("y".to_string()));
        let params = ParamValues::from_overrides(&schema, &overrides).unwrap();
        let frame = crate::graph::node::FrameContext {
            frame_id: 1,
            presentation_time_sec: 0.0,
            delta_sec: 0.016,
        };
        let inputs = vec![Some(Value::Tracks(tracks()))];
        let mut ctx = NodeCookCtx {
            frame: &frame,
            inputs: &inputs,
            params: &params,
            gpu: None,
            sink: None,
            capture_triggered: false,
        };
        let out = node.cook(&mut ctx).unwrap();
        assert_eq!(out[0].port_type(), PortType::Control);
        match &out[0] {
            Value::Control(ControlValue::Scalar(v)) => assert!((*v - 0.6).abs() < 1e-6),
            other => panic!("unexpected {other:?}"),
        }
    }
}
