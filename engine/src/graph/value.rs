use serde::{Deserialize, Serialize};

use crate::gpu::texture::TextureHandle;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortType {
    Texture,
    Tracks,
    Control,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorSpace {
    Srgb,
    Linear,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ControlValue {
    Scalar(f32),
    Vec2([f32; 2]),
    Vec4([f32; 4]),
    Bool(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SubjectKind {
    Hand,
    Face,
    Pose,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Handedness {
    Left,
    Right,
}

/// One point of a `TrackedSubject`. `x`/`y` are normalized to the source
/// frame (origin top-left, x right, y down); `z` is model-relative depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landmark {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub visibility: Option<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrackedSubject {
    pub kind: SubjectKind,
    pub confidence: f32,
    pub handedness: Option<Handedness>,
    pub landmarks: Vec<Landmark>,
}

/// Structured tracking result for one source frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Tracks {
    pub source_frame_id: u64,
    pub subjects: Vec<TrackedSubject>,
}

#[derive(Clone, Debug)]
pub struct TextureRef {
    pub handle: TextureHandle,
    pub source_frame_id: Option<u64>,
    pub color_space: ColorSpace,
}

#[derive(Clone, Debug)]
pub enum Value {
    Texture(TextureRef),
    Tracks(Tracks),
    Control(ControlValue),
}

impl Value {
    pub fn port_type(&self) -> PortType {
        match self {
            Value::Texture(_) => PortType::Texture,
            Value::Tracks(_) => PortType::Tracks,
            Value::Control(_) => PortType::Control,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_port_types_match_variants() {
        assert_eq!(
            Value::Control(ControlValue::Bool(true)).port_type(),
            PortType::Control
        );
        let lm = Landmark {
            x: 0.25,
            y: 0.5,
            z: -0.1,
            visibility: None,
        };
        let tracks = Tracks {
            source_frame_id: 7,
            subjects: vec![TrackedSubject {
                kind: SubjectKind::Hand,
                confidence: 0.9,
                handedness: Some(Handedness::Left),
                landmarks: vec![lm; 21],
            }],
        };
        let value = Value::Tracks(tracks);
        assert_eq!(value.port_type(), PortType::Tracks);
        match value {
            Value::Tracks(t) => {
                assert_eq!(t.source_frame_id, 7);
                assert_eq!(t.subjects[0].kind, SubjectKind::Hand);
                assert_eq!(t.subjects[0].handedness, Some(Handedness::Left));
                assert_eq!(t.subjects[0].landmarks[8], lm);
            }
            _ => unreachable!(),
        }
    }
}
