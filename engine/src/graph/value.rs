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

#[derive(Clone, Debug)]
pub enum ControlValue {
    Scalar(f32),
    Vec2([f32; 2]),
    Vec4([f32; 4]),
    Bool(bool),
}

#[derive(Clone, Debug)]
pub struct TracksFrame {
    pub source_frame_id: u64,
    pub landmarks: Vec<[f32; 2]>,
    pub confidence: f32,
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
    Tracks(TracksFrame),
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
        assert_eq!(
            Value::Tracks(TracksFrame {
                source_frame_id: 7,
                landmarks: vec![[0.0, 0.0]],
                confidence: 1.0,
            })
            .port_type(),
            PortType::Tracks
        );
    }
}
