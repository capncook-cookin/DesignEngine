pub mod hand;
pub mod ort_backend;
pub mod worker;

use crate::error::InferenceError;
use crate::graph::value::TrackedSubject;

pub trait InferenceBackend: Send {
    fn infer(
        &mut self,
        input_rgb_f32: &[f32],
        width: u32,
        height: u32,
    ) -> Result<MaskOutput, InferenceError>;

    /// Per-pixel argmax class map (human parsing / multiclass segmentation).
    fn infer_classes(
        &mut self,
        _input_rgb_f32: &[f32],
        _width: u32,
        _height: u32,
    ) -> Result<ClassMaskOutput, InferenceError> {
        Err(InferenceError::Run(
            "backend does not support class masks".into(),
        ))
    }

    /// Hand tracking: returns detected hands with normalized landmarks.
    fn infer_hand(
        &mut self,
        _input_rgb_f32: &[f32],
        _width: u32,
        _height: u32,
        _params: &HandInferParams,
    ) -> Result<Vec<TrackedSubject>, InferenceError> {
        Err(InferenceError::Run(
            "backend does not support hand tracking".into(),
        ))
    }

    /// Fixed square model input size, if the model requires one.
    fn input_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandInferParams {
    pub max_hands: u32,
    pub min_palm_confidence: f32,
    pub min_hand_confidence: f32,
}

impl Default for HandInferParams {
    fn default() -> Self {
        Self {
            max_hands: 2,
            min_palm_confidence: 0.5,
            min_hand_confidence: 0.5,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClassMaskOutput {
    pub width: u32,
    pub height: u32,
    pub num_classes: u32,
    pub classes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaskOutput {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

pub use hand::load_hand_backend;
pub use ort_backend::{OrtProvider, load_ort_backend, load_ort_backend_with_norm_and_size};
pub use worker::{InferenceWorker, WorkerOutput};
