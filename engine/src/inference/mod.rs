pub mod ort_backend;
pub mod worker;

use crate::error::InferenceError;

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

    /// Fixed square model input size, if the model requires one.
    fn input_size(&self) -> Option<(u32, u32)> {
        None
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

pub use ort_backend::{OrtProvider, load_ort_backend, load_ort_backend_with_norm_and_size};
pub use worker::InferenceWorker;
