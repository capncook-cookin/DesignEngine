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

    /// Fixed square model input size, if the model requires one.
    fn input_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaskOutput {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

pub use ort_backend::{OrtProvider, load_ort_backend, load_ort_backend_with_norm_and_size};
pub use worker::InferenceWorker;
