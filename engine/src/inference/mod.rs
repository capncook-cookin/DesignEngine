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
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaskOutput {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

pub use ort_backend::{OrtProvider, load_ort_backend};
pub use worker::InferenceWorker;
