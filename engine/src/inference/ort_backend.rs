use std::env;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ort::value::ValueType;

use crate::error::InferenceError;
use crate::inference::{ClassMaskOutput, InferenceBackend, MaskOutput};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputNorm {
    /// Raw RGB in [0, 1].
    Unit,
    /// RGB mapped to [-1, 1] as (x - 0.5) / 0.5 (MODNet and similar models).
    Pm1,
}

impl Default for InputNorm {
    fn default() -> Self {
        InputNorm::Unit
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrtProvider {
    DirectMl,
    Cpu,
}

impl Default for OrtProvider {
    fn default() -> Self {
        OrtProvider::DirectMl
    }
}

static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

fn find_ort_dylib() -> Result<PathBuf, InferenceError> {
    if let Ok(p) = env::var("ORT_DYLIB_PATH") {
        if !p.is_empty() {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return Ok(pb);
            }
            return Err(InferenceError::ModelLoad(
                pb.display().to_string(),
                "ORT_DYLIB_PATH does not point to an existing file".into(),
            ));
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let c1 = dir.join("onnxruntime.dll");
            if c1.is_file() {
                return Ok(c1);
            }
            if let Some(parent) = dir.parent() {
                let c2 = parent.join("onnxruntime.dll");
                if c2.is_file() {
                    return Ok(c2);
                }
            }
        }
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let c = dir.join("onnxruntime.dll");
            if c.is_file() {
                return Ok(c);
            }
        }
    }
    Err(InferenceError::ModelLoad(
        "onnxruntime.dll".into(),
        "onnxruntime.dll not found; place it next to the executable or set ORT_DYLIB_PATH".into(),
    ))
}

pub(crate) fn ort_environment() -> Result<&'static ort::environment::Environment, InferenceError> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let dylib = find_ort_dylib()?;
    let built = ort::init_from(&dylib)
        .map_err(|e| {
            InferenceError::ModelLoad(dylib.display().to_string(), format!("load ort dylib: {e}"))
        })?
        .with_name("design-engine")
        .with_telemetry(false)
        .build()
        .map_err(|e| {
            InferenceError::ModelLoad(dylib.display().to_string(), format!("build ort env: {e}"))
        })?;
    let _ = ORT_ENV.set(built);
    Ok(ORT_ENV.get().unwrap())
}

pub struct OrtBackend {
    session: ort::session::Session,
    input_name: String,
    output_name: String,
    nchw: bool,
    fixed_w: Option<u32>,
    fixed_h: Option<u32>,
    norm: InputNorm,
}

pub fn load_ort_backend(
    model_path: &Path,
    provider: OrtProvider,
) -> Result<Box<dyn InferenceBackend>, InferenceError> {
    load_ort_backend_with_norm(model_path, provider, InputNorm::Unit)
}

pub fn load_ort_backend_with_norm(
    model_path: &Path,
    provider: OrtProvider,
    norm: InputNorm,
) -> Result<Box<dyn InferenceBackend>, InferenceError> {
    load_ort_backend_with_norm_and_size(model_path, provider, norm, None)
}

/// Loads an ORT backend. On DirectML, a `static_size` hint pins dynamic
/// height/width dimensions to that square size, which avoids the large
/// per-frame penalty of dynamic shapes (verified ~4x on MODNet).
pub fn load_ort_backend_with_norm_and_size(
    model_path: &Path,
    provider: OrtProvider,
    norm: InputNorm,
    static_size: Option<u32>,
) -> Result<Box<dyn InferenceBackend>, InferenceError> {
    let path_str = model_path.display().to_string();
    if !model_path.is_file() {
        return Err(InferenceError::ModelLoad(
            path_str,
            "model file does not exist".into(),
        ));
    }
    let inner = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        load_inner(model_path, provider, norm, static_size)
    }));
    match inner {
        Ok(res) => res.map(|b| Box::new(b) as Box<dyn InferenceBackend>),
        Err(_) => Err(InferenceError::ModelLoad(
            model_path.display().to_string(),
            "ONNX Runtime panicked while creating session".into(),
        )),
    }
}

const BATCH_DIM_NAMES: [&str; 5] = ["batch_size", "batch", "N", "B", "batch_dim"];
const HEIGHT_DIM_NAMES: [&str; 5] = ["height", "H", "h", "image_height", "input_height"];
const WIDTH_DIM_NAMES: [&str; 5] = ["width", "W", "w", "image_width", "input_width"];

fn load_inner(
    model_path: &Path,
    provider: OrtProvider,
    norm: InputNorm,
    static_size: Option<u32>,
) -> Result<OrtBackend, InferenceError> {
    let path_str = model_path.display().to_string();
    let env = ort_environment()?;
    let session = match provider {
        OrtProvider::DirectMl => {
            // Preload system DirectML.dll if available (best effort; ORT resolves it itself too).
            let _ = ort::util::preload_dylib("DirectML.dll");
            let mut builder = ort::session::Session::builder(env)
                .map_err(|e| InferenceError::ModelLoad(path_str.clone(), e.to_string()))?
                .with_execution_providers([ort::ep::DirectML::default().build()])
                .map_err(|e| InferenceError::ModelLoad(path_str.clone(), e.to_string()))?;
            if let Some(s) = static_size {
                // Override names that do not exist are ignored by ORT; this pins
                // the common symbolic dimension names used by export tools.
                for name in BATCH_DIM_NAMES {
                    builder = builder
                        .with_dimension_override(name, 1)
                        .map_err(|e| InferenceError::ModelLoad(path_str.clone(), e.to_string()))?;
                }
                for name in HEIGHT_DIM_NAMES.iter().chain(WIDTH_DIM_NAMES.iter()) {
                    builder = builder
                        .with_dimension_override(name, s as i64)
                        .map_err(|e| InferenceError::ModelLoad(path_str.clone(), e.to_string()))?;
                }
            }
            builder.commit_from_file(model_path)
        }
        OrtProvider::Cpu => {
            let mut builder = ort::session::Session::builder(env)
                .map_err(|e| InferenceError::ModelLoad(path_str.clone(), e.to_string()))?
                .with_execution_providers([ort::ep::CPU::default().build()])
                .map_err(|e| InferenceError::ModelLoad(path_str.clone(), e.to_string()))?;
            builder.commit_from_file(model_path)
        }
    }
    .map_err(|e| InferenceError::ModelLoad(path_str.clone(), e.to_string()))?;

    let input_outlet = session
        .inputs()
        .first()
        .ok_or_else(|| InferenceError::ModelLoad(path_str.clone(), "model has no inputs".into()))?;
    let input_name = input_outlet.name().to_string();
    let output_name = session
        .outputs()
        .first()
        .map(|o| o.name().to_string())
        .ok_or_else(|| InferenceError::ModelLoad(path_str.clone(), "model has no outputs".into()))?;

    let dims: Vec<i64> = match input_outlet.dtype() {
        ValueType::Tensor { shape, .. } => shape.iter().copied().collect(),
        _ => {
            return Err(InferenceError::ModelLoad(
                path_str,
                "model first input is not a tensor".into(),
            ))
        }
    };
    if dims.len() != 4 {
        return Err(InferenceError::ModelLoad(
            path_str,
            format!("expected rank-4 NCHW/NHWC input, got dims {dims:?}"),
        ));
    }
    if dims[0] > 1 {
        return Err(InferenceError::ModelLoad(
            path_str,
            format!("batch > 1 not supported (got {})", dims[0]),
        ));
    }
    let nchw = dims[1] == 3 || dims[3] != 3;
    let (mut fixed_h, mut fixed_w) = if nchw {
        (
            if dims[2] > 0 { Some(dims[2] as u32) } else { None },
            if dims[3] > 0 { Some(dims[3] as u32) } else { None },
        )
    } else {
        (
            if dims[1] > 0 { Some(dims[1] as u32) } else { None },
            if dims[2] > 0 { Some(dims[2] as u32) } else { None },
        )
    };
    if provider == OrtProvider::DirectMl && fixed_w.is_none() && fixed_h.is_none() {
        if let Some(s) = static_size {
            fixed_w = Some(s);
            fixed_h = Some(s);
        }
    }

    Ok(OrtBackend {
        session,
        input_name,
        output_name,
        nchw,
        fixed_w,
        fixed_h,
        norm,
    })
}

impl InferenceBackend for OrtBackend {
    fn input_size(&self) -> Option<(u32, u32)> {
        match (self.fixed_w, self.fixed_h) {
            (Some(w), Some(h)) => Some((w, h)),
            _ => None,
        }
    }

    fn infer(
        &mut self,
        input_rgb_f32: &[f32],
        width: u32,
        height: u32,
    ) -> Result<MaskOutput, InferenceError> {
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (shape, data) = self.run_output(input_rgb_f32, width, height)?;
            parse_mask_output(&shape, &data)
        }));
        match run {
            Ok(r) => r,
            Err(_) => Err(InferenceError::Run("ONNX Runtime panicked during infer".into())),
        }
    }

    fn infer_classes(
        &mut self,
        input_rgb_f32: &[f32],
        width: u32,
        height: u32,
    ) -> Result<ClassMaskOutput, InferenceError> {
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (shape, data) = self.run_output(input_rgb_f32, width, height)?;
            parse_class_output(&shape, &data)
        }));
        match run {
            Ok(r) => r,
            Err(_) => Err(InferenceError::Run(
                "ONNX Runtime panicked during class infer".into(),
            )),
        }
    }
}

impl OrtBackend {
    fn run_output(
        &mut self,
        input_rgb_f32: &[f32],
        width: u32,
        height: u32,
    ) -> Result<(Vec<i64>, Vec<f32>), InferenceError> {
        if width == 0 || height == 0 || input_rgb_f32.len() != (width * height * 3) as usize {
            return Err(InferenceError::Run(format!(
                "expected {width}x{height} interleaved RGB f32 input, got {} floats",
                input_rgb_f32.len()
            )));
        }
        let tw = self.fixed_w.unwrap_or(width);
        let th = self.fixed_h.unwrap_or(height);
        let mut resized = resize_rgb_f32(input_rgb_f32, width, height, tw, th);
        if self.norm == InputNorm::Pm1 {
            for v in &mut resized {
                *v = (*v - 0.5) / 0.5;
            }
        }
        let data = if self.nchw {
            let plane = (tw * th) as usize;
            let mut chw = vec![0.0f32; plane * 3];
            for c in 0..3 {
                for p in 0..plane {
                    chw[c * plane + p] = resized[p * 3 + c];
                }
            }
            chw
        } else {
            resized
        };
        let shape: Vec<i64> = if self.nchw {
            vec![1, 3, th as i64, tw as i64]
        } else {
            vec![1, th as i64, tw as i64, 3]
        };
        let tensor = ort::value::Tensor::<f32>::from_array((shape, data))
            .map_err(|e| InferenceError::Run(format!("tensor create: {e}")))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| InferenceError::Run(format!("session run: {e}")))?;
        let out = outputs
            .get(&self.output_name)
            .ok_or_else(|| InferenceError::Run(format!("missing output '{}'", self.output_name)))?;
        let (shape, data) = out
            .try_extract_tensor::<f32>()
            .map_err(|e| InferenceError::Run(format!("extract output tensor: {e}")))?;
        Ok((
            shape.iter().copied().collect(),
            data.to_vec(),
        ))
    }
}

fn parse_mask_output(shape: &[i64], data: &[f32]) -> Result<MaskOutput, InferenceError> {
    let (mw, mh) = if shape.len() == 4 {
        // [N,C,H,W] vs [N,H,W,C]
        if shape[1] <= 64 && shape[3] >= shape[1] {
            (shape[3] as u32, shape[2] as u32)
        } else {
            (shape[2] as u32, shape[1] as u32)
        }
    } else {
        let positive: Vec<u32> = shape
            .iter()
            .filter_map(|&d| if d > 0 { Some(d as u32) } else { None })
            .collect();
        if positive.len() >= 2 {
            (
                positive[positive.len() - 1],
                positive[positive.len() - 2],
            )
        } else {
            (data.len() as u32, 1)
        }
    };
    let n = (mw as usize) * (mh as usize);
    if n == 0 || data.len() < n {
        return Err(InferenceError::Run(format!(
            "mask output shape {shape:?} smaller than expected {mw}x{mh}"
        )));
    }
    let mask_data: Vec<f32> = data[..n]
        .iter()
        .map(|&v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 })
        .collect();
    Ok(MaskOutput {
        width: mw,
        height: mh,
        data: mask_data,
    })
}

fn parse_class_output(shape: &[i64], data: &[f32]) -> Result<ClassMaskOutput, InferenceError> {
    if shape.len() != 4 {
        return Err(InferenceError::Run(format!(
            "expected rank-4 class output [N,C,H,W] or [N,H,W,C], got {shape:?}"
        )));
    }
    let (c, h, w, nchw) = if shape[1] > 1 && shape[1] <= 64 && shape[3] > 1 {
        (shape[1] as usize, shape[2] as usize, shape[3] as usize, true)
    } else if shape[3] > 1 && shape[3] <= 64 {
        (shape[3] as usize, shape[1] as usize, shape[2] as usize, false)
    } else if shape[1] <= 64 {
        (shape[1] as usize, shape[2] as usize, shape[3] as usize, true)
    } else {
        (shape[3] as usize, shape[1] as usize, shape[2] as usize, false)
    };
    if c == 0 || c > 255 || h == 0 || w == 0 {
        return Err(InferenceError::Run(format!(
            "unsupported class output shape {shape:?}"
        )));
    }
    let n = c * h * w;
    if data.len() < n {
        return Err(InferenceError::Run(format!(
            "class output shape {shape:?} expected {n} floats, got {}",
            data.len()
        )));
    }
    let mut classes = Vec::with_capacity(h * w);
    let plane = h * w;
    for y in 0..h {
        for x in 0..w {
            let mut best = 0usize;
            let mut best_v = if nchw {
                let v = data[y * w + x];
                if v.is_finite() { v } else { f32::NEG_INFINITY }
            } else {
                let v = data[(y * w + x) * c];
                if v.is_finite() { v } else { f32::NEG_INFINITY }
            };
            for k in 1..c {
                let v = if nchw {
                    data[k * plane + y * w + x]
                } else {
                    data[(y * w + x) * c + k]
                };
                if v.is_finite() && v > best_v {
                    best_v = v;
                    best = k;
                }
            }
            classes.push(best as u8);
        }
    }
    Ok(ClassMaskOutput {
        width: w as u32,
        height: h as u32,
        num_classes: c as u32,
        classes,
    })
}

fn resize_rgb_f32(src: &[f32], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; (dw * dh * 3) as usize];
    let sx = sw as f32 / dw.max(1) as f32;
    let sy = sh as f32 / dh.max(1) as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy - 0.5).max(0.0);
        let y0 = fy.floor() as u32;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx - 0.5).max(0.0);
            let x0 = fx.floor() as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            for c in 0..3usize {
                let p00 = src[((y0 * sw + x0) as usize) * 3 + c];
                let p10 = src[((y0 * sw + x1) as usize) * 3 + c];
                let p01 = src[((y1 * sw + x0) as usize) * 3 + c];
                let p11 = src[((y1 * sw + x1) as usize) * 3 + c];
                let top = p00 + (p10 - p00) * wx;
                let bot = p01 + (p11 - p01) * wx;
                out[((y * dw + x) as usize) * 3 + c] = top + (bot - top) * wy;
            }
        }
    }
    out
}
