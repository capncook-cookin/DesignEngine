//! MediaPipe Hand Landmarker ONNX pipeline: palm detector + hand landmark model.
//!
//! Models are user-supplied (see examples/hand_demo/README.md). The palm
//! detector input is a 192x192 letterboxed RGB frame; the landmark model takes
//! a 224x224 rotated crop per detected palm. Decoding follows MediaPipe:
//! SSD anchor decode + sigmoid + weighted NMS, rotated ROI (2.6x palm width,
//! shifted half a palm toward the fingers, wrist->middle-MCP pointing up).

use std::path::Path;

use crate::error::InferenceError;
use crate::graph::value::{
    Handedness, Landmark, SubjectKind, TrackedSubject,
};
use crate::inference::ort_backend::ort_environment;
use crate::inference::{HandInferParams, InferenceBackend, MaskOutput, OrtProvider};

pub const PALM_INPUT_SIZE: u32 = 192;
pub const HAND_INPUT_SIZE: u32 = 224;
pub const NUM_ANCHORS: usize = 2016;
pub const NUM_LANDMARKS: usize = 21;
const ROI_SCALE: f32 = 2.6;
const ROI_SHIFT: f32 = 0.5;
const NMS_IOU_THRESHOLD: f32 = 0.3;

struct RawModel {
    session: ort::session::Session,
    input_name: String,
    output_names: Vec<String>,
    nchw: bool,
    fixed: Option<(u32, u32)>,
}

fn load_raw(model_path: &Path, provider: OrtProvider) -> Result<RawModel, InferenceError> {
    let path_str = model_path.display().to_string();
    if !model_path.is_file() {
        return Err(InferenceError::ModelLoad(
            path_str,
            "model file does not exist".into(),
        ));
    }
    let inner = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let env = ort_environment()?;
        let mut builder = ort::session::Session::builder(env)
            .map_err(|e| InferenceError::ModelLoad(path_str.clone(), e.to_string()))?;
        builder = match provider {
            OrtProvider::DirectMl => {
                let _ = ort::util::preload_dylib("DirectML.dll");
                builder
                    .with_execution_providers([ort::ep::DirectML::default().build()])
                    .map_err(|e| InferenceError::ModelLoad(path_str.clone(), e.to_string()))?
            }
            OrtProvider::Cpu => builder
                .with_execution_providers([ort::ep::CPU::default().build()])
                .map_err(|e| InferenceError::ModelLoad(path_str.clone(), e.to_string()))?,
        };
        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| InferenceError::ModelLoad(path_str.clone(), e.to_string()))?;
        let input = session
            .inputs()
            .first()
            .ok_or_else(|| InferenceError::ModelLoad(path_str.clone(), "model has no inputs".into()))?;
        let input_name = input.name().to_string();
        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();
        let dims: Vec<i64> = match input.dtype() {
            ort::value::ValueType::Tensor { shape, .. } => shape.iter().copied().collect(),
            _ => {
                return Err(InferenceError::ModelLoad(
                    path_str.clone(),
                    "model first input is not a tensor".into(),
                ))
            }
        };
        if dims.len() != 4 {
            return Err(InferenceError::ModelLoad(
                path_str.clone(),
                format!("expected rank-4 input, got dims {dims:?}"),
            ));
        }
        if dims[0] > 1 {
            return Err(InferenceError::ModelLoad(
                path_str.clone(),
                format!("batch > 1 not supported (got {})", dims[0]),
            ));
        }
        let nchw = dims[1] == 3 || dims[3] != 3;
        let fixed = if nchw {
            match (dims[2], dims[3]) {
                (h, w) if h > 0 && w > 0 => Some((w as u32, h as u32)),
                _ => None,
            }
        } else {
            match (dims[1], dims[2]) {
                (h, w) if h > 0 && w > 0 => Some((w as u32, h as u32)),
                _ => None,
            }
        };
        Ok(RawModel {
            session,
            input_name,
            output_names,
            nchw,
            fixed,
        })
    }));
    match inner {
        Ok(res) => res,
        Err(_) => Err(InferenceError::ModelLoad(
            path_str,
            "ONNX Runtime panicked while creating session".into(),
        )),
    }
}

impl RawModel {
    fn run(&mut self, rgb_nhwc: &[f32], width: u32, height: u32) -> Result<Vec<(Vec<i64>, Vec<f32>)>, InferenceError> {
        if let Some((fw, fh)) = self.fixed {
            if (fw, fh) != (width, height) {
                return Err(InferenceError::Run(format!(
                    "model expects {fw}x{fh} input, got {width}x{height}"
                )));
            }
        }
        if rgb_nhwc.len() != (width * height * 3) as usize {
            return Err(InferenceError::Run(format!(
                "expected {} floats for {width}x{height} RGB, got {}",
                width * height * 3,
                rgb_nhwc.len()
            )));
        }
        let data = if self.nchw {
            let plane = (width * height) as usize;
            let mut chw = vec![0.0f32; plane * 3];
            for c in 0..3 {
                for p in 0..plane {
                    chw[c * plane + p] = rgb_nhwc[p * 3 + c];
                }
            }
            chw
        } else {
            rgb_nhwc.to_vec()
        };
        let shape: Vec<i64> = if self.nchw {
            vec![1, 3, height as i64, width as i64]
        } else {
            vec![1, height as i64, width as i64, 3]
        };
        let tensor = ort::value::Tensor::<f32>::from_array((shape, data))
            .map_err(|e| InferenceError::Run(format!("tensor create: {e}")))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| InferenceError::Run(format!("session run: {e}")))?;
        let mut result = Vec::with_capacity(self.output_names.len());
        for name in &self.output_names {
            let out = outputs
                .get(name.as_str())
                .ok_or_else(|| InferenceError::Run(format!("missing output '{name}'")))?;
            let (shape, data) = out
                .try_extract_tensor::<f32>()
                .map_err(|e| InferenceError::Run(format!("extract output tensor: {e}")))?;
            result.push((shape.iter().copied().collect(), data.to_vec()));
        }
        Ok(result)
    }
}

/// SSD anchor centers for palm_detection_full at 192x192: strides
/// [8, 16, 16, 16] with two anchors per stride occurrence (24x24x2 + 12x12x6).
pub fn generate_palm_anchors() -> Vec<[f32; 2]> {
    let strides = [8u32, 16, 16, 16];
    let mut anchors = Vec::with_capacity(NUM_ANCHORS);
    let mut idx = 0usize;
    while idx < strides.len() {
        let mut last = idx;
        while last < strides.len() && strides[last] == strides[idx] {
            last += 1;
        }
        let repeats = 2 * (last - idx);
        let cells = PALM_INPUT_SIZE / strides[idx];
        for y in 0..cells {
            for x in 0..cells {
                let a = [
                    (x as f32 + 0.5) / cells as f32,
                    (y as f32 + 0.5) / cells as f32,
                ];
                for _ in 0..repeats {
                    anchors.push(a);
                }
            }
        }
        idx = last;
    }
    anchors
}

/// One decoded palm detection in normalized letterbox coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PalmRow {
    pub score: f32,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub wrist: [f32; 2],
    pub mcp: [f32; 2],
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x as f64).exp()) as f32
}

fn iou(a: &PalmRow, b: &PalmRow) -> f32 {
    let (ax1, ay1, ax2, ay2) = (a.cx - a.w / 2.0, a.cy - a.h / 2.0, a.cx + a.w / 2.0, a.cy + a.h / 2.0);
    let (bx1, by1, bx2, by2) = (b.cx - b.w / 2.0, b.cy - b.h / 2.0, b.cx + b.w / 2.0, b.cy + b.h / 2.0);
    let iw = (ax2.min(bx2) - ax1.max(bx1)).max(0.0);
    let ih = (ay2.min(by2) - ay1.max(by1)).max(0.0);
    let inter = iw * ih;
    let union = (a.w * a.h) + (b.w * b.h) - inter;
    inter / union.max(1e-9)
}

/// MediaPipe weighted NMS: candidates overlapping the top detection are
/// averaged into it (weighted by score), then removed.
pub fn weighted_nms(mut rows: Vec<PalmRow>, iou_threshold: f32) -> Vec<PalmRow> {
    rows.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut remaining = rows;
    let mut out = Vec::new();
    while !remaining.is_empty() {
        let top = remaining[0];
        let mut sum_w = 0.0f32;
        let mut acc = PalmRow {
            score: top.score,
            cx: 0.0,
            cy: 0.0,
            w: 0.0,
            h: 0.0,
            wrist: [0.0, 0.0],
            mcp: [0.0, 0.0],
        };
        for r in &remaining {
            if iou(r, &top) > iou_threshold {
                let w = r.score.max(1e-6);
                sum_w += w;
                acc.cx += r.cx * w;
                acc.cy += r.cy * w;
                acc.w += r.w * w;
                acc.h += r.h * w;
                acc.wrist[0] += r.wrist[0] * w;
                acc.wrist[1] += r.wrist[1] * w;
                acc.mcp[0] += r.mcp[0] * w;
                acc.mcp[1] += r.mcp[1] * w;
            }
        }
        let n = sum_w.max(1e-9);
        acc.cx /= n;
        acc.cy /= n;
        acc.w /= n;
        acc.h /= n;
        acc.wrist[0] /= n;
        acc.wrist[1] /= n;
        acc.mcp[0] /= n;
        acc.mcp[1] /= n;
        out.push(acc);
        remaining.retain(|r| iou(r, &top) <= iou_threshold);
    }
    out
}

/// Decodes raw palm regressors/scores into weighted-NMS rows (normalized to
/// the 192x192 letterbox frame), highest score first, capped to `max_hands`.
pub fn decode_palms(
    regressors: &[f32],
    scores_raw: &[f32],
    anchors: &[[f32; 2]],
    score_threshold: f32,
    max_hands: usize,
) -> Vec<PalmRow> {
    let n = anchors.len().min(NUM_ANCHORS);
    let mut rows = Vec::new();
    for i in 0..n {
        if i * 18 + 18 > regressors.len() || i >= scores_raw.len() {
            break;
        }
        let score = sigmoid(scores_raw[i]);
        if score < score_threshold {
            continue;
        }
        let reg = &regressors[i * 18..i * 18 + 18];
        let a = anchors[i];
        let d = PALM_INPUT_SIZE as f32;
        rows.push(PalmRow {
            score,
            cx: reg[0] / d + a[0],
            cy: reg[1] / d + a[1],
            w: reg[2] / d,
            h: reg[3] / d,
            wrist: [reg[4] / d + a[0], reg[5] / d + a[1]],
            mcp: [reg[8] / d + a[0], reg[9] / d + a[1]],
        });
    }
    let mut rows = weighted_nms(rows, NMS_IOU_THRESHOLD);
    rows.truncate(max_hands);
    rows
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roi {
    pub cx: f32,
    pub cy: f32,
    pub side: f32,
    pub angle_deg: f32,
}

/// Hand ROI for the landmark model in source pixels.
pub fn palm_roi(center: [f32; 2], width_px: f32, wrist: [f32; 2], mcp: [f32; 2]) -> Roi {
    let dx = mcp[0] - wrist[0];
    let dy = mcp[1] - wrist[1];
    let norm = (dx * dx + dy * dy).sqrt();
    let unit = if norm > 0.0 {
        [dx / norm, dy / norm]
    } else {
        [0.0, -1.0]
    };
    Roi {
        cx: center[0] + ROI_SHIFT * width_px * unit[0],
        cy: center[1] + ROI_SHIFT * width_px * unit[1],
        side: ROI_SCALE * width_px,
        angle_deg: unit[1].atan2(unit[0]).to_degrees() + 90.0,
    }
}

/// Forward affine 2x3 mapping source pixels -> crop pixels (the same matrix
/// cv2.getRotationMatrix2D + shift builds in MediaPipe's ROI warp).
pub fn roi_matrix(roi: Roi, out_size: u32) -> [[f32; 3]; 2] {
    let out = out_size as f32;
    let s = out / roi.side.max(1e-6);
    let rad = roi.angle_deg.to_radians();
    let alpha = s * rad.cos();
    let beta = s * rad.sin();
    let (cx, cy) = (roi.cx, roi.cy);
    let mut m = [
        [alpha, beta, (1.0 - alpha) * cx - beta * cy],
        [-beta, alpha, beta * cx + (1.0 - alpha) * cy],
    ];
    m[0][2] += out / 2.0 - cx;
    m[1][2] += out / 2.0 - cy;
    m
}

/// Inverse of a 2x3 affine mapping (crop pixel -> source pixel).
pub fn invert_affine(m: [[f32; 3]; 2]) -> [[f32; 3]; 2] {
    let (a, b, c) = (m[0][0], m[0][1], m[0][2]);
    let (d, e, f) = (m[1][0], m[1][1], m[1][2]);
    let det = a * e - b * d;
    let inv = if det.abs() < 1e-12 { 1.0 } else { 1.0 / det };
    [
        [e * inv, -b * inv, (b * f - e * c) * inv],
        [-d * inv, a * inv, (d * c - a * f) * inv],
    ]
}

pub fn affine_apply(m: [[f32; 3]; 2], x: f32, y: f32) -> [f32; 2] {
    [
        m[0][0] * x + m[0][1] * y + m[0][2],
        m[1][0] * x + m[1][1] * y + m[1][2],
    ]
}

fn sample_rgb(src: &[f32], sw: u32, sh: u32, x: f32, y: f32) -> [f32; 3] {
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let ix = x0 as i32;
    let iy = y0 as i32;
    let get = |px: i32, py: i32| -> [f32; 3] {
        if px < 0 || py < 0 || px >= sw as i32 || py >= sh as i32 {
            [0.0, 0.0, 0.0]
        } else {
            let i = ((py as u32 * sw + px as u32) * 3) as usize;
            [src[i], src[i + 1], src[i + 2]]
        }
    };
    let p00 = get(ix, iy);
    let p10 = get(ix + 1, iy);
    let p01 = get(ix, iy + 1);
    let p11 = get(ix + 1, iy + 1);
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = p00[c] + (p10[c] - p00[c]) * fx;
        let bot = p01[c] + (p11[c] - p01[c]) * fx;
        out[c] = top + (bot - top) * fy;
    }
    out
}

/// Letterboxes a w x h RGB frame into a size x size NHWC tensor, centered.
/// Returns (tensor, scale, pad_x, pad_y).
pub fn letterbox(src: &[f32], w: u32, h: u32, size: u32) -> (Vec<f32>, f32, f32, f32) {
    let scale = size as f32 / w.max(h).max(1) as f32;
    let pad_x = (size as f32 - w as f32 * scale) / 2.0;
    let pad_y = (size as f32 - h as f32 * scale) / 2.0;
    let mut out = vec![0.0f32; (size * size * 3) as usize];
    for y in 0..size {
        for x in 0..size {
            let sx = (x as f32 - pad_x) / scale;
            let sy = (y as f32 - pad_y) / scale;
            let px = sample_rgb(src, w, h, sx, sy);
            let i = ((y * size + x) * 3) as usize;
            out[i..i + 3].copy_from_slice(&px);
        }
    }
    (out, scale, pad_x, pad_y)
}

/// Warps a rotated ROI from the source frame into an out_size square NHWC
/// tensor with zero border. Returns (crop, inverse_affine crop->source).
pub fn warp_roi(src: &[f32], w: u32, h: u32, roi: Roi, out_size: u32) -> (Vec<f32>, [[f32; 3]; 2]) {
    let inv = invert_affine(roi_matrix(roi, out_size));
    let mut out = vec![0.0f32; (out_size * out_size * 3) as usize];
    for y in 0..out_size {
        for x in 0..out_size {
            let p = affine_apply(inv, x as f32, y as f32);
            let px = sample_rgb(src, w, h, p[0], p[1]);
            let i = ((y * out_size + x) * 3) as usize;
            out[i..i + 3].copy_from_slice(&px);
        }
    }
    (out, inv)
}

pub struct HandPipeline {
    palm: RawModel,
    landmark: RawModel,
    anchors: Vec<[f32; 2]>,
}

pub fn load_hand_backend(
    palm_model_path: &Path,
    landmark_model_path: &Path,
    provider: OrtProvider,
) -> Result<Box<dyn InferenceBackend>, InferenceError> {
    let palm = load_raw(palm_model_path, provider)?;
    let landmark = load_raw(landmark_model_path, provider)?;
    Ok(Box::new(HandPipeline {
        palm,
        landmark,
        anchors: generate_palm_anchors(),
    }))
}

impl InferenceBackend for HandPipeline {
    fn infer(
        &mut self,
        _input_rgb_f32: &[f32],
        _width: u32,
        _height: u32,
    ) -> Result<MaskOutput, InferenceError> {
        Err(InferenceError::Run(
            "hand pipeline does not produce masks".into(),
        ))
    }

    fn infer_hand(
        &mut self,
        input_rgb_f32: &[f32],
        width: u32,
        height: u32,
        params: &HandInferParams,
    ) -> Result<Vec<TrackedSubject>, InferenceError> {
        if width == 0 || height == 0 || input_rgb_f32.len() != (width * height * 3) as usize {
            return Err(InferenceError::Run(format!(
                "expected {width}x{height} interleaved RGB f32 input, got {} floats",
                input_rgb_f32.len()
            )));
        }
        let (letter, scale, pad_x, pad_y) =
            letterbox(input_rgb_f32, width, height, PALM_INPUT_SIZE);
        let palm_out = self.palm.run(&letter, PALM_INPUT_SIZE, PALM_INPUT_SIZE)?;
        if palm_out.len() < 2 {
            return Err(InferenceError::Run(format!(
                "palm model returned {} outputs, expected 2",
                palm_out.len()
            )));
        }
        let reg = &palm_out[0].1;
        let scores = &palm_out[1].1;
        if reg.len() < NUM_ANCHORS * 18 || scores.len() < NUM_ANCHORS {
            return Err(InferenceError::Run(format!(
                "palm outputs too small: regressors {} scores {}",
                reg.len(),
                scores.len()
            )));
        }
        let max_hands = params.max_hands.clamp(1, 2) as usize;
        let rows = decode_palms(
            reg,
            scores,
            &self.anchors,
            params.min_palm_confidence,
            max_hands,
        );
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut hands = Vec::new();
        let unletter = |v: [f32; 2]| -> [f32; 2] {
            [
                (v[0] * PALM_INPUT_SIZE as f32 - pad_x) / scale,
                (v[1] * PALM_INPUT_SIZE as f32 - pad_y) / scale,
            ]
        };
        for row in rows {
            let center = unletter([row.cx, row.cy]);
            let wrist = unletter(row.wrist);
            let mcp = unletter(row.mcp);
            let width_px = row.w.max(row.h) * PALM_INPUT_SIZE as f32 / scale;
            if !(width_px > 0.0) {
                continue;
            }
            let roi = palm_roi(center, width_px, wrist, mcp);
            let (crop, inv) = warp_roi(input_rgb_f32, width, height, roi, HAND_INPUT_SIZE);
            let out = self.landmark.run(&crop, HAND_INPUT_SIZE, HAND_INPUT_SIZE)?;
            if out.len() < 3 {
                return Err(InferenceError::Run(format!(
                    "landmark model returned {} outputs, expected 4",
                    out.len()
                )));
            }
            let screen = &out[0].1;
            let presence = *out[1].1.first().unwrap_or(&0.0);
            let handedness = *out[2].1.first().unwrap_or(&0.5);
            if screen.len() < NUM_LANDMARKS * 3 || presence < params.min_hand_confidence {
                continue;
            }
            let mut landmarks = Vec::with_capacity(NUM_LANDMARKS);
            let z_scale = roi.side / HAND_INPUT_SIZE as f32;
            for i in 0..NUM_LANDMARKS {
                let x = screen[i * 3];
                let y = screen[i * 3 + 1];
                let z = screen[i * 3 + 2];
                let p = affine_apply(inv, x, y);
                landmarks.push(Landmark {
                    x: p[0] / width as f32,
                    y: p[1] / height as f32,
                    z: z * z_scale,
                    visibility: None,
                });
            }
            hands.push(TrackedSubject {
                kind: SubjectKind::Hand,
                confidence: presence,
                handedness: Some(if handedness > 0.5 {
                    Handedness::Left
                } else {
                    Handedness::Right
                }),
                landmarks,
            });
        }
        hands.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hands.truncate(max_hands);
        Ok(hands)
    }

    fn input_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palm_anchors_match_mediapipe_layout() {
        let a = generate_palm_anchors();
        assert_eq!(a.len(), NUM_ANCHORS);
        // First cell of the stride-8 layer, 2 repeated anchors.
        assert!((a[0][0] - 0.5 / 24.0).abs() < 1e-6);
        assert!((a[0][1] - 0.5 / 24.0).abs() < 1e-6);
        assert_eq!(a[0], a[1]);
        // After 24*24*2 anchors the stride-16 layer repeats 6 times.
        assert_eq!(a[0], a[1]);
        let idx = 24 * 24 * 2;
        assert_eq!(a[idx], a[idx + 5]);
    }

    fn row(score: f32, cx: f32, cy: f32) -> PalmRow {
        PalmRow {
            score,
            cx,
            cy,
            w: 0.2,
            h: 0.2,
            wrist: [cx - 0.05, cy + 0.1],
            mcp: [cx, cy - 0.05],
        }
    }

    #[test]
    fn weighted_nms_blends_overlaps_and_drops_low_score() {
        let rows = vec![row(0.9, 0.5, 0.5), row(0.6, 0.52, 0.5), row(0.8, 0.9, 0.9)];
        let out = weighted_nms(rows, 0.3);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].score, 0.9);
        let expected_x = (0.9 * 0.5 + 0.6 * 0.52) / 1.5;
        assert!((out[0].cx - expected_x).abs() < 1e-5);
        assert_eq!(out[1].cx, 0.9);
    }

    #[test]
    fn decode_palms_applies_sigmoid_and_anchor_offsets() {
        let anchors = generate_palm_anchors();
        let mut reg = vec![0.0f32; NUM_ANCHORS * 18];
        let mut scores = vec![-10.0f32; NUM_ANCHORS];
        // Anchor 0: strong score, center at anchor + 19.2/192 = +0.1.
        scores[0] = 0.0; // sigmoid 0.5
        reg[0] = 19.2;
        reg[1] = 0.0;
        reg[2] = 19.2;
        reg[3] = 19.2;
        reg[4] = 0.0;
        reg[5] = 0.0;
        reg[8] = 0.0;
        reg[9] = -19.2;
        let rows = decode_palms(&reg, &scores, &anchors, 0.5, 2);
        assert_eq!(rows.len(), 1);
        assert!((rows[0].score - 0.5).abs() < 1e-6);
        assert!((rows[0].cx - (anchors[0][0] + 0.1)).abs() < 1e-5);
        assert!((rows[0].w - 0.1).abs() < 1e-5);
        assert!((rows[0].cy - anchors[0][1]).abs() < 1e-5);
        // threshold above sigmoid(0)=0.5 drops it
        assert!(decode_palms(&reg, &scores, &anchors, 0.51, 2).is_empty());
    }

    #[test]
    fn letterbox_pads_and_preserves_aspect() {
        let src = vec![1.0f32; 4 * 2 * 3];
        let (out, scale, pad_x, pad_y) = letterbox(&src, 4, 2, 8);
        assert_eq!(out.len(), 8 * 8 * 3);
        assert!((scale - 2.0).abs() < 1e-6);
        assert!((pad_x - 0.0).abs() < 1e-6);
        assert!((pad_y - 2.0).abs() < 1e-6);
        // top row is padding (zero), middle rows are image (1)
        assert_eq!(out[0], 0.0);
        let mid = (4 * 8 + 4) * 3;
        assert_eq!(out[mid], 1.0);
    }

    #[test]
    fn warp_roi_inverse_maps_crop_pixels_to_source() {
        let roi = Roi {
            cx: 50.0,
            cy: 40.0,
            side: 20.0,
            angle_deg: 0.0,
        };
        let m = roi_matrix(roi, 224);
        let inv = invert_affine(m);
        // Source ROI center maps to crop center, and back.
        let crop_center = affine_apply(m, 50.0, 40.0);
        assert!((crop_center[0] - 112.0).abs() < 1e-3);
        assert!((crop_center[1] - 112.0).abs() < 1e-3);
        let back = affine_apply(inv, 112.0, 112.0);
        assert!((back[0] - 50.0).abs() < 1e-3);
        assert!((back[1] - 40.0).abs() < 1e-3);
        // Side 20 -> crop scale 224/20; one crop pixel = 20/224 source pixels.
        let p1 = affine_apply(inv, 113.0, 112.0);
        assert!((p1[0] - back[0] - 20.0 / 224.0).abs() < 1e-4);
    }

    #[test]
    fn palm_roi_shifts_toward_fingers_and_rotates() {
        // Wrist below center, MCP above -> "up" direction (0,-1).
        let roi = palm_roi([100.0, 100.0], 40.0, [100.0, 120.0], [100.0, 80.0]);
        assert!((roi.cy - 80.0).abs() < 1e-4);
        assert!((roi.cx - 100.0).abs() < 1e-4);
        assert!((roi.side - 104.0).abs() < 1e-4);
        assert!((roi.angle_deg - 0.0).abs() < 1e-4);
    }

    #[test]
    fn missing_model_files_return_model_load_error() {
        let err = load_hand_backend(
            Path::new("no_such_palm.onnx"),
            Path::new("no_such_landmark.onnx"),
            OrtProvider::Cpu,
        );
        assert!(matches!(err, Err(InferenceError::ModelLoad(_, _))));
    }
}
