use std::path::Path;

use bytemuck::{Pod, Zeroable};

use crate::error::CookError;
use crate::gpu::context::GpuContext;
use crate::gpu::pass::FragmentPass;
use crate::gpu::pipeline::{BindGroupLayoutDesc, BindingDesc};
use crate::gpu::texture::TextureHandle;
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::pairing::PairingState;
use crate::graph::param::{ParamSchema, ParamSpec, ParamType, ParamValue};
use crate::graph::value::{
    ColorSpace, PortType, SubjectKind, TextureRef, Tracks, TrackedSubject, Value,
};
use crate::inference::ort_backend::OrtProvider;
use crate::inference::{
    HandInferParams, InferenceBackend, InferenceWorker, WorkerOutput, load_hand_backend,
};
use crate::ops::{float_param, input_texture, int_param, source_restarted};
use crate::tracking::{HAND_CONNECTIONS, HAND_LANDMARK_COUNT};

/// Long side of the RGB frame read back for the two-stage hand pipeline.
const ANALYSIS_MAX_SIDE: u32 = 512;
const MAX_HANDS: usize = 2;
const MAX_POINTS: usize = MAX_HANDS * HAND_LANDMARK_COUNT;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OverlayUniform {
    resolution: [f32; 2],
    point_count: u32,
    bone_count: u32,
    /// 1.0 = sample the source image underneath; 0.0 = draw on pure black.
    show_source: f32,
    _pad: [u32; 3],
    points: [[f32; 4]; MAX_POINTS],
    bones: [[f32; 4]; MAX_POINTS],
}

#[derive(Clone)]
struct CompletedHands {
    preview: TextureRef,
    tracks: Tracks,
}

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.hand_tracking".into(),
        version: 1,
        display_name: "Hand Tracking".into(),
        inputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        outputs: vec![
            PortSpec {
                name: "preview".into(),
                ty: PortType::Texture,
            },
            PortSpec {
                name: "tracks".into(),
                ty: PortType::Tracks,
            },
        ],
        params: ParamSchema::new(vec![
            ParamSpec {
                key: "palm_model_path".into(),
                label: "Palm Model Path".into(),
                ty: ParamType::Str,
                default: ParamValue::Str(String::new()),
            },
            ParamSpec {
                key: "landmark_model_path".into(),
                label: "Landmark Model Path".into(),
                ty: ParamType::Str,
                default: ParamValue::Str(String::new()),
            },
            int_param("max_hands", 2, 1, 2),
            float_param("min_palm_confidence", 0.5, 0.0, 1.0, 0.01),
            float_param("min_hand_confidence", 0.5, 0.0, 1.0, 0.01),
        ]),
        time_dependent: true,
        factory: |_| Box::new(HandTrackingNode::default()),
    }
}

pub struct HandTrackingNode {
    worker: Option<InferenceWorker>,
    custom_backend: bool,
    loaded_paths: Option<(String, String)>,
    model_failed: Option<(String, String, String)>,
    pairing: PairingState<TextureHandle, CompletedHands>,
    last_source_dims: Option<(u32, u32)>,
    last_source_sid: Option<u64>,
    submitted_in_flight: Option<u64>,
    in_flight_age: u32,
    last_failed_job: Option<u64>,
    last_error: Option<String>,
    resize_pass: Option<FragmentPass>,
    overlay_pass: Option<FragmentPass>,
}

impl Default for HandTrackingNode {
    fn default() -> Self {
        Self::new()
    }
}

impl HandTrackingNode {
    pub fn new() -> Self {
        Self {
            worker: None,
            custom_backend: false,
            loaded_paths: None,
            model_failed: None,
            pairing: PairingState::new(),
            last_source_dims: None,
            last_source_sid: None,
            submitted_in_flight: None,
            in_flight_age: 0,
            last_failed_job: None,
            last_error: None,
            resize_pass: None,
            overlay_pass: None,
        }
    }

    /// Test constructor: injected backend implementing `infer_hand`.
    pub fn with_backend(backend: Box<dyn InferenceBackend>) -> Self {
        let mut n = Self::new();
        n.worker = Some(InferenceWorker::spawn(backend));
        n.custom_backend = true;
        n
    }

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    pub fn completed_source_frame_id(&self) -> Option<u64> {
        self.pairing.completed().map(|(id, _)| id)
    }

    pub fn pinned_len(&self) -> usize {
        self.pairing.pinned_len()
    }

    fn clear_state(&mut self) {
        self.pairing.clear();
        self.last_source_dims = None;
        self.last_source_sid = None;
        self.submitted_in_flight = None;
        self.in_flight_age = 0;
        self.last_failed_job = None;
        self.last_error = None;
    }

    fn ensure_resize_pass(&mut self, gpu: &GpuContext) -> Result<(), CookError> {
        if self.resize_pass.is_none() {
            let pass = FragmentPass::builtin(
                gpu.device(),
                gpu.pipelines(),
                "resize",
                include_str!("../../shaders/resize.wgsl"),
                BindGroupLayoutDesc::new(vec![
                    BindingDesc::texture(0),
                    BindingDesc::sampler(1),
                ]),
                wgpu::FilterMode::Linear,
            )
            .map_err(|e| CookError::Error(format!("hand_tracking resize pass: {e}")))?;
            self.resize_pass = Some(pass);
        }
        Ok(())
    }

    fn ensure_overlay_pass(&mut self, gpu: &GpuContext) -> Result<(), CookError> {
        if self.overlay_pass.is_none() {
            let pass = FragmentPass::builtin(
                gpu.device(),
                gpu.pipelines(),
                "landmarks",
                include_str!("../../shaders/landmarks.wgsl"),
                BindGroupLayoutDesc::new(vec![
                    BindingDesc::texture(0),
                    BindingDesc::sampler(1),
                    BindingDesc::uniform(2),
                ]),
                wgpu::FilterMode::Linear,
            )
            .map_err(|e| CookError::Error(format!("hand_tracking overlay pass: {e}")))?;
            self.overlay_pass = Some(pass);
        }
        Ok(())
    }

    /// GPU-resizes the pinned source to at most ANALYSIS_MAX_SIDE on the long
    /// side (aspect preserved) and reads it back as RGB f32 in [0,1].
    fn prepare_inference_input(
        &mut self,
        gpu: &GpuContext,
        src: &TextureHandle,
    ) -> Result<(Vec<f32>, u32, u32), CookError> {
        let sw = src.desc().width.max(1);
        let sh = src.desc().height.max(1);
        let long = sw.max(sh);
        let (rw, rh) = if long > ANALYSIS_MAX_SIDE {
            let s = ANALYSIS_MAX_SIDE as f32 / long as f32;
            (
                ((sw as f32 * s).round() as u32).max(1),
                ((sh as f32 * s).round() as u32).max(1),
            )
        } else {
            (sw, sh)
        };
        self.ensure_resize_pass(gpu)?;
        let dst = gpu
            .create_render_target(rw, rh, wgpu::TextureFormat::Rgba8UnormSrgb)
            .map_err(|e| CookError::Error(format!("hand_tracking resize target: {e}")))?;
        let pipeline = {
            let pass = self.resize_pass.as_mut().unwrap();
            pass.pipeline(
                gpu.device(),
                gpu.pipelines(),
                wgpu::TextureFormat::Rgba8UnormSrgb,
                None,
            )?
        };
        let pass = self.resize_pass.as_ref().unwrap();
        let src_view = src
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hand_tracking resize bg"),
            layout: &pass.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&pass.sampler),
                },
            ],
        });
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hand_tracking resize encoder"),
            });
        gpu.run_fullscreen_to_texture(&mut encoder, &pipeline, &bg, &dst);
        gpu.submit_marked(encoder, &[src, &dst]);
        let bytes = gpu
            .readback_rgba8(&dst)
            .map_err(|e| CookError::Error(format!("hand_tracking readback: {e}")))?;
        let mut rgb = Vec::with_capacity((rw * rh * 3) as usize);
        for px in bytes.chunks_exact(4) {
            rgb.push(px[0] as f32 / 255.0);
            rgb.push(px[1] as f32 / 255.0);
            rgb.push(px[2] as f32 / 255.0);
        }
        Ok((rgb, rw, rh))
    }

    /// Renders landmarks/bones over the source image (`black = false`) or on
    /// pure black (`black = true`). Returns `None` when there are no hands and
    /// `render_when_empty` is false.
    fn render_overlay(
        &mut self,
        gpu: &GpuContext,
        source: &TextureHandle,
        hands: &[TrackedSubject],
        black: bool,
        render_when_empty: bool,
    ) -> Result<Option<TextureHandle>, CookError> {
        let sw = source.desc().width;
        let sh = source.desc().height;
        let mut u = OverlayUniform {
            resolution: [sw as f32, sh as f32],
            point_count: 0,
            bone_count: 0,
            show_source: if black { 0.0 } else { 1.0 },
            _pad: [0; 3],
            points: [[0.0; 4]; MAX_POINTS],
            bones: [[0.0; 4]; MAX_POINTS],
        };
        let mut drawn_hands = 0usize;
        for hand in hands
            .iter()
            .filter(|h| h.kind == SubjectKind::Hand)
            .take(MAX_HANDS)
        {
            if hand.landmarks.len() < HAND_LANDMARK_COUNT {
                continue;
            }
            let base = drawn_hands * HAND_LANDMARK_COUNT;
            for i in 0..HAND_LANDMARK_COUNT {
                let lm = hand.landmarks[i];
                u.points[base + i] = [lm.x, lm.y, 0.0, 0.0];
            }
            for (bi, &(a, b)) in HAND_CONNECTIONS.iter().enumerate() {
                let la = hand.landmarks[a];
                let lb = hand.landmarks[b];
                u.bones[base + bi] = [la.x, la.y, lb.x, lb.y];
            }
            drawn_hands += 1;
        }
        if drawn_hands == 0 && !render_when_empty {
            return Ok(None);
        }
        u.point_count = (drawn_hands * HAND_LANDMARK_COUNT) as u32;
        u.bone_count = (drawn_hands * HAND_CONNECTIONS.len()) as u32;
        self.ensure_overlay_pass(gpu)?;
        let preview = gpu
            .create_render_target(sw, sh, wgpu::TextureFormat::Rgba8UnormSrgb)
            .map_err(|e| CookError::Error(format!("hand_tracking preview target: {e}")))?;
        let pipeline = {
            let pass = self.overlay_pass.as_mut().unwrap();
            pass.pipeline(
                gpu.device(),
                gpu.pipelines(),
                wgpu::TextureFormat::Rgba8UnormSrgb,
                None,
            )?
        };
        let uniform = gpu.create_uniform_buffer("landmarks", bytemuck::bytes_of(&u));
        gpu.write_uniform(&uniform, bytemuck::bytes_of(&u));
        let pass = self.overlay_pass.as_ref().unwrap();
        let source_view = source
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hand_tracking overlay bg"),
            layout: &pass.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&pass.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hand_tracking overlay encoder"),
            });
        gpu.run_fullscreen_to_texture(&mut encoder, &pipeline, &bg, &preview);
        gpu.submit_marked(encoder, &[source, &preview]);
        Ok(Some(preview))
    }

    /// Builds the preview (source + skeleton overlay) and Tracks for a result.
    fn handle_hands_result(
        &mut self,
        gpu: &GpuContext,
        id: u64,
        hands: Vec<TrackedSubject>,
    ) -> Result<bool, CookError> {
        if self.pairing.in_flight_id() != Some(id) {
            return Ok(false);
        }
        let source = self
            .pairing
            .in_flight_value()
            .cloned()
            .ok_or_else(|| CookError::Error("hand_tracking: missing pinned source".into()))?;
        let preview_handle = match self.render_overlay(gpu, &source, &hands, false, false)? {
            Some(handle) => handle,
            None => source.clone(),
        };

        let mut subjects: Vec<TrackedSubject> = hands
            .into_iter()
            .filter(|h| h.kind == SubjectKind::Hand)
            .collect();
        subjects.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        subjects.truncate(MAX_HANDS);
        let completed = CompletedHands {
            preview: TextureRef {
                handle: preview_handle,
                source_frame_id: Some(id),
                color_space: ColorSpace::Srgb,
            },
            tracks: Tracks {
                source_frame_id: id,
                subjects,
            },
        };
        let matched = self.pairing.complete(id, completed);
        if matched {
            self.submitted_in_flight = None;
        }
        Ok(matched)
    }
}

impl Node for HandTrackingNode {
    fn reset(&mut self) {
        self.clear_state();
        if !self.custom_backend {
            self.worker = None;
            self.loaded_paths = None;
            self.model_failed = None;
        }
    }

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let input = input_texture(ctx.inputs, 0, "image")?.clone();
        let src_w = input.handle.desc().width;
        let src_h = input.handle.desc().height;
        let sid = input.source_frame_id.unwrap_or(ctx.frame.frame_id);

        let palm_path = ctx
            .params
            .str("palm_model_path")
            .map_err(|e| CookError::Error(format!("core.hand_tracking: {e}")))?;
        let landmark_path = ctx
            .params
            .str("landmark_model_path")
            .map_err(|e| CookError::Error(format!("core.hand_tracking: {e}")))?;
        let infer_params = HandInferParams {
            max_hands: ctx
                .params
                .int("max_hands")
                .map_err(|e| CookError::Error(format!("core.hand_tracking: {e}")))?
                .clamp(1, 2) as u32,
            min_palm_confidence: ctx
                .params
                .float("min_palm_confidence")
                .map_err(|e| CookError::Error(format!("core.hand_tracking: {e}")))?
                as f32,
            min_hand_confidence: ctx
                .params
                .float("min_hand_confidence")
                .map_err(|e| CookError::Error(format!("core.hand_tracking: {e}")))?
                as f32,
        };

        if !self.custom_backend {
            if palm_path.trim().is_empty() {
                return Err(CookError::Error(
                    "core.hand_tracking: palm_model_path is empty".into(),
                ));
            }
            if landmark_path.trim().is_empty() {
                return Err(CookError::Error(
                    "core.hand_tracking: landmark_model_path is empty".into(),
                ));
            }
            let key = (palm_path.clone(), landmark_path.clone());
            if self.loaded_paths.as_ref() != Some(&key) || self.worker.is_none() {
                self.clear_state();
                if let Some((fp, fl, msg)) = self.model_failed.clone() {
                    if fp == palm_path && fl == landmark_path {
                        return Err(CookError::Error(msg));
                    }
                }
                match load_hand_backend(
                    Path::new(&palm_path),
                    Path::new(&landmark_path),
                    OrtProvider::DirectMl,
                ) {
                    Ok(backend) => {
                        self.worker = Some(InferenceWorker::spawn(backend));
                        self.loaded_paths = Some(key);
                        self.model_failed = None;
                    }
                    Err(e) => {
                        let msg = format!("core.hand_tracking: {e}");
                        self.model_failed =
                            Some((palm_path.clone(), landmark_path.clone(), msg.clone()));
                        return Err(CookError::Error(msg));
                    }
                }
            }
        } else if self.worker.is_none() {
            return Err(CookError::Error(
                "core.hand_tracking: backend missing".into(),
            ));
        }

        let dims_changed = self.last_source_dims != Some((src_w, src_h));
        let restart = source_restarted(self.last_source_sid, input.source_frame_id);
        if dims_changed || restart {
            self.pairing.clear();
            self.submitted_in_flight = None;
            self.in_flight_age = 0;
            self.last_failed_job = None;
            self.last_source_dims = Some((src_w, src_h));
        }
        if input.source_frame_id.is_some() {
            self.last_source_sid = input.source_frame_id;
        }

        let gpu: &GpuContext = ctx
            .gpu
            .as_deref()
            .ok_or_else(|| CookError::Error("GPU context unavailable".into()))?;

        let mut results = Vec::new();
        if let Some(worker) = self.worker.as_ref() {
            while let Some(res) = worker.try_recv_output() {
                let failed_id = worker.take_failed_id();
                results.push((res, failed_id));
            }
        }
        for (res, failed_id) in results {
            match res {
                Ok((id, WorkerOutput::Tracks(hands))) => {
                    match self.handle_hands_result(gpu, id, hands) {
                        Ok(_) => {
                            self.last_error = None;
                            self.last_failed_job = None;
                            self.in_flight_age = 0;
                        }
                        Err(e) => {
                            if self.pairing.in_flight_id() == Some(id) {
                                self.pairing.abort_in_flight();
                                self.submitted_in_flight = None;
                            }
                            self.in_flight_age = 0;
                            self.last_failed_job = Some(id);
                            self.last_error = Some(e.to_string());
                            return Err(e);
                        }
                    }
                }
                Ok((_, WorkerOutput::Mask(_))) => {
                    return Err(CookError::Error(
                        "core.hand_tracking: unexpected mask result from worker".into(),
                    ));
                }
                Err(e) => {
                    let fid = failed_id.or(self.pairing.in_flight_id());
                    if let Some(fid_v) = fid {
                        if self.pairing.in_flight_id() == Some(fid_v) {
                            self.pairing.abort_in_flight();
                            self.submitted_in_flight = None;
                        }
                        self.last_failed_job = Some(fid_v);
                    }
                    self.in_flight_age = 0;
                    let msg = format!("hand tracking inference failed: {e}");
                    self.last_error = Some(msg.clone());
                    return Err(CookError::Error(msg));
                }
            }
        }

        if let (Some(inf), Some(sub)) = (self.pairing.in_flight_id(), self.submitted_in_flight) {
            if inf == sub {
                self.in_flight_age += 1;
                if self.in_flight_age > 60 {
                    self.pairing.abort_in_flight();
                    self.submitted_in_flight = None;
                    self.in_flight_age = 0;
                    self.last_failed_job = Some(inf);
                    self.last_error = Some("hand tracking inference stalled".into());
                }
            } else {
                self.in_flight_age = 0;
            }
        }

        self.pairing.offer(sid, input.handle.clone());
        if let Some(jid) = self.pairing.begin_job() {
            if self.submitted_in_flight != Some(jid) && self.last_failed_job != Some(jid) {
                let pinned = self
                    .pairing
                    .in_flight_value()
                    .cloned()
                    .ok_or_else(|| CookError::Error("hand_tracking: missing pinned source".into()))?;
                let (rgb, rw, rh) = self.prepare_inference_input(gpu, &pinned)?;
                if let Some(worker) = self.worker.as_ref() {
                    worker.submit_latest_hand(jid, rgb, rw, rh, infer_params);
                    self.submitted_in_flight = Some(jid);
                }
            }
        }

        if let Some((_, done)) = self.pairing.completed() {
            return Ok(vec![
                Value::Texture(done.preview.clone()),
                Value::Tracks(done.tracks.clone()),
            ]);
        }
        Err(CookError::NotReady)
    }

    fn preview_layer(
        &mut self,
        gpu: &GpuContext,
        layer: &str,
        outputs: &[Value],
    ) -> Result<Option<TextureRef>, CookError> {
        if layer != "tracks" {
            return Ok(None);
        }
        let Some(Value::Tracks(tracks)) = outputs.get(1) else {
            return Err(CookError::Error(
                "core.hand_tracking: missing tracks output for preview".into(),
            ));
        };
        let Some(Value::Texture(preview)) = outputs.get(0) else {
            return Err(CookError::Error(
                "core.hand_tracking: missing preview output for preview".into(),
            ));
        };
        let handle = self
            .render_overlay(gpu, &preview.handle, &tracks.subjects, true, true)?
            .ok_or_else(|| {
                CookError::Error("core.hand_tracking: tracks layer not rendered".into())
            })?;
        Ok(Some(TextureRef {
            handle,
            source_frame_id: Some(tracks.source_frame_id),
            color_space: ColorSpace::Srgb,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::texture::TextureDesc;
    use crate::graph::value::{Handedness, Landmark};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    struct FakeHandBackend {
        hands: Mutex<Vec<TrackedSubject>>,
    }

    impl FakeHandBackend {
        fn new(hands: Vec<TrackedSubject>) -> Self {
            Self {
                hands: Mutex::new(hands),
            }
        }
    }

    impl InferenceBackend for FakeHandBackend {
        fn infer(
            &mut self,
            _input_rgb_f32: &[f32],
            _width: u32,
            _height: u32,
        ) -> Result<crate::inference::MaskOutput, crate::error::InferenceError> {
            Err(crate::error::InferenceError::Run("no mask".into()))
        }

        fn infer_hand(
            &mut self,
            _input_rgb_f32: &[f32],
            _width: u32,
            _height: u32,
            _params: &HandInferParams,
        ) -> Result<Vec<TrackedSubject>, crate::error::InferenceError> {
            Ok(self.hands.lock().unwrap().clone())
        }
    }

    fn hand_fixture(offset: f32) -> TrackedSubject {
        TrackedSubject {
            kind: SubjectKind::Hand,
            confidence: 0.9,
            handedness: Some(Handedness::Right),
            landmarks: (0..21)
                .map(|i| Landmark {
                    x: offset + i as f32 * 0.005,
                    y: 0.3 + i as f32 * 0.01,
                    z: 0.0,
                    visibility: None,
                })
                .collect(),
        }
    }

    fn params(node: &HandTrackingNode) -> crate::graph::param::ParamValues {
        let _ = node;
        crate::graph::param::ParamValues::from_overrides(
            &spec().params,
            &std::collections::BTreeMap::new(),
        )
        .unwrap()
    }

    fn frame(id: u64) -> crate::graph::node::FrameContext {
        crate::graph::node::FrameContext {
            frame_id: id,
            presentation_time_sec: id as f64 / 60.0,
            delta_sec: 1.0 / 60.0,
        }
    }

    fn upload_source(gpu: &GpuContext, w: u32, h: u32, sid: Option<u64>) -> Value {
        let desc = TextureDesc {
            width: w,
            height: h,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            mip_levels: 1,
            sample_count: 1,
        };
        let data = vec![128u8; (w * h * 4) as usize];
        let handle = gpu.upload_rgba8(desc, &data).unwrap();
        Value::Texture(TextureRef {
            handle,
            source_frame_id: sid,
            color_space: ColorSpace::Srgb,
        })
    }

    fn cook_once(
        node: &mut HandTrackingNode,
        gpu: &mut GpuContext,
        input: &Value,
        params: &crate::graph::param::ParamValues,
        f: &crate::graph::node::FrameContext,
    ) -> Result<Outputs, CookError> {
        let inputs = vec![Some(input.clone())];
        let mut ctx = NodeCookCtx {
            frame: f,
            inputs: &inputs,
            params,
            gpu: Some(gpu),
            sink: None,
            capture_triggered: false,
        };
        node.cook(&mut ctx)
    }

    fn poll_until_ok(
        node: &mut HandTrackingNode,
        gpu: &mut GpuContext,
        input: &Value,
        params: &crate::graph::param::ParamValues,
    ) -> Outputs {
        let deadline = Instant::now() + Duration::from_secs(5);
        let f = frame(1);
        loop {
            match cook_once(node, gpu, input, params, &f) {
                Ok(o) => return o,
                Err(CookError::NotReady) => {
                    assert!(Instant::now() < deadline, "timed out waiting for hand result");
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("unexpected cook error: {e}"),
            }
        }
    }

    #[test]
    fn pairing_emits_matched_preview_and_tracks() {
        let Some(mut gpu) = common_gpu_or_skip() else { return };
        let backend = FakeHandBackend::new(vec![hand_fixture(0.25)]);
        let mut node = HandTrackingNode::with_backend(Box::new(backend));
        let p = params(&node);
        let input = upload_source(&gpu, 160, 120, Some(7));
        let f = frame(1);
        assert!(matches!(
            cook_once(&mut node, &mut gpu, &input, &p, &f),
            Err(CookError::NotReady)
        ));
        let out = poll_until_ok(&mut node, &mut gpu, &input, &p);
        assert_eq!(out.len(), 2);
        match (&out[0], &out[1]) {
            (Value::Texture(preview), Value::Tracks(tracks)) => {
                assert_eq!(preview.source_frame_id, Some(7));
                assert_eq!(preview.handle.desc().width, 160);
                assert_eq!(preview.handle.desc().height, 120);
                assert_eq!(tracks.source_frame_id, 7);
                assert_eq!(tracks.subjects.len(), 1);
                assert_eq!(tracks.subjects[0].landmarks.len(), 21);
            }
            other => panic!("unexpected outputs: {other:?}"),
        }
    }

    #[test]
    fn no_hand_emits_empty_tracks_and_passthrough_preview() {
        let Some(mut gpu) = common_gpu_or_skip() else { return };
        let mut node = HandTrackingNode::with_backend(Box::new(FakeHandBackend::new(vec![])));
        let p = params(&node);
        let input = upload_source(&gpu, 96, 64, Some(3));
        let f = frame(1);
        assert!(matches!(
            cook_once(&mut node, &mut gpu, &input, &p, &f),
            Err(CookError::NotReady)
        ));
        let out = poll_until_ok(&mut node, &mut gpu, &input, &p);
        match (&out[0], &out[1]) {
            (Value::Texture(preview), Value::Tracks(tracks)) => {
                assert_eq!(preview.source_frame_id, Some(3));
                assert!(tracks.subjects.is_empty());
                assert_eq!(tracks.source_frame_id, 3);
            }
            other => panic!("unexpected outputs: {other:?}"),
        }
        assert_eq!(node.completed_source_frame_id(), Some(3));
    }

    #[test]
    fn source_restart_drops_previous_pairing_and_tracks_new_source() {
        let Some(mut gpu) = common_gpu_or_skip() else { return };
        let backend = FakeHandBackend::new(vec![hand_fixture(0.2)]);
        let mut node = HandTrackingNode::with_backend(Box::new(backend));
        let p = params(&node);
        let f = frame(1);
        let old = upload_source(&gpu, 64, 64, Some(5));
        assert!(matches!(
            cook_once(&mut node, &mut gpu, &old, &p, &f),
            Err(CookError::NotReady)
        ));
        poll_until_ok(&mut node, &mut gpu, &old, &p);
        assert_eq!(node.completed_source_frame_id(), Some(5));

        // New source restarts at id 1 (same dimensions).
        let new = upload_source(&gpu, 64, 64, Some(1));
        assert!(matches!(
            cook_once(&mut node, &mut gpu, &new, &p, &f),
            Err(CookError::NotReady)
        ));
        let out = poll_until_ok(&mut node, &mut gpu, &new, &p);
        match &out[1] {
            Value::Tracks(t) => assert_eq!(t.source_frame_id, 1),
            other => panic!("unexpected: {other:?}"),
        }
        assert_eq!(node.completed_source_frame_id(), Some(1));
    }

    #[test]
    fn tracks_preview_layer_renders_skeleton_on_black() {
        let Some(mut gpu) = common_gpu_or_skip() else { return };
        let backend = FakeHandBackend::new(vec![hand_fixture(0.25)]);
        let mut node = HandTrackingNode::with_backend(Box::new(backend));
        let p = params(&node);
        let input = upload_source(&gpu, 160, 120, Some(7));
        let f = frame(1);
        assert!(matches!(
            cook_once(&mut node, &mut gpu, &input, &p, &f),
            Err(CookError::NotReady)
        ));
        let out = poll_until_ok(&mut node, &mut gpu, &input, &p);
        let layer = node
            .preview_layer(&gpu, "tracks", &out)
            .unwrap()
            .expect("tracks layer exists");
        assert_eq!(layer.source_frame_id, Some(7));
        assert_eq!(layer.handle.desc().width, 160);
        assert_eq!(layer.handle.desc().height, 120);
        let px = gpu.readback_rgba8(&layer.handle).unwrap();
        let mut lit = 0usize;
        let mut black = 0usize;
        for p in px.chunks_exact(4) {
            if p[0] > 8 || p[1] > 8 || p[2] > 8 {
                lit += 1;
            } else if p[0] == 0 && p[1] == 0 && p[2] == 0 {
                black += 1;
            }
        }
        assert!(lit > 10, "expected drawn skeleton/points, lit={lit}");
        assert!(black > 100, "expected pure black background, black={black}");
        assert!(node.preview_layer(&gpu, "other", &out).unwrap().is_none());
    }

    #[test]
    fn tracks_preview_layer_is_black_without_hands() {
        let Some(mut gpu) = common_gpu_or_skip() else { return };
        let mut node = HandTrackingNode::with_backend(Box::new(FakeHandBackend::new(vec![])));
        let p = params(&node);
        let input = upload_source(&gpu, 64, 48, Some(4));
        let f = frame(1);
        assert!(matches!(
            cook_once(&mut node, &mut gpu, &input, &p, &f),
            Err(CookError::NotReady)
        ));
        let out = poll_until_ok(&mut node, &mut gpu, &input, &p);
        let layer = node
            .preview_layer(&gpu, "tracks", &out)
            .unwrap()
            .expect("tracks layer exists");
        assert_eq!(layer.handle.desc().width, 64);
        assert_eq!(layer.handle.desc().height, 48);
        let px = gpu.readback_rgba8(&layer.handle).unwrap();
        assert!(
            px.chunks_exact(4).all(|p| p[0] == 0 && p[1] == 0 && p[2] == 0),
            "no-hand tracks layer must be pure black"
        );
    }

    // Small local wrapper so this module's test can skip without GPU.
    fn common_gpu_or_skip() -> Option<GpuContext> {
        GpuContext::new_headless().ok()
    }
}
