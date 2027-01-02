use std::path::Path;

use bytemuck::{Pod, Zeroable};

use crate::error::{CookError, InferenceError};
use crate::gpu::context::GpuContext;
use crate::gpu::pass::FragmentPass;
use crate::gpu::pipeline::{BindGroupLayoutDesc, BindingDesc};
use crate::gpu::texture::{TextureDesc, TextureHandle};
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::pairing::PairingState;
use crate::graph::param::{ParamSchema, ParamSpec, ParamType, ParamValue, ParamValues};
use crate::graph::value::{ColorSpace, PortType, TextureRef, Value};
use crate::inference::ort_backend::{InputNorm, load_ort_backend_with_norm_and_size};
use crate::inference::{InferenceBackend, InferenceWorker, MaskOutput, OrtProvider};
use crate::ops::{float_param, input_texture};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RefineUniform {
    temporal_blend: f32,
    has_prev: f32,
    radius_uv_x: f32,
    radius_uv_y: f32,
    gate_on: f32,
    gate_step_x: f32,
    gate_step_y: f32,
    pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeconUniform {
    decontaminate: f32,
    texel_w: f32,
    texel_h: f32,
    pad: f32,
}

#[derive(Clone, Debug)]
struct CompletedTuple {
    foreground: TextureRef,
    matte: TextureRef,
    source: TextureRef,
}

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.matte".into(),
        version: 1,
        display_name: "Matte".into(),
        inputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        outputs: vec![
            PortSpec {
                name: "foreground".into(),
                ty: PortType::Texture,
            },
            PortSpec {
                name: "matte".into(),
                ty: PortType::Texture,
            },
            PortSpec {
                name: "source".into(),
                ty: PortType::Texture,
            },
        ],
        params: ParamSchema::new(vec![
            ParamSpec {
                key: "model_path".into(),
                label: "Model Path".into(),
                ty: ParamType::Str,
                default: ParamValue::Str(String::new()),
            },
            crate::ops::int_param("resolution", 512, 64, 1024),
            ParamSpec {
                key: "decontamination".into(),
                label: "Decontamination".into(),
                ty: ParamType::Bool,
                default: ParamValue::Bool(true),
            },
            float_param("temporal_blend", 0.25, 0.0, 1.0, 0.01),
            ParamSpec {
                key: "input_norm".into(),
                label: "Input Norm".into(),
                ty: ParamType::Enum {
                    choices: vec!["unit".into(), "pm1".into()],
                },
                default: ParamValue::Enum("unit".into()),
            },
            ParamSpec {
                key: "gate_model_path".into(),
                label: "Gate Model Path".into(),
                ty: ParamType::Str,
                default: ParamValue::Str(String::new()),
            },
            crate::ops::int_param("gate_resolution", 256, 64, 1024),
            ParamSpec {
                key: "gate_classes".into(),
                label: "Gate Classes".into(),
                ty: ParamType::Str,
                default: ParamValue::Str("1,2,3,4".into()),
            },
            crate::ops::int_param("gate_dilate", 2, 0, 16),
            crate::ops::int_param("gate_interval", 3, 1, 30),
            ParamSpec {
                key: "gate_auto_exposure".into(),
                label: "Gate Auto Exposure".into(),
                ty: ParamType::Bool,
                default: ParamValue::Bool(true),
            },
            float_param("gate_min_person", 0.005, 0.0, 1.0, 0.001),
            ParamSpec {
                key: "gate_input_norm".into(),
                label: "Gate Input Norm".into(),
                ty: ParamType::Enum {
                    choices: vec!["unit".into(), "pm1".into()],
                },
                default: ParamValue::Enum("unit".into()),
            },
        ]),
        time_dependent: true,
        factory: |_| Box::new(MatteNode::default()),
    }
}

pub struct MatteNode {
    worker: Option<InferenceWorker>,
    pairing: PairingState<TextureHandle, CompletedTuple>,
    last_source_dims: Option<(u32, u32)>,
    last_source_sid: Option<u64>,
    last_resolution: u32,
    submitted_in_flight: Option<u64>,
    resize_pass: Option<FragmentPass>,
    refine_pass: Option<FragmentPass>,
    decon_pass: Option<FragmentPass>,
    prev_matte: Option<TextureHandle>,
    dummy_prev: Option<TextureHandle>,
    last_error: Option<String>,
    custom_backend: bool,
    loaded_model_path: Option<String>,
    loaded_resolution: u32,
    loaded_input_size: Option<(u32, u32)>,
    model_failed: Option<(String, String)>,
    in_flight_age: u32,
    last_failed_job: Option<u64>,
    gate_worker: Option<InferenceWorker>,
    gate_loaded: Option<(String, u32, InputNorm)>,
    gate_failed: Option<(String, u32, InputNorm, String)>,
    gate_tex: Option<TextureHandle>,
    gate_dummy: Option<TextureHandle>,
    gate_submitted_sid: Option<u64>,
    gate_last_sid: Option<u64>,
    gate_low_streak: u32,
    gate_custom: bool,
}

impl Default for MatteNode {
    fn default() -> Self {
        Self::new()
    }
}

impl MatteNode {
    pub fn new() -> Self {
        Self {
            worker: None,
            pairing: PairingState::new(),
            last_source_dims: None,
            last_source_sid: None,
            last_resolution: 0,
            submitted_in_flight: None,
            resize_pass: None,
            refine_pass: None,
            decon_pass: None,
            prev_matte: None,
            dummy_prev: None,
            last_error: None,
            custom_backend: false,
            loaded_model_path: None,
            loaded_resolution: 0,
            loaded_input_size: None,
            model_failed: None,
            in_flight_age: 0,
            last_failed_job: None,
            gate_worker: None,
            gate_loaded: None,
            gate_failed: None,
            gate_tex: None,
            gate_dummy: None,
            gate_submitted_sid: None,
            gate_last_sid: None,
            gate_low_streak: 0,
            gate_custom: false,
        }
    }

    pub fn with_backend(backend: Box<dyn InferenceBackend>) -> Self {
        let mut n = Self::new();
        n.worker = Some(InferenceWorker::spawn(backend));
        n.custom_backend = true;
        n
    }

    /// Test constructor: custom matting backend plus custom gate (class-map)
    /// backend whose `infer` returns class IDs in `MaskOutput.data`.
    pub fn with_backends(
        backend: Box<dyn InferenceBackend>,
        gate_backend: Box<dyn InferenceBackend>,
    ) -> Self {
        let mut n = Self::new();
        n.worker = Some(InferenceWorker::spawn(backend));
        n.custom_backend = true;
        n.gate_worker = Some(InferenceWorker::spawn(gate_backend));
        n.gate_custom = true;
        n
    }

    pub fn in_flight_id(&self) -> Option<u64> {
        self.pairing.in_flight_id()
    }

    pub fn pinned_len(&self) -> usize {
        self.pairing.pinned_len()
    }

    pub fn completed_source_frame_id(&self) -> Option<u64> {
        self.pairing.completed().map(|(id, _)| id)
    }

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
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
            .map_err(|e| CookError::Error(format!("matte resize pass: {e}")))?;
            self.resize_pass = Some(pass);
        }
        Ok(())
    }

    fn ensure_refine_pass(&mut self, gpu: &GpuContext) -> Result<(), CookError> {
        if self.refine_pass.is_none() {
            let pass = FragmentPass::builtin(
                gpu.device(),
                gpu.pipelines(),
                "matte_refine",
                include_str!("../../shaders/matte_refine.wgsl"),
                BindGroupLayoutDesc::new(vec![
                    BindingDesc::texture(0),
                    BindingDesc::texture(1),
                    BindingDesc::sampler(2),
                    BindingDesc::uniform(3),
                    BindingDesc::texture(4),
                ]),
                wgpu::FilterMode::Linear,
            )
            .map_err(|e| CookError::Error(format!("matte refine pass: {e}")))?;
            self.refine_pass = Some(pass);
        }
        Ok(())
    }

    fn ensure_decon_pass(&mut self, gpu: &GpuContext) -> Result<(), CookError> {
        if self.decon_pass.is_none() {
            let pass = FragmentPass::builtin(
                gpu.device(),
                gpu.pipelines(),
                "decontaminate",
                include_str!("../../shaders/decontaminate.wgsl"),
                BindGroupLayoutDesc::new(vec![
                    BindingDesc::texture(0),
                    BindingDesc::texture(1),
                    BindingDesc::sampler(2),
                    BindingDesc::uniform(3),
                ]),
                wgpu::FilterMode::Linear,
            )
            .map_err(|e| CookError::Error(format!("matte decon pass: {e}")))?;
            self.decon_pass = Some(pass);
        }
        Ok(())
    }

    fn prepare_inference_input(
        &mut self,
        gpu: &GpuContext,
        src: &TextureHandle,
        resolution: u32,
    ) -> Result<Vec<f32>, CookError> {
        self.ensure_resize_pass(gpu)?;
        let dst = gpu
            .create_render_target(
                resolution,
                resolution,
                wgpu::TextureFormat::Rgba8UnormSrgb,
            )
            .map_err(|e| CookError::Error(format!("matte resize target: {e}")))?;

        let pass = self.resize_pass.as_mut().unwrap();
        let pipeline = pass.pipeline(
            gpu.device(),
            gpu.pipelines(),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            None,
        )?;
        let pass = self.resize_pass.as_ref().unwrap();
        let src_view = src
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matte resize bg"),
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
                label: Some("matte resize encoder"),
            });
        gpu.run_fullscreen_to_texture(&mut encoder, &pipeline, &bg, &dst);
        gpu.submit_marked(encoder, &[src, &dst]);

        let bytes = gpu
            .readback_rgba8(&dst)
            .map_err(|e| CookError::Error(format!("matte input readback: {e}")))?;
        let mut out = Vec::with_capacity((resolution * resolution * 3) as usize);
        for px in bytes.chunks_exact(4) {
            out.push(px[0] as f32 / 255.0);
            out.push(px[1] as f32 / 255.0);
            out.push(px[2] as f32 / 255.0);
        }
        Ok(out)
    }

    pub fn handle_mask_result(
        &mut self,
        gpu: &GpuContext,
        params: &ParamValues,
        id: u64,
        mask: &MaskOutput,
    ) -> Result<bool, CookError> {
        if self.pairing.in_flight_id() != Some(id) {
            return Ok(false);
        }
        let source = self
            .pairing
            .in_flight_value()
            .cloned()
            .ok_or_else(|| CookError::Error("matte: missing pinned source".into()))?;
        if mask.width == 0 || mask.height == 0 {
            return Err(CookError::Error("matte: empty mask".into()));
        }
        let temporal_blend = params
            .float("temporal_blend")
            .map_err(|e| CookError::Error(format!("matte: {e}")))? as f32;
        let decontamination = params
            .bool("decontamination")
            .map_err(|e| CookError::Error(format!("matte: {e}")))?;

        let src_w = source.desc().width;
        let src_h = source.desc().height;

        // Upload model mask as R8Unorm texture.
        let mask_bytes: Vec<u8> = mask
            .data
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        if mask_bytes.len() != (mask.width * mask.height) as usize {
            return Err(CookError::Error(format!(
                "matte: mask data len {} != {}x{}",
                mask_bytes.len(),
                mask.width,
                mask.height
            )));
        }
        let mask_tex = gpu
            .upload_r8(
                TextureDesc {
                    width: mask.width,
                    height: mask.height,
                    format: wgpu::TextureFormat::R8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST,
                    mip_levels: 1,
                    sample_count: 1,
                },
                &mask_bytes,
            )
            .map_err(|e| CookError::Error(format!("matte mask upload: {e}")))?;

        if self.dummy_prev.is_none() {
            let dummy = gpu
                .upload_r8(
                    TextureDesc {
                        width: 1,
                        height: 1,
                        format: wgpu::TextureFormat::R8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_SRC
                            | wgpu::TextureUsages::COPY_DST,
                        mip_levels: 1,
                        sample_count: 1,
                    },
                    &[0u8],
                )
                .map_err(|e| CookError::Error(format!("matte dummy prev: {e}")))?;
            self.dummy_prev = Some(dummy);
        }

        // Refine / upsample mask to source resolution.
        self.ensure_refine_pass(gpu)?;
        let refined = gpu
            .create_render_target(src_w, src_h, wgpu::TextureFormat::R8Unorm)
            .map_err(|e| CookError::Error(format!("matte refine target: {e}")))?;
        let has_prev = self.prev_matte.is_some();
        let prev_handle = self
            .prev_matte
            .clone()
            .unwrap_or_else(|| self.dummy_prev.clone().unwrap());
        if self.gate_dummy.is_none() {
            let dummy = gpu
                .upload_r8(
                    TextureDesc {
                        width: 1,
                        height: 1,
                        format: wgpu::TextureFormat::R8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_SRC
                            | wgpu::TextureUsages::COPY_DST,
                        mip_levels: 1,
                        sample_count: 1,
                    },
                    &[255u8],
                )
                .map_err(|e| CookError::Error(format!("matte gate dummy: {e}")))?;
            self.gate_dummy = Some(dummy);
        }
        let gate_handle = self
            .gate_tex
            .clone()
            .unwrap_or_else(|| self.gate_dummy.clone().unwrap());
        let gate_on = self.gate_tex.is_some();
        let gate_dilate = params
            .int("gate_dilate")
            .map_err(|e| CookError::Error(format!("matte: {e}")))?
            .max(0) as f32;
        let gate_step = if gate_on {
            gate_dilate / gate_handle.desc().width.max(1) as f32
        } else {
            0.0
        };
        let refine_uniform = RefineUniform {
            temporal_blend: temporal_blend.clamp(0.0, 1.0),
            has_prev: if has_prev { 1.0 } else { 0.0 },
            radius_uv_x: 0.5 / src_w.max(1) as f32,
            radius_uv_y: 0.5 / src_h.max(1) as f32,
            gate_on: if gate_on { 1.0 } else { 0.0 },
            gate_step_x: gate_step,
            gate_step_y: gate_step,
            pad: 0.0,
        };
        let refine_buf = gpu.create_uniform_buffer("matte refine", bytemuck::bytes_of(&refine_uniform));
        gpu.write_uniform(&refine_buf, bytemuck::bytes_of(&refine_uniform));
        let refine_pipeline = self.refine_pass.as_mut().unwrap().pipeline(
            gpu.device(),
            gpu.pipelines(),
            wgpu::TextureFormat::R8Unorm,
            None,
        )?;
        let pass = self.refine_pass.as_ref().unwrap();
        let mask_view = mask_tex
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let prev_view = prev_handle
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let gate_view = gate_handle
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let refine_bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matte refine bg"),
            layout: &pass.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&prev_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&pass.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: refine_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&gate_view),
                },
            ],
        });
        {
            let mut encoder = gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("matte refine encoder"),
                });
            gpu.run_fullscreen_to_texture(&mut encoder, &refine_pipeline, &refine_bg, &refined);
            gpu.submit_marked(encoder, &[&mask_tex, &prev_handle, &refined]);
        }

        // Decontaminate source against refined matte -> foreground.
        self.ensure_decon_pass(gpu)?;
        let foreground = gpu
            .create_render_target(src_w, src_h, wgpu::TextureFormat::Rgba8UnormSrgb)
            .map_err(|e| CookError::Error(format!("matte foreground target: {e}")))?;
        let decon_uniform = DeconUniform {
            decontaminate: if decontamination { 1.0 } else { 0.0 },
            texel_w: 1.0 / src_w.max(1) as f32,
            texel_h: 1.0 / src_h.max(1) as f32,
            pad: 0.0,
        };
        let decon_buf = gpu.create_uniform_buffer("matte decon", bytemuck::bytes_of(&decon_uniform));
        gpu.write_uniform(&decon_buf, bytemuck::bytes_of(&decon_uniform));
        let decon_pipeline = self.decon_pass.as_mut().unwrap().pipeline(
            gpu.device(),
            gpu.pipelines(),
            wgpu::TextureFormat::Rgba8UnormSrgb,
            None,
        )?;
        let pass = self.decon_pass.as_ref().unwrap();
        let src_view = source
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let refined_view = refined
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let decon_bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matte decon bg"),
            layout: &pass.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&refined_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&pass.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: decon_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut encoder = gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("matte decon encoder"),
                });
            gpu.run_fullscreen_to_texture(&mut encoder, &decon_pipeline, &decon_bg, &foreground);
            gpu.submit_marked(encoder, &[&source, &refined, &foreground]);
        }

        self.prev_matte = Some(refined.clone());
        let tuple = CompletedTuple {
            foreground: TextureRef {
                handle: foreground,
                source_frame_id: Some(id),
                color_space: ColorSpace::Srgb,
            },
            matte: TextureRef {
                handle: refined,
                source_frame_id: Some(id),
                color_space: ColorSpace::Srgb,
            },
            source: TextureRef {
                handle: source,
                source_frame_id: Some(id),
                color_space: ColorSpace::Srgb,
            },
        };
        let matched = self.pairing.complete(id, tuple);
        if matched {
            self.submitted_in_flight = None;
        }
        Ok(matched)
    }
}

struct ClassAsMaskBackend {
    inner: Box<dyn InferenceBackend>,
}

impl InferenceBackend for ClassAsMaskBackend {
    fn infer(
        &mut self,
        input_rgb_f32: &[f32],
        width: u32,
        height: u32,
    ) -> Result<MaskOutput, InferenceError> {
        let out = self.inner.infer_classes(input_rgb_f32, width, height)?;
        Ok(MaskOutput {
            width: out.width,
            height: out.height,
            data: out.classes.iter().map(|&c| c as f32).collect(),
        })
    }

    fn input_size(&self) -> Option<(u32, u32)> {
        self.inner.input_size()
    }
}

fn parse_class_list(raw: &str) -> Result<Vec<u8>, CookError> {
    let mut out = Vec::new();
    for part in raw.split(|c: char| c == ',' || c == ';' || c == ' ') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let v: u16 = t
            .parse()
            .map_err(|_| CookError::Error(format!("core.matte: invalid gate class id '{t}'")))?;
        if v > 255 {
            return Err(CookError::Error(format!(
                "core.matte: gate class id {v} out of range (0..=255)"
            )));
        }
        out.push(v as u8);
    }
    if out.is_empty() {
        return Err(CookError::Error(
            "core.matte: gate_classes is empty".into(),
        ));
    }
    Ok(out)
}

impl Node for MatteNode {
    fn reset(&mut self) {
        self.pairing.clear();
        self.prev_matte = None;
        self.submitted_in_flight = None;
        self.last_source_dims = None;
        self.last_source_sid = None;
        self.last_resolution = 0;
        self.in_flight_age = 0;
        self.last_failed_job = None;
        self.last_error = None;
        if !self.custom_backend {
            self.worker = None;
            self.loaded_model_path = None;
            self.loaded_resolution = 0;
            self.loaded_input_size = None;
            self.model_failed = None;
        }
        if !self.gate_custom {
            self.gate_worker = None;
            self.gate_loaded = None;
            self.gate_failed = None;
            self.gate_tex = None;
            self.gate_submitted_sid = None;
            self.gate_last_sid = None;
        }
    }

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let input = input_texture(ctx.inputs, 0, "image")?.clone();
        let src_w = input.handle.desc().width;
        let src_h = input.handle.desc().height;
        let sid = input.source_frame_id.unwrap_or(ctx.frame.frame_id);
        let model_path = ctx
            .params
            .str("model_path")
            .map_err(|e| CookError::Error(format!("matte: {e}")))?;
        let requested_resolution = ctx
            .params
            .int("resolution")
            .map_err(|e| CookError::Error(format!("matte: {e}")))?
            as u32;

        if !self.custom_backend {
            if model_path.trim().is_empty() {
                return Err(CookError::Error("core.matte: model_path is empty".into()));
            }
            let model_changed = self.loaded_model_path.as_deref() != Some(model_path.as_str());
            let res_changed = self.loaded_resolution != requested_resolution;
            if model_changed || res_changed {
                let prev_fail = self.model_failed.clone();
                self.reset();
                if model_changed {
                    if let Some((bad_path, msg)) = prev_fail {
                        if bad_path == model_path {
                            self.model_failed = Some((bad_path, msg.clone()));
                            return Err(CookError::Error(msg));
                        }
                    }
                }
                let norm = match ctx.params.str("input_norm").unwrap_or_default().as_str() {
                    "pm1" => InputNorm::Pm1,
                    _ => InputNorm::Unit,
                };
                // Pin dynamic input dims to the requested square size: DirectML
                // re-plans dynamic graphs every frame (~2-4x slower).
                match load_ort_backend_with_norm_and_size(
                    Path::new(&model_path),
                    OrtProvider::DirectMl,
                    norm,
                    Some(requested_resolution),
                ) {
                    Ok(backend) => {
                        self.loaded_input_size = backend.input_size();
                        self.worker = Some(InferenceWorker::spawn(backend));
                        self.loaded_model_path = Some(model_path.clone());
                        self.loaded_resolution = requested_resolution;
                        self.model_failed = None;
                    }
                    Err(e) => {
                        let msg = format!("core.matte: {e}");
                        self.model_failed = Some((model_path.clone(), msg.clone()));
                        return Err(CookError::Error(msg));
                    }
                }
            }
        } else if self.worker.is_none() {
            return Err(CookError::Error("core.matte: backend missing".into()));
        }
        let resolution = match self.loaded_input_size {
            Some((w, h)) if w == h && w > 0 => w,
            _ => requested_resolution,
        };

        let dims_changed = self.last_source_dims != Some((src_w, src_h))
            || self.last_resolution != resolution;
        let source_restart = crate::ops::source_restarted(self.last_source_sid, input.source_frame_id);
        if dims_changed || source_restart {
            if source_restart && !dims_changed {
                self.gate_tex = None;
                self.gate_last_sid = None;
                self.gate_low_streak = 0;
            }
            self.pairing.clear();
            self.prev_matte = None;
            self.submitted_in_flight = None;
            self.in_flight_age = 0;
            self.last_failed_job = None;
            self.last_source_dims = Some((src_w, src_h));
            self.last_resolution = resolution;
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
            while let Some(res) = worker.try_recv() {
                let failed_id = worker.take_failed_id();
                results.push((res, failed_id));
            }
        }
        for (res, failed_id) in results {
            match res {
                Ok((id, mask)) => match self.handle_mask_result(gpu, ctx.params, id, &mask) {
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
                },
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
                    let msg = format!("matte inference failed: {e}");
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
                    self.last_error = Some("matte inference stalled".into());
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
                    .ok_or_else(|| CookError::Error("matte: missing pinned source".into()))?;
                let inp = self.prepare_inference_input(gpu, &pinned, resolution)?;
                if let Some(worker) = self.worker.as_ref() {
                    worker.submit_latest(jid, inp, resolution, resolution);
                    self.submitted_in_flight = Some(jid);
                }
            }
        }

        // B2 gate: parsing model produces a person class mask, held across
        // frames and refreshed every `gate_interval` source frames.
        // Deliberate simplifications: auto-exposure is a global p99 gain and
        // the min-person guard keeps the previous gate for 3 refreshes; add
        // per-region exposure / confidence weighting when real footage needs it.
        let gate_path = ctx
            .params
            .str("gate_model_path")
            .map_err(|e| CookError::Error(format!("matte: {e}")))?;
        if self.gate_custom || !gate_path.trim().is_empty() {
            let gate_res = ctx
                .params
                .int("gate_resolution")
                .map_err(|e| CookError::Error(format!("matte: {e}")))?
                .max(1) as u32;
            let gate_classes = parse_class_list(
                &ctx.params
                    .str("gate_classes")
                    .map_err(|e| CookError::Error(format!("matte: {e}")))?,
            )?;
            let gate_interval = ctx
                .params
                .int("gate_interval")
                .map_err(|e| CookError::Error(format!("matte: {e}")))?
                .max(1) as u64;
            let gate_norm = match ctx
                .params
                .str("gate_input_norm")
                .unwrap_or_default()
                .as_str()
            {
                "pm1" => InputNorm::Pm1,
                _ => InputNorm::Unit,
            };
            let gate_auto_exposure = ctx
                .params
                .bool("gate_auto_exposure")
                .unwrap_or(true);
            let gate_min_person = ctx
                .params
                .float("gate_min_person")
                .unwrap_or(0.005) as f32;
            if !self.gate_custom {
                let key = (gate_path.clone(), gate_res, gate_norm);
                if self.gate_worker.is_none() || self.gate_loaded.as_ref() != Some(&key) {
                    if let Some((fp, fr, fnorm, msg)) = self.gate_failed.clone() {
                        if fp == gate_path && fr == gate_res && fnorm == gate_norm {
                            return Err(CookError::Error(msg));
                        }
                    }
                    match load_ort_backend_with_norm_and_size(
                        Path::new(&gate_path),
                        OrtProvider::DirectMl,
                        gate_norm,
                        Some(gate_res),
                    ) {
                        Ok(backend) => {
                            self.gate_worker = Some(InferenceWorker::spawn(Box::new(
                                ClassAsMaskBackend { inner: backend },
                            )));
                            self.gate_loaded = Some(key);
                            self.gate_failed = None;
                            self.gate_tex = None;
                            self.gate_submitted_sid = None;
                            self.gate_last_sid = None;
                            self.gate_low_streak = 0;
                        }
                        Err(e) => {
                            let msg = format!("core.matte gate model load: {e}");
                            self.gate_failed =
                                Some((gate_path.clone(), gate_res, gate_norm, msg.clone()));
                            return Err(CookError::Error(msg));
                        }
                    }
                }
            }
            let mut gate_results = Vec::new();
            if let Some(wk) = self.gate_worker.as_ref() {
                while let Some(r) = wk.try_recv() {
                    gate_results.push(r);
                }
            }
            for r in gate_results {
                self.gate_submitted_sid = None;
                match r {
                    Ok((_jid, mask)) => {
                        let n = (mask.width as usize) * (mask.height as usize);
                        if mask.width == 0 || mask.height == 0 || mask.data.len() < n {
                            return Err(CookError::Error(format!(
                                "core.matte gate: invalid class mask {}x{} len {}",
                                mask.width,
                                mask.height,
                                mask.data.len()
                            )));
                        }
                        let mut person_px = 0usize;
                        let bytes: Vec<u8> = mask.data[..n]
                            .iter()
                            .map(|&c| {
                                if gate_classes.contains(&(c.round().clamp(0.0, 255.0) as u8)) {
                                    person_px += 1;
                                    255u8
                                } else {
                                    0u8
                                }
                            })
                            .collect();
                        let fraction = person_px as f32 / n as f32;
                        if !gate_result_acceptable(
                            fraction,
                            gate_min_person,
                            self.gate_tex.is_some(),
                            &mut self.gate_low_streak,
                        ) {
                            continue;
                        }
                        let tex = gpu
                            .upload_r8(
                                TextureDesc {
                                    width: mask.width,
                                    height: mask.height,
                                    format: wgpu::TextureFormat::R8Unorm,
                                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                                        | wgpu::TextureUsages::COPY_SRC
                                        | wgpu::TextureUsages::COPY_DST,
                                    mip_levels: 1,
                                    sample_count: 1,
                                },
                                &bytes,
                            )
                            .map_err(|e| {
                                CookError::Error(format!("core.matte gate texture: {e}"))
                            })?;
                        self.gate_tex = Some(tex);
                    }
                    Err(e) => {
                        return Err(CookError::Error(format!(
                            "core.matte gate inference failed: {e}"
                        )));
                    }
                }
            }
            let due = self
                .gate_last_sid
                .map_or(true, |last| sid >= last.saturating_add(gate_interval));
            if self.gate_submitted_sid.is_none() && due && self.gate_worker.is_some() {
                let mut inp = self.prepare_inference_input(gpu, &input.handle, gate_res)?;
                if gate_auto_exposure {
                    normalize_gate_exposure(&mut inp);
                }
                if let Some(wk) = self.gate_worker.as_ref() {
                    wk.submit_latest(sid, inp, gate_res, gate_res);
                }
                self.gate_submitted_sid = Some(sid);
                self.gate_last_sid = Some(sid);
            }
        }

        if let Some((_, tuple)) = self.pairing.completed() {
            return Ok(vec![
                Value::Texture(tuple.foreground.clone()),
                Value::Texture(tuple.matte.clone()),
                Value::Texture(tuple.source.clone()),
            ]);
        }
        Err(CookError::NotReady)
    }

    fn preview_layer(
        &mut self,
        _gpu: &GpuContext,
        layer: &str,
        _outputs: &[Value],
    ) -> Result<Option<crate::graph::value::TextureRef>, CookError> {
        if layer != "gate" {
            return Ok(None);
        }
        Ok(self.gate_tex.clone().map(|handle| {
            crate::graph::value::TextureRef {
                handle,
                source_frame_id: self.last_source_sid,
                color_space: ColorSpace::Srgb,
            }
        }))
    }
}

/// Stretch the gate input so its 99th luminance percentile lands at 0.9.
/// Only brightens (gain clamped to 1..=8): the 256px parsing model classifies
/// dim frames as all-background, which would erase the person completely.
/// `data` is interleaved RGB floats in display space.
fn normalize_gate_exposure(data: &mut [f32]) {
    const TARGET_P99: f32 = 0.9;
    const MAX_GAIN: f32 = 8.0;
    let mut lumas: Vec<f32> = data
        .chunks_exact(3)
        .step_by(4)
        .map(|px| 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2])
        .collect();
    if lumas.is_empty() {
        return;
    }
    lumas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p99 = lumas[lumas.len().saturating_sub(1) * 99 / 100];
    if !(p99 > 0.0) {
        return;
    }
    let gain = (TARGET_P99 / p99).clamp(1.0, MAX_GAIN);
    if gain <= 1.0 {
        return;
    }
    for v in data.iter_mut() {
        *v = (*v * gain).clamp(0.0, 1.0);
    }
}

/// Guard against parser false negatives wiping out the person: while a valid
/// gate exists, reject person fractions below `min_person` for up to 3
/// refreshes (keeps the previous gate), then accept so a stale gate cannot
/// linger forever when the person actually leaves.
fn gate_result_acceptable(
    person_fraction: f32,
    min_person: f32,
    has_gate: bool,
    low_streak: &mut u32,
) -> bool {
    if person_fraction >= min_person || !has_gate || *low_streak >= 3 {
        *low_streak = 0;
        return true;
    }
    *low_streak += 1;
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_gate_exposure_brightens_dark_input() {
        let mut dark = vec![0.1f32; 64 * 64 * 3];
        normalize_gate_exposure(&mut dark);
        assert!((dark[0] - 0.8).abs() < 0.01, "got {}", dark[0]);
    }

    #[test]
    fn normalize_gate_exposure_stretches_bright_input_to_target() {
        let mut bright = vec![0.8f32; 64 * 64 * 3];
        normalize_gate_exposure(&mut bright);
        assert!((bright[0] - 0.9).abs() < 0.01, "got {}", bright[0]);
    }

    #[test]
    fn gate_guard_keeps_previous_gate_then_releases() {
        let mut streak = 0;
        // valid result resets
        assert!(gate_result_acceptable(0.3, 0.005, true, &mut streak));
        assert_eq!(streak, 0);
        // empty result with existing gate is rejected for 3 refreshes
        assert!(!gate_result_acceptable(0.0, 0.005, true, &mut streak));
        assert!(!gate_result_acceptable(0.0, 0.005, true, &mut streak));
        assert!(!gate_result_acceptable(0.0, 0.005, true, &mut streak));
        // 4th consecutive empty accepted so gate cannot go stale forever
        assert!(gate_result_acceptable(0.0, 0.005, true, &mut streak));
        assert_eq!(streak, 0);
        // no previous gate: accept empty immediately
        assert!(gate_result_acceptable(0.0, 0.005, false, &mut streak));
    }
}
