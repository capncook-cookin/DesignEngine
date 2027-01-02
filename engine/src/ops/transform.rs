use bytemuck::{Pod, Zeroable};

use crate::error::CookError;
use crate::gpu::pass::FragmentPass;
use crate::gpu::pipeline::{BindGroupLayoutDesc, BindingDesc};
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::{ParamSchema, ParamSpec, ParamType, ParamValue};
use crate::graph::value::PortType;
use crate::graph::value::{ControlValue, Value};
use crate::ops::{color_value, float_param, input_texture, int_param, require_gpu};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TransformUniform {
    out_w: f32,
    out_h: f32,
    scale_x: f32,
    scale_y: f32,
    cos_r: f32,
    sin_r: f32,
    tx: f32,
    ty: f32,
    transparent_outside: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

pub fn spec() -> NodeSpec {
    NodeSpec {
        kind: "core.transform".into(),
        version: 1,
        display_name: "Transform".into(),
        inputs: vec![
            PortSpec {
                name: "image".into(),
                ty: PortType::Texture,
            },
            PortSpec {
                name: "move".into(),
                ty: PortType::Control,
            },
        ],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![
            float_param("translate_x", 0.0, -4096.0, 4096.0, 1.0),
            float_param("translate_y", 0.0, -4096.0, 4096.0, 1.0),
            float_param("rotate_deg", 0.0, -360.0, 360.0, 1.0),
            float_param("scale_x", 1.0, 0.01, 16.0, 0.05),
            float_param("scale_y", 1.0, 0.01, 16.0, 0.05),
            float_param("move_gain", 1.0, -4.0, 4.0, 0.05),
            int_param("width", 0, 0, 8192),
            int_param("height", 0, 0, 8192),
            ParamSpec {
                key: "fit".into(),
                label: "Fit".into(),
                ty: ParamType::Enum {
                    choices: vec!["stretch".into(), "contain".into(), "cover".into()],
                },
                default: ParamValue::Enum("stretch".into()),
            },
        ]),
        time_dependent: false,
        factory: |_| Box::new(TransformNode::default()),
    }
}

/// Pixel offset added by a Control Vec2 `move` input (center = no shift).
pub fn move_offset_px(move_value: [f32; 2], out_w: f32, out_h: f32, gain: f32) -> [f32; 2] {
    [
        (move_value[0] - 0.5) * out_w * gain,
        (move_value[1] - 0.5) * out_h * gain,
    ]
}

#[derive(Default)]
pub struct TransformNode {
    pass: Option<FragmentPass>,
    uniform: Option<wgpu::Buffer>,
}

impl Node for TransformNode {
    fn reset(&mut self) {}

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let src = input_texture(ctx.inputs, 0, "image")?.clone();
        let p = ctx.params;
        let get_f = |k: &str| p.float(k).map_err(|e| CookError::Error(format!("transform: {e}")));
        let get_i = |k: &str| p.int(k).map_err(|e| CookError::Error(format!("transform: {e}")));
        let out_w = match get_i("width")? {
            0 => src.handle.desc().width,
            w => w as u32,
        };
        let out_h = match get_i("height")? {
            0 => src.handle.desc().height,
            h => h as u32,
        };
        let move_gain = get_f("move_gain")? as f32;
        let move_offset = match ctx.inputs.get(1).and_then(|v| v.as_ref()) {
            None => [0.0f32; 2],
            Some(Value::Control(ControlValue::Vec2(v))) => [
                (v[0] - 0.5) * out_w as f32 * move_gain,
                (v[1] - 0.5) * out_h as f32 * move_gain,
            ],
            Some(Value::Control(other)) => {
                return Err(CookError::Error(format!(
                    "transform: move expects Control Vec2, got {other:?}"
                )))
            }
            Some(other) => {
                return Err(CookError::Error(format!(
                    "transform: move expects Control Vec2, got {:?}",
                    other.port_type()
                )))
            }
        };
        let tx = get_f("translate_x")? as f32 + move_offset[0];
        let ty = get_f("translate_y")? as f32 + move_offset[1];
        let rad = (get_f("rotate_deg")? as f32).to_radians();
        let src_w = src.handle.desc().width as f32;
        let src_h = src.handle.desc().height as f32;
        let fit = p
            .enum_str("fit")
            .map_err(|e| CookError::Error(format!("transform: {e}")))?;
        // `scale` in the shader divides sample UV (scale > 1 zooms in), so the
        // fit factor must be the source's on-screen extent relative to output.
        let fit_pixels = match fit.as_str() {
            "contain" => (out_w as f32 / src_w.max(1.0)).min(out_h as f32 / src_h.max(1.0)),
            "cover" => (out_w as f32 / src_w.max(1.0)).max(out_h as f32 / src_h.max(1.0)),
            _ => 0.0,
        };
        let (fit_sx, fit_sy) = if fit_pixels > 0.0 {
            (
                src_w * fit_pixels / out_w as f32,
                src_h * fit_pixels / out_h as f32,
            )
        } else {
            (1.0, 1.0)
        };
        let u = TransformUniform {
            out_w: out_w as f32,
            out_h: out_h as f32,
            scale_x: get_f("scale_x")? as f32 * fit_sx,
            scale_y: get_f("scale_y")? as f32 * fit_sy,
            cos_r: rad.cos(),
            sin_r: rad.sin(),
            tx,
            ty,
            transparent_outside: if fit == "contain" { 1.0 } else { 0.0 },
            pad0: 0.0,
            pad1: 0.0,
            pad2: 0.0,
        };
        let gpu = require_gpu(ctx)?;

        if self.pass.is_none() {
            let bgl_desc = BindGroupLayoutDesc::new(vec![
                BindingDesc::texture(0),
                BindingDesc::sampler(1),
                BindingDesc::uniform(2),
            ]);
            self.pass = Some(
                FragmentPass::builtin(
                    gpu.device(),
                    gpu.pipelines(),
                    "transform",
                    include_str!("../../shaders/transform.wgsl"),
                    bgl_desc,
                    wgpu::FilterMode::Linear,
                )
                .map_err(|e| CookError::Error(format!("transform shader: {e}")))?,
            );
        }
        if self.uniform.is_none() {
            self.uniform = Some(gpu.create_uniform_buffer(
                "transform uniform",
                bytemuck::bytes_of(&u),
            ));
        }
        gpu.write_uniform(self.uniform.as_ref().unwrap(), bytemuck::bytes_of(&u));

        let dst = gpu
            .create_render_target(out_w, out_h, wgpu::TextureFormat::Rgba8UnormSrgb)
            .map_err(|e| CookError::Error(format!("transform alloc: {e}")))?;
        let pipeline = {
            let pass = self.pass.as_mut().unwrap();
            pass.pipeline(gpu.device(), gpu.pipelines(), dst.desc().format, None)?
        };
        let src_view = src
            .handle
            .texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = {
            let pass = self.pass.as_ref().unwrap();
            gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("transform bind group"),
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
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.uniform.as_ref().unwrap(),
                            offset: 0,
                            size: None,
                        }),
                    },
                ],
            })
        };

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("transform encoder"),
            });
        gpu.run_fullscreen_to_texture(&mut encoder, &pipeline, &bind_group, &dst);
        gpu.submit_marked(encoder, &[&src.handle, &dst]);
        Ok(vec![color_value(dst, src.source_frame_id)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_offset_centers_on_half_and_scales_to_output() {
        assert_eq!(move_offset_px([0.5, 0.5], 1280.0, 720.0, 1.0), [0.0, 0.0]);
        assert_eq!(move_offset_px([1.0, 0.0], 1280.0, 720.0, 1.0), [640.0, -360.0]);
        assert_eq!(move_offset_px([0.75, 0.5], 100.0, 50.0, 2.0), [50.0, 0.0]);
    }
}
