mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::gpu_or_skip;
use design_engine::error::CookError;
use design_engine::gpu::context::GpuContext;
use design_engine::gpu::texture::TextureDesc;
use design_engine::graph::document::{Document, NodeDoc, Wire};
use design_engine::graph::node::{FrameContext, Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use design_engine::graph::param::ParamSchema;
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::runtime::GraphRuntime;
use design_engine::graph::value::{ColorSpace, NodeId, PortType, TextureRef, Value};

struct PassThroughLayerNode;

impl Node for PassThroughLayerNode {
    fn reset(&mut self) {}

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let input = match ctx.inputs.first().and_then(|v| v.as_ref()) {
            Some(Value::Texture(t)) => t.clone(),
            _ => return Err(CookError::NotReady),
        };
        Ok(vec![Value::Texture(input)])
    }

    fn preview_layer(
        &mut self,
        _gpu: &GpuContext,
        layer: &str,
        outputs: &[Value],
    ) -> Result<Option<TextureRef>, CookError> {
        if layer != "internal" {
            return Ok(None);
        }
        match outputs.first() {
            Some(Value::Texture(t)) => Ok(Some(TextureRef {
                handle: t.handle.clone(),
                source_frame_id: Some(999),
                color_space: t.color_space,
            })),
            _ => Ok(None),
        }
    }
}

fn frame(id: u64) -> FrameContext {
    FrameContext {
        frame_id: id,
        presentation_time_sec: id as f64 / 60.0,
        delta_sec: 1.0 / 60.0,
    }
}

#[test]
fn runtime_preview_layer_returns_outputs_and_internal_layers() {
    let Some(gpu) = gpu_or_skip() else { return };
    let mut registry = NodeRegistry::new();
    registry
        .register(NodeSpec {
            kind: "test.src".into(),
            version: 1,
            display_name: "Src".into(),
            inputs: vec![],
            outputs: vec![PortSpec {
                name: "image".into(),
                ty: PortType::Texture,
            }],
            params: ParamSchema::new(vec![]),
            time_dependent: false,
            factory: |_| Box::new(PassThroughLayerNode),
        })
        .unwrap();
    registry
        .register(NodeSpec {
            kind: "test.layer".into(),
            version: 1,
            display_name: "Layer".into(),
            inputs: vec![PortSpec {
                name: "image".into(),
                ty: PortType::Texture,
            }],
            outputs: vec![PortSpec {
                name: "image".into(),
                ty: PortType::Texture,
            }],
            params: ParamSchema::new(vec![]),
            time_dependent: false,
            factory: |_| Box::new(PassThroughLayerNode),
        })
        .unwrap();

    // Source node needs a real texture: upload one and pass via a tiny image node? Use
    // the layer node directly with no wire by cooking from a custom source that holds
    // an uploaded texture would add code; instead wire test.src -> test.layer and make
    // test.src produce NotReady, so validate the layer node error path separately.
    // Simpler: wrap the GPU upload in a node below.
    struct UploadNode {
        tex: Option<design_engine::gpu::texture::TextureHandle>,
    }
    impl Node for UploadNode {
        fn reset(&mut self) {
            self.tex = None;
        }
        fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
            let gpu = ctx
                .gpu
                .as_deref()
                .ok_or_else(|| CookError::Error("no gpu".into()))?;
            if self.tex.is_none() {
                let desc = TextureDesc {
                    width: 8,
                    height: 8,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    mip_levels: 1,
                    sample_count: 1,
                };
                self.tex = Some(gpu.upload_rgba8(desc, &[200u8; 8 * 8 * 4]).unwrap());
            }
            Ok(vec![Value::Texture(TextureRef {
                handle: self.tex.clone().unwrap(),
                source_frame_id: Some(1),
                color_space: ColorSpace::Srgb,
            })])
        }
    }
    registry
        .register(NodeSpec {
            kind: "test.upload".into(),
            version: 1,
            display_name: "Upload".into(),
            inputs: vec![],
            outputs: vec![PortSpec {
                name: "image".into(),
                ty: PortType::Texture,
            }],
            params: ParamSchema::new(vec![]),
            time_dependent: false,
            factory: |_| Box::new(UploadNode { tex: None }),
        })
        .unwrap();

    let doc = Document {
        format_version: 1,
        nodes: vec![
            NodeDoc::new(NodeId(1), "test.upload".into(), "Upload".into(), [0.0, 0.0], BTreeMap::new()),
            NodeDoc::new(NodeId(2), "test.layer".into(), "Layer".into(), [0.0, 0.0], BTreeMap::new()),
        ],
        wires: vec![Wire {
            from_node: NodeId(1),
            from_port: "image".into(),
            to_node: NodeId(2),
            to_port: "image".into(),
        }],
    };
    let mut rt = GraphRuntime::new(Arc::new(registry), Some(gpu));
    rt.sync(&doc).unwrap();
    let f = frame(1);

    let out_layer = rt.request_preview_layer(NodeId(2), "image", &f).unwrap();
    assert_eq!(out_layer.handle.desc().width, 8);
    let internal = rt.request_preview_layer(NodeId(2), "internal", &f).unwrap();
    assert_eq!(internal.source_frame_id, Some(999));
    assert_eq!(internal.handle.desc().width, 8);

    let err = rt.request_preview_layer(NodeId(2), "missing", &f).unwrap_err();
    assert!(
        err.to_string().contains("preview layer 'missing' unavailable"),
        "got {err}"
    );
}
