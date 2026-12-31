mod common;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use common::gpu_or_skip;
use design_engine::gpu::context::GpuContext;
use design_engine::gpu::texture::{OwnerTag, TextureDesc, TextureHandle};
use design_engine::graph::document::{Document, NodeDoc, Wire};
use design_engine::graph::node::{FrameContext, Node, NodeCookCtx, NodeSpec, Outputs, PortSpec, SinkCtx};
use design_engine::graph::param::{ParamSchema, ParamValue};
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::runtime::GraphRuntime;
use design_engine::graph::value::{ColorSpace, NodeId, PortType, TextureRef, Value};
use design_engine::ops::register_core_ops;

struct SourceNode {
    id: NodeId,
}

thread_local! {
    static SRC_HANDLES: std::cell::RefCell<HashMap<NodeId, TextureHandle>> = std::cell::RefCell::new(HashMap::new());
}

impl Node for SourceNode {
    fn reset(&mut self) {}
    fn cook(&mut self, _ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, design_engine::error::CookError> {
        let h = SRC_HANDLES.with(|s| s.borrow().get(&self.id).cloned().unwrap());
        Ok(vec![Value::Texture(TextureRef {
            handle: h,
            source_frame_id: None,
            color_space: ColorSpace::Srgb,
        })])
    }
}

fn make_registry() -> NodeRegistry {
    let mut r = NodeRegistry::new();
    register_core_ops(&mut r).unwrap();
    r.register(NodeSpec {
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
        factory: |id| Box::new(SourceNode { id }),
    })
    .unwrap();
    r
}

fn rgba_desc(w: u32, h: u32) -> TextureDesc {
    TextureDesc {
        width: w,
        height: h,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        mip_levels: 1,
        sample_count: 1,
    }
}

fn frame(id: u64) -> FrameContext {
    FrameContext {
        frame_id: id,
        presentation_time_sec: id as f64 / 60.0,
        delta_sec: 1.0 / 60.0,
    }
}

fn node(id: u64, kind: &str) -> NodeDoc {
    NodeDoc::new(NodeId(id), kind.into(), kind.into(), [0.0, 0.0], BTreeMap::new())
}

fn wire(from: u64, fp: &str, to: u64, tp: &str) -> Wire {
    Wire {
        from_node: NodeId(from),
        from_port: fp.into(),
        to_node: NodeId(to),
        to_port: tp.into(),
    }
}

fn runtime_for(kind: &str, src_handle: &TextureHandle, gpu: GpuContext, extra_param: Option<(&str, ParamValue)>) -> GraphRuntime {
    SRC_HANDLES.with(|s| {
        s.borrow_mut().insert(NodeId(1), src_handle.clone());
    });
    let mut sink_node = node(2, kind);
    if let Some((k, v)) = extra_param {
        sink_node.params.insert(k.into(), v);
    }
    let doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.src"), sink_node],
        wires: vec![wire(1, "image", 2, "image")],
    };
    let mut rt = GraphRuntime::new(Arc::new(make_registry()), Some(gpu));
    rt.sync(&doc).unwrap();
    rt
}

fn present_target(gpu: &GpuContext, w: u32, h: u32) -> (TextureHandle, wgpu::TextureFormat) {
    let desc = rgba_desc(w, h);
    let tex = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("present target"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: desc.format,
        usage: desc.usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    (TextureHandle::new(tex, desc, OwnerTag::Viewer, None), wgpu::TextureFormat::Rgba8UnormSrgb)
}

#[test]
fn output_blits_to_target() {
    let Some(gpu) = gpu_or_skip() else { return };
    let data: Vec<u8> = (0..4 * 4 * 4).map(|i| (i * 17 % 247) as u8).collect();
    let src = gpu.upload_rgba8(rgba_desc(4, 4), &data).unwrap();
    let (target, fmt) = present_target(&gpu, 4, 4);
    let mut rt = runtime_for("core.output", &src, gpu, None);

    let view = target
        .texture()
        .create_view(&wgpu::TextureViewDescriptor::default());
    let mut sink = SinkCtx::with_present(view, fmt);
    rt.request_sink(NodeId(2), &frame(1), &mut sink).unwrap();

    // core.output itself must not read back.
    let (_, rb) = rt.gpu().unwrap().take_io_counters();
    assert_eq!(rb, 0);

    let back = rt.gpu().unwrap().readback_rgba8(&target).unwrap();
    for (a, b) in back.iter().zip(data.iter()) {
        assert!((*a as i32 - *b as i32).abs() <= 1, "got {a} expected {b}");
    }
}

#[test]
fn output_without_target_errors() {
    let Some(gpu) = gpu_or_skip() else { return };
    let src = gpu.upload_rgba8(rgba_desc(4, 4), &[50u8; 64]).unwrap();
    let mut rt = runtime_for("core.output", &src, gpu, None);
    let mut sink = SinkCtx::new();
    let err = rt.request_sink(NodeId(2), &frame(1), &mut sink).unwrap_err();
    assert!(err.to_string().contains("output: no presentation target"), "{err}");

    // R8 input rejected.
    let r8_desc = TextureDesc {
        format: wgpu::TextureFormat::R8Unorm,
        ..rgba_desc(4, 4)
    };
    let r8 = rt.gpu().unwrap().upload_r8(r8_desc, &[1u8; 16]).unwrap();
    SRC_HANDLES.with(|s| {
        s.borrow_mut().insert(NodeId(1), r8);
    });
    rt.reset_node(NodeId(1));
    let (target, fmt) = present_target(rt.gpu().unwrap(), 4, 4);
    let mut sink = SinkCtx::with_present(
        target.texture().create_view(&wgpu::TextureViewDescriptor::default()),
        fmt,
    );
    assert!(rt.request_sink(NodeId(2), &frame(2), &mut sink).is_err());
}

#[test]
fn capture_writes_png_once() {
    let Some(gpu) = gpu_or_skip() else { return };
    let data: Vec<u8> = (0..4 * 4 * 4).map(|i| (i * 3 % 255) as u8).collect();
    let src = gpu.upload_rgba8(rgba_desc(4, 4), &data).unwrap();
    let dir = std::env::temp_dir().join(format!("de_cap_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("shot.png");
    std::fs::remove_file(&path).ok();

    let mut rt = runtime_for(
        "core.capture",
        &src,
        gpu,
        Some(("path", ParamValue::Str(path.to_str().unwrap().into()))),
    );
    let mut sink = SinkCtx::new();
    rt.trigger_capture(NodeId(2)).unwrap();
    rt.request_sink(NodeId(2), &frame(1), &mut sink).unwrap();
    assert!(path.exists());
    let loaded = image::open(&path).unwrap().to_rgba8().into_raw();
    assert_eq!(loaded, data);
    let mtime1 = std::fs::metadata(&path).unwrap().modified().unwrap();
    let _ = rt.gpu().unwrap().take_io_counters();

    std::thread::sleep(Duration::from_millis(25));
    rt.request_sink(NodeId(2), &frame(2), &mut sink).unwrap();
    let (_, rb) = rt.gpu().unwrap().take_io_counters();
    assert_eq!(rb, 0, "second sink cook must not read back without trigger");
    let mtime2 = std::fs::metadata(&path).unwrap().modified().unwrap();
    assert_eq!(mtime1, mtime2);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn capture_failure_keeps_trigger() {
    let Some(gpu) = gpu_or_skip() else { return };
    let data: Vec<u8> = (0..4 * 4 * 4).map(|i| (i * 5) as u8).collect();
    let src = gpu.upload_rgba8(rgba_desc(4, 4), &data).unwrap();
    let dir = std::env::temp_dir().join(format!("de_cap_retry_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let missing_sub = dir.join("no_such_subdir");
    std::fs::remove_dir_all(&missing_sub).ok();
    let bad_path = missing_sub.join("shot.png");
    let good_path = dir.join("good.png");

    let mut doc = Document {
        format_version: 1,
        nodes: {
            SRC_HANDLES.with(|s| {
                s.borrow_mut().insert(NodeId(1), src.clone());
            });
            let mut n = node(2, "core.capture");
            n.params.insert("path".into(), ParamValue::Str(bad_path.to_str().unwrap().into()));
            vec![node(1, "test.src"), n]
        },
        wires: vec![wire(1, "image", 2, "image")],
    };
    let mut rt = GraphRuntime::new(Arc::new(make_registry()), Some(gpu));
    rt.sync(&doc).unwrap();

    let mut sink = SinkCtx::new();
    rt.trigger_capture(NodeId(2)).unwrap();
    assert!(rt.request_sink(NodeId(2), &frame(1), &mut sink).is_err());
    assert!(rt.node_error(NodeId(2)).is_some());
    assert!(!good_path.exists());

    // Fix path param only; do not call trigger_capture again.
    doc.nodes[1].params.insert(
        "path".into(),
        ParamValue::Str(good_path.to_str().unwrap().into()),
    );
    rt.sync(&doc).unwrap();
    rt.request_sink(NodeId(2), &frame(2), &mut sink).unwrap();
    assert!(good_path.exists());
    assert!(rt.node_error(NodeId(2)).is_none());
    let loaded = image::open(&good_path).unwrap().to_rgba8().into_raw();
    assert_eq!(loaded, data);

    std::fs::remove_dir_all(&dir).ok();
}
