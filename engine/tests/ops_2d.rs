mod common;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use common::gpu_or_skip;
use design_engine::error::{CookError, EngineError};
use design_engine::gpu::context::GpuContext;
use design_engine::gpu::texture::{TextureDesc, TextureHandle};
use design_engine::graph::document::{Document, NodeDoc, Wire};
use design_engine::graph::node::{FrameContext, Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use design_engine::graph::param::{ParamSchema, ParamValue};
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::runtime::GraphRuntime;
use design_engine::graph::value::{ColorSpace, NodeId, PortType, TextureRef, Value};
use design_engine::ops::register_core_ops;

#[derive(Default)]
struct SourceSlot {
    handle: Option<TextureHandle>,
    sid: Option<u64>,
}

thread_local! {
    static SOURCES: RefCell<HashMap<NodeId, SourceSlot>> = RefCell::new(HashMap::new());
    static B_COOKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct SourceNode(NodeId);
impl Node for SourceNode {
    fn reset(&mut self) {}
    fn cook(&mut self, _ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        SOURCES.with(|s| {
            let map = s.borrow();
            let slot = map.get(&self.0).expect("source slot set");
            Ok(vec![Value::Texture(TextureRef {
                handle: slot.handle.clone().expect("handle set"),
                source_frame_id: slot.sid,
                color_space: ColorSpace::Srgb,
            })])
        })
    }
}

struct CountingPass;
impl Node for CountingPass {
    fn reset(&mut self) {}
    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        B_COOKS.with(|c| c.set(c.get() + 1));
        Ok(vec![ctx.inputs[0].clone().unwrap()])
    }
}

fn make_registry() -> NodeRegistry {
    let mut r = NodeRegistry::new();
    register_core_ops(&mut r).unwrap();
    r.register(NodeSpec {
        kind: "test.src".into(),
        version: 1,
        display_name: "Test Src".into(),
        inputs: vec![],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![]),
        time_dependent: true,
        factory: |id| Box::new(SourceNode(id)),
    })
    .unwrap();
    r.register(NodeSpec {
        kind: "test.countpass".into(),
        version: 1,
        display_name: "Count Pass".into(),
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
        factory: |_| Box::new(CountingPass),
    })
    .unwrap();
    r
}

fn set_source(id: u64, handle: TextureHandle, sid: Option<u64>) {
    SOURCES.with(|s| {
        s.borrow_mut().insert(
            NodeId(id),
            SourceSlot {
                handle: Some(handle),
                sid,
            },
        );
    });
}

fn rgba_desc(w: u32, h: u32) -> TextureDesc {
    TextureDesc {
        width: w,
        height: h,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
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
    NodeDoc::new(NodeId(id), kind.into(), format!("{kind}{id}"), [0.0, 0.0], BTreeMap::new())
}

fn wire(from: u64, fp: &str, to: u64, tp: &str) -> Wire {
    Wire {
        from_node: NodeId(from),
        from_port: fp.into(),
        to_node: NodeId(to),
        to_port: tp.into(),
    }
}

fn build_runtime(doc: &Document, gpu: GpuContext) -> GraphRuntime {
    let mut rt = GraphRuntime::new(Arc::new(make_registry()), Some(gpu));
    rt.sync(doc).unwrap();
    rt
}

fn request_tex(rt: &mut GraphRuntime, node: u64, frame_id: u64) -> TextureRef {
    match rt
        .request_output(NodeId(node), "image", &frame(frame_id))
        .unwrap()
    {
        Value::Texture(t) => t,
        _ => panic!("expected texture"),
    }
}

#[test]
fn image_load_missing_path_is_error() {
    let Some(gpu) = gpu_or_skip() else { return };
    let mut doc = Document {
        format_version: 1,
        nodes: vec![node(1, "core.image")],
        wires: vec![],
    };
    let mut rt = build_runtime(&doc, gpu);

    assert!(rt.request_output(NodeId(1), "image", &frame(1)).is_err());
    assert!(rt.node_error(NodeId(1)).unwrap().contains("image:"));

    let bad_path = "C:/de_no_such_dir_xyz_123/nope_missing.png".to_string();
    doc.nodes[0]
        .params
        .insert("path".into(), design_engine::graph::param::ParamValue::Str(bad_path.clone()));
    rt.sync(&doc).unwrap();
    assert!(rt.request_output(NodeId(1), "image", &frame(2)).is_err());
    assert!(rt.node_error(NodeId(1)).unwrap().contains(&bad_path));

    let path = std::env::temp_dir().join(format!("de_img_valid_{}.png", std::process::id()));
    let data: Vec<u8> = (0..4 * 4 * 4).map(|i| (i * 5 % 251) as u8).collect();
    let img = image::RgbaImage::from_raw(4, 4, data.clone()).unwrap();
    img.save(&path).unwrap();
    let path_str = path.to_str().unwrap().to_string();
    doc.nodes[0].params.insert(
        "path".into(),
        design_engine::graph::param::ParamValue::Str(path_str),
    );
    rt.sync(&doc).unwrap();
    let t = request_tex(&mut rt, 1, 3);
    assert_eq!(t.source_frame_id, None);
    assert_eq!(t.handle.desc().width, 4);
    assert_eq!(t.handle.desc().height, 4);
    let back = rt.gpu().unwrap().readback_rgba8(&t.handle).unwrap();
    assert_eq!(back, data);
    assert!(rt.node_error(NodeId(1)).is_none());
    std::fs::remove_file(&path).ok();
}

#[test]
fn resize_outputs_requested_size_and_source_frame_id() {
    let Some(gpu) = gpu_or_skip() else { return };
    let src = gpu.upload_rgba8(rgba_desc(8, 8), &[200u8; 8 * 8 * 4]).unwrap();
    set_source(1, src, Some(42));

    let mut n_resize = node(2, "core.resize");
    n_resize
        .params
        .insert("width".into(), design_engine::graph::param::ParamValue::Int(16));
    n_resize
        .params
        .insert("height".into(), design_engine::graph::param::ParamValue::Int(12));
    let doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.src"), n_resize],
        wires: vec![wire(1, "image", 2, "image")],
    };
    let mut rt = build_runtime(&doc, gpu);
    let out = request_tex(&mut rt, 2, 1);
    assert_eq!(out.handle.desc().width, 16);
    assert_eq!(out.handle.desc().height, 12);
    assert_eq!(out.source_frame_id, Some(42));
}

#[test]
fn color_identity_unchanged() {
    let Some(gpu) = gpu_or_skip() else { return };
    let data: Vec<u8> = (0..8 * 8 * 4).map(|i| (i * 13 % 253) as u8).collect();
    let src = gpu.upload_rgba8(rgba_desc(8, 8), &data).unwrap();
    set_source(1, src, None);
    let doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.src"), node(2, "core.color")],
        wires: vec![wire(1, "image", 2, "image")],
    };
    let mut rt = build_runtime(&doc, gpu);
    let out = request_tex(&mut rt, 2, 1);
    assert_eq!(out.source_frame_id, None);
    let back = rt.gpu().unwrap().readback_rgba8(&out.handle).unwrap();
    for (a, b) in back.iter().zip(data.iter()) {
        assert!((*a as i32 - *b as i32).abs() <= 1, "got {a} expected {b}");
    }
}

fn linear_to_srgb_u8(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    s * 255.0
}

#[test]
fn composite_over() {
    let Some(gpu) = gpu_or_skip() else { return };
    let fg = gpu
        .upload_rgba8(rgba_desc(4, 4), &[255, 0, 0, 128].repeat(16).as_slice())
        .unwrap();
    let bg = gpu
        .upload_rgba8(rgba_desc(4, 4), &[0, 0, 255, 255].repeat(16).as_slice())
        .unwrap();
    set_source(1, fg, Some(7));
    set_source(2, bg, Some(7));

    let mut doc = Document {
        format_version: 1,
        nodes: vec![
            node(1, "test.src"),
            node(2, "test.src"),
            node(3, "core.composite"),
        ],
        wires: vec![wire(1, "image", 3, "foreground"), wire(2, "image", 3, "background")],
    };
    let mut rt = build_runtime(&doc, gpu);
    let out = request_tex(&mut rt, 3, 1);
    assert_eq!(out.source_frame_id, Some(7));
    let back = rt.gpu().unwrap().readback_rgba8(&out.handle).unwrap();
    let a = 128.0 / 255.0;
    let expected_r = linear_to_srgb_u8(a);
    let expected_b = linear_to_srgb_u8(1.0 - a);
    assert!((back[0] as f32 - expected_r).abs() <= 3.0, "R {} expected {}", back[0], expected_r);
    assert!(back[1] <= 3);
    assert!((back[2] as f32 - expected_b).abs() <= 3.0, "B {} expected {}", back[2], expected_b);
    assert!((back[3] as i32 - 255).abs() <= 2);

    // Mismatched source_frame_id fails.
    let bg8 = rt
        .gpu()
        .unwrap()
        .upload_rgba8(rgba_desc(8, 8), &[0, 0, 255, 255].repeat(64).as_slice())
        .unwrap();
    set_source(2, bg8, Some(7));
    assert!(matches!(
        rt.request_output(NodeId(3), "image", &frame(2)),
        Err(EngineError::Cook(CookError::Error(_)))
    ));

    // Size match but source_frame_id mismatch fails.
    let bg_same_size = rt
        .gpu()
        .unwrap()
        .upload_rgba8(rgba_desc(4, 4), &[0, 0, 255, 255].repeat(16).as_slice())
        .unwrap();
    set_source(2, bg_same_size.clone(), Some(8));
    assert!(matches!(
        rt.request_output(NodeId(3), "image", &frame(3)),
        Err(EngineError::Cook(CookError::Error(_)))
    ));

    // One None tag is allowed and takes the tagged side.
    set_source(2, bg_same_size, None);
    let out2 = request_tex(&mut rt, 3, 4);
    assert_eq!(out2.source_frame_id, Some(7));
    doc.nodes.clear();
}

#[test]
fn feedback_holds_previous_frame_and_resets() {
    let Some(gpu) = gpu_or_skip() else { return };
    let red = gpu
        .upload_rgba8(rgba_desc(4, 4), &[255, 0, 0, 255].repeat(16).as_slice())
        .unwrap();
    let blue = gpu
        .upload_rgba8(rgba_desc(4, 4), &[0, 0, 255, 255].repeat(16).as_slice())
        .unwrap();
    let green8 = gpu
        .upload_rgba8(rgba_desc(8, 8), &[0, 255, 0, 255].repeat(64).as_slice())
        .unwrap();

    set_source(1, red, Some(10));
    let mut doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.src"), node(2, "core.feedback")],
        wires: vec![wire(1, "image", 2, "image")],
    };
    let mut rt = build_runtime(&doc, gpu);

    let o1 = request_tex(&mut rt, 2, 1);
    assert_eq!(o1.source_frame_id, None);
    assert_eq!(rt.gpu().unwrap().readback_rgba8(&o1.handle).unwrap()[0], 255);

    set_source(1, blue, Some(11));
    let o2 = request_tex(&mut rt, 2, 2);
    assert_eq!(o2.source_frame_id, None);
    let px2 = rt.gpu().unwrap().readback_rgba8(&o2.handle).unwrap();
    assert_eq!((px2[0], px2[2]), (255, 0), "second cook emits previous stored frame");

    let o3 = request_tex(&mut rt, 2, 3);
    let px3 = rt.gpu().unwrap().readback_rgba8(&o3.handle).unwrap();
    assert_eq!((px3[0], px3[2]), (0, 255), "third cook emits blue");

    // Resolution change resets state to current input.
    set_source(1, green8, Some(12));
    let o4 = request_tex(&mut rt, 2, 4);
    assert_eq!(o4.handle.desc().width, 8);
    assert_eq!(rt.gpu().unwrap().readback_rgba8(&o4.handle).unwrap()[1], 255);

    // reset param true resets immediately to input.
    doc.nodes[1]
        .params
        .insert("reset".into(), design_engine::graph::param::ParamValue::Bool(true));
    rt.sync(&doc).unwrap();
    let o5 = request_tex(&mut rt, 2, 5);
    assert_eq!(rt.gpu().unwrap().readback_rgba8(&o5.handle).unwrap()[1], 255);
}

#[test]
fn transform_contain_letterboxes_transparent() {
    let Some(gpu) = gpu_or_skip() else { return };
    let data: Vec<u8> = vec![255, 0, 0, 255, 0, 0, 255, 255];
    let src = gpu.upload_rgba8(rgba_desc(2, 1), &data).unwrap();
    set_source(1, src, None);
    let mut t = node(2, "core.transform");
    t.params.insert("width".into(), ParamValue::Int(4));
    t.params.insert("height".into(), ParamValue::Int(4));
    t.params.insert("fit".into(), ParamValue::Enum("contain".into()));
    let mut t_cover = node(3, "core.transform");
    t_cover.params.insert("width".into(), ParamValue::Int(4));
    t_cover.params.insert("height".into(), ParamValue::Int(4));
    t_cover.params.insert("fit".into(), ParamValue::Enum("cover".into()));
    let doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.src"), t, t_cover],
        wires: vec![wire(1, "image", 2, "image"), wire(1, "image", 3, "image")],
    };
    let mut rt = build_runtime(&doc, gpu);
    let contain = request_tex(&mut rt, 2, 1);
    let pixels = rt.gpu().unwrap().readback_rgba8(&contain.handle).unwrap();
    let px = |x: usize, y: usize| -> [u8; 4] {
        let i = (y * 4 + x) * 4;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };
    assert_eq!(px(2, 0)[3], 0, "top letterbox row must be transparent");
    assert_eq!(px(2, 3)[3], 0, "bottom letterbox row must be transparent");
    assert!(px(2, 1)[3] > 200, "middle row must contain image, got {:?}", px(2, 1));
    let cover = request_tex(&mut rt, 3, 2);
    let pixels = rt.gpu().unwrap().readback_rgba8(&cover.handle).unwrap();
    for y in 0..4usize {
        assert_eq!(pixels[(y * 4 + 1) * 4 + 3], 255, "cover row {y} must be opaque");
    }
}

#[test]
fn bypass_passes_first_input() {
    let Some(gpu) = gpu_or_skip() else { return };
    let data: Vec<u8> = (0..4 * 4 * 4).map(|i| (i * 9 % 250) as u8).collect();
    let src = gpu.upload_rgba8(rgba_desc(4, 4), &data).unwrap();
    set_source(1, src, None);
    let mut b = node(2, "test.countpass");
    b.bypass = true;
    let doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.src"), b, node(3, "core.color")],
        wires: vec![wire(1, "image", 2, "image"), wire(2, "image", 3, "image")],
    };
    B_COOKS.with(|c| c.set(0));
    let mut rt = build_runtime(&doc, gpu);
    let out = request_tex(&mut rt, 3, 1);
    assert_eq!(B_COOKS.with(|c| c.get()), 0);
    let back = rt.gpu().unwrap().readback_rgba8(&out.handle).unwrap();
    for (a, b) in back.iter().zip(data.iter()) {
        assert!((*a as i32 - *b as i32).abs() <= 1);
    }
}
