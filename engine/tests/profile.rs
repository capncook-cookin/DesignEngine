mod common;

use std::sync::Arc;
use std::thread;
use std::time::Duration;

use common::gpu_or_skip;
use design_engine::error::CookError;
use design_engine::graph::document::{Document, NodeDoc, Wire};
use design_engine::graph::node::{
    FrameContext, Node, NodeCookCtx, NodeSpec, Outputs, PortSpec, SinkCtx,
};
use design_engine::graph::param::ParamSchema;
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::runtime::GraphRuntime;
use design_engine::graph::value::{ControlValue, NodeId, PortType, Value};
use design_engine::profile::{FrameStats, ProfileRecorder};

struct GenNode;
impl Node for GenNode {
    fn reset(&mut self) {}
    fn cook(&mut self, _ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        Ok(vec![Value::Control(ControlValue::Scalar(1.0))])
    }
}

struct TimePassNode;
impl Node for TimePassNode {
    fn reset(&mut self) {}
    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let v = ctx.inputs[0]
            .clone()
            .unwrap_or(Value::Control(ControlValue::Scalar(0.0)));
        Ok(vec![v])
    }
}

struct SleepNode;
impl Node for SleepNode {
    fn reset(&mut self) {}
    fn cook(&mut self, _ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        thread::sleep(Duration::from_millis(2));
        Ok(vec![Value::Control(ControlValue::Scalar(7.0))])
    }
}

struct SubmitBurstNode;
impl Node for SubmitBurstNode {
    fn reset(&mut self) {}
    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        let Some(gpu) = ctx.gpu.as_deref() else {
            return Ok(vec![Value::Control(ControlValue::Scalar(0.0))]);
        };
        for _ in 0..200 {
            let enc = gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("profile submit burst"),
                });
            gpu.submit_marked(enc, &[]);
        }
        Ok(vec![Value::Control(ControlValue::Scalar(0.0))])
    }
}

fn control_spec(
    kind: &str,
    inputs: Vec<PortSpec>,
    time_dependent: bool,
    factory: fn(NodeId) -> Box<dyn Node>,
) -> NodeSpec {
    NodeSpec {
        kind: kind.into(),
        version: 1,
        display_name: kind.into(),
        inputs,
        outputs: vec![PortSpec {
            name: "out".into(),
            ty: PortType::Control,
        }],
        params: ParamSchema::new(vec![]),
        time_dependent,
        factory,
    }
}

fn registry() -> Arc<NodeRegistry> {
    let mut reg = NodeRegistry::new();
    reg.register(control_spec("t.gen", vec![], false, |_| Box::new(GenNode)))
        .unwrap();
    reg.register(control_spec(
        "t.time",
        vec![PortSpec {
            name: "in".into(),
            ty: PortType::Control,
        }],
        true,
        |_| Box::new(TimePassNode),
    ))
    .unwrap();
    reg.register(control_spec("t.sleep", vec![], false, |_| Box::new(SleepNode)))
        .unwrap();
    reg.register(control_spec(
        "t.submit_burst",
        vec![],
        false,
        |_| Box::new(SubmitBurstNode),
    ))
    .unwrap();
    Arc::new(reg)
}

fn frame(id: u64) -> FrameContext {
    FrameContext {
        frame_id: id,
        presentation_time_sec: id as f64 / 60.0,
        delta_sec: 1.0 / 60.0,
    }
}

fn single_node_doc(kind: &str) -> Document {
    Document {
        format_version: 1,
        nodes: vec![NodeDoc {
            id: NodeId(1),
            kind: kind.into(),
            kind_version: 1,
            name: String::new(),
            pos: [0.0, 0.0],
            params: Default::default(),
            bypass: false,
            display: false,
            children: None,
        }],
        wires: vec![],
    }
}

fn doc_chain() -> Document {
    Document {
        format_version: 1,
        nodes: vec![
            NodeDoc {
                id: NodeId(1),
                kind: "t.gen".into(),
                kind_version: 1,
                name: String::new(),
                pos: [0.0, 0.0],
                params: Default::default(),
                bypass: false,
                display: false,
                children: None,
            },
            NodeDoc {
                id: NodeId(2),
                kind: "t.time".into(),
                kind_version: 1,
                name: String::new(),
                pos: [0.0, 0.0],
                params: Default::default(),
                bypass: false,
                display: false,
                children: None,
            },
        ],
        wires: vec![Wire {
            from_node: NodeId(1),
            from_port: "out".into(),
            to_node: NodeId(2),
            to_port: "in".into(),
        }],
    }
}

fn texture_desc() -> design_engine::gpu::texture::TextureDesc {
    design_engine::gpu::texture::TextureDesc {
        width: 2,
        height: 2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        mip_levels: 1,
        sample_count: 1,
    }
}

#[test]
fn stats_show_cook_count() {
    let mut rt = GraphRuntime::new(registry(), None);
    rt.sync(&doc_chain()).unwrap();

    let f1 = frame(1);
    rt.begin_frame(&f1);
    rt.request_output(NodeId(2), "out", &f1).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 2, "A and B cooked");
    assert_eq!(rt.stats().cook_count, 2);
    assert_eq!(rt.stats().frame_id, 1);

    rt.request_output(NodeId(2), "out", &f1).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 2);
    assert_eq!(rt.stats().cook_count, 2);

    let f2 = frame(2);
    rt.begin_frame(&f2);
    assert_eq!(rt.stats().cooked_this_frame, 0);
    rt.request_output(NodeId(2), "out", &f2).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 1, "only time-dependent B recooks");
    assert_eq!(rt.stats().cook_count, 3);
    assert_eq!(rt.stats().last_frame_id, 2);
}

#[test]
fn prepare_time_measured_and_stats_serialize() {
    let mut rt = GraphRuntime::new(registry(), None);
    rt.sync(&single_node_doc("t.sleep")).unwrap();
    let f = frame(1);
    rt.begin_frame(&f);
    rt.request_output(NodeId(1), "out", &f).unwrap();
    assert!(
        rt.stats().cpu_prepare_us >= 1000,
        "2ms sleep cook must show in cpu_prepare_us, got {}",
        rt.stats().cpu_prepare_us
    );

    let line = rt.stats().to_json_line();
    let parsed: serde_json::Value = serde_json::from_str(&line).expect("json line parses");
    assert_eq!(parsed["frame_id"], 1);
    assert_eq!(parsed["cooked_this_frame"], 1);

    rt.report_dropped_frames(3);
    assert_eq!(rt.stats().dropped_frames, 3);
    let f2 = frame(2);
    rt.begin_frame(&f2);
    assert_eq!(rt.stats().dropped_frames, 0);
}

#[test]
fn upload_readback_counters() {
    let Some(gpu) = gpu_or_skip() else { return };
    let tex = gpu.upload_rgba8(texture_desc(), &[10u8; 16]).unwrap();
    let _ = gpu.readback_rgba8(&tex).unwrap();
    let mut rt = GraphRuntime::new(registry(), Some(gpu));
    let f = frame(1);
    rt.begin_frame(&f);
    assert_eq!(rt.stats().upload_bytes, 16);
    assert_eq!(rt.stats().readback_bytes, 16);
}

#[test]
fn gpu_timestamp_never_cpu() {
    let Some(gpu) = gpu_or_skip() else { return };
    let mut rt = GraphRuntime::new(registry(), Some(gpu));
    let mut f = frame(1);

    let token = rt.gpu().unwrap().begin_timer();
    match token {
        None => {
            rt.begin_frame(&f);
            assert!(rt.stats().gpu_execution_us.is_none());
            rt.sync(&single_node_doc("t.submit_burst")).unwrap();
            rt.begin_frame(&f);
            rt.request_output(NodeId(1), "out", &f).unwrap();
            assert!(
                rt.stats().cpu_submit_us >= 1,
                "submit micros tracked independently of gpu timer"
            );
        }
        Some(token) => {
            {
                let gpu = rt.gpu().unwrap();
                let src = gpu.upload_rgba8(texture_desc(), &[200u8; 16]).unwrap();
                let dst = gpu
                    .create_render_target(2, 2, wgpu::TextureFormat::Rgba8UnormSrgb)
                    .unwrap();
                let mut enc = gpu
                    .device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("profile timed blit"),
                    });
                gpu.blit_timed(&mut enc, &src, &dst, Some(&token)).unwrap();
                gpu.end_timer(&mut enc, token);
                gpu.queue().submit([enc.finish()]);
            }
            let mut resolved = None;
            for fid in 2..400u64 {
                f.frame_id = fid;
                rt.begin_frame(&f);
                if let Some(us) = rt.stats().gpu_execution_us {
                    resolved = Some(us);
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
            assert!(resolved.is_some(), "gpu timer should resolve when supported");

            rt.sync(&single_node_doc("t.submit_burst")).unwrap();
            rt.begin_frame(&f);
            rt.request_output(NodeId(1), "out", &f).unwrap();
            assert!(
                rt.stats().cpu_submit_us >= 1,
                "submit micros tracked alongside gpu timer"
            );
        }
    }
}

#[test]
fn profile_recorder_summary_percentiles() {
    let mut rec = ProfileRecorder::new();
    for i in 1..=10u64 {
        rec.record(&FrameStats {
            frame_id: i,
            cpu_prepare_us: i * 10,
            cpu_submit_us: i,
            cpu_wait_us: 0,
            gpu_execution_us: if i <= 2 { None } else { Some(i * 100) },
            ..Default::default()
        });
    }
    let s = rec.summary();
    assert_eq!(s.frames, 10);
    assert_eq!(s.cpu_prepare_p50_us, 50);
    assert_eq!(s.cpu_prepare_p95_us, 100);
    assert_eq!(s.gpu_p50_us, Some(600));
    assert_eq!(s.gpu_p95_us, Some(1000));
    assert_eq!(s.total_p50_us, 50 + 5 + 500);
}

#[test]
fn sink_cook_time_and_no_gpu_timestamp_none() {
    let mut rt = GraphRuntime::new(registry(), None);
    rt.sync(&single_node_doc("t.gen")).unwrap();
    let f = frame(1);
    let mut sink = SinkCtx { present: None };
    rt.begin_frame(&f);
    assert!(rt.stats().gpu_execution_us.is_none());
    let _ = rt.request_sink(NodeId(1), &f, &mut sink);
}
