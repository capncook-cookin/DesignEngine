use std::sync::Arc;
use std::time::{Duration, Instant};

use criterion::{criterion_group, criterion_main, Criterion};
use design_engine::error::{CookError, EngineError, InferenceError};
use design_engine::graph::document::{Document, NodeDoc, Wire, FORMAT_VERSION};
use design_engine::graph::node::{FrameContext, Node, NodeCookCtx, NodeSpec, Outputs, PortSpec, SinkCtx};
use design_engine::graph::param::ParamSchema;
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::runtime::GraphRuntime;
use design_engine::graph::value::{ColorSpace, NodeId, PortType, TextureRef, Value};
use design_engine::gpu::context::GpuContext;
use design_engine::gpu::texture::{OwnerTag, TextureDesc, TextureHandle};
use design_engine::inference::{InferenceBackend, MaskOutput};
use design_engine::ops::matte::{self, MatteNode};
use design_engine::ops::register_core_ops;
use design_engine::profile::{FrameStats, ProfileRecorder};

struct SolidSource {
    width: u32,
    height: u32,
    cached: Option<TextureHandle>,
}

impl SolidSource {
    fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            cached: None,
        }
    }
}

impl Node for SolidSource {
    fn reset(&mut self) {
        self.cached = None;
    }

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        if self.cached.is_none() {
            let gpu = ctx
                .gpu
                .as_deref_mut()
                .ok_or_else(|| CookError::Error("bench source: no gpu".into()))?;
            let desc = TextureDesc {
                width: self.width,
                height: self.height,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                mip_levels: 1,
                sample_count: 1,
            };
            let px = [120u8, 130, 140, 255];
            let mut bytes = vec![0u8; (self.width * self.height * 4) as usize];
            for chunk in bytes.chunks_exact_mut(4) {
                chunk.copy_from_slice(&px);
            }
            let handle = gpu
                .upload_rgba8(desc, &bytes)
                .map_err(|e| CookError::Error(format!("bench source upload: {e}")))?;
            self.cached = Some(handle);
        }
        Ok(vec![Value::Texture(TextureRef {
            handle: self.cached.clone().unwrap(),
            source_frame_id: Some(ctx.frame.frame_id),
            color_space: ColorSpace::Srgb,
        })])
    }
}

fn make_source_1080p(_: NodeId) -> Box<dyn Node> {
    Box::new(SolidSource::new(1920, 1080))
}

fn make_source_720p(_: NodeId) -> Box<dyn Node> {
    Box::new(SolidSource::new(1280, 720))
}

struct FixedLatencyBackend {
    latency: Duration,
}

impl InferenceBackend for FixedLatencyBackend {
    fn infer(
        &mut self,
        _input_rgb_f32: &[f32],
        width: u32,
        height: u32,
    ) -> Result<MaskOutput, InferenceError> {
        std::thread::sleep(self.latency);
        Ok(MaskOutput {
            width,
            height,
            data: vec![0.5; (width * height) as usize],
        })
    }
}

fn make_bench_matte(_: NodeId) -> Box<dyn Node> {
    Box::new(MatteNode::with_backend(Box::new(FixedLatencyBackend {
        latency: Duration::from_millis(5),
    })))
}

fn registry_with_bench_nodes() -> Arc<NodeRegistry> {
    let mut reg = NodeRegistry::new();
    register_core_ops(&mut reg).expect("core ops register");
    reg.register(NodeSpec {
        kind: "bench.source.1080p".into(),
        version: 1,
        display_name: "Bench Source 1080p".into(),
        inputs: vec![],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![]),
        time_dependent: true,
        factory: make_source_1080p,
    })
    .unwrap();
    reg.register(NodeSpec {
        kind: "bench.source.720p".into(),
        version: 1,
        display_name: "Bench Source 720p".into(),
        inputs: vec![],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![]),
        time_dependent: true,
        factory: make_source_720p,
    })
    .unwrap();
    let mut mspec = matte::spec();
    mspec.kind = "bench.matte".into();
    mspec.display_name = "Bench Matte (fake 5ms)".into();
    mspec.factory = make_bench_matte;
    reg.register(mspec).unwrap();
    Arc::new(reg)
}

fn node(id: u64, kind: &str) -> NodeDoc {
    let mut nd = NodeDoc::new(
        NodeId(id),
        kind.to_string(),
        format!("{kind}{id}"),
        [0.0, 0.0],
        Default::default(),
    );
    nd.kind_version = 1;
    nd
}

fn wire(from: u64, fp: &str, to: u64, tp: &str) -> Wire {
    Wire {
        from_node: NodeId(from),
        from_port: fp.into(),
        to_node: NodeId(to),
        to_port: tp.into(),
    }
}

enum Target {
    Outputs(Vec<(NodeId, &'static str)>),
    Sink {
        node: NodeId,
        view: wgpu::TextureView,
        format: wgpu::TextureFormat,
    },
}

struct BenchCtx {
    runtime: GraphRuntime,
    target: Target,
    frame_id: u64,
    start: Instant,
    last: Instant,
    recorder: ProfileRecorder,
    peak_texture_bytes: u64,
    adapter: String,
    _sink_handle: Option<TextureHandle>,
}

impl BenchCtx {
    fn new(registry: Arc<NodeRegistry>, doc: Document, gpu: GpuContext, target: Target, sink_handle: Option<TextureHandle>) -> Self {
        let adapter = gpu.info().name.clone();
        let mut runtime = GraphRuntime::new(registry, Some(gpu));
        runtime.sync(&doc).expect("bench doc sync");
        let now = Instant::now();
        Self {
            runtime,
            target,
            frame_id: 0,
            start: now,
            last: now,
            recorder: ProfileRecorder::new(),
            peak_texture_bytes: 0,
            adapter,
            _sink_handle: sink_handle,
        }
    }

    fn step(&mut self) -> Result<FrameStats, EngineError> {
        let now = Instant::now();
        let delta = now.duration_since(self.last).as_secs_f64();
        self.last = now;
        self.frame_id += 1;
        let frame = FrameContext {
            frame_id: self.frame_id,
            presentation_time_sec: self.start.elapsed().as_secs_f64(),
            delta_sec: delta,
        };
        self.runtime.begin_frame(&frame);
        match &self.target {
            Target::Outputs(outs) => {
                for (id, port) in outs {
                    self.runtime.request_output(*id, port, &frame)?;
                }
            }
            Target::Sink { node, view, format } => {
                let mut sink = SinkCtx {
                    present: Some(design_engine::graph::node::PresentTarget {
                        view: view.clone(),
                        format: *format,
                    }),
                };
                self.runtime.request_sink(*node, &frame, &mut sink)?;
            }
        }
        let stats = self.runtime.stats().clone();
        self.peak_texture_bytes = self.peak_texture_bytes.max(stats.cached_texture_bytes);
        self.recorder.record(&stats);
        Ok(stats)
    }
}

fn run_bench(c: &mut Criterion, name: &str, mut ctx: BenchCtx, warmup_frames: usize) {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut completed = 0usize;
    while completed < warmup_frames && Instant::now() < deadline {
        match ctx.step() {
            Ok(_) => completed += 1,
            Err(EngineError::Cook(CookError::NotReady)) => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(e) => panic!("warmup frame: {e:?}"),
        }
    }
    assert!(completed >= 1, "bench {name}: no frame completed during warmup");
    ctx.recorder = ProfileRecorder::new();
    ctx.peak_texture_bytes = 0;
    c.bench_function(name, |b| {
        b.iter(|| {
            ctx.step().expect("bench frame");
        })
    });
    let summary = ctx.recorder.summary();
    let line = serde_json::json!({
        "bench": name,
        "adapter": ctx.adapter,
        "frames": summary.frames,
        "cpu_prepare_p50_us": summary.cpu_prepare_p50_us,
        "cpu_prepare_p95_us": summary.cpu_prepare_p95_us,
        "cpu_submit_p50_us": summary.cpu_submit_p50_us,
        "cpu_submit_p95_us": summary.cpu_submit_p95_us,
        "cpu_wait_p50_us": summary.cpu_wait_p50_us,
        "cpu_wait_p95_us": summary.cpu_wait_p95_us,
        "gpu_p50_us": summary.gpu_p50_us,
        "gpu_p95_us": summary.gpu_p95_us,
        "total_p50_us": summary.total_p50_us,
        "total_p95_us": summary.total_p95_us,
        "texture_bytes_peak": ctx.peak_texture_bytes,
        "last_frame": ctx.runtime.stats(),
    });
    println!("BENCH_STATS {line}");
}

fn criterion_config() -> Criterion {
    Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_secs(1))
}

fn bench_workload1(c: &mut Criterion) {
    let Some(gpu) = GpuContext::new_headless().ok() else {
        eprintln!("skipping workload1: no GPU adapter");
        return;
    };
    let mut nodes = vec![node(1, "bench.source.1080p")];
    let mut wires = vec![];
    for i in 0..10u64 {
        let id = i + 2;
        let kind = if i % 2 == 0 { "core.color" } else { "core.transform" };
        nodes.push(node(id, kind));
        let prev = id - 1;
        wires.push(wire(prev, "image", id, "image"));
    }
    let doc = Document {
        format_version: FORMAT_VERSION,
        nodes,
        wires,
    };
    let ctx = BenchCtx::new(
        registry_with_bench_nodes(),
        doc,
        gpu,
        Target::Outputs(vec![(NodeId(11), "image")]),
        None,
    );
    run_bench(c, "workload1_1080p_source_10_ops", ctx, 3);
}

fn workload2_ctx(gpu: GpuContext) -> BenchCtx {
    let doc = Document {
        format_version: FORMAT_VERSION,
        nodes: vec![node(1, "bench.source.720p"), node(2, "bench.matte")],
        wires: vec![wire(1, "image", 2, "image")],
    };
    BenchCtx::new(
        registry_with_bench_nodes(),
        doc,
        gpu,
        Target::Outputs(vec![(NodeId(2), "foreground")]),
        None,
    )
}

fn bench_workload2(c: &mut Criterion) {
    let Some(gpu) = GpuContext::new_headless().ok() else {
        eprintln!("skipping workload2: no GPU adapter");
        return;
    };
    let ctx = workload2_ctx(gpu);
    run_bench(c, "workload2_matte_pairing_steady_state", ctx, 25);
}

fn bench_workload3(c: &mut Criterion) {
    let Some(gpu) = GpuContext::new_headless().ok() else {
        eprintln!("skipping workload3: no GPU adapter");
        return;
    };
    let doc = Document {
        format_version: FORMAT_VERSION,
        nodes: vec![
            node(1, "bench.source.720p"),
            node(2, "bench.source.720p"),
            node(3, "bench.matte"),
            node(4, "bench.matte"),
        ],
        wires: vec![wire(1, "image", 3, "image"), wire(2, "image", 4, "image")],
    };
    let ctx = BenchCtx::new(
        registry_with_bench_nodes(),
        doc,
        gpu,
        Target::Outputs(vec![(NodeId(3), "foreground"), (NodeId(4), "foreground")]),
        None,
    );
    run_bench(c, "workload3_two_sources_two_mattes", ctx, 25);
}

fn workload4_ctx(gpu: GpuContext) -> BenchCtx {
    let desc = TextureDesc {
        width: 1280,
        height: 720,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        mip_levels: 1,
        sample_count: 1,
    };
    let handle = gpu
        .pool()
        .allocate(gpu.device(), gpu.queue(), desc, OwnerTag::Viewer)
        .expect("sink texture");
    let view = handle
        .texture()
        .create_view(&wgpu::TextureViewDescriptor::default());
    let doc = Document {
        format_version: FORMAT_VERSION,
        nodes: vec![
            node(1, "bench.source.720p"),
            node(2, "core.color"),
            node(3, "core.output"),
        ],
        wires: vec![wire(1, "image", 2, "image"), wire(2, "image", 3, "image")],
    };
    BenchCtx::new(
        registry_with_bench_nodes(),
        doc,
        gpu,
        Target::Sink {
            node: NodeId(3),
            view,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
        },
        Some(handle),
    )
}

fn bench_workload4(c: &mut Criterion) {
    let Some(gpu) = GpuContext::new_headless().ok() else {
        eprintln!("skipping workload4: no GPU adapter");
        return;
    };
    let ctx = workload4_ctx(gpu);
    run_bench(c, "workload4_viewer_sink_offscreen", ctx, 3);

    if let Ok(gpu) = GpuContext::new_headless() {
        let ctx = workload4_ctx(gpu);
        run_bench(c, "workload4_perform_sink_direct", ctx, 3);
    }
}

criterion_group! {
    name = workloads;
    config = criterion_config();
    targets = bench_workload1, bench_workload2, bench_workload3, bench_workload4
}
criterion_main!(workloads);
