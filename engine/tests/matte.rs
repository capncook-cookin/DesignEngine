mod common;

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use common::gpu_or_skip;
use design_engine::error::{CookError, InferenceError};
use design_engine::gpu::context::GpuContext;
use design_engine::gpu::texture::{TextureDesc, TextureHandle};
use design_engine::graph::node::{FrameContext, Node, NodeCookCtx, Outputs};
use design_engine::graph::param::{ParamValue, ParamValues};
use design_engine::graph::value::{ColorSpace, TextureRef, Value};
use design_engine::inference::{InferenceBackend, MaskOutput};
use design_engine::ops::matte::{MatteNode, spec};

struct Gate {
    state: Mutex<bool>,
    cv: Condvar,
}

impl Gate {
    fn new(open: bool) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(open),
            cv: Condvar::new(),
        })
    }

    fn open(&self) {
        *self.state.lock().unwrap() = true;
        self.cv.notify_all();
    }
}

/// Blocks in `infer` until the gate opens. Never returns early unless safety timeout elapses.
struct GateBackend {
    gate: Arc<Gate>,
    val: f32,
}

impl InferenceBackend for GateBackend {
    fn infer(
        &mut self,
        _input: &[f32],
        width: u32,
        height: u32,
    ) -> Result<MaskOutput, InferenceError> {
        let mut g = self.gate.state.lock().unwrap();
        let start = Instant::now();
        while !*g && start.elapsed() < Duration::from_secs(3) {
            let (ng, _) = self.gate.cv.wait_timeout(g, Duration::from_millis(50)).unwrap();
            g = ng;
        }
        drop(g);
        Ok(MaskOutput {
            width,
            height,
            data: vec![self.val; (width * height) as usize],
        })
    }
}

struct EmptyMaskOnceBackend {
    calls: Arc<AtomicU32>,
}
impl InferenceBackend for EmptyMaskOnceBackend {
    fn infer(
        &mut self,
        _input: &[f32],
        width: u32,
        height: u32,
    ) -> Result<MaskOutput, InferenceError> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            return Ok(MaskOutput {
                width: 0,
                height: 0,
                data: vec![],
            });
        }
        Ok(MaskOutput {
            width,
            height,
            data: vec![0.5; (width * height) as usize],
        })
    }
}

struct FailOnceBackend {
    calls: Arc<AtomicU32>,
}
impl InferenceBackend for FailOnceBackend {
    fn infer(
        &mut self,
        _input: &[f32],
        width: u32,
        height: u32,
    ) -> Result<MaskOutput, InferenceError> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            return Err(InferenceError::Run("boom".into()));
        }
        Ok(MaskOutput {
            width,
            height,
            data: vec![0.5; (width * height) as usize],
        })
    }
}

struct ValueMaskBackend {
    value_bits: Arc<AtomicU32>,
}

impl InferenceBackend for ValueMaskBackend {
    fn infer(
        &mut self,
        _input: &[f32],
        width: u32,
        height: u32,
    ) -> Result<MaskOutput, InferenceError> {
        let v = f32::from_bits(self.value_bits.load(Ordering::SeqCst));
        Ok(MaskOutput {
            width,
            height,
            data: vec![v; (width * height) as usize],
        })
    }
}

fn params(overrides: &[(&str, ParamValue)]) -> ParamValues {
    let s = spec();
    let mut map = std::collections::BTreeMap::new();
    for (k, v) in overrides {
        map.insert((*k).to_string(), v.clone());
    }
    ParamValues::from_overrides(&s.params, &map).unwrap()
}

fn frame(id: u64) -> FrameContext {
    FrameContext {
        frame_id: id,
        presentation_time_sec: id as f64 / 60.0,
        delta_sec: 1.0 / 60.0,
    }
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

fn solid(gpu: &GpuContext, w: u32, h: u32, rgba: [u8; 4]) -> TextureHandle {
    gpu.upload_rgba8(rgba_desc(w, h), &rgba.repeat((w * h) as usize))
        .unwrap()
}

fn call_cook(
    node: &mut MatteNode,
    gpu: &mut GpuContext,
    params: &ParamValues,
    input: &TextureHandle,
    sid: u64,
    frame_id: u64,
) -> Result<Outputs, CookError> {
    let input_val = Value::Texture(TextureRef {
        handle: input.clone(),
        source_frame_id: Some(sid),
        color_space: ColorSpace::Srgb,
    });
    let inputs = vec![Some(input_val)];
    let f = frame(frame_id);
    let mut ctx = NodeCookCtx {
        frame: &f,
        inputs: &inputs,
        params,
        gpu: Some(gpu),
        sink: None,
        capture_triggered: false,
    };
    node.cook(&mut ctx)
}

fn out_texs(outs: &[Value]) -> (TextureRef, TextureRef, TextureRef) {
    assert_eq!(outs.len(), 3);
    let fg = match &outs[0] {
        Value::Texture(t) => t.clone(),
        _ => panic!("out0 texture"),
    };
    let m = match &outs[1] {
        Value::Texture(t) => t.clone(),
        _ => panic!("out1 texture"),
    };
    let s = match &outs[2] {
        Value::Texture(t) => t.clone(),
        _ => panic!("out2 texture"),
    };
    (fg, m, s)
}

fn dist_rgb(a: &[u8], b: &[u8]) -> f32 {
    let dr = a[0] as f32 - b[0] as f32;
    let dg = a[1] as f32 - b[1] as f32;
    let db = a[2] as f32 - b[2] as f32;
    (dr * dr + dg * dg + db * db).sqrt()
}

#[test]
fn matte_registered_spec_contract() {
    let mut reg = design_engine::graph::registry::NodeRegistry::new();
    design_engine::ops::register_core_ops(&mut reg).unwrap();
    let s = reg.get("core.matte").expect("core.matte registered");
    assert_eq!(s.inputs.len(), 1);
    assert_eq!(s.inputs[0].name, "image");
    assert_eq!(s.inputs[0].ty, design_engine::graph::value::PortType::Texture);
    let names: Vec<&str> = s.outputs.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, vec!["foreground", "matte", "source"]);
    assert_eq!(s.outputs[1].ty, design_engine::graph::value::PortType::Texture);
    assert!(s.params.get("model_path").is_some());
    assert!(s.params.get("resolution").is_some());
    assert!(s.params.get("decontamination").is_some());
    assert!(s.params.get("temporal_blend").is_some());
    assert!(s.params.get("ring_capacity").is_none());
}

#[test]
fn not_ready_before_first_result() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let gate = Gate::new(false);
    let mut node = MatteNode::with_backend(Box::new(GateBackend { gate: gate.clone(), val: 1.0 }));
    let p = params(&[]);
    let src = solid(&gpu, 32, 32, [255, 0, 0, 255]);
    let res = call_cook(&mut node, &mut gpu, &p, &src, 1, 1);
    assert!(matches!(res, Err(CookError::NotReady)));
    assert_eq!(node.in_flight_id(), Some(1));
    gate.open();
}

#[test]
fn paired_outputs_share_frame_id_and_slow_inference_no_livelock() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let gate = Gate::new(false);
    let mut node = MatteNode::with_backend(Box::new(GateBackend { gate: gate.clone(), val: 0.9 }));
    let p = params(&[]);

    let src1 = solid(&gpu, 32, 32, [255, 0, 0, 255]);
    assert!(matches!(
        call_cook(&mut node, &mut gpu, &p, &src1, 1, 1),
        Err(CookError::NotReady)
    ));
    assert_eq!(node.in_flight_id(), Some(1));
    assert_eq!(node.pinned_len(), 1);

    // Offer 10 newer frames while inference on source 1 is still blocked.
    let mut latest_src = src1.clone();
    for id in 2..=11u64 {
        let s = solid(&gpu, 32, 32, [0, (id * 10) as u8, 255, 255]);
        latest_src = s.clone();
        let res = call_cook(&mut node, &mut gpu, &p, &s, id, id);
        assert!(matches!(res, Err(CookError::NotReady)));
        assert_eq!(node.in_flight_id(), Some(1), "in-flight job 1 must never be evicted");
        assert!(node.pinned_len() <= 2);
    }

    // Let result 1 arrive: must pair with pinned source 1 (red), not source 11 (blue).
    gate.open();
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut first_tuple = None;
    let mut fid = 100;
    while Instant::now() < deadline {
        fid += 1;
        match call_cook(&mut node, &mut gpu, &p, &latest_src, 11, fid) {
            Ok(outs) => {
                first_tuple = Some(outs);
                break;
            }
            Err(CookError::NotReady) => thread::sleep(Duration::from_millis(5)),
            Err(e) => panic!("unexpected cook error: {e}"),
        }
    }
    let outs = first_tuple.expect("tuple 1 should complete");
    let (fg, m, s) = out_texs(&outs);
    assert_eq!(s.source_frame_id, Some(1));
    assert_eq!(m.source_frame_id, Some(1));
    assert_eq!(fg.source_frame_id, Some(1));
    let px = gpu.readback_rgba8(&s.handle).unwrap();
    assert_eq!((px[0], px[1], px[2]), (255, 0, 0), "tuple 1 must hold pinned red source, not source 11");

    // Next job runs on latest pending source 11 and eventually completes tuple 11.
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        fid += 1;
        match call_cook(&mut node, &mut gpu, &p, &latest_src, 11, fid) {
            Ok(outs) => {
                let (_, m, s) = out_texs(&outs);
                if s.source_frame_id == Some(11) {
                    assert_eq!(m.source_frame_id, Some(11));
                    assert_eq!(fg_id(&outs), Some(11));
                    break;
                }
            }
            Err(CookError::NotReady) => {}
            Err(e) => panic!("unexpected error after tuple 1: {e}"),
        }
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(node.completed_source_frame_id(), Some(11));
}

fn fg_id(outs: &[Value]) -> Option<u64> {
    match &outs[0] {
        Value::Texture(t) => t.source_frame_id,
        _ => None,
    }
}

#[test]
fn stale_result_dropped() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let gate = Gate::new(false);
    let mut node = MatteNode::with_backend(Box::new(GateBackend { gate: gate.clone(), val: 1.0 }));
    let p = params(&[]);
    let src = solid(&gpu, 32, 32, [10, 20, 30, 255]);

    // Put source 1 in flight (blocked in worker).
    assert!(matches!(
        call_cook(&mut node, &mut gpu, &p, &src, 1, 1),
        Err(CookError::NotReady)
    ));
    assert_eq!(node.in_flight_id(), Some(1));

    // Inject a stale result for id 999 via the direct result handler: dropped.
    let mask = MaskOutput {
        width: 32,
        height: 32,
        data: vec![1.0; 32 * 32],
    };
    let matched = node
        .handle_mask_result(&mut gpu, &p, 999, &mask)
        .expect("handle stale ok");
    assert!(!matched, "stale result must report not matched");
    assert_eq!(node.completed_source_frame_id(), None);

    // Now satisfy in-flight id 1 manually and verify completed becomes 1.
    let matched = node.handle_mask_result(&mut gpu, &p, 1, &mask).unwrap();
    assert!(matched);
    assert_eq!(node.completed_source_frame_id(), Some(1));

    // Stale result for an older id 1 when in-flight is id 2 must leave completed 1 intact.
    let src2 = solid(&gpu, 32, 32, [40, 50, 60, 255]);
    let _ = call_cook(&mut node, &mut gpu, &p, &src2, 2, 2);
    assert_eq!(node.in_flight_id(), Some(2));
    let stale1 = MaskOutput {
        width: 32,
        height: 32,
        data: vec![0.0; 32 * 32],
    };
    assert!(!node.handle_mask_result(&mut gpu, &p, 1, &stale1).unwrap());
    assert_eq!(node.completed_source_frame_id(), Some(1));
    gate.open();
}

#[test]
fn resolution_change_resets() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let val_bits = Arc::new(AtomicU32::new(0.8f32.to_bits()));
    let mut node = MatteNode::with_backend(Box::new(ValueMaskBackend {
        value_bits: val_bits,
    }));
    let p = params(&[]);
    let src32 = solid(&gpu, 32, 32, [200, 10, 10, 255]);
    let mut completed_once = false;
    for fid in 1..200u64 {
        match call_cook(&mut node, &mut gpu, &p, &src32, 1, fid) {
            Ok(_) => {
                completed_once = true;
                break;
            }
            Err(CookError::NotReady) => thread::sleep(Duration::from_millis(3)),
            Err(e) => panic!("unexpected error: {e}"),
        }
    }
    assert!(completed_once);
    assert_eq!(node.completed_source_frame_id(), Some(1));

    // Different input resolution clears completed/pending state.
    let src64 = solid(&gpu, 64, 64, [10, 200, 10, 255]);
    let res = call_cook(&mut node, &mut gpu, &p, &src64, 2, 300);
    assert!(matches!(res, Err(CookError::NotReady)), "resolution change must clear completed tuple");
    assert_eq!(node.completed_source_frame_id(), None);
    assert!(node.pinned_len() <= 2);
}

fn make_decon_node(decon_on: bool, gate: &Arc<Gate>) -> MatteNode {
    let n = MatteNode::with_backend(Box::new(GateBackend {
        gate: gate.clone(),
        val: 0.0,
    }));
    let _ = decon_on;
    n
}

#[test]
fn decontamination_reduces_edge_fringe_and_off_keeps_source() {
    let Some(mut gpu) = gpu_or_skip() else { return };

    for decon in [true, false] {
        let gate = Gate::new(false);
        let mut node = make_decon_node(decon, &gate);
        let p = params(&[
            ("decontamination", ParamValue::Bool(decon)),
            ("resolution", ParamValue::Int(64)),
        ]);

        // Build synthetic 64x64 source: red left, blue right, blended edge at x=31.
        let mut raw = Vec::with_capacity(64 * 64 * 4);
        for _y in 0..64 {
            for x in 0..64 {
                let px = if x <= 30 {
                    [255u8, 0, 0, 255]
                } else if x == 31 {
                    [188, 0, 188, 255]
                } else {
                    [0, 0, 255, 255]
                };
                raw.extend_from_slice(&px);
            }
        }
        let src = gpu.upload_rgba8(rgba_desc(64, 64), &raw).unwrap();
        assert!(matches!(
            call_cook(&mut node, &mut gpu, &p, &src, 1, 1),
            Err(CookError::NotReady)
        ));
        assert_eq!(node.in_flight_id(), Some(1));

        // Hand-crafted full-res mask: alpha 1 on x<=30, 0.5 on x=31, 0 on x>=32.
        let mut mdata = vec![0.0f32; 64 * 64];
        for y in 0..64 {
            for x in 0..64 {
                mdata[y * 64 + x] = if x <= 30 {
                    1.0
                } else if x == 31 {
                    0.5
                } else {
                    0.0
                };
            }
        }
        let mask = MaskOutput {
            width: 64,
            height: 64,
            data: mdata,
        };
        assert!(node.handle_mask_result(&mut gpu, &p, 1, &mask).unwrap());

        let outs = call_cook(&mut node, &mut gpu, &p, &src, 1, 2).unwrap();
        let (fg, m, s) = out_texs(&outs);
        assert_eq!(fg.source_frame_id, Some(1));
        assert_eq!(m.source_frame_id, Some(1));
        assert_eq!(s.source_frame_id, Some(1));

        let fg_bytes = gpu.readback_rgba8(&fg.handle).unwrap();
        let edge = &fg_bytes[31 * 4..31 * 4 + 4];
        let edge_a = edge[3];
        assert!((edge_a as i32 - 128).abs() <= 12, "edge alpha ~128, got {edge_a}");

        let edge_rgb = &edge[0..3];
        let to_red = dist_rgb(edge_rgb, &[255, 0, 0]);
        if decon {
            assert!(to_red < 40.0, "decontaminated edge should be near pure red, got {edge_rgb:?} dist {to_red}");
        } else {
            assert!(dist_rgb(edge_rgb, &[188, 0, 188]) < 25.0, "off keeps fringe source color: {edge_rgb:?}");
            assert!(edge_rgb[2] > 100, "blue fringe preserved when off: {edge_rgb:?}");
        }
        gate.open();
    }
}

#[test]
fn temporal_blend_bounded() {
    let Some(mut gpu) = gpu_or_skip() else { return };

    for blend in [0.0f64, 1.0f64] {
        let val_bits = Arc::new(AtomicU32::new(0.2f32.to_bits()));
        let mut node = MatteNode::with_backend(Box::new(ValueMaskBackend {
            value_bits: val_bits.clone(),
        }));
        let p = params(&[
            ("temporal_blend", ParamValue::Float(blend)),
            ("resolution", ParamValue::Int(64)),
        ]);
        let src = solid(&gpu, 64, 64, [100, 100, 100, 255]);

        // First result (0.2) becomes completed.
        let mut got_first = false;
        for fid in 1..300u64 {
            match call_cook(&mut node, &mut gpu, &p, &src, 1, fid) {
                Ok(outs) => {
                    let (_, m, _) = out_texs(&outs);
                    let b = gpu.readback_r8(&m.handle).unwrap();
                    assert!((b[0] as i32 - 51).abs() <= 3, "initial matte ~0.2, got {}", b[0]);
                    got_first = true;
                    break;
                }
                Err(CookError::NotReady) => thread::sleep(Duration::from_millis(3)),
                Err(e) => panic!("unexpected error: {e}"),
            }
        }
        assert!(got_first);

        // Second result 0.8: blend=0 -> current 0.8; blend=1 -> previous 0.2.
        val_bits.store(0.8f32.to_bits(), Ordering::SeqCst);
        let expected_byte = if blend == 0.0 { 204.0 } else { 51.0 };
        let mut got_second = false;
        for fid in 300..600u64 {
            match call_cook(&mut node, &mut gpu, &p, &src, 2, fid) {
                Ok(outs) => {
                    let (_, m, s) = out_texs(&outs);
                    if s.source_frame_id != Some(2) {
                        thread::sleep(Duration::from_millis(3));
                        continue;
                    }
                    assert_eq!(m.source_frame_id, Some(2));
                    let b = gpu.readback_r8(&m.handle).unwrap();
                    assert!((b[0] as f32 - expected_byte).abs() <= 4.0, "blend {blend}: got {} expected {expected_byte}", b[0]);
                    got_second = true;
                    break;
                }
                Err(CookError::NotReady) => thread::sleep(Duration::from_millis(3)),
                Err(e) => panic!("unexpected error: {e}"),
            }
        }
        assert!(got_second, "second matte result should complete");
        assert!(node.pinned_len() <= 2);
    }
}

#[test]
fn inference_input_readback_is_model_resolution() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let val_bits = Arc::new(AtomicU32::new(1.0f32.to_bits()));
    let mut node = MatteNode::with_backend(Box::new(ValueMaskBackend {
        value_bits: val_bits,
    }));
    let p = params(&[("resolution", ParamValue::Int(256))]);
    let src = solid(&gpu, 1920, 1080, [128, 64, 32, 255]);

    let _ = gpu.take_io_counters();
    let res = call_cook(&mut node, &mut gpu, &p, &src, 1, 1);
    assert!(matches!(res, Err(CookError::NotReady)));
    let (_, rb) = gpu.take_io_counters();
    assert_eq!(rb, 256 * 256 * 4, "only model-resolution readback allowed, got {rb} bytes");
}

#[test]
fn post_inference_gpu_error_does_not_wedge_pairing() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let calls = Arc::new(AtomicU32::new(0));
    let mut node = MatteNode::with_backend(Box::new(EmptyMaskOnceBackend {
        calls: calls.clone(),
    }));
    let p = params(&[("resolution", ParamValue::Int(64))]);
    let src = solid(&gpu, 64, 64, [100, 100, 100, 255]);

    let mut saw_err = false;
    let mut saw_ok = false;
    for fid in 1..40u64 {
        match call_cook(&mut node, &mut gpu, &p, &src, fid, fid) {
            Err(CookError::NotReady) => thread::sleep(Duration::from_millis(2)),
            Err(_) => {
                saw_err = true;
                thread::sleep(Duration::from_millis(2));
            }
            Ok(outs) => {
                out_texs(&outs);
                saw_ok = true;
                break;
            }
        }
    }
    assert!(saw_err, "empty mask from backend must surface an error");
    assert!(saw_ok, "matte must recover and complete a later frame (not wedge)");
    assert!(calls.load(Ordering::SeqCst) >= 2);
}

#[test]
fn inference_worker_failure_surfaces_error_and_recovers() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let calls = Arc::new(AtomicU32::new(0));
    let mut node = MatteNode::with_backend(Box::new(FailOnceBackend {
        calls: calls.clone(),
    }));
    let p = params(&[("resolution", ParamValue::Int(64))]);
    let src = solid(&gpu, 64, 64, [100, 100, 100, 255]);

    let mut saw_err = false;
    let mut saw_ok = false;
    for fid in 1..40u64 {
        match call_cook(&mut node, &mut gpu, &p, &src, fid, fid) {
            Err(CookError::NotReady) => thread::sleep(Duration::from_millis(2)),
            Err(e) => {
                saw_err = true;
                assert!(e.to_string().contains("boom") || e.to_string().contains("inference"), "error should mention inference failure: {e}");
                thread::sleep(Duration::from_millis(2));
            }
            Ok(outs) => {
                out_texs(&outs);
                saw_ok = true;
                break;
            }
        }
    }
    assert!(saw_err, "worker inference failure must propagate as node error");
    assert!(saw_ok, "matte must recover after inference failure");
}

#[test]
fn stalled_inference_aborts_in_flight_after_timeout() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let gate = Gate::new(false);
    let mut node = MatteNode::with_backend(Box::new(GateBackend {
        gate: gate.clone(),
        val: 1.0,
    }));
    let p = params(&[("resolution", ParamValue::Int(64))]);
    let src = solid(&gpu, 64, 64, [100, 100, 100, 255]);
    for fid in 1..=70u64 {
        let _ = call_cook(&mut node, &mut gpu, &p, &src, fid, fid);
    }
    assert_ne!(node.in_flight_id(), Some(1), "stalled in-flight job must be aborted and replaced");
    gate.open();
}

struct ConstMask(f32);
impl InferenceBackend for ConstMask {
    fn infer(
        &mut self,
        _input: &[f32],
        width: u32,
        height: u32,
    ) -> Result<MaskOutput, InferenceError> {
        Ok(MaskOutput {
            width,
            height,
            data: vec![self.0; (width * height) as usize],
        })
    }
}

/// Left half = class 4 (person/clothes), right half = class 5 (others/objects).
struct HalfClassGate {
    w: u32,
    h: u32,
}
impl InferenceBackend for HalfClassGate {
    fn infer(
        &mut self,
        _input: &[f32],
        _width: u32,
        _height: u32,
    ) -> Result<MaskOutput, InferenceError> {
        let mut data = Vec::with_capacity((self.w * self.h) as usize);
        for _y in 0..self.h {
            for x in 0..self.w {
                data.push(if x < self.w / 2 { 4.0 } else { 5.0 });
            }
        }
        Ok(MaskOutput {
            width: self.w,
            height: self.h,
            data,
        })
    }
}

#[test]
fn gate_filters_non_person_classes_out_of_matte() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let mut node = MatteNode::with_backends(
        Box::new(ConstMask(1.0)),
        Box::new(HalfClassGate { w: 64, h: 64 }),
    );
    let p = params(&[
        ("resolution", ParamValue::Int(64)),
        ("gate_resolution", ParamValue::Int(64)),
        ("gate_classes", ParamValue::Str("1,2,3,4".into())),
        ("gate_interval", ParamValue::Int(1)),
        ("gate_dilate", ParamValue::Int(0)),
        ("temporal_blend", ParamValue::Float(0.0)),
        ("decontamination", ParamValue::Bool(false)),
    ]);
    let src = solid(&gpu, 64, 64, [100, 100, 100, 255]);
    let mut last_matte: Option<TextureHandle> = None;
    for fid in 1..=80u64 {
        if let Ok(outs) = call_cook(&mut node, &mut gpu, &p, &src, fid, fid) {
            let (_, m, _) = out_texs(&outs);
            last_matte = Some(m.handle);
            // Once gate has been applied at least once the right half must be filtered;
            // loop a little further so the post-gate result is definitely the latest.
            if fid > 20 {
                break;
            }
        }
        thread::sleep(Duration::from_millis(2));
    }
    let matte = last_matte.expect("matte output produced");
    let px = gpu.readback_r8(&matte).unwrap();
    let w = 64usize;
    let left = px[32 * w + 10];
    let right = px[32 * w + 50];
    assert!(left > 200, "person class must stay in matte, got {left}");
    assert!(right < 20, "non-person class must be gated out, got {right}");
}

#[test]
fn gate_invalid_class_list_errors() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let mut node = MatteNode::with_backends(
        Box::new(ConstMask(1.0)),
        Box::new(HalfClassGate { w: 8, h: 8 }),
    );
    let p = params(&[
        ("resolution", ParamValue::Int(64)),
        ("gate_classes", ParamValue::Str("abc".into())),
    ]);
    let src = solid(&gpu, 64, 64, [100, 100, 100, 255]);
    let res = call_cook(&mut node, &mut gpu, &p, &src, 1, 1);
    assert!(matches!(&res, Err(CookError::Error(msg)) if msg.contains("invalid gate class")), "got {res:?}");
}

#[test]
fn preview_layer_gate_returns_parser_mask() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let mut node = MatteNode::with_backends(
        Box::new(ConstMask(1.0)),
        Box::new(HalfClassGate { w: 64, h: 64 }),
    );
    let p = params(&[
        ("resolution", ParamValue::Int(64)),
        ("gate_resolution", ParamValue::Int(64)),
        ("gate_classes", ParamValue::Str("1,2,3,4".into())),
        ("gate_interval", ParamValue::Int(1)),
        ("gate_dilate", ParamValue::Int(0)),
        ("temporal_blend", ParamValue::Float(0.0)),
    ]);
    let src = solid(&gpu, 64, 64, [100, 100, 100, 255]);
    let mut last_outs = None;
    let mut gate_layer = None;
    for fid in 1..=120u64 {
        if let Ok(outs) = call_cook(&mut node, &mut gpu, &p, &src, fid, fid) {
            if let Some(tex) = node.preview_layer(&gpu, "gate", &outs).unwrap() {
                gate_layer = Some(tex);
                last_outs = Some(outs);
                if fid > 20 {
                    break;
                }
            }
        }
        thread::sleep(Duration::from_millis(2));
    }
    let _ = last_outs.expect("matte outputs produced");
    let gate = gate_layer.expect("gate preview layer available");
    assert_eq!(gate.handle.desc().width, 64);
    assert_eq!(gate.handle.desc().height, 64);
    let px = gpu.readback_r8(&gate.handle).unwrap();
    let w = 64usize;
    assert!(px[32 * w + 10] > 200, "left half is person class");
    assert!(px[32 * w + 50] < 20, "right half is background class");
}
