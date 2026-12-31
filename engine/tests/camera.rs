mod common;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use common::gpu_or_skip;
use design_engine::error::{CookError, IoError};
use design_engine::io::camera::{FrameSource, RawFrame};
use design_engine::ops::camera::CameraNode;
use design_engine::graph::node::{FrameContext, Node, NodeCookCtx};
use design_engine::graph::param::{ParamSchema, ParamValues};
use design_engine::graph::value::Value;

struct PushSource {
    queue: Arc<Mutex<VecDeque<RawFrame>>>,
}

impl FrameSource for PushSource {
    fn next_frame(&mut self, timeout: Duration) -> Result<Option<RawFrame>, IoError> {
        let next = self.queue.lock().unwrap().pop_front();
        match next {
            Some(f) => Ok(Some(f)),
            None => {
                thread::sleep(Duration::from_millis(3).min(timeout));
                Ok(None)
            }
        }
    }
}

fn solid(w: u32, h: u32, rgba: [u8; 4]) -> RawFrame {
    RawFrame {
        width: w,
        height: h,
        rgba8: rgba.to_vec().repeat((w * h) as usize),
    }
}

fn params_for(node: &CameraNode) -> ParamValues {
    // Build ParamValues from CameraNode's spec via registry-like ParamSchema of its spec.
    let spec = design_engine::ops::camera::spec();
    let _ = node;
    ParamValues::from_overrides(&spec.params, &Default::default()).unwrap()
}

fn ctx_frame(id: u64) -> FrameContext {
    FrameContext {
        frame_id: id,
        presentation_time_sec: id as f64 / 60.0,
        delta_sec: 1.0 / 60.0,
    }
}

#[test]
fn camera_node_with_source_not_ready_then_frames_and_reset() {
    let Some(mut gpu) = gpu_or_skip() else { return };
    let queue: Arc<Mutex<VecDeque<RawFrame>>> = Arc::new(Mutex::new(VecDeque::new()));
    let mut node = CameraNode::with_source(Box::new(PushSource {
        queue: queue.clone(),
    }));
    let params = params_for(&node);

    // Before first frame: NotReady.
    let f1 = ctx_frame(1);
    let inputs: Vec<Option<Value>> = vec![];
    {
        let mut cook_ctx = NodeCookCtx {
            frame: &f1,
            inputs: &inputs,
            params: &params,
            gpu: Some(&mut gpu),
            sink: None,
            capture_triggered: false,
        };
        assert!(matches!(node.cook(&mut cook_ctx), Err(CookError::NotReady)));
    }

    // Push red → first accepted source_frame_id = 1.
    queue
        .lock()
        .unwrap()
        .push_back(solid(4, 4, [255, 0, 0, 255]));
    let mut got_red = false;
    for fid in 2..120 {
        let f = ctx_frame(fid);
        let inputs: Vec<Option<Value>> = vec![];
        let res = {
            let mut cook_ctx = NodeCookCtx {
                frame: &f,
                inputs: &inputs,
                params: &params,
                gpu: Some(&mut gpu),
                sink: None,
                capture_triggered: false,
            };
            node.cook(&mut cook_ctx)
        };
        if let Ok(outs) = res {
            match &outs[0] {
                Value::Texture(t) => {
                    assert_eq!(t.source_frame_id, Some(1));
                    assert_eq!(t.handle.desc().width, 4);
                    assert_eq!(t.handle.desc().format, wgpu::TextureFormat::Rgba8UnormSrgb);
                    let px = gpu.readback_rgba8(&t.handle).unwrap();
                    assert_eq!((px[0], px[2]), (255, 0));
                }
                _ => panic!("expected texture"),
            }
            got_red = true;
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    assert!(got_red, "camera node should deliver red frame");

    // Push blue → source_frame_id increments to 2, pixel is blue.
    queue
        .lock()
        .unwrap()
        .push_back(solid(4, 4, [0, 0, 255, 255]));
    let mut got_blue = false;
    for fid in 200..320 {
        let f = ctx_frame(fid);
        let inputs: Vec<Option<Value>> = vec![];
        let res = {
            let mut cook_ctx = NodeCookCtx {
                frame: &f,
                inputs: &inputs,
                params: &params,
                gpu: Some(&mut gpu),
                sink: None,
                capture_triggered: false,
            };
            node.cook(&mut cook_ctx)
        };
        if let Ok(outs) = res {
            if let Value::Texture(t) = &outs[0] {
                if t.source_frame_id == Some(2) {
                    let px = gpu.readback_rgba8(&t.handle).unwrap();
                    assert_eq!((px[0], px[2]), (0, 255));
                    got_blue = true;
                    break;
                }
            }
        }
        thread::sleep(Duration::from_millis(5));
    }
    assert!(got_blue, "camera node should deliver blue frame with id 2");

    // Reset drops stream and cache; next accepted frame restarts source_frame_id at 1.
    node.reset();
    queue
        .lock()
        .unwrap()
        .push_back(solid(4, 4, [0, 255, 0, 255]));
    let mut got_reset_frame = false;
    for fid in 400..520 {
        let f = ctx_frame(fid);
        let inputs: Vec<Option<Value>> = vec![];
        let res = {
            let mut cook_ctx = NodeCookCtx {
                frame: &f,
                inputs: &inputs,
                params: &params,
                gpu: Some(&mut gpu),
                sink: None,
                capture_triggered: false,
            };
            node.cook(&mut cook_ctx)
        };
        if let Ok(outs) = res {
            if let Value::Texture(t) = &outs[0] {
                assert_eq!(t.source_frame_id, Some(1));
                let px = gpu.readback_rgba8(&t.handle).unwrap();
                assert_eq!((px[0], px[1], px[2]), (0, 255, 0));
                got_reset_frame = true;
                break;
            }
        }
        thread::sleep(Duration::from_millis(5));
    }
    assert!(got_reset_frame, "reset restarts id sequence and uploads fresh input");

    let _ = ParamSchema::new(vec![]);
}
