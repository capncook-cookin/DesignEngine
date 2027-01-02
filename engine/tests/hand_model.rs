//! Real-model hand pipeline check. Skips automatically when local models or
//! sample images are absent (models are user-supplied and git-ignored).

use std::path::PathBuf;

use design_engine::inference::hand::load_hand_backend;
use design_engine::inference::{HandInferParams, OrtProvider};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_rgb_f32(path: &std::path::Path) -> Option<(Vec<f32>, u32, u32)> {
    let img = image::open(path).ok()?.to_rgb8();
    let (w, h) = (img.width(), img.height());
    let data = img
        .as_raw()
        .chunks_exact(3)
        .flat_map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0])
        .collect();
    Some((data, w, h))
}

#[test]
fn local_models_detect_hand_in_sample_images() {
    let root = repo_root();
    let palm = root.join("examples/hand_demo/models/hand_detector.onnx");
    let landmark = root.join("examples/hand_demo/models/hand_landmarks_detector.onnx");
    let img_path = root.join("target/hand_test/pointing_up.jpg");
    if !palm.is_file() || !landmark.is_file() || !img_path.is_file() {
        eprintln!("skipping real hand model test: models or sample image missing");
        return;
    }
    let mut backend = load_hand_backend(&palm, &landmark, OrtProvider::Cpu).unwrap();
    let params = HandInferParams::default();
    for name in ["pointing_up", "thumb_up", "victory"] {
        let img_path = root.join(format!("target/hand_test/{name}.jpg"));
        if !img_path.is_file() {
            continue;
        }
        let (rgb, w, h) = load_rgb_f32(&img_path).unwrap();
        let hands = backend.infer_hand(&rgb, w, h, &params).unwrap();
        eprintln!("{name}: hands={}", hands.len());
        for hand in &hands {
            eprintln!(
                "  confidence={:.3} handedness={:?} wrist=({:.2},{:.2}) index_tip=({:.2},{:.2})",
                hand.confidence,
                hand.handedness,
                hand.landmarks[0].x,
                hand.landmarks[0].y,
                hand.landmarks[8].x,
                hand.landmarks[8].y
            );
        }
        assert!(!hands.is_empty(), "{name}: expected at least one hand");
        let hand = &hands[0];
        assert_eq!(hand.landmarks.len(), 21);
        for lm in &hand.landmarks {
            assert!(lm.x > -0.1 && lm.x < 1.1, "{name}: x out of range: {lm:?}");
            assert!(lm.y > -0.1 && lm.y < 1.1, "{name}: y out of range: {lm:?}");
        }
        if name == "pointing_up" {
            assert!(hand.landmarks[8].y < hand.landmarks[0].y);
        }
    }
    let two = root.join("target/hand_test/woman_hands.jpg");
    if two.is_file() {
        let (rgb, w, h) = load_rgb_f32(&two).unwrap();
        let hands = backend.infer_hand(&rgb, w, h, &params).unwrap();
        eprintln!("woman_hands: hands={}", hands.len());
        assert!(!hands.is_empty());
        assert!(hands.len() <= 2);
    }
}

#[test]
fn local_graph_runs_hand_tracking_on_gpu_and_emits_tracks() {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use design_engine::graph::document::{Document, NodeDoc};
    use design_engine::graph::node::FrameContext;
    use design_engine::graph::param::ParamValue;
    use design_engine::graph::registry::NodeRegistry;
    use design_engine::graph::runtime::GraphRuntime;
    use design_engine::graph::value::{NodeId, SubjectKind, Value};
    use design_engine::gpu::context::GpuContext;
    use design_engine::ops::register_core_ops;

    let root = repo_root();
    let palm = root.join("examples/hand_demo/models/hand_detector.onnx");
    let landmark = root.join("examples/hand_demo/models/hand_landmarks_detector.onnx");
    let img = root.join("target/hand_test/pointing_up.jpg");
    if !palm.is_file() || !landmark.is_file() || !img.is_file() {
        eprintln!("skipping GPU hand graph test: models or sample image missing");
        return;
    }
    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("skipping GPU hand graph test: no adapter");
        return;
    };
    let mut registry = NodeRegistry::new();
    register_core_ops(&mut registry).unwrap();
    let mut image_params = BTreeMap::new();
    image_params.insert(
        "path".to_string(),
        ParamValue::Str(img.display().to_string()),
    );
    let mut hand_params = BTreeMap::new();
    hand_params.insert(
        "palm_model_path".to_string(),
        ParamValue::Str(palm.display().to_string()),
    );
    hand_params.insert(
        "landmark_model_path".to_string(),
        ParamValue::Str(landmark.display().to_string()),
    );
    let doc = Document {
        format_version: 1,
        nodes: vec![
            NodeDoc::new(NodeId(1), "core.image".into(), "Img".into(), [0.0, 0.0], image_params),
            NodeDoc::new(NodeId(2), "core.hand_tracking".into(), "Hand".into(), [100.0, 0.0], hand_params),
        ],
        wires: vec![design_engine::graph::document::Wire {
            from_node: NodeId(1),
            from_port: "image".into(),
            to_node: NodeId(2),
            to_port: "image".into(),
        }],
    };
    let mut rt = GraphRuntime::new(Arc::new(registry), Some(gpu));
    rt.sync(&doc).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let mut tracks = None;
    let mut frame_id = 0u64;
    while std::time::Instant::now() < deadline {
        frame_id += 1;
        let frame = FrameContext {
            frame_id,
            presentation_time_sec: frame_id as f64 / 60.0,
            delta_sec: 1.0 / 60.0,
        };
        rt.begin_frame(&frame);
        match rt.request_output(NodeId(2), "tracks", &frame) {
            Ok(Value::Tracks(t)) => {
                tracks = Some(t);
                break;
            }
            Ok(_) => panic!("expected Tracks output"),
            Err(design_engine::error::EngineError::Cook(
                design_engine::error::CookError::NotReady,
            )) => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(e) => panic!("hand tracking cook failed: {e}"),
        }
    }
    let tracks = tracks.expect("timed out waiting for Tracks");
    eprintln!(
        "gpu graph tracks: sid={} subjects={}",
        tracks.source_frame_id,
        tracks.subjects.len()
    );
    assert_eq!(tracks.subjects.len(), 1);
    assert_eq!(tracks.subjects[0].kind, SubjectKind::Hand);
    assert_eq!(tracks.subjects[0].landmarks.len(), 21);
}
