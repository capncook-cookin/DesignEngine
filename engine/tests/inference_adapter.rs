use std::path::Path;

use design_engine::error::InferenceError;
use design_engine::inference::{InferenceBackend, OrtProvider, load_ort_backend};

#[test]
fn missing_model_path_returns_model_load_error_without_panic() {
    let p = Path::new("C:/definitely_no_such_model_dir_xyz/model_missing.onnx");
    let err = match load_ort_backend(p, OrtProvider::DirectMl) {
        Ok(_) => panic!("missing model must not load"),
        Err(e) => e,
    };
    assert!(matches!(err, InferenceError::ModelLoad(..)), "got {err:?}");
}

#[test]
fn invalid_model_file_returns_error_without_crash() {
    let dir = std::env::temp_dir().join(format!("de_bad_onnx_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bad.onnx");
    std::fs::write(&path, b"this is not a valid onnx protobuf").unwrap();
    let res = load_ort_backend(&path, OrtProvider::DirectMl);
    assert!(res.is_err(), "invalid onnx file must fail cleanly");
    drop(res);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn env_model_smoke() {
    let Ok(model_path) = std::env::var("DESIGN_ENGINE_TEST_ONNX") else {
        eprintln!("skipping env_model_smoke: DESIGN_ENGINE_TEST_ONNX not set");
        return;
    };
    let provider = match std::env::var("DESIGN_ENGINE_TEST_ONNX_PROVIDER").as_deref() {
        Ok("cpu") => OrtProvider::Cpu,
        _ => OrtProvider::DirectMl,
    };
    let norm = match std::env::var("DESIGN_ENGINE_TEST_ONNX_NORM").as_deref() {
        Ok("pm1") => design_engine::inference::ort_backend::InputNorm::Pm1,
        _ => design_engine::inference::ort_backend::InputNorm::Unit,
    };
    let mut backend = design_engine::inference::ort_backend::load_ort_backend_with_norm(
        Path::new(&model_path),
        provider,
        norm,
    )
    .expect("env model should load when specified");
    let input = vec![0.5f32; 512 * 512 * 3];
    let mask = backend.infer(&input, 512, 512).expect("infer should succeed");
    assert!(mask.width > 0 && mask.height > 0);
    assert_eq!(mask.data.len() as u64, mask.width as u64 * mask.height as u64);
    for v in &mask.data {
        assert!(v.is_finite() && *v >= 0.0 && *v <= 1.0);
    }
    let _ = mask;
    let _: Box<dyn InferenceBackend> = backend;
}
