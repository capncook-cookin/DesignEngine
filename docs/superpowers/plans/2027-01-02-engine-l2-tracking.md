# L2 Implementation Plan — Hardening, Packaging, Hand Tracking

Spec: [`docs/superpowers/specs/2027-01-02-engine-l2-tracking-design.md`](../specs/2027-01-02-engine-l2-tracking-design.md)

Build note (Windows): `RUSTFLAGS='-C dlltool=C:\Users\Admin\AppData\Local\Temp\rust-tools\dlltool-shim.exe'` is required for cargo.

## Task 1: Hardening — output versions, source restart, shared budget, shader reload logging

- **Files**: `engine/src/graph/runtime.rs`, `engine/src/ops/feedback.rs`, `engine/src/ops/matte.rs`, `engine/src/gpu/pool.rs`, `engine/src/gpu/context.rs`, `apps/editor/src/app.rs`, tests.
- **Change**:
  - runtime: stop writing `rt.output_versions = versions` on error paths; add test asserting `output_version` stays unchanged after a failing cook (and downstream key unchanged).
  - helper `pub(crate) fn source_restarted(prev: Option<u64>, cur: Option<u64>) -> bool` (`cur <= prev` with both `Some`); feedback resets stored frame + tracks `last_sid`; matte clears pairing/prev_matte on restart (without dropping models); unit tests.
  - `TexturePool` optional `Arc<AtomicU64>` shared allocation counter; `GpuContext::from_device_sharing_budget(...)`; `pool` checks shared budget atomically; editor constructs runtime context sharing viewer `gpu` budget; test shared budget across two contexts.
  - editor `poll_shaders`: when reload errors change, append to log + stderr + set `error_toast`; log recovery when cleared.
- **Verify**: `cargo test -p design_engine --lib` + relevant integration tests, `cargo check -p editor`.

## Task 2: Packaging + soak scripts

- **Files**: `scripts/package.ps1`, `scripts/soak.ps1`, dist launcher scripts (generated), `.gitignore` (`dist/`, `examples/hand_demo/models/`, `examples/hand_demo/assets/`), README packaging section.
- **Verify**: run `package.ps1`; run `dist/DesignEngine/editor.exe --graph examples\photobooth\photobooth.dgraph --no-input --bench 3` from dist dir, expect fps output and no errors; run `soak.ps1 -Seconds 20` smoke and check log.

## Task 3: Tracks data model

- **Files**: `engine/src/graph/value.rs`, tests in same file / `engine/tests/hierarchy.rs`?; update any users (`TracksFrame` only in value tests).
- **Change**: `SubjectKind`, `Handedness`, `Landmark`, `TrackedSubject`, `Tracks`; `Value::Tracks(Tracks)`; hand topology helpers + landmark name resolution + palm center in `engine/src/tracking.rs` (exported in lib.rs); tests.
- **Verify**: `cargo test -p design_engine --lib` + `--test serialization`.

## Task 4: Inference backend + worker for hand pipeline

- **Files**: `engine/src/inference/mod.rs`, `engine/src/inference/worker.rs`, `engine/src/inference/ort_backend.rs` (expose session helpers / `OrtModel`), new `engine/src/inference/hand.rs`, `engine/src/tracking_pipeline.rs`? (keep decode pure functions in `hand.rs` or `tracking.rs`).
- **Change**:
  - trait `infer_hand(&mut self, input_rgb_f32, w, h, &HandInferParams) -> Result<Vec<TrackedSubject>, InferenceError>` default Err.
  - worker generalized: job kinds Mask/Hand; results enum `WorkerOutput { Mask, Hands }`; preserve existing matte API (`submit_latest`, `try_recv`) and tests; add track job methods.
  - `hand.rs`: load palm + landmark ORT sessions (NHWC/NCHW auto-detect, batch 1, DirectML/CPU), pure `generate_palm_anchors`, `decode_palms`, `weighted_nms`, `palm_roi`, `warp_roi`, `infer_hand`: letterbox 192, palm detect, ROI crops 224, landmark outputs, map back normalized; tests for pure functions + model-load error paths.
- **Verify**: `cargo test -p design_engine --lib`, `--test inference_adapter`.

## Task 5: Ops — hand_tracking node, tracks_channel, switch, transform move

- **Files**: new `engine/src/ops/hand_tracking.rs`, new `engine/src/ops/tracks_channel.rs`, new `engine/src/ops/switch.rs`, `engine/src/ops/transform.rs`, `engine/src/ops/mod.rs`, new `engine/shaders/landmarks.wgsl`.
- **Change**:
  - `HandTrackingNode`: params per spec; pairing like matte; GPU resize to ≤512 long side + readback RGB f32; worker submit; result builds Tracks + preview overlay (FragmentPass `landmarks.wgsl`); outputs `preview`, `tracks`; reset; stall guard; fake-backend test constructor; model path load/retry logic.
  - `TracksChannelNode`, `SwitchNode`, transform `move` input + `move_gain`.
  - register all in `register_core_ops`.
- **Verify**: `cargo test -p design_engine --test ops_2d --test matte --lib`; new tests in `engine/tests/tracking.rs` (tracks_channel/switch/transform control pure + GPU where needed; hand node fake backend).

## Task 6: Editor, example, models, docs

- **Files**: `apps/editor/src/canvas.rs` (verify Tracks/Control port drawing/connection; add test if needed), `examples/hand_demo/hand_demo.dgraph`, `examples/hand_demo/README.md`, `examples/hand_demo/assets/cover.png` (local copy, git-ignored), models downloaded locally, `engine/tests/examples.rs`, `README.md`, `docs/editor-smoke-checklist.md`, `GLOSSARY.md` (add Control, Tracks Channel, Switch terms if resolved).
- **Verify**: `cargo test -p design_engine --test examples`; `cargo check --workspace --tests`; release build; run hand_demo with real models + webcam (manual/bench) and photobooth bench unchanged.

## Task 7: Final verification + commit/push

- Full relevant tests, release build, packaging script, clean-folder run, soak smoke (or full 30 min if time), commit + push.
