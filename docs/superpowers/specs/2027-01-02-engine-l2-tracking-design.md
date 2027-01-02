# L2: Remaining hardening, packaging, and Hand Tracking

Date: 2027-01-02
Context: [`docs/superpowers/specs/2026-12-31-engine-core-l1-design.md`](2026-12-31-engine-core-l1-design.md), [`GLOSSARY.md`](../../../GLOSSARY.md), [`ADR 0001`](../../adr/0001-control-data-over-typed-wires.md), [`ADR 0002`](../../adr/0002-tracking-as-built-in-nodes-onnx-only.md)

## 1. Scope

Three parts, in order:

1. **L1 deferred hardening** — four correctness fixes from the L1 final review: items 1, 3, 4, 5 (see §2). Explicitly skipped: `gpu_execution_us` (timestamp-query instrumentation) and `core.resize` crop mode.
2. **Packaging and soak** — portable `dist/DesignEngine/` folder + 30-minute photobooth soak harness.
3. **Hand Tracking** — first Tracking Node: `core.hand_tracking`, structured `Tracks` value, `core.tracks_channel`, `core.switch`, `core.transform` control input, `examples/hand_demo`, models downloaded locally (git-ignored).

Face/Pose Tracking and gesture recognition are explicitly later slices; the `Tracks` type and tracking node skeleton must not block them.

## 2. Hardening

- **Shared VRAM budget.** Editor currently creates two `GpuContext`s (`gpu` for viewer/egui, `gpu_runtime` for the graph) each with its own 512 MiB budget; viewer texture and egui allocations are invisible to the runtime budget. Fix: `GpuContext` owns a shared `Arc<AtomicU64>` allocation counter used by every `TexturePool` connected to it (`GpuContext::from_device_sharing_budget`). `TexturePool::allocate` checks and reserves against the shared counter; `used_bytes()` stays per-pool for stats. Editor creates runtime context sharing the viewer context's budget.
- **Shader reload errors.** `poll_shaders` records reload errors only in the overlay list. Fix: when the error set changes, append each error to the editor log (`log` panel), print to stderr, and set `error_toast`; when errors clear after a successful reload, log a recovery line.
- **Source-restart reset.** `core.feedback` and `core.matte` reset temporal state only on dimension change. Fix: a decreasing input `source_frame_id` (`cur < prev` while both `Some`) is a source restart: feedback drops its stored frame, matte clears pairing/temporal state (`prev_matte`, in-flight) while keeping loaded models; a repeated id is a held frame, not a restart. Shared pure helper `source_restarted(prev, cur)` tested in unit tests. Frame id `None` is ignored (treated as not restarting).
- **`output_versions` on cook error.** Runtime bumps a node's `output_versions` even when the cook fails, changing downstream cache keys on failure. Fix: keep previous versions on every error path (upstream error, bypass error, wrong output count, cook error); versions change only on a successful cook.

## 3. Packaging and soak

- `scripts/package.ps1`: builds release `editor`, creates `dist/DesignEngine/` containing `editor.exe`, `onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `DirectML.dll`, `scripts/run_photobooth.bat`, `scripts/edit_photobooth.bat` (dist variants that run from the dist root), `examples/photobooth/` graph + README + locally present `assets/` + `models/` (models/assets remain git-ignored in repo, never committed), `README.md`, `LICENSE`. `dist/` is git-ignored.
- `scripts/soak.ps1`: runs `editor.exe --graph examples\photobooth\photobooth.dgraph --bench <secs>` (default 1800), samples `nvidia-smi --query-gpu=memory.used` every 10 s into `dist/soak.log`; editor prints fps every second. Pass criteria: no upward VRAM trend across the run, fps stays near its start value, no `cook error` after the two startup `not ready` lines.
- Verification on this machine uses a clean copy under `dist/` (no `target/`); installer is deferred.

## 4. Hand Tracking

### 4.1 Data model (`engine/src/graph/value.rs`)

Replace unused `TracksFrame` with:

```rust
pub enum SubjectKind { Hand, Face, Pose }
pub enum Handedness { Left, Right }
pub struct Landmark { pub x: f32, pub y: f32, pub z: f32, pub visibility: Option<f32> }
pub struct TrackedSubject { pub kind: SubjectKind, pub confidence: f32, pub handedness: Option<Handedness>, pub landmarks: Vec<Landmark> }
pub struct Tracks { pub source_frame_id: u64, pub subjects: Vec<TrackedSubject> }
Value::Tracks(Tracks)
```

Coordinates: `x` right, `y` down, origin top-left, normalized `[0,1]` relative to the source frame (values may fall slightly outside for out-of-frame points); `z` is relative depth scaled by the hand crop side. Hand topology: 21 landmarks (MediaPipe): wrist 0; fingertip indices 4 (thumb), 8 (index), 12 (middle), 16 (ring), 20 (pinky); finger-base indices 5/9/13/17; palm center = mean of landmarks 5, 9, 13, 17. Hand subjects sorted by confidence descending.

### 4.2 `core.hand_tracking`

Built-in Node. Input `image` Texture. Outputs `preview` Texture (matched source frame with skeleton/points drawn) and `tracks` Tracks (matched). Params:

| key | type | default |
|---|---|---|
| `palm_model_path` | Str | `""` |
| `landmark_model_path` | Str | `""` |
| `max_hands` | Int 1..2 | 2 |
| `min_palm_confidence` | Float 0..1 | 0.5 |
| `min_hand_confidence` | Float 0..1 | 0.5 |

Pipeline: MediaPipe Hand Landmarker ONNX (Apache-2.0 conversion from Google's model, user-supplied, git-ignored): palm detector `[1,192,192,3]` NHWC RGB `[0,1]` letterboxed, outputs raw regressors `[1,2016,18]` + score logits `[1,2016,1]`; SSD anchor decode (strides 8/16/16/16, 2016 anchors) + sigmoid + MediaPipe weighted NMS (IoU 0.3); per palm, rotated square ROI (2.6× palm width, center shifted 0.5 width toward wrist→middle-MCP direction, rotation wrist→middle-MCP up) warped to `[1,224,224,3]` NHWC; landmark model outputs 21 screen landmarks in 224-crop pixels, presence, handedness, world landmarks; landmarks mapped back through inverse ROI affine, normalized to source frame. Hands with presence `< min_hand_confidence` dropped; at most `max_hands` kept, confidence descending. Handedness: value `> 0.5` → `Left`, else `Right` (advisory, mirroring swaps it).

Async: follows `core.matte`'s bounded pairing pattern — one inference job in flight, latest pending source frame wins, completed result paired with its exact source frame; preview draws overlay over the matched source frame; `tracks.source_frame_id` equals preview frame's id. Cold start / no completed result → `CookError::NotReady`. No hand detected → Tracks with empty subjects and preview equal to the source frame (no overlay, no stale hold). Stall guard: after 60 frames without result, abort in-flight and resubmit.

Analysis input: GPU resizes the pinned source to at most 512 px on the long side preserving aspect (no param), readback RGBA8 → RGB f32; two models run in one worker thread per node.

Preview overlay: fullscreen WGSL pass (`engine/shaders/landmarks.wgsl`) sampling the matched source and drawing hand bones (21 connections) and points (21 landmarks) for up to 2 hands from a uniform buffer; output is `Rgba8UnormSrgb`, same size as source.

Model file loading on DirectML uses the existing worker/session pattern; missing/invalid paths produce a cached cook error naming the parameter; changing a path retries.

### 4.3 `core.tracks_channel`

Input `tracks` Tracks. Output `value` Control. Params: `hand` Int 0..1 default 0 (index into Hand subjects sorted by confidence), `landmark` Str default `index_tip` (names `wrist`, `palm`, `thumb_tip`, `index_tip`, `middle_tip`, `ring_tip`, `pinky_tip`, or numeric 0..20), `component` Enum `xy|x|y` default `xy`. Unknown landmark name or index → cook error. Hand missing → Vec2 `[0.5,0.5]` for `xy`, Scalar `0.0` for `x`/`y`.

### 4.4 `core.switch`

Inputs `a` Texture, `b` Texture, `select` Control (optional). Output `image` Texture. Params `threshold` Float 0..1 default 0.5, `select_default` Bool default false. `select`: Bool → b if true; Scalar → b if `>= threshold`; Vec2/Vec4 → cook error; unconnected → `select_default`. Selected input unconnected → cook error. Output is the selected `TextureRef` (pass-through, no copy, `source_frame_id` preserved).

### 4.5 `core.transform` control input

Add optional input `move` Control and param `move_gain` Float -4..4 default 1.0. When `move` is a Vec2 `[x,y]`, adds `((x - 0.5) * out_w * move_gain, (y - 0.5) * out_h * move_gain)` to the pixel translate; center → no shift. Other Control variants → cook error. Unconnected → unchanged behavior.

### 4.6 Example `examples/hand_demo`

- `examples/hand_demo/hand_demo.dgraph`: `Camera(device 0, 1280×720) → core.hand_tracking → preview`; `tracks → core.tracks_channel(index_tip, xy) → core.transform.move` on cover image; `tracks → core.tracks_channel(index_tip, x) → core.switch.select` (threshold 0.5) switching between preview (a) and moved cover (b); `core.switch → core.output`.
- `examples/hand_demo/README.md`: model download URLs (tommymitch/mediapipe-onnx-models, Apache-2.0), SHA256, params, gesture deferred, wiring explanation.
- `examples/hand_demo/models/` and `assets/` git-ignored; models downloaded locally by the implementer, not committed.

### 4.7 Tests

- `value.rs`: Tracks/TrackedSubject/Landmark port types and Handedness.
- Hand decode pure functions: anchor generation count/values (2016), weighted NMS blend, letterbox/ROI inverse mapping round-trip, landmark name resolution, palm center.
- `core.tracks_channel`: hand selection, named/numeric landmark, component variants, missing-hand defaults, unknown landmark error.
- `core.switch`: Bool/Scalar threshold/default/unconnected-selected error/Vec2 error, pass-through preserves source_frame_id.
- `core.transform`: move offsets (via uniform-level unit test or GPU test), center no shift, wrong Control error.
- `core.hand_tracking`: with fake backend (synthetic tracks) — pairing NotReady → matched preview/tracks, no-hand empty tracks, source restart clears state. Real-model smoke gated by model files env (manual, not CI).
- Hardening: shared budget test (`GpuContext` two pools share limit), feedback/matte source restart helper test, runtime output_versions stable on error test, shader reload error logging test (HotReloadState/log formatting helper).
- `examples` test: `hand_demo.dgraph` validates with core registry.
- Editor builds; canvas/inspector allow Tracks/Control ports via generic port types.

## 5. Out of scope

Face/Pose Tracking nodes, gesture/sign recognition, parameter binding, custom nodes/plugin ABI, TFLite runtime, installer, `gpu_execution_us`, `core.resize` crop mode.
