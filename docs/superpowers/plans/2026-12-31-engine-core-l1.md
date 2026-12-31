# Engine Core + L1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship the v0 engine core (graph, params, serialization, GPU pool, profiling) and the first 2D release (ops, camera/matte pairing, minimal editor, photobooth example) per the design doc.

**Architecture:** One `design_engine` library crate with `graph`, `gpu`, `ops`, `io`, `inference`, `profile` modules; pull-based single-threaded graph cook in a deterministic order; async camera/inference workers feed bounded queues; GPU textures are ref-counted pooled handles reclaimed after submission fences. Editor is a separate `apps/editor` egui+winit+wgpu binary; photobooth is example graph + assets instructions.

**Tech Stack:** Rust edition 2024, `wgpu` (DX12 first, WGSL), `winit`, `egui`/`egui-wgpu`/`egui-winit`, `serde`/`serde_json`, `thiserror`, `image`, `bytemuck`, `pollster`, `nokhwa` (Windows camera), `ort` (ONNX Runtime, DirectML provider first), `criterion` benches.

**Spec:** [`docs/superpowers/specs/2026-12-31-engine-core-l1-design.md`](../specs/2026-12-31-engine-core-l1-design.md)

## Global Constraints

- Rust edition 2024; Windows x64 first; Apache-2.0.
- `wgpu` DX12 backend first; WGSL only; no raw Vulkan/DX12.
- No CPU fallback on production paths; no panics on bad user input/graph/IO; node cooks return `Result`.
- Texture formats: `R8Unorm` for matte, `Rgba8UnormSrgb` for color images; linear-light math in shaders; no HDR/`Rgba16Float` unless an op documents it.
- Default texture budget 512 MiB; exceeding returns `GpuError::BudgetExceeded`, never OOM.
- Graph file extension `.dgraph`, JSON, `format_version: 1`.
- Frame pairing only through `source_frame_id`; never composite a new source with an old matte.
- No bundled copyrighted artwork, model, or asset; no telemetry; no QR/printing/download/staff logic in core or repo.
- Tests run with `cargo test -p design_engine` (and `-p editor` for editor logic); GPU tests skip with an explicit message if no adapter. Benches are not CI gates.
- Commit after every task; keep the working tree shippable.

## Review Focus

- **Malformed `.dgraph` input** (missing port, type mismatch, cycle, out-of-range param, unknown kind/version, future `format_version`): load must fail with node/port context, never panic.
- **Scheduling correctness**: pulling one branch must not cook unrelated nodes; a param change invalidates only downstream; time-dependent nodes recook every frame; cached nodes do not.
- **Texture lifetime and budget**: a handle still held by viewer/downstream must not be reused under it after cache overwrite; pool exhaustion returns `BudgetExceeded`; no per-frame readback.
- **Pairing under latency/drops**: inference backlog or dropped camera frames must never yield new source + old matte; `NotReady` holds the last presented frame; stale results dropped; state resets on source/resolution/stall.
- **Boundary failures**: missing/invalid image, model, camera, or WGSL compile error surfaces as node error, preserves last good frame/pipeline, and clears when fixed.

---

### Task 1: Workspace, core value types, errors, texture descriptor

**Files:**
- Create: `Cargo.toml` (workspace: `engine`, later `apps/editor`, `examples/photobooth`)
- Create: `engine/Cargo.toml` (crate `design_engine`)
- Create: `.gitignore` (`/target`)
- Create: `engine/src/lib.rs`
- Create: `engine/src/error.rs`
- Create: `engine/src/graph/mod.rs`, `engine/src/graph/value.rs`
- Create: `engine/src/gpu/mod.rs`, `engine/src/gpu/texture.rs`, `engine/src/gpu/context.rs`
- Test: unit tests in `engine/src/graph/value.rs`, `engine/src/gpu/texture.rs`

**Interfaces:**
- Produces:
  - `pub struct NodeId(pub u64);`
  - `pub enum PortType { Texture, Tracks, Control }`
  - `pub enum ColorSpace { Srgb, Linear }`
  - `pub enum ControlValue { Scalar(f32), Vec2([f32; 2]), Vec4([f32; 4]), Bool(bool) }`
  - `pub struct TracksFrame { pub source_frame_id: u64, pub landmarks: Vec<[f32; 2]>, pub confidence: f32 }` (data model only; no producer in v0)
  - `pub struct TextureRef { pub handle: TextureHandle, pub source_frame_id: Option<u64>, pub color_space: ColorSpace }`
  - `pub enum Value { Texture(TextureRef), Tracks(TracksFrame), Control(ControlValue) }` with `pub fn port_type(&self) -> PortType`
  - `pub enum EngineError { Graph(GraphError), Param(ParamError), Serialization(FormatError), Cook(CookError), Gpu(GpuError), Io(IoError), Inference(InferenceError) }` and simple `thiserror` enums `GraphError`, `ParamError`, `FormatError`, `CookError`, `GpuError`, `IoError`, `InferenceError` (variants added with the task that needs them; `CookError::NotReady`, `CookError::Upstream { node: NodeId, cause: String }`, `GpuError::BudgetExceeded { requested: u64, budget: u64 }`, `GpuError::NoAdapter` now)
  - `pub struct DeviceId(pub u64); pub struct TextureId(pub u64); pub enum OwnerTag { Node(NodeId), Pool, Transient, Viewer }`
  - `pub struct TextureDesc { pub width: u32, pub height: u32, pub format: wgpu::TextureFormat, pub usage: wgpu::TextureUsages, pub mip_levels: u32, pub sample_count: u32 }` with `pub fn bytes(&self) -> u64` (sum all mips, block size from format)
  - `pub struct TextureHandle(Arc<PooledTexture>)` cloneable; `new(wgpu::Texture, TextureDesc, OwnerTag, Option<Arc<dyn Fn(Reclaimed) + Send + Sync>>)`, `texture()`, `desc()`, `bytes()`, `mark_submission(SubmissionIndex)`, `last_submission() -> Option<SubmissionIndex>`; on last drop, takes the `wgpu::Texture` and calls the recycle callback with `Reclaimed { texture, desc, last_submission }` if set.
  - `pub struct GpuConfig { pub texture_budget_bytes: u64 }` (`Default` = 512 MiB) and `pub struct GpuContext { device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, info: wgpu::AdapterInfo, config: GpuConfig }` with `from_device(...) -> Self`, `device()`, `queue()`, `info()`, `config()`. Task 6 extends this struct with pool/headless/readback; defining it here lets `NodeCookCtx.gpu: Option<&mut GpuContext>` compile in Task 3–4.

- [ ] **Step 1: Create workspace and module skeleton** with dependencies `wgpu`, `serde = { version = "1", features = ["derive"] }`, `serde_json = "1"`, `thiserror = "2"`, `bytemuck = { version = "1", features = ["derive"] }`, `image = "0.25"`, `pollster = "0.4"`, `log = "0.4"`, `env_logger = "0.11"`. Use latest stable `wgpu` at implementation time; commit `Cargo.lock`.

- [ ] **Step 2: Write tests** in `value.rs` and `texture.rs`:

```rust
#[test]
fn value_port_types_match_variants() {
    assert_eq!(Value::Control(ControlValue::Bool(true)).port_type(), PortType::Control);
    assert_eq!(Value::Tracks(TracksFrame { source_frame_id: 7, landmarks: vec![[0.0, 0.0]], confidence: 1.0 }).port_type(), PortType::Tracks);
}

#[test]
fn reference_texture_sizes() {
    let rgba = TextureDesc { width: 1920, height: 1080, format: wgpu::TextureFormat::Rgba8UnormSrgb, usage: wgpu::TextureUsages::TEXTURE_BINDING, mip_levels: 1, sample_count: 1 };
    let r8 = TextureDesc { format: wgpu::TextureFormat::R8Unorm, ..rgba.clone() };
    let f16 = TextureDesc { format: wgpu::TextureFormat::Rgba16Float, ..rgba.clone() };
    assert_eq!(r8.bytes(), 2_073_600);
    assert_eq!(rgba.bytes(), 8_294_400);
    assert_eq!(f16.bytes(), 16_588_800);
}
```

- [ ] **Step 3: Run `cargo test -p design_engine`** — expect FAIL (types missing).

- [ ] **Step 4: Implement** `value.rs`, `error.rs`, `texture.rs`, `context.rs` per Interfaces. `TextureDesc::bytes()` sums `max(1, width >> i) * max(1, height >> i) * format.block_copy_size(None).unwrap_or(4) as u64` over `0..mip_levels`.

- [ ] **Step 5: Run `cargo test -p design_engine`** — expect PASS.

- [ ] **Step 6: Commit** (`feat: workspace, core value and texture types`).

---

### Task 2: Parameter schema, values, validation, param versioning

**Files:**
- Create: `engine/src/graph/param.rs`
- Modify: `engine/src/graph/mod.rs`
- Test: unit tests in `param.rs`

**Interfaces:**
- Consumes: `ParamError` from Task 1.
- Produces:
  - `pub enum ParamValue { Bool(bool), Int(i64), Float(f64), Str(String), Enum(String) }` (`serde(untagged)`), `#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]`
  - `pub enum ParamType { Bool, Int { min: i64, max: i64 }, Float { min: f64, max: f64, step: f64 }, Enum { choices: Vec<String> }, Str }`
  - `pub struct ParamSpec { pub key: String, pub label: String, pub ty: ParamType, pub default: ParamValue }`
  - `pub struct ParamSchema { specs: Vec<ParamSpec>, by_key: HashMap<String, usize> }` with `new(Vec<ParamSpec>)`, `specs()`, `get(key)`, `validate(key, &ParamValue) -> Result<(), ParamError>`
  - `pub struct ParamValues { values: BTreeMap<String, ParamValue>, version: u64 }` with `from_overrides(schema: &ParamSchema, overrides: &BTreeMap<String, ParamValue>) -> Result<Self, ParamError>` (fills defaults, validates, rejects unknown keys), `get(&str) -> Option<&ParamValue>`, `set(&mut self, schema: &ParamSchema, key: &str, value: ParamValue) -> Result<bool, ParamError>` (returns true and bumps version only on real change), `version() -> u64`, `bool/int/float/str/enum_str` helpers returning `Result<T, ParamError>`.

- [ ] **Step 1: Write failing tests**: defaults filled; override of default changes value/version; setting same value does not bump version; out-of-range float/int, wrong variant, unknown key, invalid enum choice return `ParamError`.

```rust
#[test]
fn set_same_value_keeps_version() {
    let schema = ParamSchema::new(vec![ParamSpec { key: "radius".into(), label: "Radius".into(), ty: ParamType::Float { min: 0.0, max: 32.0, step: 1.0 }, default: ParamValue::Float(4.0) }]);
    let mut p = ParamValues::from_overrides(&schema, &BTreeMap::new()).unwrap();
    assert!(!p.set(&schema, "radius", ParamValue::Float(4.0)).unwrap());
    assert_eq!(p.version(), 0);
    assert!(p.set(&schema, "radius", ParamValue::Float(8.0)).unwrap());
    assert_eq!(p.version(), 1);
}
```

- [ ] **Step 2: Run test — expect FAIL.**

- [ ] **Step 3: Implement** `param.rs`; `validate` checks variant equality and bounds; enum choice membership.

- [ ] **Step 4: Run `cargo test -p design_engine` — expect PASS.**

- [ ] **Step 5: Commit** (`feat: parameter schema and versioned values`).

---

### Task 3: Node trait, NodeSpec, registry; document and `.dgraph` serialization

**Files:**
- Create: `engine/src/graph/node.rs`, `engine/src/graph/registry.rs`, `engine/src/graph/document.rs`, `engine/src/graph/serialize.rs`
- Modify: `engine/src/graph/mod.rs`
- Test: unit tests in `param`/`document` + `engine/tests/serialization.rs`

**Interfaces:**
- Consumes: Task 1–2 types.
- Produces:
  - `pub type Outputs = Vec<Value>;`
  - `pub struct FrameContext { pub frame_id: u64, pub presentation_time_sec: f64, pub delta_sec: f64 }` (in `node.rs` or `graph/mod.rs`)
  - `pub struct NodeCookCtx<'a> { pub frame: &'a FrameContext, pub inputs: &'a [Option<Value>], pub params: &'a ParamValues, pub gpu: Option<&'a mut GpuContext>, pub sink: Option<&'a mut SinkCtx>, pub capture_triggered: bool }` (`SinkCtx` declared in `ops/sink.rs` in Task 11; for Task 3 set `pub sink: Option<&'a mut crate::graph::SinkCtx>` with `SinkCtx { pub present: Option<PresentTarget> }` defined in `graph/node.rs`? Keep `SinkCtx` in `engine/src/graph/node.rs` now: `pub struct PresentTarget { pub view: wgpu::TextureView, pub format: wgpu::TextureFormat }`, `pub struct SinkCtx { pub present: Option<PresentTarget> }`.)
  - `pub trait Node { fn reset(&mut self); fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError>; }`
  - `pub struct PortSpec { pub name: String, pub ty: PortType }`
  - `pub struct NodeSpec { pub kind: String, pub version: u32, pub display_name: String, pub inputs: Vec<PortSpec>, pub outputs: Vec<PortSpec>, pub params: ParamSchema, pub time_dependent: bool, pub factory: fn(NodeId) -> Box<dyn Node> }`
  - `pub struct NodeRegistry { ... }` with `new()`, `register(NodeSpec) -> Result<(), GraphError>` (duplicate kind is error), `get(&str) -> Option<&NodeSpec>`, `kinds() -> Vec<&str>`
  - `pub struct Document { pub format_version: u32, pub nodes: Vec<NodeDoc>, pub wires: Vec<Wire> }`
  - `pub struct NodeDoc { pub id: NodeId, pub kind: String, pub kind_version: u32, pub name: String, pub params: BTreeMap<String, ParamValue>, pub pos: [f32; 2], #[serde(default)] pub bypass: bool }`
  - `pub struct Wire { pub from_node: NodeId, pub from_port: String, pub to_node: NodeId, pub to_port: String }`
  - `Document::to_json(&self) -> Result<String, FormatError>`, `Document::from_json(&str) -> Result<Document, FormatError>` (parse only), `Document::save(&self, path: &Path) -> Result<(), FormatError>` (temp file in same dir + rename), `Document::load(path) -> Result<Document, FormatError>`; `NodeDoc::new(id, kind, name, pos, params)` helper.
  - `Document::validate(&self, registry: &NodeRegistry) -> Result<(), GraphError>`: unknown kind/kind_version mismatch, duplicate NodeId, wire references missing node/port, type mismatch, self/cycle, port with >1 incoming wire, invalid params against schema (returns `ParamError` wrapped or `GraphError::Param`). `GraphRuntime::sync` calls it.

- [ ] **Step 1: Write failing tests** in `engine/tests/serialization.rs` with a tiny fake `NodeSpec` (`kind: "test.pass"`, one `Control` input/output, param `gain` Float default 1.0):
  - roundtrip: doc with node + param override + bypass + wire → `to_json` → `from_json` equals original; `format_version == 1`.
  - roundtrip error: `format_version: 2` rejected with `FormatError::UnsupportedVersion`; malformed JSON rejected; unknown node kind / unknown port / type mismatch / cycle / out-of-range param rejected with node/port context (`err.to_string()` contains node id or port name).
  - atomic save: save to temp dir then reload equals doc.

- [ ] **Step 2: Run `cargo test -p design_engine --test serialization` — expect FAIL.**

- [ ] **Step 3: Implement** types and validation. Serialization uses serde_json with `format_version` checked on parse; Duplicate/unknown wire ports errors name node/port. Cycle check via DFS over wires.

- [ ] **Step 4: Run test — expect PASS.**

- [ ] **Step 5: Commit** (`feat: node spec registry and dgraph serialization`).

---

### Task 4: Pull-based GraphRuntime: versions, cache, errors, resets

**Files:**
- Create: `engine/src/graph/runtime.rs`, `engine/src/profile/mod.rs`
- Modify: `engine/src/graph/mod.rs`, `engine/src/graph/node.rs` (if needed), `engine/src/lib.rs`
- Test: `engine/tests/runtime.rs` (fake nodes using `Control` values; no GPU)

**Interfaces:**
- Consumes: Task 1–3. `GpuContext` may be `None` in tests.
- Produces:
  - `pub struct GraphRuntime { ... }`
  - `GraphRuntime::new(registry: Arc<NodeRegistry>, gpu: Option<GpuContext>) -> Self`
  - `GraphRuntime::sync(&mut self, doc: &Document) -> Result<(), EngineError>` — validate, add/remove nodes, rebuild incoming/outgoing edges, update params (bump param version on real change), bump affected `topology_generation`, mark bypass, preserve runtime state for unchanged nodes, reset stateful nodes per §5.4 (source param change, input size/format change detected after cook, node replaced).
  - `GraphRuntime::request_output(&mut self, node: NodeId, port: &str, frame: &FrameContext) -> Result<Value, EngineError>`
  - `GraphRuntime::request_sink(&mut self, node: NodeId, frame: &FrameContext, sink: &mut SinkCtx) -> Result<(), EngineError>`
  - `GraphRuntime::trigger_capture(&mut self, node: NodeId) -> Result<(), EngineError>` (pending trigger is consumed by `request_sink` only after a successful capture cook; see Task 9)
  - `GraphRuntime::reset_node(&mut self, node: NodeId)` — resets that node, clears its cache, and resets all downstream nodes (clears their cache/state; safe for stateless nodes)
  - `GraphRuntime::node_error(&self, node: NodeId) -> Option<String>`
  - `GraphRuntime::stats(&self) -> &FrameStats`
  - `engine/src/profile/mod.rs`: `pub struct FrameStats` with fields `frame_id`, `cpu_prepare_us`, `cpu_submit_us`, `cpu_wait_us`, `gpu_execution_us: Option<u64>`, `cook_count`, `cooked_this_frame`, `texture_bytes`, `cached_texture_bytes`, `upload_bytes`, `readback_bytes`, `inference_latency_frames: Option<u64>`, `dropped_frames`, `last_frame_id` (derive Default, Clone, Debug, Serialize).

- [ ] **Step 1: Write failing tests** in `engine/tests/runtime.rs`:
  - lazy pull: chain A→B→C and isolated D; request C → only A,B,C cooked (`cooked_this_frame == 3`).
  - cache: same `FrameContext` + no changes → second request does not cook again (`cooked_this_frame == 0`).
  - param invalidation: change B param → sync → request C cooks B and C, not A.
  - time dependency: node with `time_dependent: true` recooks on changed `frame.frame_id`, cached node does not.
  - input version invalidation: change A param → B and C recook.
  - error propagation: node returns `CookError::NotReady` → downstream gets `CookError::Upstream { node: A, .. }`, `node_error(A)` set; fixing param clears on next cook.
  - cycle rejected at `sync` (document built with cycle) with `GraphError::Cycle`.
  - `reset_node` calls fake node `reset()` (`reset_count` incremented) and clears cache.
  - cache eviction: frame 1 requests C (A,B,C cooked); frame 2 `begin_frame`, request only D; frame 3 `begin_frame` → A,B,C cached outputs/keys dropped (requests to C recook A,B,C, `cooked_this_frame == 3`), D keeps its cache if requested.
  - sink: fake sink node with one input is cooked via `request_sink`, input pulled.
  - `trigger_capture` + sink cook sets `capture_triggered == true` once and clears.

- [ ] **Step 2: Run `cargo test -p design_engine --test runtime` — expect FAIL.**

- [ ] **Step 3: Implement** pull recursion, `CookKey { param_version, input_versions: Vec<u64>, topology_generation, time_key: Option<u64> }` where `time_key = if time_dependent { Some(frame.frame_id) } else { None }`, output version = hash of `(node id, output port index, CookKey)` via `DefaultHasher` (stable within run; serialized nowhere; changes only when the node actually cooks, cache hit keeps it), error cache per `CookKey`, single-threaded deterministic port order. `sync` preserves node runtime when `(NodeId, kind, kind_version)` unchanged; replaced node is new + reset. Stats reset per frame via `begin_frame(frame)` or update on first request for a new `frame_id`; expose `cooked_this_frame` counting cooks in current frame. In `begin_frame`, drop cached output values, error cache, and `last_cook_key` of every node not requested in the frame that just ended (keep stateful internal state); track requested-this-frame flags; update `cached_texture_bytes` when output values are cached/dropped.

- [ ] **Step 4: Run test — expect PASS; run full `cargo test -p design_engine`.**

- [ ] **Step 5: Commit** (`feat: pull-based graph runtime with invalidation and errors`).

---

### Task 5: Frame pairing slots and clock rules

**Files:**
- Create: `engine/src/graph/pairing.rs`
- Modify: `engine/src/graph/mod.rs`
- Test: unit tests in `pairing.rs`

**Interfaces:**
- Produces:
  - `pub struct PairingState<T> { in_flight: Option<(u64, T)>, pending: Option<(u64, T)>, completed: Option<(u64, T)> }` with:
    - `new() -> Self`
    - `offer(&mut self, id: u64, value: T) -> bool` — stores as `pending` when `id` differs from the `in_flight` id, the `pending` id, and the `completed` id; replaces an older pending (drops its value); returns whether stored.
    - `begin_job(&mut self) -> Option<u64>` — if `in_flight` is empty and `pending` is Some, moves `pending` to `in_flight`; returns the `in_flight` id.
    - `complete(&mut self, id: u64, matched: T) -> bool` — if `in_flight` id matches, clears `in_flight`, stores `completed`, returns true; otherwise false (stale, caller drops).
    - `completed(&self) -> Option<(u64, &T)>`, `in_flight_id(&self) -> Option<u64>`, `pending_id(&self) -> Option<u64>`, `pinned_len(&self) -> usize` (≤ 2), `clear(&mut self)`.
  - `pub const DEFAULT_STALL_TIMEOUT: Duration = Duration::from_millis(500);`
  - `pub struct StallDetector { timeout: Duration, last_frame_at: Option<Instant> }` with `observe(&mut self, now: Instant) -> bool` (true when previous frame observed and gap > timeout), `reset()`.

- [ ] **Step 1: Write failing tests**: offer id 1 → pending; `begin_job` → in_flight 1; offer 2,3 while in-flight → pending is 3 (2 dropped), `pinned_len() == 2`; complete(1, t) → completed 1, in_flight empty; next `begin_job` → in_flight 3; complete(2, t) false (stale); 20 newer offers while in-flight does not evict in-flight (no livelock); `clear()` empties all; stall detector triggers after >500ms gap, not before, resets on observe; first observe never stalls.

- [ ] **Step 2: Run test — expect FAIL.**

- [ ] **Step 3: Implement** `pairing.rs` per interface (plain `Option` slots, no age-based eviction).

- [ ] **Step 4: Run test — expect PASS.**

- [ ] **Step 5: Commit** (`feat: bounded source ring and stall detector`).

---

### Task 6: GPU context, texture pool, budget, fences, readback primitives

**Files:**
- Create: `engine/src/gpu/context.rs`, `engine/src/gpu/pool.rs`, `engine/src/gpu/readback.rs`
- Modify: `engine/src/gpu/mod.rs`, `engine/src/gpu/texture.rs` (if needed)
- Test: `engine/tests/gpu_pool.rs` (headless; skip with message if no adapter)

**Interfaces:**
- Consumes: Task 1 types; Task 4 `GraphRuntime` will receive `Option<GpuContext>`.
- Produces:
  - `pub struct GpuConfig { pub texture_budget_bytes: u64 }` `Default` = 512 MiB.
  - `pub struct GpuContext { ... }` with `new_headless() -> Result<Self, GpuError>`, `new_headless_with_config(GpuConfig) -> Result<Self, GpuError>`, `from_device(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, info: wgpu::AdapterInfo, config: GpuConfig) -> Self`, `device() -> &wgpu::Device`, `queue() -> &wgpu::Queue`, `pool() -> &TexturePool`, `config()`, `bytes_used() -> u64`, `poll()`.
  - `TexturePool`: `allocate(&self, device: &wgpu::Device, queue: &wgpu::Queue, desc: TextureDesc, owner: OwnerTag) -> Result<TextureHandle, GpuError>` (reuse matching free texture only after its submission completed; else allocate if within budget; if over budget, wait on oldest pending submission via `device.poll(Maintain::WaitForSubmissionIndex(..))` and retry once, else `BudgetExceeded`), `used_bytes()`, `live_count()`, `free_count()`, `collect(&self, device: &wgpu::Device)`.
  - Recycle path: `TextureHandle` drop → pool pending list keyed by desc with `Reclaimed { texture, desc, last_submission }`; `collect` moves completed entries to free list. Test hook `GpuContext::wait_all()` / `collect` so tests deterministic.
  - `GpuContext::upload_rgba8(&self, desc: TextureDesc, data: &[u8]) -> Result<TextureHandle, GpuError>` (validates byte length; staging buffer + copy; marks submission; increments `upload_bytes` counter).
  - `GpuContext::upload_r8(&self, desc: TextureDesc, data: &[u8]) -> Result<TextureHandle, GpuError>`.
  - `GpuContext::readback_rgba8(&self, handle: &TextureHandle) -> Result<Vec<u8>, GpuError>` and `readback_r8(&self, handle: &TextureHandle) -> Result<Vec<u8>, GpuError>`: `COPY_SRC` required, copy to padded staging buffer, map, unpad, increment `readback_bytes` counter. `take_io_counters() -> (u64, u64)` returns and resets `(upload_bytes, readback_bytes)`.
  - Test helper in `engine/tests/common/mod.rs`: `fn gpu_or_skip() -> Option<GpuContext>` printing `"skipping GPU test: no adapter"` and returning None.

- [ ] **Step 1: Write failing tests** in `engine/tests/gpu_pool.rs`:
  - `texture_upload_readback_roundtrip`: 8×8 RGBA8 known pixels → upload → readback → equal; R8 same.
  - `budget_exceeded`: config budget 1024 bytes, allocate 1024-byte texture twice without dropping first → second returns `GpuError::BudgetExceeded`; after dropping first + `wait_all()` + `collect` → allocation succeeds and reuses same `TextureId`/`live_count` stable.
  - `dropped_handle_not_reused_until_completed`: submit upload, drop handle, before `wait_all` pool either returns a different allocation or blocks; after `wait_all` + `collect` reuse occurs; assert no duplicate live id.
  - `no_per_frame_readback`: readback counters remain 0 after upload/allocate.

- [ ] **Step 2: Run `cargo test -p design_engine --test gpu_pool` — expect FAIL (or skip message if no GPU; run on dev machine with GTX 950).**

- [ ] **Step 3: Implement** `GpuContext::new_headless` requesting `wgpu::Backends::DX12` first (fallback to `PRIMARY` only if DX12 returns None? Spec says DX12 first: request DX12; if None return `GpuError::NoAdapter`), default features, `trace: wgpu::Trace::Off`; device with default limits. Pool uses `Mutex<PoolInner>`, per-format free list; budget accounts allocated bytes (live + free + pending). `readback` uses `COPY_BYTES_PER_ROW_ALIGNMENT` padding and strips padding.

- [ ] **Step 4: Run test — expect PASS (or skip).**

- [ ] **Step 5: Commit** (`feat: headless gpu context, texture pool with fence reclaim and budget`).

---

### Task 7: Render/compute pass helpers, pipeline cache, WGSL shader loader/hot reload, GPU timers

**Files:**
- Create: `engine/src/gpu/pass.rs`, `engine/src/gpu/pipeline.rs`, `engine/src/gpu/shader.rs`, `engine/src/gpu/timer.rs`
- Create: `engine/shaders/fullscreen.wgsl`, `engine/shaders/blit.wgsl`
- Modify: `engine/src/gpu/mod.rs`
- Test: `engine/tests/gpu_passes.rs` (headless GPU)

**Interfaces:**
- Consumes: Task 6.
- Produces:
  - `pub struct ShaderCompiler { ... }` or concrete `ShaderSet`: `ShaderSet::load_dir(dir: &Path) -> Result<Self, GpuError>` loading `*.wgsl` by file stem; `get(&self, name: &str) -> Option<&wgpu::ShaderModule>`; `reload_changed(&mut self, device: &wgpu::Device) -> Vec<ShaderError>` — re-reads files whose mtime changed, recompiles via `device.push_error_scope(Validation)` + `pop_error_scope` (pollster), keeps old module on failure and records `ShaderError { name, path, message }`.
  - Testable core without GPU: `pub fn reload_with<F: FnMut(&str) -> Result<M, String>, M>(state: &mut ReloadState<M>, dir: &Path, compile: F) -> Vec<ShaderError>`; `ShaderSet` uses it with wgpu modules.
  - `pub struct PipelineCache { ... }` with `render_pipeline(&self, device: &wgpu::Device, desc: PipelineDesc) -> Result<wgpu::RenderPipeline, GpuError>` keyed by `PipelineDesc { shader_name, shader_hash, entry_point, target_format, blend, bind_group_layouts }`. Bind group layouts cached.
  - `GpuContext::blit(&self, encoder: &mut wgpu::CommandEncoder, src: &TextureHandle, dst: &TextureHandle) -> Result<(), GpuError>` (uses `blit.wgsl`; formats sRGB/R8 compatible; mismatched sizes error).
  - `pub struct GpuTimer { ... }` in `timer.rs`: optional timestamp queries behind `Features::TIMESTAMP_QUERY`; `GpuContext::begin_timer(&self) -> Option<GpuTimerToken>`, `end_timer(&self, encoder: &mut CommandEncoder, token)`; `resolve_timers(&self) -> Option<u64>` returning microseconds for completed frame (readback minimal once per frame; if feature missing returns None; never substitutes CPU time).

- [ ] **Step 1: Write failing tests** in `engine/tests/gpu_passes.rs`:
  - `blit_copies_pixels`: upload 4×4 RGBA8 pattern to sRGB texture, allocate dst, blit in encoder submit, readback → pixels equal within ±1.
  - `blit_size_mismatch_errors`.
  - `hot_reload_keeps_old_on_compile_error`: temp dir with `"ok.wgsl"`, load, modify file to invalid text, `reload_with` returns error and `get("ok")` still old module (test at `ReloadState` level without GPU); then fix file, reload succeeds.
  - `timer_not_cpu`: when timestamps supported, resolved gpu time is Some and independent of CPU sleep; when unsupported, None.

- [ ] **Step 2: Run tests — expect FAIL.**

- [ ] **Step 3: Implement** pass/pipeline/shader/timer. Pipelines use explicit bind group layouts; `blit` uses sampler + texture bind group. Timer resolves query set into a `COPY_DST|MAP_READ` buffer (4 bytes × 2), reads back only when requested; `gpu_execution_us` stays None when feature unavailable.

- [ ] **Step 4: Run tests — expect PASS (or skip).**

- [ ] **Step 5: Commit** (`feat: gpu passes, pipeline cache, shader hot reload and timers`).

---

### Task 8: Core 2D op set — image, resize, color, transform, blur, composite, feedback

**Files:**
- Create: `engine/src/ops/mod.rs`, `engine/src/ops/image.rs`, `resize.rs`, `color.rs`, `transform.rs`, `blur.rs`, `composite.rs`, `feedback.rs`
- Create: `engine/shaders/{resize,color,transform,blur_h,blur_v,composite}.wgsl`
- Modify: `engine/src/lib.rs` (re-export `ops::register_core_ops`), `engine/src/graph/runtime.rs` (sink/capture hooks from Task 11 not yet)
- Test: `engine/tests/ops_2d.rs` (headless GPU)

**Interfaces:**
- Consumes: Task 3–7.
- Produces:
  - `pub fn register_core_ops(registry: &mut NodeRegistry) -> Result<(), GraphError>` registering all L1 kinds (incrementally: image/resize/color/transform/blur/composite/feedback now; output/capture Task 9; camera Task 10; matte Task 12).
  - Specs/params (exact keys):
    - `core.image`: output `image`; params `path: Str("")`. Missing/empty/invalid path → `CookError::Error(format!("image: ..."))`; reloads on param change; output `source_frame_id = None`, `Rgba8UnormSrgb`.
    - `core.resize`: input `image`; output `image`; params `width: Int(1280, 1..=8192)`, `height: Int(720, 1..=8192)`.
    - `core.color`: input `image`; output `image`; params `exposure: Float(0, -4..=4)`, `gamma: Float(1, 0.1..=4)`, `contrast: Float(1, 0..=4)`, `saturation: Float(1, 0..=4)`, `tint_r/tint_g/tint_b: Float(1, 0..=4)`.
    - `core.transform`: input `image`; output `image`; params `translate_x: Float(0, -4096..=4096)`, `translate_y: Float(0, ...)`, `rotate_deg: Float(0, -360..=360)`, `scale_x: Float(1, 0.01..=16)`, `scale_y: Float(1, ...)`, `width: Int(0, 0..=8192)` (0 = input width), `height: Int(0, ...)`; output size resolved per cook.
    - `core.blur`: input `image`; output `image`; params `radius: Float(4, 0..=32)`. Two-pass separable Gaussian using two transient textures; `radius == 0` passes input through; premultiply RGB by alpha before filtering and unpremultiply after (straight-alpha foregrounds must not halo).
    - `core.composite`: inputs `foreground`, `background`; output `image`; straight-alpha over in linear light `out = fg * a + bg * (1 - a)`; size mismatch → `CookError`; if both inputs have `Some(source_frame_id)` and differ → `CookError`; output `source_frame_id` = foreground's or background's when only one is tagged.
    - `core.feedback`: input `image`; output `image`; param `reset: Bool(false)`; first cook after reset outputs input and stores it; subsequent cooks output previous stored texture then store current input; resolution change resets state. Bounded to one frame texture. Output `source_frame_id = None`.
  - Every texture op preserves `source_frame_id` from its primary input. Bypass behavior implemented in runtime: if `NodeDoc.bypass`, runtime returns first connected input of matching type (for `core.composite` foreground first) without cooking; no input → pass-through error.

- [ ] **Step 1: Write failing tests** in `engine/tests/ops_2d.rs`:
  - `image_load_missing_path_is_error`: missing path → `node_error` contains path; valid temp PNG generated via `image` crate loads and pixels roundtrip through `request_output`.
  - `resize_outputs_requested_size_and_source_frame_id`: camera-tagged fake producer TextureRef (via test node) → resize → size matches params, `source_frame_id` preserved.
  - `color_identity_unchanged`: default params → output pixels equal input ±1.
  - `composite_over`: fg=(1,0,0,0.5), bg=(0,0,1,1) → linear result approx `(0.5,0,0.5,1)` in sRGB decode/encode tolerance ±3; mismatched sizes → cook error.
  - `feedback_holds_previous_frame`: feed red frame then blue frame → outputs red then blue; resolution change resets; param `reset` clears; output `source_frame_id` is `None`.
  - `bypass_passes_first_input`: chain A→B(bypass=true)→C; request C cooks A and C, not B.

- [ ] **Step 2: Run `cargo test -p design_engine --test ops_2d` — expect FAIL.**

- [ ] **Step 3: Implement** ops; each creates output textures via pool (`RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC`), caches pipelines in `GpuContext`, samples `Rgba8UnormSrgb`, writes linear math. `GpuContext` needs `create_render_target` helper. Color shader: linearize handled by hardware sRGB sampling; apply exposure (`* 2^exposure`), tint, contrast around 0.5 linear? define contrast: `(c - 0.5) * contrast + 0.5`, saturation luma weights (0.2126, 0.7152, 0.0722), gamma clamp 0.1, encode to sRGB target.

- [ ] **Step 4: Run test — expect PASS (or skip).**

- [ ] **Step 5: Commit** (`feat: core 2d operators image resize color transform blur composite feedback`).

---

### Task 9: Sink ops — `core.output`, `core.capture`; PNG capture

**Files:**
- Create: `engine/src/ops/output.rs`, `engine/src/ops/capture.rs`, `engine/src/io/capture.rs`
- Modify: `engine/src/ops/mod.rs`, `engine/src/graph/runtime.rs` (request_sink trigger flag), `engine/src/lib.rs`
- Test: `engine/tests/sinks.rs`

**Interfaces:**
- Consumes: Task 8; `SinkCtx`/`PresentTarget` from Task 3.
- Produces:
  - `core.output`: input `image`; no outputs; `cook` requires `ctx.sink` with `present: Some(PresentTarget { view, format })` else error `"output: no presentation target"`; blits input to target view (sRGB target; R8 input not accepted). Does not readback.
  - `core.capture`: input `image`; no outputs; params `path: Str("capture.png")`; requires `ctx.capture_triggered == true` on sink cook else no-op ok; when triggered: readback RGBA8, save PNG via `image::save_buffer` (atomic temp+rename in same dir), increment readback counters. On failure returns `CookError` with path; trigger is cleared only on success (so next frame retries) or on explicit cancel? Spec: consume only when succeeds; document in test.
  - `GraphRuntime::trigger_capture(node)` sets pending flag; `request_sink` pops it only after successful sink cook (Task 4 behavior adjusted).
  - `io/capture.rs`: `pub fn save_png_rgba8(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), IoError>`.

- [ ] **Step 1: Write failing tests** in `engine/tests/sinks.rs`:
  - `output_blits_to_target`: present target texture; request_sink; readback target equals input.
  - `output_without_target_errors`.
  - `capture_writes_png_once`: trigger → request_sink twice; PNG exists with expected pixels; second sink call does not readback/write (mtime unchanged); trigger reset.
  - `capture_failure_keeps_trigger`: invalid directory path → error; fix path param → next sink writes successfully without retrigger.

- [ ] **Step 2: Run test — expect FAIL.**

- [ ] **Step 3: Implement** sinks + capture IO; register in `register_core_ops`.

- [ ] **Step 4: Run test — expect PASS (or skip).**

- [ ] **Step 5: Commit** (`feat: output and capture sinks`).

---

### Task 10: Camera IO with bounded capture thread

**Files:**
- Create: `engine/src/io/mod.rs`, `engine/src/io/camera.rs`, `engine/src/ops/camera.rs`
- Modify: `engine/src/ops/mod.rs`, `engine/Cargo.toml` (add `nokhwa` with Windows native input features if needed)
- Test: unit tests in `io/camera.rs` using fake `FrameSource`; `engine/tests/camera.rs` headless GPU with fake source

**Interfaces:**
- Consumes: Task 6 upload/RGBA8, Task 8 ops pattern.
- Produces:
  - `pub struct RawFrame { pub width: u32, pub height: u32, pub rgba8: Vec<u8> }`
  - `pub trait FrameSource: Send { fn next_frame(&mut self, timeout: Duration) -> Result<Option<RawFrame>, IoError>; }`
  - `pub struct CaptureStream { ... }` spawning a thread that loops `next_frame`, tags each accepted frame with increasing `source_frame_id: u64` (starting 1), and pushes into a bounded latest-wins slot (capacity 2: drain old if full); `try_latest(&self) -> Option<(u64, RawFrame)>`; `shutdown()` on drop.
  - `CameraNode` (`core.camera`): params `device_index: Int(0, 0..=16)`, `width: Int(1280, 1..=3840)`, `height: Int(720, 1..=2160)`; output `image`; opens capture lazily on first cook using `nokhwa`; `CameraNode::with_source(Box<dyn FrameSource>)` constructor for tests. Each cook uploads newest frame if its id differs from last uploaded, else reuses cached `TextureRef`; before any frame available returns `CookError::NotReady`. Reset drops stream/cache and reopens. On camera open failure returns `CookError` naming device.
  - `register_core_ops` adds `core.camera`.

- [ ] **Step 1: Write failing tests**: fake source yields frames with ids 1,2,3; capture stream delivers latest while slow consumer skips older (assert no unbounded growth: channel capacity respected); `CameraNode::with_source` outputs red then blue frame, `source_frame_id` increments, `NotReady` before first frame; reset resets id sequence/cache; shutdown stops thread.

- [ ] **Step 2: Run tests — expect FAIL.**

- [ ] **Step 3: Implement** camera io + node; ensure capture thread never blocks render: latest-wins drain, `try_latest` non-blocking; logs errors once, retries? On open error return error each cook (no infinite thread spawn); if stream ends, return `CookError` "camera closed".

- [ ] **Step 4: Run tests — expect PASS.**

- [ ] **Step 5: Commit** (`feat: camera capture stream and core.camera node`).

---

### Task 11: Inference trait, worker queue, ONNX Runtime adapter

**Files:**
- Create: `engine/src/inference/mod.rs`, `engine/src/inference/worker.rs`, `engine/src/inference/ort_backend.rs`
- Modify: `engine/Cargo.toml` (add `ort` with DirectML feature; verify feature names against the resolved version)
- Test: unit tests in `inference/worker.rs` with fake backend; `engine/tests/inference_adapter.rs` skips unless env `DESIGN_ENGINE_TEST_ONNX` set

**Interfaces:**
- Produces:
  - `pub trait InferenceBackend: Send { fn infer(&mut self, input_rgb_f32: &[f32], width: u32, height: u32) -> Result<MaskOutput, InferenceError>; }`
  - `pub struct MaskOutput { pub width: u32, pub height: u32, pub data: Vec<f32> }` (values 0..=1)
  - `pub struct InferenceWorker { ... }` owns thread + backend; `spawn(backend: Box<dyn InferenceBackend>) -> Self`; `submit_latest(&self, source_frame_id: u64, input: Vec<f32>, width: u32, height: u32)` — bounded queue depth 1: replaces pending job (drops old, returns dropped count), never blocks; `try_recv(&self) -> Option<Result<(u64, MaskOutput), InferenceError>>`; `dropped_jobs() -> u64`.
  - `pub fn load_ort_backend(model_path: &Path, provider: OrtProvider) -> Result<Box<dyn InferenceBackend>, InferenceError>` with `pub enum OrtProvider { DirectMl, Cpu }` (default DirectMl on Windows; CUDA added only after benchmark evidence; CPU only for tests/adapter debugging, never silently selected for `core.matte`).
  - `OrtBackend::infer`: converts `input_rgb_f32` (CHW or NHWC input expected by model? normalize to model input dims: resize input to model input width/height with `image` nearest/bilinear, layout NCHW if model expects; inspect model input shape at load and store layout). Output single-channel mask resampled not here (return model-size mask).
  - Model path missing/unreadable → `InferenceError::ModelLoad(path, message)`; inference failure → `InferenceError::Run(message)`.

- [ ] **Step 1: Write failing tests** in `worker.rs`: fake backend sleeps and returns mask with value = job marker; submit 5 jobs quickly with depth 1 → `dropped_jobs() >= 3`; `try_recv` yields a complete result tagged with one of the submitted frame ids; never blocks submit (assert submit elapsed < 50ms while fake backend blocks on channel); worker thread exits on drop (join completes).

- [ ] **Step 2: Run `cargo test -p design_engine inference` — expect FAIL.**

- [ ] **Step 3: Implement** worker with `Mutex<Option<Pending>>` + `Condvar`; worker takes pending, runs, stores result into `Mutex<Option<Result>>` (latest result wins); `try_recv` takes it. Implement ORT adapter; adapter test loads env model and checks output dims finite if set, else prints skip.

- [ ] **Step 4: Run tests — expect PASS (adapter test may skip).**

- [ ] **Step 5: Commit** (`feat: bounded inference worker and ONNX Runtime adapter`).

---

### Task 12: `core.matte` — pairing, edge refine, decontamination, reset

**Files:**
- Create: `engine/src/ops/matte.rs`, `engine/shaders/matte_refine.wgsl`, `engine/shaders/decontaminate.wgsl`
- Modify: `engine/src/ops/mod.rs`, `engine/src/graph/runtime.rs` if needed
- Test: `engine/tests/matte.rs` (headless GPU + fake inference backend)

**Interfaces:**
- Consumes: Task 5 ring/stall, Task 6–7 GPU, Task 8 ops, Task 11 worker, Task 10 camera tags.
- Produces:
  - `core.matte` spec: input `image`; outputs `foreground` (Rgba8UnormSrgb, straight alpha = matte), `matte` (R8Unorm), `source` (Rgba8UnormSrgb, matched source). Params: `model_path: Str("")`, `resolution: Int(256, 32..=1024)`, `decontamination: Bool(true)`, `temporal_blend: Float(0.5, 0..=1)`. No `ring_capacity` param: pairing uses `PairingState<MatteOutputs>` (Task 5) with ≤ 2 pinned sources + last completed tuple.
  - Inference input path: downscale the source on GPU to `resolution × resolution` (render pass), read back only that model-resolution RGBA8 (≤ 1 MiB at 512; counted in `readback_bytes`), convert to linear f32 RGB for the backend. Never read back full-resolution frames for inference.
  - Test constructor `MatteNode::with_backend(Box<dyn InferenceBackend>)` so tests bypass ONNX; production factory requires non-empty `model_path` and returns backend from `load_ort_backend` (missing model → `CookError`).
  - `MatteOutputs { source: TextureRef, matte: TextureRef, foreground: TextureRef }` internal tuple stored in `PairingState<MatteOutputs>` (`completed` slot), pinned with `source_frame_id`.
  - Cook behavior per spec §6 (pinned slots, no age-based eviction):
    - poll worker `try_recv`: on Ok((id, mask)) call `pairing.complete(id, tuple)`: only when `id == in_flight` id build the tuple from the pinned in-flight source (upscale mask to source size, optional edge refine blur; foreground via decontamination shader: estimate foreground color from source around matte edge, simple bounded 3×3 color-guided refine; when `decontamination=false`, copy source + alpha); else drop stale result. On no completed tuple yet, remember the last error and return it; once a tuple exists keep presenting it;
    - read input `Value::Texture` and `pairing.offer(id, source.clone())` (newer source replaces `pending` only; in-flight source is never evicted);
    - if `pairing.begin_job()` returns Some(job_id), downscale the pinned source to `resolution` (GPU render pass + readback of only model-resolution RGBA8, ≤ 1 MiB at 512, counted in `readback_bytes`), convert to RGB f32 0..1, submit one tagged inference job (never blocks the cook, at most one in flight);
    - emit `pairing.completed()` (hold when a newer source is pending/in-flight), all three outputs tagged with the completed source_frame_id; if none yet → `CookError::NotReady`;
    - reset on source identity change (`param_version`? camera device param change detected via source node? `core.camera` reset propagates: runtime resets downstream stateful nodes when an upstream node resets or input resolution/format changes — implement: `MatteNode` checks input texture size vs last, and runtime on `reset_node` of upstream marks dependent nodes? Simplify: `GraphRuntime::reset_node` also resets downstream stateful nodes; camera reset calls it; source id discontinuity > 1 gap triggers ring trim but NOT reset automatically? Spec: stall detector > 500ms resets; matte tracks `Instant` of last input id change and uses StallDetector; source identity change resets via runtime propagation; resolution/format change detected in cook → clear ring/state).
  - Shader tests verify no color fringe: synthetic 64×64 source: left half red, right half blue, matte alpha 1 on left with soft edge; decontaminated foreground edge pixels' RGB distance to pure red < source edge distance to pure red (assert); `decontamination=false` preserves blue fringe.

- [ ] **Step 1: Write failing tests** in `engine/tests/matte.rs` with fake backend returning a deterministic mask (e.g. full 1.0 except right column):
  - `not_ready_before_first_result`: backend blocks/no result → cook returns `CookError::NotReady`.
  - `paired_outputs_share_frame_id`: feed frames 1,2; backend responds for 1 → outputs frame 1; feed new frame 3 while result for 2 pending → still outputs frame 1 (hold) or 2; assert never outputs source 3 with matte 1; all three outputs share id.
  - `stale_result_dropped`: result with an id that is not the current in-flight id → dropped, `completed` unchanged.
  - `slow_inference_no_livelock`: backend holds the result for source 1 while 10 newer source frames arrive (each downscaled/offered); then result 1 arrives → completes tuple with pinned source 1 (never source 11), outputs switch to tuple 1; next job runs on latest pending source; `pairing.pinned_len() <= 2` throughout.
  - `resolution_change_resets`: change input texture size → pairing/state cleared, `NotReady` until new result.
  - `decontamination_reduces_edge_fringe` and `decontamination_off_keeps_source_color`.
  - `temporal_blend_bounded`: `temporal_blend` 0 and 1 produce expected matte values on synthetic mask sequence; no unbounded history (pinned sources ≤ 2, one completed tuple).
  - `inference_input_readback_is_model_resolution`: 1920×1080 input with `resolution = 256` increments `readback_bytes` by `256 * 256 * 4`, not a full-frame readback.

- [ ] **Step 2: Run `cargo test -p design_engine --test matte` — expect FAIL.**

- [ ] **Step 3: Implement** matte node/shader/worker wiring; add `matte_refine` WGSL (mask upscale with bilinear, optional small blur controlled by resolution ratio) and `decontaminate` WGSL (3×3 guided color ratio: foreground = (source - (1-a)*bg_estimate) / max(a, eps) clamped, where bg_estimate is neighborhood average of pixels with a≈0; for a=1 output source). Keep bounded.

- [ ] **Step 4: Run test — expect PASS (or GPU skip).**

- [ ] **Step 5: Commit** (`feat: core.matte with frame pairing, decontamination and bounded temporal state`).

---

### Task 13: Profiling integration (FrameStats, GPU timers, editor/headless dump)

**Files:**
- Create/modify: `engine/src/profile/mod.rs` (FrameStats already from Task 4; add formatting/serialization helper)
- Modify: `engine/src/graph/runtime.rs`, `engine/src/gpu/context.rs`, `engine/src/gpu/timer.rs`
- Test: `engine/tests/profile.rs`

**Interfaces:**
- Consumes: Task 4 skeleton, Task 7 timer, Task 6 IO counters.
- Produces:
  - `GraphRuntime::begin_frame(&mut self, frame: &FrameContext)` resets per-frame stats (`cooked_this_frame = 0`, `upload_bytes/readback_bytes` from GPU counters, `dropped_frames` from worker/camera), sets `last_frame_id`, evicts caches per §5.3 and updates `cached_texture_bytes`, measures `cpu_prepare_us`/`cpu_submit_us` around cook+submit phases, `cpu_wait_us` around explicit waits (`wait_all`/readback).
  - `FrameStats::to_json_line(&self) -> String` (serde_json).
  - `ProfileRecorder` optional: `record(&FrameStats)`, `summary()` p50/p95 for cpu/gpu/total over collected frames (for bench/headless).

- [ ] **Step 1: Write failing tests**:
  - `stats_show_cook_count`: request graph after begin_frame → `cooked_this_frame` equals cooked nodes, `cook_count` cumulative; second request same frame doesn't increase `cooked_this_frame`; new frame time-dependent recooks while static cached doesn't.
  - `gpu_timestamp_never_cpu`: when timer unsupported `gpu_execution_us` is None; when supported it is Some and `cpu_submit_us` exists independently.
  - `upload_readback_counters`: upload/readback increment counters for next `begin_frame`.

- [ ] **Step 2: Run test — expect FAIL.**

- [ ] **Step 3: Implement** integration; ensure runtime passes `gpu` and collects counters only once per frame (no per-frame readback except explicit capture/tests/timer query).

- [ ] **Step 4: Run test — expect PASS.**

- [ ] **Step 5: Commit** (`feat: per-frame profiling with gpu timers and counters`).

---

### Task 14: Editor app skeleton — window, device, canvas, node add/connect, inspector, viewer, bypass

**Files:**
- Create: `apps/editor/Cargo.toml` (package `editor`, deps `design_engine`, `wgpu`, `winit`, `egui`, `egui-wgpu`, `egui-winit`, `pollster`, `log`, `env_logger`)
- Create: `apps/editor/src/main.rs`, `app.rs`, `canvas.rs`, `inspector.rs`, `viewer.rs`
- Modify: root `Cargo.toml` workspace members
- Test: unit tests in `canvas.rs` (hit testing/graph edits) and `inspector.rs` (param editing roundtrip); manual smoke checklist in `docs/editor-smoke-checklist.md`

**Interfaces:**
- Consumes: Task 3–13, `GraphRuntime::request_sink`, `PresentTarget`, `Document`, `NodeRegistry`, `register_core_ops`.
- Produces:
  - `EditorApp` owning `wgpu::Surface`, `GpuContext::from_device(Arc<Device>, Arc<Queue>, info, GpuConfig::default())`, `egui_wgpu::Renderer`, `Document`, `GraphRuntime`, `UndoStack` (Task 15), `Viewer`.
  - Canvas: pan (drag empty space), zoom (scroll), node rects at `NodeDoc.pos`, ports as circles, click output port then input port creates wire (validates via `Document::validate` / runtime sync), drag nodes updates `pos` via command, Delete removes selected node, toolbar/menu "Add node" lists registry kinds, error toast shows `EngineError`.
  - Inspector: renders each `ParamSpec` via appropriate widget (`Checkbox`, `DragValue`, `ComboBox`, `TextEdit`), applies via command (Task 15) or direct doc mutation now (undo arrives Task 15 — implement direct mutation + `sync` in Task 14, refactor to commands in Task 15 without changing behavior).
  - Viewer: offscreen target `TextureDesc` 1280×720 `Rgba8UnormSrgb` with `RENDER_ATTACHMENT | TEXTURE_BINDING`; find `core.output` node (first in doc) and call `runtime.request_sink` with `PresentTarget { view, format }`; register with egui via `Renderer::register_native_texture`; if no output node or cook error, show error text + last frame.
  - Bypass: checkbox on selected node toggles `NodeDoc.bypass`, syncs runtime.
  - CLI args: `--graph <path>` optional, `--perform` (Task 16), `--check-headless <path>` maybe not now.

- [ ] **Step 1: Write failing unit tests** (logic modules, no egui): canvas hit-test node/port at zoom/pan transforms; wire drag from output to matching input returns valid Wire, mismatched type rejected, cycle rejected; delete node removes wires; inspector editing enum/float rejects invalid and accepts valid.

- [ ] **Step 2: Run `cargo test -p editor` — expect FAIL.**

- [ ] **Step 3: Implement** winit/egui/wgpu window loop (surface config with sRGB format, resize handling, update `SurfaceConfiguration`, egui input/output, render pass drawing UI then egui), modules above. Ensure egui and engine share the same device/queue. `Document::validate` before sync; on error keep previous doc.

- [ ] **Step 4: Run tests — expect PASS; run `cargo run -p editor` manually on dev machine and verify canvas drag, add node, connect, inspector, viewer, bypass, error badge.**

- [ ] **Step 5: Commit** (`feat: editor app with canvas, inspector, viewer and bypass`).

---

### Task 15: Undo/redo commands and save/load UI

**Files:**
- Create: `apps/editor/src/commands.rs`
- Modify: `apps/editor/src/app.rs`, `canvas.rs`, `inspector.rs`
- Test: unit tests in `commands.rs`

**Interfaces:**
- Consumes: Task 14.
- Produces:
  - `pub enum Command { AddNode(NodeDoc), RemoveNode { node: NodeDoc, wires: Vec<Wire> }, Connect(Wire), Disconnect(Wire), SetParam { node: NodeId, key: String, old: Option<ParamValue>, new: ParamValue }, MoveNode { node: NodeId, from: [f32; 2], to: [f32; 2] }, RenameNode { node: NodeId, from: String, to: String }, SetBypass { node: NodeId, from: bool, to: bool } }`
  - `pub struct UndoStack { done: Vec<Command>, undone: Vec<Command>, limit: usize }` (`limit` default 100) with `apply(&mut self, doc: &mut Document, registry: &NodeRegistry, cmd: Command) -> Result<(), EngineError>` (applies + validates; clears redo), `undo(&mut self, doc: &mut Document, registry: &NodeRegistry)`, `redo(...)`, `can_undo()`, `can_redo()`.
  - App shortcuts: Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y; Ctrl+S saves current path (or text field path, default `project.dgraph`); Ctrl+O loads path from text field; runtime re-synced after each document change (preserving state for unchanged nodes).
  - Save/load errors shown as toast, document unchanged on failed load.

- [ ] **Step 1: Write failing tests**: each command apply→undo restores exact `Document` equality; redo re-applies; new command clears redo stack; limit 100 drops oldest; invalid command (connect cycle) returns error and leaves doc unchanged; save/load roundtrip uses `Document::save/load`.

- [ ] **Step 2: Run `cargo test -p editor` — expect FAIL.**

- [ ] **Step 3: Implement** commands, undo stack, UI wiring; remove direct mutation paths from Task 14. Loading a doc replaces document and clears undo stacks; reset runtime state for replaced nodes via `sync`.

- [ ] **Step 4: Run tests — expect PASS; manual smoke save/edit/undo/redo/load on dev machine.**

- [ ] **Step 5: Commit** (`feat: editor undo/redo and graph save/load`).

---

### Task 16: Perform Mode, shader hot reload wiring, editor smoke checklist

**Files:**
- Modify: `apps/editor/src/app.rs`, `main.rs`, `viewer.rs`
- Create: `apps/editor/src/perform.rs`, `docs/editor-smoke-checklist.md`
- Test: unit tests for perform state machine (no window) + manual checklist

**Interfaces:**
- Consumes: Task 7 `ShaderSet`, Task 14–15.
- Produces:
  - `PerformMode` toggle (F11 or Tab): when on, stop drawing egui panels/canvas; request `core.output` sink with `PresentTarget` pointing at the swapchain texture view directly each frame (no offscreen viewer copy); window fullscreen via winit; `Esc` exits perform (or restores window).
  - Hot reload: editor polls `engine/shaders` dir every 500 ms (or path from env `DESIGN_ENGINE_SHADERS_DIR`); calls `ShaderSet::reload_changed`; on errors show overlay/toast with shader name+message, keep old pipelines; on success clear overlay.
  - Editor error badges for nodes from `GraphRuntime::node_error`.

- [ ] **Step 1: Write failing test** for a pure `PerformState` (offscreen vs surface target choice, toggle transitions) and hot-reload poll scheduling (given clock, reloads at most once per 500ms; errors retained until success).

- [ ] **Step 2: Run tests — expect FAIL.**

- [ ] **Step 3: Implement** perform target path, hot reload polling, overlays; write `docs/editor-smoke-checklist.md` covering: launch, add/connect nodes, inspector, viewer updates, bypass, undo/redo, save/load, Perform Mode fullscreen + Esc, corrupt WGSL file shows error and keeps rendering, fix WGSL recovers.

- [ ] **Step 4: Run unit tests — expect PASS; execute manual checklist in a real window (required before release).**

- [ ] **Step 5: Commit** (`feat: perform mode and shader hot reload in editor`).

---

### Task 17: Photobooth example (graph + README, no bundled assets)

**Files:**
- Create: `examples/photobooth/photobooth.dgraph`
- Create: `examples/photobooth/README.md`
- Modify: `README.md` (link example + how to run)
- Test: none runtime (graph validate test in `engine/tests/examples.rs` loads and validates the `.dgraph` with core registry)

**Interfaces:**
- Consumes: Task 8–10, 12, 14–16.
- Produces:
  - `photobooth.dgraph`: `core.camera` → `core.matte` → `core.transform` (fit to cover size) → `core.composite` (foreground = transformed foreground, background = `core.image` cover) → `core.color` → `core.output`. Paths/params placeholders clearly user-supplied (`assets/cover.png`, `models/matting.onnx`); no asset files committed.
  - README: steps to put own cover + licensed model, launch `cargo run -p editor -- --graph examples/photobooth/photobooth.dgraph --perform`, expected behavior when assets missing (clear node error, held/black output).
  - `engine/tests/examples.rs`: parse + validate `examples/photobooth/photobooth.dgraph` against `register_core_ops` registry succeeds; no missing nodes/ports.

- [ ] **Step 1: Write failing test** `examples/photobooth graph validates`.
- [ ] **Step 2: Run test — expect FAIL (file missing).**
- [ ] **Step 3: Create graph + README; run test — expect PASS.**
- [ ] **Step 4: Commit** (`docs: photobooth example graph and setup guide`).

---

### Task 18: Benchmarks and VRAM validation harness

**Files:**
- Create: `engine/benches/workloads.rs`, `engine/Cargo.toml` dev-dep `criterion`
- Create: `docs/benchmarks.md` (how to run, what to record, TouchDesigner comparison rules)
- Test: bench compiles (`cargo bench -p design_engine --no-run`)

**Interfaces:**
- Consumes: Task 4–13; use `GpuContext::new_headless`, `GraphRuntime`, fake camera frame source (deterministic 1080p RGBA frames) to avoid camera hardware dependency.
- Produces:
  - Four criterion benches matching spec workloads: (1) 1080p synthetic source → 10 image ops → output; (2) source → 512px fake inference (fixed latency) matte → 25 repeated paired frames (steady state with pinned pairing slots: ≤ 2 sources + last completed tuple) → composite; (3) two sources → two inference workers → two outputs; (4) editor runtime with viewer vs perform-mode style sink (no UI).
  - Harness prints `FrameStats` JSON lines (p50/p95 computed by `ProfileRecorder` for CPU prepare/submit/total and `texture_bytes` peak) with `--sample-size` kept small; docs specify 30-min dropped-frame run and VRAM peak measurement via `nvidia-smi`/Task Manager separately on target GPU, plus TouchDesigner comparison eligibility (≥4GB VRAM machine only).
  - No CI gate on bench timing.

- [ ] **Step 1: Write bench harness + docs; run `cargo bench -p design_engine --no-run` — expect compile PASS.**
- [ ] **Step 2: Run one quick bench sample on dev GTX 950 (`cargo bench -p design_engine -- --sample-size 10`) and record results in `docs/benchmarks.md` (clearly labeled single run, not claims).**
- [ ] **Step 3: Commit** (`test: benchmark workloads and vram validation notes`).

---

## Self-Review

1. **Spec coverage:** graph/ports/versions/cook/reset → Tasks 1–4; clocks/pairing → Tasks 5, 10, 12; params/serialization → Tasks 2–3; GPU pool/budget/passes/profiling → Tasks 6–7, 13; ops → Tasks 8–9, 12; camera/inference → Tasks 10–11; errors → Tasks 1–4, 8–12; editor L1 → Tasks 14–16; photobooth → Task 17; benchmarks/VRAM → Task 18. Coverage complete.
2. **Step scan:** every task has a failing test (or logic test for UI), run step, implementation step with exact signatures/values, pass check, commit. No TBD/"handle edge cases".
3. **Type consistency:** `NodeId`, `Value`, `ParamValue`, `Document`, `NodeSpec`, `GraphRuntime`, `FrameContext`, `SinkCtx`, `TextureHandle`, `TextureDesc`, `GpuContext`, `InferenceBackend`, `FrameStats`, `UndoStack` names/signatures match across tasks.
4. **Review Focus:** malformed `.dgraph` tests → Task 3; scheduling/invalidation → Task 4; texture lifetime/budget → Task 6 (and Task 8/12 usage); pairing under latency/drops → Tasks 5, 12; boundary failures → Tasks 8 (image), 9 (capture), 10 (camera), 11 (model), 12 (inference/matte), 7/16 (WGSL).
5. **Proportion:** plan defines interfaces, exact keys, test assertions; no full implementation bodies except acronym-free algorithm notes.

**Decisions made by the planner (not in spec):** `bypass: bool` on `NodeDoc` (serde default false); color params `tint_r/tint_g/tint_b` instead of a vec3 param type; exact op parameter keys/ranges listed in Task 8; `core.capture` trigger kept until successful save; `core.composite` allows one `None` `source_frame_id` (static background) and errors only when both are tagged and differ; editor save/load uses a path text field (no file dialog dependency).
