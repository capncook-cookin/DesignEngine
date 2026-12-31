# Design — v0 Engine Core + L1 (2D realtime node engine)

Date: 2026-12-31
Status: draft for approval
Context: [`docs/handoffs/native-engine-handoff.md`](../../handoffs/native-engine-handoff.md)

## 1. Intent

Native, open-source realtime node-based graphics engine, inspired by TouchDesigner, targeting Windows first and a ≤2GB VRAM 2D/photobooth profile. First release ships a generic 2D engine core, minimal editor, and a photobooth example outside the core.

Not affiliated with Derivative/TouchDesigner. No `.toe`/`.tox` compatibility, no Python CLI, no "faster than TouchDesigner" claims.

## 2. Goals and non-goals

Goals (this design):

- L0 core: graph runtime, typed ports, pull-based lazy cook, version/invalidation/reset, independent clocks, parameter schema, versioned serialization, GPU texture pool with ownership/fence, profiling, headless execution.
- L1: 2D node set, minimal egui editor (canvas, wires, params, viewer, bypass, undo/redo, save/load, Perform Mode), WGSL hot reload, photobooth example using core nodes only.
- Windows x64, Rust, `wgpu` (DX12 first, WGSL), `winit`, `egui`, ONNX Runtime behind a swappable Rust adapter.
- Correct frame pairing between camera, inference, and presentation.

Non-goals (v0/L1):

- 3D, geometry/camera/light/material, particles, timeline/animation, component nesting, scripting/Python, data tables, plugin ABI.
- NDI/DMX/network protocols, multi-window editor, package manager, `.toe`/`.tox` import.
- macOS/Linux releases (code stays portable where free).
- QR, printing, staff, download flow, Node/web integration.
- Bundled album artwork, Steve Lacy assets, or any model/asset without verified license.
- Telemetry; camera frames stay local by default.
- Custom user-authored WGSL shader node (hot reload covers engine shader files).

## 3. Approaches considered

1. **Cook scheduling: push vs pull.** Push cooks everything every frame and wastes work on unviewed branches. Pull cooks only what a consumer (viewer, output, capture) requests, matches TouchDesigner's model, and lets caching skip unchanged nodes. Chosen: **pull**.
2. **GPU API: raw Vulkan/DX12 vs `wgpu`.** Raw Vulkan buys little here (GTX 950, 2GB target) and adds platform/backing cost. Chosen: **wgpu with DX12 backend first**; no raw backend work in v0.
3. **Crate layout: multi-crate workspace vs one engine crate.** Multi-crate adds interfaces before the API is stable. Chosen: **one `engine` library crate with modules** (`graph`, `gpu`, `ops`, `io`, `inference`, `profile`), one `apps/editor` binary, `examples/photobooth`; split only when a real external consumer or plugin boundary exists.
4. **Graph format: JSON vs binary.** Binary is faster to load but opaque and version-migration-hostile early. Chosen: **versioned JSON** with extension `.dgraph`; revisit binary only if load-time benchmarks justify it.
5. **Source/matte frame pairing: delay ring buffer vs motion propagation.** Motion propagation is harder to make correct and test. Chosen: **bounded source ring buffer for v0**; motion/tracking is a later option.
6. **Matte temporal state: inside matte op vs generic feedback node.** Matte refinement needs matte-specific state (confidence, decontamination history). Chosen: **bounded temporal state inside `core.matte`** plus a generic `core.feedback` op for explicit single-frame feedback elsewhere.

## 4. Repository layout

```
engine/                      # library crate: design_engine
  src/
    graph/                   # document, ports, versions, cook scheduler, serialization
    gpu/                     # device, textures, pool, passes, pipeline cache, readback, timestamps
    ops/                     # built-in 2D operators
    io/                      # camera capture, image load/save, PNG capture
    inference/               # backend trait + ONNX Runtime adapter
    profile/                 # frame stats, budgets
  shaders/                   # WGSL sources (hot-reloadable)
  tests/                     # headless CPU + GPU integration tests
  benches/                   # criterion benchmarks (not CI gates)
apps/editor/                 # egui + winit desktop app: editor + Perform Mode
examples/photobooth/         # example app/graph; user-supplied assets only
docs/
```

Rust edition 2024, Apache-2.0. Windows x64 is the only release target for v0.

## 5. Graph model

### 5.1 Ports and values

```rust
enum PortType { Texture, Tracks, Control }

enum Value {
    Texture(TextureRef),   // handle + metadata; see §8.1
    Tracks(TracksFrame),   // landmarks + confidence + source_frame_id
    Control(ControlValue), // scalar/vec2/vec4/bool
}

struct TextureRef {
    handle: TextureHandle,             // ref-counted pooled texture
    source_frame_id: Option<u64>,      // set by producers (camera/matte); preserved by pure ops
    color_space: ColorSpace,           // implied by format; see §9.1
}
```

Every texture producer or transformer preserves the input `source_frame_id` unless it creates a genuinely new frame; nodes that require pairing check it. `Tracks` is part of the public data model in v0 but no built-in node produces it (synthetic test fixtures only; tracking backend is L2+). Ports are named, typed, and directional (`Input`/`Output`). A wire connects an output port to an input port of the same `PortType`; mismatch is rejected at connect time and at load time. No `Any` port. `Geometry`, `Table`, `Script` are future port types, not stubs now.

`NodeKind` is a stable string ID (e.g. `core.resize`). Each kind registers a `NodeSpec`: version, display name, input/output port descriptors, parameter schema, time-dependency declaration, bypass behavior, factory. Node kinds are Rust types compiled in; registry order is deterministic.

### 5.2 Document vs runtime

- `Document`: serializable graph state — nodes (`NodeId`, kind, kind version, name, parameter overrides, editor position), wires, format version. No GPU resources, no clocks, no caches.
- `NodeRuntime`: per-node GPU resources, state (feedback/history), parameter values, output cache, error state. Owned by `GraphRuntime`, not by `Document`.
- `GraphRuntime::sync(&Document)` reconciles runtime to document: adds/removes nodes, updates wires, applies parameter changes, preserves runtime state for unchanged nodes. A reset is triggered explicitly when a stateful node's source identity, resolution, seek, or input format changes.
- Editor selection, zoom, and undo stack are editor state, not part of `Document`.

### 5.3 Versions, invalidation, cook

Each runtime node tracks:

- `param_version: u64` — incremented when a parameter value actually changes.
- `input_versions: Vec<u64>` — upstream output versions for each connected input (0 if unconnected).
- `topology_generation: u64` — bumped on any wire add/remove affecting the node.
- `time_dependent: bool` — from kind/params (clock-driven nodes, feedback, animation).
- `last_cook_key: Option<CookKey>` and cached output values with per-port `output_version: u64`.
- `state_reset_count: u64` (diagnostics).

`CookKey` = `(param_version, input_versions, topology_generation, if time_dependent { Some(frame_id) } else { None })`. `frame_id` is the presentation frame id (`u64`); float presentation time is never part of the key.

`output_version` identifies the produced value and changes only when the node actually cooks successfully (e.g. hash of `(node_id, port_index, CookKey)`); a cache hit keeps the version, so downstream keys stay stable. `input_versions` are read after requesting the connected inputs, so a downstream node always keys on the versions its upstream nodes actually produced this cook.

Cook algorithm (`GraphRuntime::request_output(node, port, frame_ctx)`):

1. Recursively request connected inputs for this node in deterministic port order.
2. If any required input failed, mark this node failed with `CookError::Upstream`; do not cook it.
3. If `last_cook_key` equals current key and cached output exists, return cached output without cooking.
4. Otherwise call `node.cook(&mut NodeCookCtx)` once; store outputs and key.
5. Errors are cached for the current key (so downstream does not retry the same failing cook within a frame) and clear when inputs/params change or next time-dependent frame.
6. Output cache eviction: at `begin_frame`, any node that was not requested during the frame that just ended has its cached output `Value`s, error cache, and `last_cook_key` dropped (its `TextureHandle`s release to the pool; internal stateful state such as feedback/matte slots is kept). Bounded cache lifetime: unviewed branches never pin VRAM across frames, and requesting them again recooks. `FrameStats::cached_texture_bytes` reports bytes held by runtime output caches.

Sink nodes (`core.output`, `core.capture`) have input ports only; the host requests them via `GraphRuntime::request_sink(node_id, &mut SinkCtx, frame_ctx)`. `request_sink` pulls the sink's inputs exactly as above, then runs the sink action (present to viewer/Perform target, or capture). `core.capture` is armed by an explicit host call `GraphRuntime::trigger_capture(node_id)` (editor button or CLI); the next sink cook consumes the pending trigger, does one readback + PNG write, and clears it. No polling params for triggers.

Graph cycles are rejected at wire creation and load. Explicit feedback (`core.feedback`) is an internal one-frame state, not a graph cycle. v0 cooks single-threaded on the render thread in deterministic order; independent-node parallelism is not in v0. Async producers (camera, inference) run on their own threads and deliver frames/state via bounded channels; graph cook is synchronous.

`NodeCookCtx` provides `FrameContext`, input `Value`s, `&mut GpuContext`, parameter values, and `reset()` notification.

### 5.4 Reset rules

Stateful nodes (`core.feedback`, `core.matte`, temporal blur/filter) expose `reset()`. Runtime calls it when:

- input source identity changes (e.g., different camera device or file),
- input resolution or format changes,
- graph load/reload replaces a node,
- explicit user reset,
- camera stall/foreground-loss detector fires (see clock section).

State is always bounded; no unbounded history.

## 6. Clocks and frame pairing

Three independent clocks:

- **Capture clock**: camera frames with `source_frame_id: u64` and capture timestamp.
- **Inference clock**: inference jobs tagged with `source_frame_id`; bounded queue depth 1 (latest pending job wins; stale results dropped).
- **Presentation clock**: presentation frames with monotonically increasing `frame_id`, presentation time, delta.

`FrameContext` carries presentation frame id/time; producers attach their own IDs. Compositing must pair the same `source_frame_id` between source image and matte.

`core.camera` output is the newest captured frame (latest-wins bounded queue from the capture thread); it carries `source_frame_id`. `core.matte` owns the inference pairing with **pinned slots, not age-based eviction**, so slow inference can never livelock:

- `in_flight: Option<(source_frame_id, TextureRef)>` — source pinned for the single running inference job; released only when that job's result arrives or on reset.
- `pending: Option<(source_frame_id, TextureRef)>` — newest source waiting for the next job; replaced by a newer source on each cook.
- `completed: Option<MatteOutputs>` — last completed matched tuple `(source N, matte N, foreground N)`.

Cook sequence:

1. Drain worker results (`try_recv`). A result whose id matches `in_flight` builds a tuple from the pinned source (matte upscale/refine, decontamination), stores `completed`, clears `in_flight`. Any other id is stale and dropped.
2. Read the input texture with id N. If N differs from the `in_flight` and `pending` ids, store it as `pending` (replacing an older pending, dropping its handle).
3. If `in_flight` is empty and `pending` is Some, move `pending` to `in_flight` and submit one tagged inference job (queue depth 1, at most one job in flight, never blocks the cook).
4. Emit `completed` (hold) with `foreground`, `matte`, and `source` all tagged with the same matched `source_frame_id`; if none exists yet, return `CookError::NotReady` (the sink holds the previously presented frame, black on cold start, and shows status).

Pinned sources are ≤ 2 plus the completed tuple, independent of inference latency and camera frame rate: a result arriving after any number of newer frames still pairs with its own pinned source, so latency cannot starve the node. A completed tuple is only ever built from the source with the same id, so a new source is never combined with an old matte; superseded camera frames simply never reach matte. Reset temporal state and clear all slots when input source identity changes, resolution/format changes, capture stalls (> 500 ms without a frame, configurable), or the camera reports foreground loss.

Consumers that must stay paired (composite) use `core.matte`'s `source` output alongside `foreground`/`matte`, so pairing is guaranteed by graph wiring; any node that detects mismatched `source_frame_id` across paired inputs returns a cook error. Latency (`inference_latency_frames`, dropped frames) is recorded per frame.

## 7. Parameters and serialization

### 7.1 Parameters

Node kind declares schema entries: key, type (`Bool`, `Int`, `Float{min,max,step}`, `Enum`, `String`), default, label. `ParamValue` variants match. Document stores only non-default overrides; runtime resolves full values from schema + overrides. Setting validates type/range and increments `param_version` only on real change. Unknown node kind or unknown parameter key is a load error for v0.

### 7.2 Graph file `.dgraph`

JSON, UTF-8, human-readable, deterministic key order where practical:

```json
{
  "format_version": 1,
  "nodes": [
    { "id": 1, "kind": "core.image", "kind_version": 1, "name": "Cover",
      "params": { "path": "assets/cover.png" }, "pos": [120, 80] }
  ],
  "wires": [
    { "from_node": 1, "from_port": "image", "to_node": 2, "to_port": "image" }
  ]
}
```

- `format_version` gates migrations; loader rejects newer versions with a clear error.
- `kind_version` allows per-node migration; loader rejects unknown kind/version with path context.
- Save is atomic (write temp file in same directory, then rename).
- Load validates wires, types, parameter ranges, and cycle freedom before building runtime; errors identify node/port.
- `NodeId` is `u64`, assigned by the document and stable across save/load; editor positions stored separately from runtime.

## 8. GPU model

Single `GpuContext` owns `wgpu::Device`/`Queue`, sampler cache, pipeline cache, texture pool, timestamp state. DX12 backend preferred on Windows. WGSL shader modules compiled from `engine/shaders/` (hot-reloadable).

### 8.1 TextureHandle and ownership

```rust
struct TextureHandle(Arc<PooledTexture>); // cloneable handle; see lifetime below

struct PooledTexture {
    id: TextureId,
    device: DeviceId,
    desc: TextureDesc,        // size, format, usage, mip_levels, sample_count
    owner: OwnerTag,          // node id or pool/transient
    last_submission: Option<SubmissionIndex>,
}
```

`TextureHandle` is a ref-counted cloneable handle (`Arc<PooledTexture>`). Node output caches, downstream values, and the egui viewer each hold clones; the backing texture is reclaimable only when the last clone drops and its `last_submission` has completed, so a handle still held by a viewer or another cache cannot be reused underneath it. `PooledTexture`'s drop returns the entry to the pool's pending-reclaim list; actual reuse happens only after the submission fence check. `sync` removing a node simply drops its references.

`Destination`/`Source` usage flags are explicit. Formats used in v0: `R8Unorm` (matte), `Rgba8UnormSrgb` (all color image ports/ops), `Rgba16Float` (only where a specific op documents it; not default), `Rgba8UnormSrgb` surface target for output. One 1920×1080 reference: R8 ≈ 1.98 MiB, RGBA8 ≈ 7.91 MiB, RGBA16F ≈ 15.82 MiB.

### 8.2 Pool and fences

- Pool keys free textures by `(size, format, usage)`; allocation reuses only completed textures.
- Every queue submission returns a `SubmissionIndex`; textures written/read by that submission record it.
- A texture is not reused while its `last_submission` may still be in flight. Pool checks completion cheaply (maintain/poll) and keeps a pending-reclaim list. If pool is empty, allocate a new texture up to budget; only when budget is hit does it wait on the oldest submission, else returns `GpuError::BudgetExceeded`.
- Explicit `TextureHandle::bytes()` and per-node `bytes()` feed accounting; `texture_bytes`, `cached_texture_bytes`, `upload_bytes`, `readback_bytes` are reported per frame. Node output caches are evicted per §5.3 so cache bytes stay bounded.
- Default texture budget for the 2D profile: 512 MiB (`GpuConfig::texture_budget_bytes`), configurable via CLI/config; exceeding returns an error surfaced in editor/CLI rather than OOM.
- No hidden CPU fallback in production paths. Tests may use any adapter for logic, never as GPU performance evidence.

### 8.3 Passes and pipeline cache

Abstraction covers render and compute passes, 2D/3D/array textures, buffers, and samplers — not only fullscreen 2D. Pipelines cached by `(shader_hash, entry_point, formats, bind group layout)`. Uploads via staging buffers + copy; readback (capture/tests) via staging buffer with explicit map, never per-frame implicit readback.

### 8.4 Hot reload

Shader files watched/polled; on change, affected pipelines recompile. Compile failure keeps the previous working pipeline and surfaces the WGSL error in the editor; success swaps pipelines at frame boundary.

## 9. Built-in operators (L1)

| Kind | Inputs | Outputs | Notes |
|---|---|---|---|
| `core.image` | — | Texture | Load still image from param path; reloads on path change; state resets. |
| `core.camera` | — | Texture | Capture thread, bounded frames; `source_frame_id` tag. No Tracks port in v0 (no stub port). |
| `core.resize` | Texture | Texture | Scale/fit/crop; output format/size explicit. |
| `core.color` | Texture | Texture | Exposure/gamma/contrast/saturation/tint. |
| `core.matte` | `image` Texture | `foreground` Texture (sRGB color + straight alpha = matte), `matte` Texture (R8), `source` Texture (matched source) | Inference at configured resolution; edge refine + color decontamination; owns bounded source ring and pairing per §6; all three outputs share one `source_frame_id`. |
| `core.blur` | `image` Texture | `image` Texture | Separable Gaussian; bounded taps; premultiplies RGB by alpha before filtering and unpremultiplies after so straight-alpha foregrounds do not halo; preserves `source_frame_id`. |
| `core.transform` | `image` Texture | `image` Texture | 2D affine, sampler clamp; explicit output size; preserves `source_frame_id`. |
| `core.composite` | `foreground` Texture, `background` Texture | `image` Texture | Straight-alpha over in linear light: `out = fg * a + bg * (1 - a)`; foreground/background must have equal dimensions (use resize/transform first, else cook error); output is sRGB-encoded RGBA (opaque if background opaque); both inputs must carry the same `source_frame_id` or be `None`. |
| `core.feedback` | `image` Texture | `image` Texture | Explicit 1-frame state, bounded resolution, reset input/param; no hidden cycles; output `source_frame_id = None` (a new frame, never paired with a source). |
| `core.output` | `image` Texture | — | Sink; host calls `request_sink`; viewer/Perform Mode supplies the presentation target. |
| `core.capture` | `image` Texture | — | Sink; host calls `trigger_capture` then `request_sink`; one explicit readback + PNG write. |

Port names, types, and the pairings above are the v0 contract; exact parameter keys are settled in the implementation plan from this spec. No CPU fallback ops; no hidden nodes. `core.composite` bypass passes `foreground`; other texture ops bypass by passing their first input `image`.

### 9.1 Color space (v0)

All color image ports use `Rgba8UnormSrgb`. Shaders sample sRGB textures (hardware decodes to linear), do math in linear light, and write to an sRGB target (hardware encodes). `R8Unorm` is linear mask data, never color. Foreground output from `core.matte` is straight-alpha (sRGB-encoded color + linear alpha = matte); `core.composite` decodes, premultiplies, and composites in linear light. `core.output` writes to the swapchain target using its sRGB format; display conversion is implicit. HDR/linear float working formats are deferred; `Rgba16Float` is not used by any v0 op unless explicitly stated. There is no graph-level color setting.

## 10. Inference adapter

`InferenceBackend` trait: load model (path, provider config), input/output tensor descriptors, `infer(inputs) -> outputs`, resource accounting. ONNX Runtime adapter in `engine/inference`; Windows DirectML first, CUDA benchmarked on target hardware before choosing default. TensorRT only if benchmarking justifies it. Model path is a `core.matte` parameter; no model bundled until license review. Missing/invalid model produces a node error, not a crash. Inference runs off the render thread; workspace/memory accounted outside the texture pool (target ≤256 MiB weights + ≤512 MiB workspace, to be measured).

## 11. Error model

```rust
enum EngineError {
    Graph(GraphError),        // bad wire, cycle, unknown node/kind/port
    Param(ParamError),        // type/range/unknown key
    Gpu(GpuError),            // device lost, budget exceeded, readback/shader failure
    Io(IoError),              // camera/image/capture
    Inference(InferenceError),
    Serialization(FormatError),
    Cook(CookError),          // node failure or Upstream(node, cause)
}
```

Runtime never panics on bad user input/graph/IO; node cooks return `Result`. Failures are cached per cook key and surfaced on the node in the editor and in CLI stderr with node id/kind/port. Device loss is fatal for the session in v0 (clear error; no silent recreate). Headless CLI exits non-zero on load/cook/validation failure.

## 12. Editor (L1)

`apps/editor`: egui + winit + wgpu (`egui-wgpu`). Features:

- Canvas: pan/zoom, node boxes, ports, wire drag/connect, select/move, delete.
- Parameter inspector for selected node, validated against schema.
- Viewer: displays `core.output` texture via egui; does not force cooking of unviewed branches.
- Node bypass toggle (pass-through per node spec; texture ops pass first texture input).
- Undo/redo: command stack over `Document` mutations (add/remove node, connect/disconnect, set param, move, rename), bounded (100 entries); runtime synced after each committed command.
- Save/load `.dgraph`; error dialogs include node/port path.
- Perform Mode: hides editor/network UI, presents output fullscreen/window with minimal overhead.
- Shader error overlay and node error badges.

Out of editor scope: copy/paste, multi-window, custom shader authoring, 3D viewport, timeline.

## 13. Photobooth example

`examples/photobooth`: graph + app using only core nodes (`core.camera` → `core.matte` → composite with user-provided cover/mask → `core.color`/`core.output`, optional `core.feedback`). Assets (album cover, mask, model) are user-supplied or CC0/self-made; repo contains none. Missing asset/model shows a clear error. No QR/printing/download/staff logic in repo.

## 14. Profiling

Per presentation frame `FrameStats`:

- `cpu_prepare_us`, `cpu_submit_us`, `cpu_wait_us` (kept separate),
- `gpu_execution_us` from timestamp queries when `TIMESTAMP_QUERY` is available (else `None`, never approximated from CPU submit time),
- `cook_count`, `cooked_this_frame`, `last_frame_id`,
- `texture_bytes`, `cached_texture_bytes`, `upload_bytes`, `readback_bytes`,
- `inference_latency_frames`, `dropped_frames`.

Exposed in editor performance panel; headless mode can dump JSON stats per run. Allocation/copy avoidance is a review criterion on every node.

## 15. Testing and verification

- **CPU/headless graph tests** (no GPU): invalidation/version rules, lazy pull (unviewed branch not cooked), cycle rejection, parameter validation/versioning, reset triggers, serialization roundtrip and error paths, clock pairing rules.
- **GPU headless integration tests**: offscreen texture render/readback on real adapter; pixel assertions with tolerance; pool reuse/fence accounting; budget exceeded error; readback/upload byte accounting. Tests skip with an explicit message if no adapter; never claim performance from software adapter.
- **Editor smoke**: headless/PTY-limited check where possible; real-window smoke manual checklist in docs. UI surface verified in a real window before release.
- **Benchmarks** (`benches/`, not CI gates): the four handoff workloads (1080p camera → 10/25 image nodes; camera → 512px matte → 25-frame paired history → composite; two cameras → inference → two outputs; editor open vs Perform Mode). Metrics: p50/p95 CPU/GPU/total frame time, dropped frames over 30 min, VRAM baseline/peak, upload/readback bytes/sec, graph load time, pixel correctness.
- All non-trivial logic leaves one runnable check (assert-based self-check or small test file); no test frameworks beyond Rust's built-in test harness/criterion for benches.

## 16. VRAM budget (estimate, to be measured)

| Bucket | Budget |
|---|---:|
| Textures/compositor pool | ≤ 512 MiB |
| Model weights/state | ≤ 256 MiB |
| Inference workspace | ≤ 512 MiB |
| App total target | ≤ 1.25 GiB |

Headroom ~768 MiB inside 2GB. These buckets exclude surface/swapchain, egui, driver, and desktop-shared VRAM, so validate with real measurements on the target 2GB GTX 950 with a display attached before claiming the ≤2GB target. No full-HD multi-frame history; matte/history use R8 where sufficient; pairing pins ≤ 2 sources plus the last completed tuple.

## 17. Implementation slices (for the plan)

1. Workspace, `engine` crate skeleton, graph/params/document/serialization, CPU graph runtime + tests.
2. GPU layer: device, textures, pool/fences, pipeline cache, WGSL passes, readback, profiling types + headless GPU tests.
3. Core 2D ops (image/resize/color/transform/blur/composite/feedback/output/capture) + tests.
4. Camera IO, clock/pairing ring buffer, inference adapter, matte op (refine/decontamination/reset) + tests.
5. Editor app: canvas/wires/params/viewer/bypass/undo-redo/save-load/Perform Mode/hot reload.
6. Photobooth example, profiling panel, benchmarks, VRAM validation.

Detailed step ordering and test-first checkpoints belong to the implementation plan (`writing-plans`), not this document.

## 18. Open decisions left for implementation

- Exact parameter keys/ranges per op (settled with op specs in the plan, within the table above).
- Matting model choice (RVM/MODNet later; v0 adapter model-agnostic, license reviewed before any model enters repo).
- Default ONNX execution provider after DirectML vs CUDA benchmark on target hardware.
- Exact threshold values (stall timeout, inference resolution) finalized during implementation with defaults noted above.
