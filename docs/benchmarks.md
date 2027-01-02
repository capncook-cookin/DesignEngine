# Benchmarks and VRAM validation

## How to run

```bash
# compile check (no GPU run)
cargo bench -p design_engine --bench workloads --no-run

# quick single run
cargo bench -p design_engine --bench workloads -- --sample-size 10 --nocapture

# default full run
cargo bench -p design_engine --bench workloads
```

Note: `--bench workloads` is required; plain `cargo bench -p design_engine -- <args>` also runs the lib test harness, which rejects criterion flags.

Each benchmark prints one `BENCH_STATS <json>` line (CPU prepare/submit/wait, GPU execution if timestamp query available, p50/p95 from `ProfileRecorder`, `texture_bytes_peak`, last `FrameStats`). `--nocapture` shows them in the terminal. Criterion HTML reports go to `target/criterion/`.

## Workloads

1. `workload1_1080p_source_10_ops` — synthetic 1920×1080 source → 10 ops (alternating `core.color` / `core.transform`) → `request_output`.
2. `workload2_matte_pairing_steady_state` — 1280×720 synthetic source → `core.matte` with fake 5 ms-latency inference backend (512 px model resolution), 25 warmup frames to reach steady state, then paired-frame cook (`foreground` output held from pinned pairing slots).
3. `workload3_two_sources_two_mattes` — two 720p sources → two matte workers (5 ms fake inference) → both outputs pulled per frame.
4. `workload4_viewer_sink_offscreen` / `workload4_perform_sink_direct` — source → color → `core.output` with `request_sink` blit to a 1280×720 `Rgba8UnormSrgb` target (no egui); models editor viewer vs Perform Mode sink path.

Synthetic source and fake inference avoid webcam hardware and ORT/model files; both are deterministic.

## What to record

For each run record:

- GPU/adapter name (printed in `BENCH_STATS.adapter`) and driver version.
- `BENCH_STATS` p50/p95 for `cpu_prepare_us`, `cpu_submit_us`, `cpu_wait_us`, `total_us`, and `texture_bytes_peak` (engine texture pool accounting).
- Criterion mean/interval printed per workload.
- `gpu_p50_us` when timestamp queries are supported (currently `null` on GTX 950 headless).

## Single quick run — dev GTX 950 (not a claim)

One `--sample-size 10` run, Windows 10 x64, NVIDIA GeForce GTX 950, 2027-01-01. Labeled single run only.

| Workload | Criterion time | CPU prepare p50/p95 | CPU submit p50/p95 | total p50/p95 | texture peak |
|---|---|---|---|---|---|
| 1: 1080p source + 10 ops | 3.50–4.99 ms | 3313 / 5346 µs | 1433 / 2486 µs | 4747 / 7716 µs | 91.2 MB |
| 2: matte pairing steady state | 14.3–15.0 µs | 0 / 0 µs | 0 / 0 µs | 0 / 0 µs | 12.0 MB |
| 3: two sources + two mattes | 1.33–4.13 ms | 0 / 13276 µs | 0 / 1782 µs | 0 / 15621 µs | 24.0 MB |
| 4a: viewer sink (offscreen) | 523–609 µs | 461 / 779 µs | 236 / 415 µs | 698 / 1187 µs | 7.4 MB |
| 4b: perform sink (direct) | 516–572 µs | 472 / 814 µs | 244 / 446 µs | 717 / 1264 µs | 7.4 MB |

Notes: workload 2 is a held-pair cook (no GPU work while no new mask); workload 3 p95 spikes when a fake inference result completes and the matte does readback/refine/decontaminate on that frame; perform vs viewer sink differ only by egui/UI cost in the real editor, which this headless bench excludes.

## 30-minute soak and VRAM validation (target GPU, separate from benches)

1. Run the editor with the photobooth graph (`cargo run -p editor --release -- --graph examples/photobooth/photobooth.dgraph --perform`) for 30 minutes on the target GPU (.1% low frame time, dropped frames from HUD/profiling stats).
2. Sample VRAM every 5 s with `nvidia-smi --query-gpu=memory.used --format=csv,noheader` (or Task Manager GPU dedicated memory). Record peak VRAM; pass criteria: steady-state ≤ 2 GB for the 2D/photobooth profile, no monotonic growth over 30 minutes.
3. Record dropped-frame count (`FrameStats.dropped_frames`), adapter, driver version, camera model, and ONNX model name/license.

### Result — dev GTX 950, portable `dist/DesignEngine/editor.exe`, 2027-01-02

Command: `powershell -File scripts\soak.ps1 -Seconds 1800` (photobooth graph, webcam `Wed Camera`, MODNet + MediaPipe selfie parse, DirectML).
Loop fps (editor log, 1788 samples): avg 131.7, range ~111–144 after startup (camera source capped ~17 fps; loop fps is not person fps).
VRAM (`nvidia-smi memory.used`, 10 s samples): 922 MB at t=1s (pre-load), ~1753 MB once models loaded, 300–900 s avg 1716 MB, 900–1804 s avg 1676 MB, last 1774 MB — flat, no upward trend. Peak 1844 MB device-wide (includes desktop/other apps).
Errors: 0 cook errors after the two expected startup `not ready` lines (Webcam, Person Matte). Log: `dist\soak.log`.

## TouchDesigner comparison rules

- Compare only on machines with ≥ 4 GB VRAM; do not claim parity/advantage from benches on lower-VRAM or different-GPU systems.
- Same resolution, same camera fps, same model, same frame count; report both tools' frame times and VRAM with method and versions.
- No comparative claims from the single-run table above.
