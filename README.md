# Native realtime node engine

Open-source native realtime node-based graphics engine, inspired by TouchDesigner. Target Windows first, low-VRAM (≤2GB) 2D/photobooth profile.

Not affiliated with or endorsed by Derivative / TouchDesigner. No `.toe`/`.tox` compatibility promised.

## Status

L0 engine core and L1 first slice implemented: pull-based graph runtime, typed ports, parameter schema, `.dgraph` JSON serialization, GPU texture pool/budget, 2D node set, camera IO, matte inference pipeline (ORT adapter with DirectML static-shape pinning), profiling, editor app (fps HUD, log panel, file dialogs, camera picker/mirror, dirty indicator), Perform Mode, shader hot reload, benchmarks.

L2 slice implemented: hierarchical project model (unique names, network paths, components, display flag), hand tracking (`core.hand_tracking`, structured `Tracks`, `core.tracks_channel`, `core.switch`, `core.transform` control input). Face/Pose tracking and gesture recognition are next slices.

## Roadmap

- **L0** — engine core: graph runtime, typed ports, pull-based cook, clocks, parameter schema, serialization, GPU resource pool, profiling, headless execution.
- **L1** — first open-source release: 2D node set + minimal editor; photobooth as `examples/photobooth`.

## Run

- Editor: `cargo run --release -p editor -- [--graph <path.dgraph>] [--perform] [--no-input] [--bench <secs>]`
- Photobooth example: [`examples/photobooth/README.md`](examples/photobooth/README.md); launch with `scripts\run_photobooth.bat` (perform) or `scripts\edit_photobooth.bat` (editor)
- Hand tracking example: [`examples/hand_demo/README.md`](examples/hand_demo/README.md); download the two ONNX models (git-ignored) then run `target\release\editor.exe --graph examples\hand_demo\hand_demo.dgraph`
- Portable build: `powershell -File scripts\package.ps1` → `dist\DesignEngine\` (editor, ORT/DirectML DLLs, example, local models/assets if present)
- Soak: `powershell -File scripts\soak.ps1 [-Seconds 1800]` → fps + VRAM samples in `dist\soak.log`
- Tests: `cargo test --workspace`
- Editor manual smoke checklist: [`docs/editor-smoke-checklist.md`](docs/editor-smoke-checklist.md)

## Project model

- Networks are hierarchical like TouchDesigner: a `core.comp` node holds a child network (`children` in the `.dgraph` JSON). Double-click a component in the editor to enter its network; **Up** returns to the parent; the toolbar shows the current network path (`/Photo Booth/...`).
- Component ports are derived from boundary nodes inside the network: add `core.comp_in` to expose an input port and `core.comp_out` to expose an output port, both named after the boundary node. v0 boundary ports are `Texture` only. The runtime flattens components at sync (inner nodes get runtime ids above the document ids; top-level ids are preserved) and rewires boundary wires directly.
- Every non-empty node name must be unique inside its network and must not contain `/`; runtime errors show the network path (`upstream: node /Photo Booth/Matte: ...`).
- `display: true` (one per network, editor checkbox **Display**) picks the output node the viewer/Perform Mode presents; without a flag the first `core.output` is used.

## Hand tracking

- `core.hand_tracking` runs MediaPipe Hand Landmarker ONNX (palm detector + hand landmark, user-supplied models) through ORT/DirectML and outputs `preview` (matched source frame with skeleton) and `tracks` (structured `Tracks`: up to 2 hands, 21 landmarks each, handedness, confidence). Pairing matches `tracks.source_frame_id` to the preview frame; no hand → empty tracks + raw preview.
- `core.tracks_channel` picks a hand (`0`/`1`, confidence order) and landmark (`wrist`, `palm`, five `*_tip` names or `0..20`), outputting a `Control` value (`xy`, `x`, or `y`).
- Control values flow only over wires (see [`docs/adr/0001-control-data-over-typed-wires.md`](docs/adr/0001-control-data-over-typed-wires.md)): `core.transform.move` shifts by `(move - 0.5) * output_size * move_gain`; `core.switch` selects between two textures using Bool or Scalar ≥ `threshold`.
- Face/Pose tracking and gesture recognition are later slices; details in [`docs/superpowers/specs/2027-01-02-engine-l2-tracking-design.md`](docs/superpowers/specs/2027-01-02-engine-l2-tracking-design.md).

## Docs

- [`docs/handoffs/native-engine-handoff.md`](docs/handoffs/native-engine-handoff.md) — decision context and research.
- [`docs/superpowers/specs/2026-12-31-engine-core-l1-design.md`](docs/superpowers/specs/2026-12-31-engine-core-l1-design.md) — engine core + L1 design.
- [`docs/superpowers/plans/2026-12-31-engine-core-l1.md`](docs/superpowers/plans/2026-12-31-engine-core-l1.md) — implementation plan.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
