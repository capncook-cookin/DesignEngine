# Native realtime node engine

Open-source native realtime node-based graphics engine, inspired by TouchDesigner. Target Windows first, low-VRAM (≤2GB) 2D/photobooth profile.

Not affiliated with or endorsed by Derivative / TouchDesigner. No `.toe`/`.tox` compatibility promised.

## Status

L0 engine core and L1 first slice implemented: pull-based graph runtime, typed ports, parameter schema, `.dgraph` JSON serialization, GPU texture pool/budget, 2D node set, camera IO, matte inference pipeline (ORT adapter with DirectML static-shape pinning), profiling, editor app (fps HUD, log panel, file dialogs, camera picker/mirror, dirty indicator), Perform Mode, shader hot reload, benchmarks.

## Roadmap

- **L0** — engine core: graph runtime, typed ports, pull-based cook, clocks, parameter schema, serialization, GPU resource pool, profiling, headless execution.
- **L1** — first open-source release: 2D node set + minimal editor; photobooth as `examples/photobooth`.

## Run

- Editor: `cargo run --release -p editor -- [--graph <path.dgraph>] [--perform] [--no-input] [--bench <secs>]`
- Photobooth example: [`examples/photobooth/README.md`](examples/photobooth/README.md); launch with `scripts\run_photobooth.bat` (perform) or `scripts\edit_photobooth.bat` (editor)
- Tests: `cargo test --workspace`
- Editor manual smoke checklist: [`docs/editor-smoke-checklist.md`](docs/editor-smoke-checklist.md)

## Project model

- Networks are hierarchical like TouchDesigner: a `core.comp` node holds a child network (`children` in the `.dgraph` JSON). Double-click a component in the editor to enter its network; **Up** returns to the parent; the toolbar shows the current network path (`/Photo Booth/...`).
- Component ports are derived from boundary nodes inside the network: add `core.comp_in` to expose an input port and `core.comp_out` to expose an output port, both named after the boundary node. v0 boundary ports are `Texture` only. The runtime flattens components at sync (inner nodes get runtime ids above the document ids; top-level ids are preserved) and rewires boundary wires directly.
- Every non-empty node name must be unique inside its network and must not contain `/`; runtime errors show the network path (`upstream: node /Photo Booth/Matte: ...`).
- `display: true` (one per network, editor checkbox **Display**) picks the output node the viewer/Perform Mode presents; without a flag the first `core.output` is used.

## Docs

- [`docs/handoffs/native-engine-handoff.md`](docs/handoffs/native-engine-handoff.md) — decision context and research.
- [`docs/superpowers/specs/2026-12-31-engine-core-l1-design.md`](docs/superpowers/specs/2026-12-31-engine-core-l1-design.md) — engine core + L1 design.
- [`docs/superpowers/plans/2026-12-31-engine-core-l1.md`](docs/superpowers/plans/2026-12-31-engine-core-l1.md) — implementation plan.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
