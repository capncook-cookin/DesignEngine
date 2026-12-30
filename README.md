# Native realtime node engine

Open-source native realtime node-based graphics engine, inspired by TouchDesigner. Target Windows first, low-VRAM (≤2GB) 2D/photobooth profile.

Not affiliated with or endorsed by Derivative / TouchDesigner. No `.toe`/`.tox` compatibility promised.

## Status

Pre-code: design docs only. No implementation yet.

## Roadmap

- **L0** — engine core: graph runtime, typed ports, pull-based cook, clocks, parameter schema, serialization, GPU resource pool, profiling, headless execution.
- **L1** — first open-source release: 2D node set + minimal editor; photobooth as `examples/photobooth`.

## Docs

- [`docs/handoffs/native-engine-handoff.md`](docs/handoffs/native-engine-handoff.md) — decision context and research.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
