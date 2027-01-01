# Photobooth example

Reference graph for the L1 2D/photobooth profile. **No assets or models are bundled** — bring your own (paths in the graph are relative to the repo root; run the editor from the repo root):

- `examples/photobooth/assets/cover.png` — background image (any PNG/JPEG you have rights to use).
- `examples/photobooth/models/matting.onnx` — ONNX portrait-matting model you are licensed to use (RGB float32 input at model resolution; single-channel mask output in `[0,1]`). The engine loads it through the ORT adapter with DirectML: the `onnxruntime` DLL (DirectML build) must be discoverable next to the executable or on PATH. v0 uses the DirectML execution provider only.

Graph layout:

```
core.camera ──► core.matte ──► core.transform ─┐
                 (foreground)   (fit 1280x720)  ├──► core.composite ──► core.color ──► core.output
core.image ─────────────────────────────────────┘
(cover.png, background)
```

## Run

From the repo root:

```bash
cargo run -p editor -- --graph examples/photobooth/photobooth.dgraph --perform
```

`--perform` starts directly in Perform Mode (fullscreen, no UI; press Esc to exit). Omit it to open the editor with canvas/inspector/viewer.

## Expected behavior when assets are missing

- Missing/unavailable webcam (or device blocked by Windows privacy settings): `core.camera` reports a node error (red ERR badge + viewer toast) and downstream nodes report upstream errors; Perform/viewer shows black.
- Missing `onnxruntime.dll` (DirectML build) or missing model file: `core.matte` reports a node error (`model load ...`, e.g. `models/matting.onnx` not found); downstream nodes report upstream errors.
- Missing cover image: `core.image` reports `failed to load 'examples/photobooth/assets/cover.png'`; downstream composite/color/output report upstream errors.
- Errors clear on the next frame after the missing file/device becomes available (image and model-load errors are retried / re-checked).

Put real files in place and press **Load** in the toolbar (or restart with the same `--graph`); errors clear once the files load.
