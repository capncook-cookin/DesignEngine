# Photobooth example

Reference graph for the L1 2D/photobooth profile. **No assets or models are bundled** — bring your own:

- `examples/photobooth/assets/cover.png` — background image (any PNG/JPEG you have rights to use).
- `examples/photobooth/models/matting.onnx` — ONNX portrait-matting model you are licensed to use (input: RGB float32 NCHW `1x3xHxW` or `1xHxWx3` as your model expects; output: single-channel mask in `[0,1]`). The engine loads it through the ORT adapter with DirectML (Dynamic-Linking `onnxruntime` DLL required next to the executable or on PATH; CPU provider available as fallback via code).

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

Or open in the editor without `--perform` to inspect/edit parameters.

## Expected behavior when assets are missing

- Missing webcam device: `core.camera` reports a node error (red badge/ERR text) and downstream shows held/black output.
- Missing model: `core.matte` reports a node error (`ModelLoad`); graph keeps rendering the last valid frame where possible.
- Missing cover image: `core.image` reports a node error; composite shows foreground over last valid/blank background.

Put real files in place and press **Reload**/reopen; errors clear once the files load.
