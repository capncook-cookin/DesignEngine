# Photobooth example

Reference graph for the L1 2D/photobooth profile. **No assets or models are bundled** — bring your own (paths in the graph are relative to the repo root; run the editor from the repo root):

- `examples/photobooth/assets/cover.png` — background image (any PNG/JPEG you have rights to use; any aspect ratio, fitted with `cover`).
- `examples/photobooth/models/parse.onnx` — optional human-parsing **gate** model (multi-class output, used to strip non-person objects; see below). Known-good drop-in: MediaPipe selfie multiclass 256×256 ONNX (`senty-au/selfie_multiclass_256x256-ONNX` on Hugging Face, Apache-2.0, input NHWC float `[0,1]`, output `[1,256,256,6]` logits, ~16 MB). Set `core.matte.gate_model_path` to enable; empty path disables the gate.
- `examples/photobooth/models/matting.onnx` — ONNX portrait-matting model you are licensed to use (RGB float32 input; single-channel mask output in `[0,1]`). The engine loads it through the ORT adapter with DirectML: `onnxruntime.dll` (DirectML build) + `onnxruntime_providers_shared.dll` + `DirectML.dll` must be discoverable next to the executable or via `ORT_DYLIB_PATH` / PATH. v0 uses the DirectML execution provider only.
  - Known-good drop-in: MODNet — `Xenova/modnet` ONNX export (`onnx/model.onnx`, Apache-2.0), dynamic input shape, normalization `(x-0.5)/0.5` → the graph sets `core.matte.input_norm = "pm1"`. Other models expecting raw `[0,1]` RGB use `input_norm = "unit"` (default).
  - Model input layout (NCHW/NHWC) and fixed input size are read from ONNX metadata automatically. For dynamic-shape models, the model's height/width dims are pinned to `core.matte.resolution` at session load (DirectML is 2–4× faster with static shapes); changing `resolution` reloads the model. Fixed-shape models use their own size regardless of `resolution`.
  - Local drop-in files (`examples/photobooth/models/*.onnx`, `examples/photobooth/assets/*`) are git-ignored and not committed.
  - B2 gate (object rejection): `gate_classes` lists parsing class IDs treated as person. For MediaPipe selfie multiclass classes are `0 background, 1 hair, 2 body-skin, 3 face-skin, 4 clothes, 5 others (accessories/objects)` → graph uses `"1,2,3,4"`; class 5 (objects) and background are multiplied out of the MODNet alpha. `gate_resolution` = model size, `gate_dilate` = dilation in gate pixels (max of 3×3 neighborhood offsets), `gate_interval` = run the gate every N source frames and hold its mask between runs (MODNet alpha detail is kept, only object/background regions outside the person classes are dropped). `gate_input_norm` = `unit` for this model. `gate_auto_exposure` (default true) stretches the gate input (p99 luminance → 0.9, gain up to 8×) because the 256px parser classifies dim frames as all-background and would erase the person; `gate_min_person` (default 0.005) rejects gate refreshes whose person-class fraction falls below the threshold, keeping the previous gate for up to 3 refreshes before accepting, so a false negative cannot wipe the matte and a stale gate cannot linger after the person leaves.

Graph layout:

```
core.camera ──► core.matte ──► core.transform ───┐
                 (foreground)  (cover 1280x720)    ├──► core.composite ──► core.color ──► core.output
core.image ──► core.transform ────────────────────┘
(cover.png)     (cover 1280x720)
```

## Run

From the repo root:

```bat
scripts\run_photobooth.bat        :: release build, Perform Mode (fullscreen), Esc to exit
scripts\edit_photobooth.bat       :: release build, editor UI
```

Or manually:

```bash
cargo run --release -p editor -- --graph examples/photobooth/photobooth.dgraph --perform
```

`--perform` starts directly in Perform Mode (fullscreen, no UI; press Esc to exit). Omit it to open the editor with canvas/inspector/viewer. `--no-input` skips opening webcam/model (graph smoke). `--bench <secs>` prints editor FPS once per second to stderr and exits after `<secs>` (measurement).

Editor controls relevant to photobooth:

- Toolbar: **Load / Open… / Save / Save…**, Undo/Redo, Bypass, Delete, Capture, live **fps** and VRAM readout, title shows `*` when modified.
- Inspector: `core.camera` has a camera **device picker** (from MSMF enumeration) and **Mirror** checkbox; `path` / `model_path` params have a **…** file picker. `core.matte` params: `resolution`, `decontamination`, `temporal_blend`, `input_norm`.
- Bottom **Log** panel lists cook errors (also printed to stderr once per new error).

## Performance notes

- Webcam format selection prefers NV12 → MJPEG → YUYV; forcing YUYV at 720p made MSMF fall back to a 1 fps converter on some drivers. Actual webcam FPS still depends on the device/driver.
- `core.matte`: DirectML with static input bounds; on GTX 950 (MODNet): 512 → ~76 ms, 384 → ~42 ms, 320 → ~31 ms, 256 → ~20 ms per inference. Gate parsing model (selfie multiclass 256) adds ~31–52 ms per gate run on DirectML (2nd worker, parallel to MODNet); graph default `resolution = 256`, `gate_interval = 2` → render loop ~66 fps while camera runs (~17 fps `Wed Camera` here). `gate_interval = 3` raises headroom (~70 fps loop) at the cost of slower gate refresh; `256` MODNet + interval 2 is the balance for a 30 fps camera budget (~85 ms work per 2 frames). Set `gate_model_path` empty to disable the gate and go back to ~87 fps loop. Increase `resolution` (320/384/512) only if edge quality matters more than latency.
- The matte is held (paired with its source frame) while a new inference runs; output keeps rendering at display rate with the latest completed matte.

## Expected behavior when assets are missing

- Missing/unavailable webcam (or device blocked by Windows privacy settings): `core.camera` reports a node error (red ERR badge + viewer toast + log panel) and downstream nodes report upstream errors; Perform/viewer shows black.
- Missing `onnxruntime.dll` (DirectML build) or missing model file: `core.matte` reports a node error (`model load ...`); downstream nodes report upstream errors.
- Missing cover image: `core.image` reports `failed to load '...'`; downstream composite/color/output report upstream errors.
- Errors clear on the next frame after the missing file/device becomes available (image and model-load errors are retried / re-checked).

Put real files in place and press **Load** in the toolbar (or restart with the same `--graph`).
