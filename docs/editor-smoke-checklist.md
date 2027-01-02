# Editor smoke checklist (manual, Windows DX12)

Run: `cargo run --release -p editor` (optionally `--graph <path.dgraph>`, `--perform`, `--no-input`, `--bench <secs>`).

## Launch and graph editing
- [ ] Window opens, toolbar/inspector/viewer/canvas visible.
- [ ] Add node from "Add node" menu; node appears at canvas center and runtime syncs.
- [ ] Drag node with primary mouse; position updates on release and persists on Save.
- [ ] Pan empty canvas with drag; zoom with scroll keeps point under cursor fixed.
- [ ] Click output port then input port of matching type; wire appears.
- [ ] Click output port then mismatched input port; error toast shown, no wire added.
- [ ] Click input port already connected; error toast shown, no duplicate wire.
- [ ] Attempt feedback cycle; cycle rejected with error toast.
- [ ] Select node; inspector widgets reflect schema (float/int/bool/enum/string).
- [ ] Edit float/int within range; change applies. Out-of-range value rejected with toast.
- [ ] Bypass checkbox (or toolbar checkbox) toggles `bypass` and syncs.
- [ ] Delete key / Delete button removes selected node and its wires.
- [ ] Viewer shows 1280x720 render of first `core.output` node; no output node shows blank viewer without crash.
- [ ] Cook error shows as red node badge (ERR text) and red viewer text; previous frame remains.

## Undo/redo and save/load
- [ ] Ctrl+Z undoes last edit (param, wire, move, delete, bypass); Ctrl+Shift+Z / Ctrl+Y redoes.
- [ ] New edit after undo clears redo.
- [ ] Toolbar path field + Save writes `.dgraph`; Load restores identical graph.
- [ ] Ctrl+S / Ctrl+O use path field; failed load shows toast and leaves current doc unchanged.
- [ ] Load clears undo/redo history.

## Perform Mode
- [ ] F11 or Tab enters Perform Mode: window fullscreen, all egui panels/canvas hidden; `core.output` renders directly to swapchain each frame.
- [ ] Esc exits Perform Mode: windowed, egui UI restored, viewer still rendering.
- [ ] Toggle again from UI works after exiting.

## Shader hot reload
- [ ] With editor running, corrupt a WGSL file in `engine/shaders` (or `DESIGN_ENGINE_SHADERS_DIR`): within ~500 ms error appears in viewer panel (name + message); rendering keeps using previous working pipeline.
- [ ] Fix WGSL file: within ~500 ms error overlay clears.
- [ ] Node using reloaded shader keeps cooking; reload works in Perform Mode too (errors visible after exit).

## Capture
- [ ] Capture button with `core.capture` node connected triggers PNG write to its `path` param; failure shows toast.

## Phase A additions
- [ ] Toolbar shows live fps and VRAM; title shows `*` after edit and clears after Save.
- [ ] "Open…" / "Save…" file dialogs pick `.dgraph`; "…" next to `path` / `model_path` picks image/model.
- [ ] Camera inspector shows MSMF device picker and Mirror checkbox (flips image horizontally).
- [ ] Transform `fit` enum: stretch / contain (transparent borders) / cover (crops).
- [ ] Bottom Log panel records cook errors; Clear empties it.
- [ ] `--bench 5` prints fps once per second to stderr and exits after 5s.

## Project model
- [ ] Add `core.comp` → node shows no ports; double-click enters its network; toolbar shows `/Component`; **Up** returns.
- [ ] Inside a component, `core.comp_in` (named e.g. `src`) and `core.comp_out` (named `dst`) appear on the parent component as ports `src`/`dst` after returning Up.
- [ ] Wires through the component render the image end-to-end.
- [ ] Rename a node in the inspector; duplicate or `/` name is rejected with a toast.
- [ ] Display checkbox marks one output node; unchecking falls back to first `core.output`.
- [ ] Nested component (comp inside comp) works and error toast shows `/Outer/Inner/...` path.

## Hand tracking demo
- [ ] Models in `examples/hand_demo/models/` + cover asset in `examples/hand_demo/assets/`; launch `editor.exe --graph examples\hand_demo\hand_demo.dgraph`.
- [ ] Camera preview shows green skeleton + yellow landmarks on hands; up to 2 hands tracked.
- [ ] Hand absent → raw camera preview, no stale skeleton.
- [ ] Index fingertip moving right of center switches output to the cover image; cover follows fingertip; fingertip left of center returns to preview.
- [ ] `core.tracks_channel` landmark param accepts `wrist`, `palm`, `index_tip`, numeric 8; unknown name shows node error.
- [ ] Missing model path shows a clear `core.hand_tracking: ...` error; fixing path recovers without restart.

## Layer preview (tracking / matte)
- [ ] Select Hand Tracking: inspector shows `Layer` dropdown with only `Tracks (on black)` and a 16:9 thumbnail under the params.
- [ ] Tracks thumbnail: pure black background with green bones + yellow points over hands; no hand → solid black (no stale skeleton).
- [ ] Select Matte: dropdown lists `Matte`, `Gate`, `Foreground`, `Source`; `Matte` default shows white mask on black; `Gate` shows parser mask (or red error when no gate model); `Foreground` shows decontaminated subject on black; `Source` shows raw input.
- [ ] Selected node not wired to Display still updates its thumbnail every frame; cook errors show red text instead of image.
- [ ] Thumbnail/layer choice is not saved into `.dgraph`; entering Perform Mode (F11/Tab) hides the inspector and stops preview cooking.
