# Editor smoke checklist (manual, Windows DX12)

Run: `cargo run -p editor` (optionally `--graph <path.dgraph>`).

- [ ] Window opens, toolbar/inspector/viewer/canvas visible.
- [ ] Add node from "Add node" menu; node appears at canvas center and runtime syncs.
- [ ] Drag node with primary mouse; position updates and persists on Save.
- [ ] Pan empty canvas with drag; zoom with scroll keeps point under cursor fixed.
- [ ] Click output port then input port of matching type; wire appears.
- [ ] Click output port then mismatched input port; error toast shown, no wire added.
- [ ] Click input port already connected; engine returns error toast, no duplicate wire.
- [ ] Create feedback loop attempt; cycle rejected with error toast.
- [ ] Select node; inspector widgets reflect schema (float/int/bool/enum/string).
- [ ] Edit float/int within range; change applies without error. Out-of-range value rejected.
- [ ] Bypass checkbox on selected node toggles `bypass` and syncs.
- [ ] Delete key / Delete button removes selected node and its wires.
- [ ] Viewer shows 1280x720 render of first `core.output` node; no output node shows blank viewer without crash.
- [ ] Cook error shows in red viewer text; previous frame remains visible where possible.
- [ ] Capture button triggers one capture for first `core.output` when connected to `core.capture`.
- [ ] Save/Load roundtrip keeps nodes, wires, params, positions, bypass.
