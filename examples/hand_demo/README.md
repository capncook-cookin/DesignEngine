# Hand Demo (Hand Tracking)

Camera → `core.hand_tracking` shows the webcam with the 21-point hand skeleton.
The index fingertip drives two things:

- **Move Cover**: `core.tracks_channel` (`index_tip`, `xy`) feeds `core.transform.move`; the cover image follows the fingertip around the frame.
- **Finger Switch**: `core.tracks_channel` (`index_tip`, `x`) feeds `core.switch.select` (threshold 0.5); fingertip left of center shows the camera preview, right of center shows the moved cover.

Hands are tracked per frame asynchronously; preview and `Tracks` share the same `source_frame_id` (may lag the camera 1–3 frames). No hand → empty `Tracks`, preview is the raw camera frame.

## Models (not bundled, git-ignored)

Download the two ONNX files (Apache-2.0, converted from Google MediaPipe Hand Landmarker by
[tommymitch/mediapipe-onnx-models](https://github.com/tommymitch/mediapipe-onnx-models))
into `examples/hand_demo/models/`:

| file | SHA256 |
|---|---|
| `hand_detector.onnx` | `43a4b5c073fa8c4be7545070d45e68af54617b48361a1b32ad41959bfe0a73e1` |
| `hand_landmarks_detector.onnx` | `bb89672bff70f50d27e88a082dd6374561203282364df8829aab659877de12eb` |

```powershell
New-Item -ItemType Directory -Force examples\hand_demo\models | Out-Null
curl.exe -L -o examples\hand_demo\models\hand_detector.onnx https://raw.githubusercontent.com/tommymitch/mediapipe-onnx-models/main/hand_detector.onnx
curl.exe -L -o examples\hand_demo\models\hand_landmarks_detector.onnx https://raw.githubusercontent.com/tommymitch/mediapipe-onnx-models/main/hand_landmarks_detector.onnx
```

The cover asset (`examples/hand_demo/assets/cover.png`) is also git-ignored; copy it from
`examples/photobooth/assets/cover.png` or use any PNG and update the `Cover` node's `path`.

Requires `onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `DirectML.dll` next to the editor
executable (same as the photobooth example).

## Run

```powershell
.\target\release\editor.exe --graph examples\hand_demo\hand_demo.dgraph
```

## Node params

- `core.hand_tracking`: `palm_model_path`, `landmark_model_path`, `max_hands` (1–2), `min_palm_confidence`, `min_hand_confidence`. Analysis runs on the long side resized to 512 px.
- `core.tracks_channel`: `hand` (0 = highest-confidence hand, 1 = second), `landmark` (`wrist`, `palm`, `thumb_tip`, `index_tip`, `middle_tip`, `ring_tip`, `pinky_tip`, or 0–20), `component` (`xy` | `x` | `y`). Missing hand → `[0.5, 0.5]` / `0.0`.
- `core.switch`: inputs `a`, `b`, `select` (Bool or Scalar ≥ `threshold`), params `threshold`, `select_default`; selected input must be connected.
- `core.transform`: optional `move` Control Vec2 shifts by `(move - 0.5) * output_size * move_gain`.

Gesture recognition (hand signs) and Face/Pose tracking are not in this slice.
