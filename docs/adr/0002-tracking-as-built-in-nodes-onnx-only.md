# Trackers are built-in nodes running user-supplied ONNX models

Hand/Face/Pose tracking ships as built-in nodes (`core.hand_tracking`, …) that run user-supplied MediaPipe-derived ONNX models through the existing ORT/DirectML path; the repo never bundles model weights. Custom user-authored operators (a stable plugin ABI) are deferred, and so is a TFLite runtime — ONNX-only. This avoids committing to an ABI before the node set is understood and reuses the matte adapter's static-shape pinning for DirectML.
