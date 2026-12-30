# Handoff — Open-source native realtime node engine

Handoff này để mang sang repository mới. Đây là context quyết định và nghiên cứu; chưa có product code, design doc hay implementation plan nào được viết.

## 1. Mục tiêu

Xây **native app, open source**, cảm hứng từ TouchDesigner: node-based realtime graphics, tối ưu cho GPU nhỏ, mục tiêu **≤2GB VRAM** cho profile 2D/photobooth.

Sản phẩm đầu tiên là photobooth album-cover effect: khách chụp webcam và “nhập vai” vào bìa album, bắt đầu bằng hiệu ứng mặt nạ kiểu Steve Lacy — *Gemini Rights*. Ảnh gốc không được đưa vào repository open source.

Hướng đã chốt:

- Mở source **generic engine core trước**, không phải chỉ open-source app photobooth.
- Photobooth là `examples/photobooth`, không phải core.
- Dài hạn có thể phát triển thành bản clone TouchDesigner tương đương tính năng, nhưng **không hứa tương thích binary**, `.toe`/`.tox` hay CLI Python của TouchDesigner.
- Không dùng tên hoặc branding gây hiểu nhầm là sản phẩm chính thức của Derivative/TouchDesigner.
- “Tối ưu hơn” chỉ được tuyên bố theo workload benchmark xác định, cùng GPU/driver/resolution/quality; không khẳng định nhanh hơn mọi network TouchDesigner.

## 2. Quyết định kỹ thuật và ràng buộc

- **Windows native trước**, ưu tiên trải nghiệm trên máy phát triển hiện tại: NVIDIA GTX 950, 2GB VRAM, driver `32.0.15.8228`.
- Stack dự kiến:
  - **Rust**
  - **`winit`**
  - **`wgpu`** (DX12 backend trước; WGSL shader)
  - **`egui`** cho editor/UI tối thiểu
  - **ONNX Runtime** sau adapter Rust nhỏ, backend swappable
- Benchmark inference backend DirectML vs CUDA trước; TensorRT chỉ cân nhắc nếu GPU/hardware hỗ trợ và nhanh hơn rõ rệt.
- 2GB VRAM là mục tiêu của **profile 2D/photobooth**, không áp dụng cho toàn bộ platform clone trong tương lai.
- Code license đề xuất: **Apache-2.0**. License model, asset và shader bên thứ ba phải tách riêng và kiểm tra trước khi phân phối.
- Không có telemetry; camera frame mặc định ở lại máy.
- Core **không được chứa** QR, printing, album artwork, download flow hay logic riêng của Node/web app. Các API Node hiện tại (QR, download, staff, printing) giữ nguyên bên ngoài core.
- **Không đưa vào repo open source** bìa album, artwork Steve Lacy, ảnh nhãn đĩa hoặc asset có bản quyền. Dùng CC0/asset tự tạo hoặc để người dùng tự cung cấp cover.
- Chưa viết product code. Quy trình: design doc → approval → implementation plan → code.

## 3. Vì sao không giữ web pipeline

Pipeline web hiện tại chậm vì nhiều readback/copy CPU và nhiều context:

- MediaPipe `ImageSegmenter` với `selfie_segmenter.tflite`, chạy ~256px, GPU delegate có CPU fallback.
- Matte CPU có bounded region growth + One-Euro smoothing; upload full-HD RGBA sang WebGL.
- WebGL1 matte shader làm morphology → color-guided refine → temporal feedback → present; có `preserveDrawingBuffer`.
- Material LUT chạy CPU bằng `getImageData`/`putImageData` mỗi frame ở độ phân giải thấp.
- Canvas2D đảm nhiệm composite và overlay.
- Chất lượng mask bị giới hạn bởi model resolution thấp, chủ yếu một người, matte chỉ có alpha nên thiếu **foreground color decontamination** ở tóc/ngón tay, gây viền màu.

Native implementation phải tránh lặp lại các vấn đề này: hạn chế copy/readback, mask cần decontamination, temporal feedback có bound/reset, clock camera/inference/render tách nhau và ghép đúng frame.

Các file tham khảo trong repo hiện tại (chỉ để đọc, không copy sang core mới):

- `web/src/lib/albumPortrait.ts`
- `web/src/lib/albumMatteShader.ts`
- `web/src/lib/albumMaterial.ts`
- `web/src/lib/albumScene.ts`
- `web/src/pages/AlbumCamera.tsx`

## 4. Nghiên cứu TouchDesigner: điều đáng học và điều không nên sao chép

Nguồn công khai chính: tài liệu Derivative tại `https://docs.derivative.ca/`.

### Đáng học

- **Vulkan** từ năm 2022; MoltenVK trên macOS. Rust/wgpu vẫn là lựa chọn hợp lý; không cần viết raw Vulkan chỉ vì TouchDesigner dùng Vulkan.
- **Operator families:** COMP, TOP, CHOP, POP, DAT, MAT, SOP. Cùng family nối trực tiếp; khác family tham chiếu qua parameter/link. Bài học: port có kiểu rõ ràng, không đưa mọi thứ thành `Any`.
- **TOP:** xử lý ảnh trên GPU, render/composite offscreen, mỗi node có resolution và pixel format riêng. Có GLSL TOP pixel/compute shader và custom C++ operator.
- **Pull-based cook:** node chỉ cook khi có consumer yêu cầu output và input/parameter/expression/time đổi. Viewer cũng tạo cook request. Hiển thị/debug không được kéo runtime production.
- **Designer Mode vs Perform Mode:** Perform Mode tắt network editor để giảm overhead UI/bộ nhớ.
- **Time:** component có clock/rate/range riêng; movie FPS tách khỏi cook FPS.
- **History tường minh:** `Cache TOP` và `Feedback TOP` có index/delay/reset và giới hạn state. NVIDIA Background TOP có độ trễ nhiều frame, tài liệu khuyến nghị delay source bằng cache để ghép đúng frame.
- **Color:** working color space rõ ràng, composite bằng linear khi phù hợp, output về display space.
- **Profiling:** Performance Monitor cho thấy CPU cook time; với TOP, đó chủ yếu là thời gian submit, **không phải GPU execution time**. Probe có CPU/GPU time và memory.
- **Texture sharing:** TouchEngine dùng shareable texture, resource pool, begin/end-use và fence/semaphore khi chia sẻ giữa host và engine.

### Không nên sao chép/mắc kẹt

- Toàn bộ bảy operator family, Python expression engine và full visual editor ngay từ đầu.
- Graph tùy ý có feedback ẩn/cycle không kiểm soát.
- Full-frame history/cache lớn trên 2GB VRAM.
- TouchEngine cho sản phẩm này: là runtime embeddable nhưng yêu cầu TouchDesigner/TouchPlayer license trên máy và hệ yêu cầu GPU tối thiểu 4GB; không phù hợp mục tiêu 2GB.
- NVIDIA Background TOP cho nhóm người: yêu cầu RTX 20–50 series, chủ yếu tune cho một người trước webcam, output trễ nhiều frame.
- Tuyên bố tương thích `.toe/.tox`, CLI Python hoặc “nhanh hơn TouchDesigner” khi chưa có benchmark tương đương.

### Nguồn nên đọc lại

- https://docs.derivative.ca/Vulkan
- https://docs.derivative.ca/Operator_Family
- https://docs.derivative.ca/TOP
- https://docs.derivative.ca/GLSL_TOP
- https://docs.derivative.ca/Custom_Operators
- https://docs.derivative.ca/Cook
- https://docs.derivative.ca/Perform_Mode
- https://docs.derivative.ca/Time_COMP
- https://docs.derivative.ca/Frame_Rate
- https://docs.derivative.ca/Cache_TOP
- https://docs.derivative.ca/Feedback_TOP
- https://docs.derivative.ca/NVIDIA_Background_TOP
- https://docs.derivative.ca/Performance_Monitor
- https://docs.derivative.ca/Palette:probe
- https://docs.derivative.ca/Pixel_Formats
- https://docs.derivative.ca/Optimize
- https://docs.derivative.ca/Color_Space
- https://docs.derivative.ca/TouchEngine
- https://docs.derivative.ca/System_Requirements
- https://github.com/TouchDesigner/TouchEngine-Windows

## 5. Kiến trúc đề xuất cho engine lõi

### Graph và runtime

- Pull-based, lazy cook. Mỗi node có:
  - `input_version`, `parameter_version`, `time_dependency`
  - `requested()` / `dirty()`
  - `cook(frame_context)` chỉ khi cần
  - `reset()` khi source, kích thước, seek hoặc state đổi
- Node runtime tách khỏi document/editor state. Runtime node gồm resource + clock + parameter + context; **frame không phải mode duy nhất**.
- Graph serialization có version, node registry ổn định; parameter dùng schema + value + default thay vì struct cố định của photobooth.
- Port dữ liệu ban đầu: `Texture`, `Tracks`, `Control`. Chừa đường mở rộng cho `Geometry`, `Table`, `Script`; không dùng `Any` tràn lan.
- Feedback chỉ qua node tường minh, có reset và state bounded.

### GPU

- Trừu tượng hóa render pass/compute pass, texture 2D/3D/array, buffer, pool — không chỉ fullscreen 2D shader.
- `TextureHandle` ghi rõ device, format, size, owner.
- Pool chỉ tái sử dụng texture sau fence/begin-use/end-use phù hợp.
- Không silently fallback sang CPU trên production path. Có thể dùng SwiftShader/headless test cho logic nhưng không dùng kết quả đó làm bằng chứng GPU performance.
- Chỉ copy giữa adapter nếu backend không hỗ trợ shared resource; đo upload/readback.

### Đồng bộ thời gian

Clock độc lập cho camera, inference, presentation, face/hand, capture. Composite phải dùng đúng cặp source frame + matte frame. Hai lựa chọn hợp lệ:

1. Delay source trong ring buffer nhỏ để khớp matte.
2. Truyền matte sang frame mới bằng motion/tracking.

Không ghép mask cũ với ảnh mới rồi xử lý symptom bằng threshold. Reset temporal state khi camera đổi, resolution đổi, stall hoặc foreground biến mất.

### VRAM

Dung lượng mỗi texture 1920×1080:

| Format | Dung lượng |
|---|---:|
| R8 | 1,98 MiB |
| RG8 | 3,96 MiB |
| RGBA8 | 7,91 MiB |
| RGBA16F | 15,82 MiB |

Nguyên tắc:

- Matte/history dùng R8 nếu đủ; camera dùng RGBA8 hoặc native format; inference chạy resolution riêng.
- Ring buffer 2–3 frame; không cache lịch sử full-HD hàng chục frame.
- Mỗi node báo `bytes()` và có `resize()` rõ ràng.
- Budget nháp chưa đo: texture/compositor ≤~512 MiB, model weights/state ≤~256 MiB, inference workspace ≤~512 MiB, tổng app ≤~1,25 GiB, còn ~768 MiB headroom trong 2GB. **Phải validate bằng số đo thật.**

### Profiling

Ghi riêng CPU và GPU:

- `cpu_prepare_us`, `cpu_submit_us`, `cpu_wait_us`
- `gpu_execution_us` bằng timestamp/query
- `cook_count`, `cooked_this_frame`, `last_frame_id`
- `texture_bytes`, `upload_bytes`, `readback_bytes`
- `inference_latency_frames`
- dropped-frame count

Không lấy CPU submit time làm GPU execution time.

## 6. Scope và roadmap

### L0 — Engine lõi

Graph runtime, typed ports, pull-based cook, clock, parameter schema, serialization, GPU resource pool, profiling, headless execution.

### L1 — Bản open source đầu tiên

General realtime 2D engine + editor tối thiểu:

- Node 2D: source/image, resize/color, matte, blur/transform/composite, output/capture.
- Editor: kéo node, nối wire, parameter panel, viewer, bypass, undo/redo, save/load.
- WGSL hot reload, graph file/versioned format.
- Photobooth là example, không phải core.

### L2–L4 — mở rộng sau

- **L2:** control/channel data, parameter bindings, data tables, scripting sau này; không đưa Python vào hot path.
- **L3:** geometry, render/camera/light/material, instancing, particles.
- **L4:** timeline/animation, component nesting, devices/protocols, plugin API ổn định, presets/package manager.

Không hứa 3D, Python, NDI/DMX, timeline DCC, stable plugin ABI, `.toe/.tox` compatibility hoặc cross-platform mọi thứ ngay từ đầu. Plugin ban đầu là Rust trait compiled-in.

## 7. Cấu trúc repo dự kiến

```text
engine/
  graph/       # ports, versions, scheduling, reset
  gpu/         # textures, pool, passes, timestamps
  ops/         # built-in operators
  io/          # camera, image/video, capture
app/
  editor/      # canvas, wires, parameters, viewers
  runtime/     # kiosk/perform mode
examples/
  photobooth/
  camera-matting/
benches/
tests/
docs/
```

Tên crate, file graph format và cấu trúc chính xác chưa chốt; tránh dựng boilerplate trước khi design doc được duyệt.

## 8. Benchmark và tiêu chí đúng

Workload tối thiểu:

1. Camera 1080p → 10 và 25 image nodes → một output.
2. Camera → matte 512px → 25-frame paired history → composite.
3. Hai camera → inference → hai output.
4. Editor mở và Perform Mode tắt editor.

Metric:

- p50/p95 CPU prepare, GPU execution, total frame time.
- Dropped frames sau 30 phút.
- VRAM baseline/peak.
- Upload/readback mỗi giây.
- Thời gian load graph.
- Output pixel correctness.

So sánh TouchDesigner chỉ trên máy đủ yêu cầu của TouchDesigner (tối thiểu 4GB GPU memory, NVIDIA 1000-series trở lên), cùng GPU/driver/resolution/quality. Máy GTX 950 2GB hiện tại **không chạy được TouchDesigner** nên không dùng để tuyên bố thắng hiệu năng.

## 9. Việc chưa quyết/điểm mở

- Tên sản phẩm, tên repo, branding, governance; cần tránh trademark của Derivative.
- Tên crate, graph file extension, format chính xác.
- Chọn model matting cuối cùng; model hiện tại chỉ là tham khảo. Không đưa model vào repo khi chưa rà license. RVM/MODNet chỉ thử sau khi pipeline, edge refinement và color decontamination ổn định, và chỉ nếu benchmark chứng minh tốt hơn.
- Benchmark DirectML vs CUDA thực tế trên máy đích.
- Ngân sách VRAM phải được đo lại; bảng hiện tại là ước tính.
- Đóng gói Windows, installer, signing và chính sách release chưa quyết.

## 10. Bước tiếp theo trong repo mới

1. Tạo repo sạch, license Apache-2.0 (nếu chưa đổi quyết định), README mục tiêu ngắn và văn bản này trong `docs/`.
2. Viết design doc cho **v0 engine core + L1** trước khi code. Bao gồm API graph, version/invalidation, clock, serialization, GPU ownership/pool, error model, headless test và scope không làm.
3. Xin approval design doc.
4. Dùng skill `writing-plans` để lập implementation plan có test-first checkpoints.
5. Chỉ sau đó implement. Kiểm thử tối thiểu: graph invalidation/version/reset, serialization roundtrip, texture pool/format accounting, headless GPU test; GPU performance chỉ tin trên GPU thật.
6. Giữ repo mới độc lập với các thay đổi web hiện có. Không copy artwork, model, build artifact hoặc untracked files từ repo cũ.
