use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use design_engine::graph::document::Document;
use design_engine::graph::node::{FrameContext, PresentTarget, SinkCtx};
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::runtime::GraphRuntime;
use design_engine::graph::value::{NodeId, TextureRef};
use design_engine::gpu::context::{GpuConfig, GpuContext};
use design_engine::gpu::shader::ShaderSet;
use design_engine::ops::register_core_ops;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

use design_engine::graph::param::ParamValue;

use crate::canvas::{self, CanvasInteraction, ViewTransform};
use crate::commands::{Command, UndoStack};
use crate::inspector;
use crate::perform::{HotReloadState, PerformState};
use crate::preview::PreviewView;
use crate::viewer::Viewer;

pub struct EditorApp {
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    gpu: Option<GpuContext>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    egui_renderer: Option<egui_wgpu::Renderer>,
    registry: Arc<NodeRegistry>,
    /// Full project document (runtime always syncs this).
    root: Document,
    /// Currently edited network (root when active_path is empty).
    doc: Document,
    /// Component node ids from the root to the network being edited.
    active_path: Vec<NodeId>,
    runtime: GraphRuntime,
    viewer: Option<Viewer>,
    preview_view: Option<PreviewView>,
    /// Layer chosen per flat runtime node id (editor session only).
    preview_layers: HashMap<NodeId, String>,
    preview_error: Option<String>,
    view: ViewTransform,
    canvas: CanvasInteraction,
    undo: UndoStack,
    path_field: String,
    perform: PerformState,
    reload: HotReloadState,
    shader_set: Option<ShaderSet>,
    shader_hashes: Vec<(String, u64)>,
    start_perform: bool,
    start: Instant,
    pending_capture: bool,
    error_toast: Option<String>,
    frame_id: u64,
    last_frame: Instant,
    fps: f32,
    fps_frames: u32,
    fps_since: Instant,
    dirty: bool,
    log: Vec<String>,
    last_title: String,
    bench_secs: Option<f64>,
}

struct WindowHandleOwner(Arc<Window>);

impl wgpu::rwh::HasWindowHandle for WindowHandleOwner {
    fn window_handle(&self) -> Result<wgpu::rwh::WindowHandle<'_>, wgpu::rwh::HandleError> {
        self.0.window_handle()
    }
}

impl wgpu::rwh::HasDisplayHandle for WindowHandleOwner {
    fn display_handle(&self) -> Result<wgpu::rwh::DisplayHandle<'_>, wgpu::rwh::HandleError> {
        self.0.display_handle()
    }
}

impl EditorApp {
    pub fn new(
        graph_path: Option<PathBuf>,
        start_perform: bool,
        interactive: bool,
        bench_secs: Option<f64>,
    ) -> Self {
        let mut registry = NodeRegistry::new();
        if let Err(e) = register_core_ops(&mut registry) {
            eprintln!("failed to register core ops: {e}");
        }
        let registry = Arc::new(registry);
        let root = match &graph_path {
            Some(p) => match Document::load(p) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("failed to load {}: {e}", p.display());
                    Document {
                        format_version: design_engine::graph::document::FORMAT_VERSION,
                        nodes: vec![],
                        wires: vec![],
                    }
                }
            },
            None => Document {
                format_version: design_engine::graph::document::FORMAT_VERSION,
                nodes: vec![],
                wires: vec![],
            },
        };
        let doc = root.clone();
        let path_field = graph_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "project.dgraph".to_string());
        let runtime = GraphRuntime::new(registry.clone(), None);
        Self {
            window: None,
            surface: None,
            surface_config: None,
            gpu: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            egui_renderer: None,
            registry,
            root,
            doc,
            active_path: Vec::new(),
            runtime,
            viewer: None,
            preview_view: None,
            preview_layers: HashMap::new(),
            preview_error: None,
            view: ViewTransform::default(),
            canvas: CanvasInteraction::default(),
            undo: UndoStack::new(),
            path_field,
            perform: PerformState::new(),
            reload: HotReloadState::new(),
            shader_set: None,
            shader_hashes: Vec::new(),
            start_perform: start_perform && interactive,
            start: Instant::now(),
            pending_capture: false,
            error_toast: None,
            frame_id: 0,
            last_frame: Instant::now(),
            fps: 0.0,
            fps_frames: 0,
            fps_since: Instant::now(),
            dirty: false,
            log: Vec::new(),
            last_title: String::new(),
            bench_secs,
        }
    }

    fn init_graphics(&mut self, event_loop: &ActiveEventLoop) {
        let attrs = Window::default_attributes()
            .with_title("DesignEngine Editor")
            .with_inner_size(LogicalSize::new(1600.0, 950.0));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                eprintln!("failed to create window: {e}");
                event_loop.exit();
                return;
            }
        };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = match instance.create_surface(WindowHandleOwner(window.clone())) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("failed to create surface: {e}");
                event_loop.exit();
                return;
            }
        };
        let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            ..Default::default()
        })) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("no adapter: {e}");
                event_loop.exit();
                return;
            }
        };
        let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) = match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("design-engine editor device"),
            required_features: features,
            ..Default::default()
        })) {
            Ok(dq) => dq,
            Err(e) => {
                eprintln!("request device failed: {e}");
                event_loop.exit();
                return;
            }
        };
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);
        let Some(mut config) = surface.get_default_config(&adapter, width, height) else {
            eprintln!("surface unsupported by adapter");
            event_loop.exit();
            return;
        };
        config.format = config.format.add_srgb_suffix();
        config.desired_maximum_frame_latency = 2;
        surface.configure(&device, &config);

        let info = adapter.get_info();
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let gpu = GpuContext::from_device(
            device.clone(),
            queue.clone(),
            info.clone(),
            GpuConfig::default(),
        );
        let shared_budget = gpu.shared_budget_counter();
        let gpu_runtime = GpuContext::from_device_sharing_budget(
            device,
            queue,
            info,
            GpuConfig::default(),
            shared_budget,
        );
        let egui_renderer = egui_wgpu::Renderer::new(
            gpu.device(),
            config.format,
            egui_wgpu::RendererOptions::default(),
        );
        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let viewer = match Viewer::new(&gpu) {
            Ok(v) => Some(v),
            Err(e) => {
                self.error_toast = Some(format!("viewer init failed: {e}"));
                None
            }
        };
        let preview_view = match PreviewView::new(&gpu) {
            Ok(v) => Some(v),
            Err(e) => {
                self.error_toast = Some(format!("preview view init failed: {e}"));
                None
            }
        };
        let mut runtime = GraphRuntime::new(self.registry.clone(), Some(gpu_runtime));
        if let Err(e) = runtime.sync(&self.doc) {
            self.error_toast = Some(format!("graph sync failed: {e}"));
        }
        let shader_dir = std::env::var_os("DESIGN_ENGINE_SHADERS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                // Portable builds ship shaders next to the executable; fall
                // back to the source tree path for `cargo run`.
                if let Ok(exe) = std::env::current_exe() {
                    if let Some(dir) = exe.parent() {
                        let shipped = dir.join("shaders");
                        if shipped.is_dir() {
                            return shipped;
                        }
                    }
                }
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("..")
                    .join("..")
                    .join("engine")
                    .join("shaders")
            });
        let shader_set = match ShaderSet::load_dir(gpu.device(), &shader_dir) {
            Ok(s) => Some(s),
            Err(e) => {
                self.error_toast = Some(format!("shader dir load failed: {e}"));
                None
            }
        };
        self.runtime = runtime;
        self.viewer = viewer;
        self.preview_view = preview_view;
        self.shader_set = shader_set;
        if let Some(set) = self.shader_set.as_ref() {
            self.shader_hashes = set.hashes();
        }
        self.gpu = Some(gpu);
        self.egui_renderer = Some(egui_renderer);
        self.egui_state = Some(egui_state);
        self.surface = Some(surface);
        self.surface_config = Some(config);
        self.window = Some(window);
    }

    fn tick_fps(&mut self) {
        self.fps_frames += 1;
        let el = self.fps_since.elapsed().as_secs_f64();
        if el >= 1.0 {
            self.fps = self.fps_frames as f32 / el as f32;
            self.fps_frames = 0;
            self.fps_since = Instant::now();
            if self.bench_secs.is_some() {
                eprintln!("editor fps: {:.1}", self.fps);
            }
        }
        if let Some(secs) = self.bench_secs {
            if self.start.elapsed().as_secs_f64() >= secs {
                eprintln!("editor bench done: {:.2}s, last fps {:.1}", self.start.elapsed().as_secs_f64(), self.fps);
                std::process::exit(0);
            }
        }
    }

    fn poll_shaders(&mut self) {
        let now = self.start.elapsed().as_secs_f64();
        if !self.reload.due(now) {
            return;
        }
        let (Some(set), Some(gpu)) = (self.shader_set.as_mut(), self.gpu.as_ref()) else {
            return;
        };
        set.reload_changed(gpu.device());
        let hashes = set.hashes();
        let errs: Vec<String> = set
            .errors()
            .into_iter()
            .map(|e| format!("{}: {}", e.name, e.message))
            .collect();
        let (new_lines, toast) =
            crate::perform::reload_error_change(self.reload.errors(), &errs);
        if !new_lines.is_empty() {
            for line in &new_lines {
                eprintln!("editor: {line}");
                self.log.push(line.clone());
            }
            if self.log.len() > 100 {
                let excess = self.log.len() - 100;
                self.log.drain(..excess);
            }
            if let Some(t) = toast {
                self.error_toast = Some(t);
            } else if self
                .error_toast
                .as_deref()
                .is_some_and(|m| m.starts_with("shader reload"))
            {
                self.error_toast = None;
            }
        }
        self.reload.record(errs);
        if hashes != self.shader_hashes {
            self.shader_hashes = hashes;
            self.runtime.invalidate_all();
        }
    }

    fn selected_preview_request(
        &self,
    ) -> Option<(NodeId, &'static design_engine::preview::PreviewLayer)> {
        let sel = self.canvas.selected?;
        let nd = self.doc.nodes.iter().find(|n| n.id == sel)?;
        let layers = design_engine::preview::layers_for_kind(&nd.kind);
        if layers.is_empty() {
            return None;
        }
        let flat_id = self.runtime.flat_node_id(&self.active_path, sel)?;
        let chosen = self
            .preview_layers
            .get(&flat_id)
            .and_then(|id| design_engine::preview::layer_for_kind(&nd.kind, id))
            .unwrap_or(&layers[0]);
        Some((flat_id, chosen))
    }

    fn set_perform(&mut self, on: bool) {
        if on == self.perform.active() {
            return;
        }
        if on {
            self.perform.enter();
        } else {
            self.perform.exit();
        }
        if let Some(w) = self.window.as_ref() {
            if on {
                w.set_fullscreen(Some(Fullscreen::Borderless(None)));
            } else {
                w.set_fullscreen(None);
            }
        }
    }

    fn render_perform(&mut self, window: &Arc<Window>) {
        let Self {
            surface,
            surface_config,
            gpu,
            runtime,
            root,
            frame_id,
            last_frame,
            pending_capture,
            error_toast,
            start,
            log,
            ..
        } = self;
        let (Some(surface), Some(config), Some(gpu)) = (surface.as_ref(), surface_config.as_ref(), gpu.as_ref()) else {
            return;
        };
        let surface_frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                surface.configure(gpu.device(), config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
            _ => return,
        };
        let view_tex = surface_frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut preview_out = None;
        let painted = run_engine_frame_parts(
            runtime,
            root,
            PresentTarget {
                view: view_tex.clone(),
                format: config.format,
            },
            frame_id,
            last_frame,
            &start,
            pending_capture,
            error_toast,
            log,
            None,
            &mut preview_out,
        );
        if !painted {
            let mut encoder = gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("perform clear"),
                });
            {
                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("perform clear pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view_tex,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            }
            gpu.queue().submit([encoder.finish()]);
        }
        gpu.queue().present(surface_frame);
        window.request_redraw();
    }

    fn render(&mut self, window: &Arc<Window>) {
        if self.perform.active() {
            self.render_perform(window);
            return;
        }
        let preview_request = self.selected_preview_request();
        let mut preview_out: Option<Result<TextureRef, String>> = None;
        if let Some(target) = self.viewer.as_ref().map(|v| v.present_target()) {
            run_engine_frame_parts(
                &mut self.runtime,
                &self.root,
                target,
                &mut self.frame_id,
                &mut self.last_frame,
                &self.start,
                &mut self.pending_capture,
                &mut self.error_toast,
                &mut self.log,
                preview_request.map(|(id, layer)| (id, layer.id)),
                &mut preview_out,
            );
        }
        let preview_err = match (preview_request, preview_out) {
            (Some((_, layer)), Some(Ok(tex))) => {
                match (self.preview_view.as_mut(), self.gpu.as_ref()) {
                    (Some(view), Some(gpu)) => view.render(gpu, &tex.handle, layer.mode).err(),
                    _ => Some("preview view unavailable".to_string()),
                }
            }
            (Some(_), Some(Err(msg))) => Some(msg),
            (Some(_), None) => Some("preview unavailable".to_string()),
            _ => None,
        };
        self.preview_error = preview_err;
        let Self {
            surface,
            surface_config,
            gpu,
            egui_ctx,
            egui_state,
            egui_renderer,
            registry,
            root,
            doc,
            active_path,
            runtime,
            viewer,
            preview_view,
            preview_layers,
            preview_error,
            view,
            canvas,
            undo,
            error_toast,
            pending_capture,
            path_field,
            reload,
            dirty,
            log,
            fps,
            ..
        } = self;
        let (Some(surface), Some(config), Some(gpu)) = (surface.as_ref(), surface_config.as_ref(), gpu.as_ref()) else {
            return;
        };
        let (Some(state), Some(renderer)) = (egui_state.as_mut(), egui_renderer.as_mut()) else {
            return;
        };

        let raw_input = state.take_egui_input(window.as_ref());
        let full_output = egui_ctx.run_ui(raw_input, |ui| {
            let (undo_pressed, redo_pressed, save_pressed, open_pressed) = ui.input(|i| {
                let cmd = i.modifiers.command;
                (
                    cmd && !i.modifiers.shift && i.key_pressed(egui::Key::Z),
                    cmd && (i.key_pressed(egui::Key::Y)
                        || (i.modifiers.shift && i.key_pressed(egui::Key::Z))),
                    cmd && i.key_pressed(egui::Key::S),
                    cmd && i.key_pressed(egui::Key::O),
                )
            });

            egui::Panel::top("toolbar").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("DesignEngine");
                    ui.separator();
                    egui::ComboBox::from_id_salt("add_node")
                        .selected_text("Add node")
                        .show_ui(ui, |ui| {
                            for kind in registry.kinds() {
                                let boundary = kind == "core.comp_in" || kind == "core.comp_out";
                                if boundary && active_path.is_empty() {
                                    continue;
                                }
                                if ui.selectable_label(false, kind).clicked() {
                                    let center = view.screen_to_graph([400.0, 300.0]);
                                    match canvas::add_node_doc(doc, registry, kind, center) {
                                        Ok(nd) => {
                                            let id = nd.id;
                                            apply_cmd(undo, doc, root, active_path, registry, runtime, Command::AddNode(nd), error_toast);
                                            *dirty = true;
                                            canvas.selected = Some(id);
                                        }
                                        Err(e) => *error_toast = Some(e.to_string()),
                                    }
                                }
                            }
                        });
                    if ui.add_enabled(!active_path.is_empty(), egui::Button::new("Up")).clicked() {
                        store_current(root, active_path, doc);
                        active_path.pop();
                        if let Some(net) = root.network(active_path) {
                            *doc = net.clone();
                        }
                        undo.clear();
                        canvas.selected = None;
                        canvas.pending_link = None;
                    }
                    let mut net = &*root;
                    let mut crumb = String::from("/");
                    for id in active_path.iter() {
                        if let Some(nd) = net.nodes.iter().find(|n| n.id == *id) {
                            if crumb != "/" {
                                crumb.push('/');
                            }
                            crumb.push_str(&nd.name);
                            match nd.children.as_deref() {
                                Some(children) => net = children,
                                None => break,
                            }
                        }
                    }
                    ui.label(format!("Network: {crumb}"));
                    ui.separator();
                    ui.label("Path:");
                    ui.add(egui::TextEdit::singleline(path_field).desired_width(200.0));
                    if ui.button("Save").clicked() && save_doc(path_field, root, doc, active_path, error_toast) {
                        *dirty = false;
                    }
                    if ui.button("Save…").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("DesignEngine", &["dgraph"])
                            .set_file_name(path_field.as_str())
                            .save_file()
                        {
                            *path_field = p.to_string_lossy().replace('\\', "/");
                            if save_doc(path_field, root, doc, active_path, error_toast) {
                                *dirty = false;
                            }
                        }
                    }
                    if ui.button("Load").clicked()
                        && open_doc(path_field, root, doc, active_path, registry, undo, runtime, error_toast)
                    {
                        *dirty = false;
                    }
                    if ui.button("Open…").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("DesignEngine", &["dgraph"])
                            .pick_file()
                        {
                            *path_field = p.to_string_lossy().replace('\\', "/");
                            if open_doc(path_field, root, doc, active_path, registry, undo, runtime, error_toast) {
                                *dirty = false;
                            }
                        }
                    }
                    if ui.button("Undo").clicked() {
                        undo.undo(doc, registry);
                        store_current(root, active_path, doc);
                        sync_after_edit(root, runtime, error_toast);
                        *dirty = true;
                    }
                    if ui.button("Redo").clicked() {
                        undo.redo(doc, registry);
                        store_current(root, active_path, doc);
                        sync_after_edit(root, runtime, error_toast);
                        *dirty = true;
                    }
                    ui.label(format!("{:.0} fps", *fps));
                    if let Some(sel) = canvas.selected {
                        if let Some(nd) = doc.nodes.iter().find(|n| n.id == sel) {
                            let cur = nd.bypass;
                            let mut checked = cur;
                            if ui.checkbox(&mut checked, "Bypass").changed() {
                                apply_cmd(
                                    undo,
                                    doc,
                                    root,
                                    active_path,
                                    registry,
                                    runtime,
                                    Command::SetBypass { node: sel, from: cur, to: checked },
                                    error_toast,
                                );
                                *dirty = true;
                            }
                        }
                        if ui.button("Delete").clicked() {
                            if let Some(cmd) = canvas::delete_node_command(doc, sel) {
                                apply_cmd(undo, doc, root, active_path, registry, runtime, cmd, error_toast);
                                *dirty = true;
                            }
                            canvas.selected = None;
                        }
                    }
                    if ui.button("Capture").clicked() {
                        *pending_capture = true;
                    }
                    ui.separator();
                    ui.label(format!("vram {:.1} MiB", runtime.stats().cached_texture_bytes as f64 / (1024.0 * 1024.0)));
                });
            });

            if undo_pressed {
                undo.undo(doc, registry);
                store_current(root, active_path, doc);
                sync_after_edit(root, runtime, error_toast);
                *dirty = true;
            }
            if redo_pressed {
                undo.redo(doc, registry);
                store_current(root, active_path, doc);
                sync_after_edit(root, runtime, error_toast);
                *dirty = true;
            }
            if save_pressed && save_doc(path_field, root, doc, active_path, error_toast) {
                *dirty = false;
            }
            if open_pressed && open_doc(path_field, root, doc, active_path, registry, undo, runtime, error_toast) {
                *dirty = false;
            }

            egui::Panel::left("inspector")
                .resizable(true)
                .default_size(280.0)
                .show(ui, |ui| {
                    if let Some(sel) = canvas.selected {
                        if let Some(nd) = doc.nodes.iter().find(|n| n.id == sel).cloned() {
                            ui.horizontal(|ui| {
                                ui.label("Name:");
                                let mut name = nd.name.clone();
                                let resp = ui.add(egui::TextEdit::singleline(&mut name).desired_width(140.0));
                                if resp.lost_focus() && name != nd.name && !name.is_empty() {
                                    apply_cmd(
                                        undo,
                                        doc,
                                        root,
                                        active_path,
                                        registry,
                                        runtime,
                                        Command::RenameNode { node: sel, from: nd.name.clone(), to: name },
                                        error_toast,
                                    );
                                    *dirty = true;
                                }
                                let mut disp = nd.display;
                                if ui.checkbox(&mut disp, "Display").changed() {
                                    apply_cmd(
                                        undo,
                                        doc,
                                        root,
                                        active_path,
                                        registry,
                                        runtime,
                                        Command::SetDisplay { node: sel, from: nd.display, to: disp },
                                        error_toast,
                                    );
                                    *dirty = true;
                                }
                            });
                            ui.separator();
                        }
                    }
                    if let Some((node, key, value)) = inspector::inspector_ui(ui, doc, registry, canvas.selected) {
                        let old: Option<ParamValue> = doc
                            .nodes
                            .iter()
                            .find(|n| n.id == node)
                            .and_then(|n| n.params.get(&key).cloned());
                        let cmd = Command::SetParam {
                            node,
                            key: key.clone(),
                            old,
                            new: value,
                        };
                        apply_cmd(undo, doc, root, active_path, registry, runtime, cmd, error_toast);
                        *dirty = true;
                    }
                    if let Some(sel) = canvas.selected {
                        if let Some(nd) = doc.nodes.iter().find(|n| n.id == sel) {
                            let layers = design_engine::preview::layers_for_kind(&nd.kind);
                            if !layers.is_empty() {
                                if let Some(flat_id) = runtime.flat_node_id(active_path, sel) {
                                    let current = preview_layers
                                        .get(&flat_id)
                                        .cloned()
                                        .unwrap_or_else(|| layers[0].id.to_string());
                                    let current_label = layers
                                        .iter()
                                        .find(|l| l.id == current)
                                        .map(|l| l.label)
                                        .unwrap_or(layers[0].label);
                                    ui.separator();
                                    ui.horizontal(|ui| {
                                        ui.label("Layer");
                                        egui::ComboBox::from_id_salt(("preview_layer", flat_id.0))
                                            .selected_text(current_label)
                                            .show_ui(ui, |ui| {
                                                for layer in layers {
                                                    if ui
                                                        .selectable_label(
                                                            layer.id == current,
                                                            layer.label,
                                                        )
                                                        .clicked()
                                                    {
                                                        preview_layers
                                                            .insert(flat_id, layer.id.to_string());
                                                    }
                                                }
                                            });
                                    });
                                    if let Some(err) = preview_error.as_ref() {
                                        ui.colored_label(
                                            egui::Color32::from_rgb(255, 120, 120),
                                            err,
                                        );
                                    } else if let Some(pv) = preview_view.as_mut() {
                                        let id = pv.texture_id(renderer, gpu.device());
                                        let w = ui
                                            .available_width()
                                            .min(crate::preview::PREVIEW_WIDTH as f32);
                                        let h = w * crate::preview::PREVIEW_HEIGHT as f32
                                            / crate::preview::PREVIEW_WIDTH as f32;
                                        ui.add(egui::Image::new(egui::load::SizedTexture::new(
                                            id,
                                            egui::vec2(w, h),
                                        )));
                                    }
                                }
                            }
                        }
                    }
                });

            egui::Panel::right("viewer")
                .resizable(true)
                .default_size(480.0)
                .show(ui, |ui| {
                    if let Some(v) = viewer.as_mut() {
                        let id = v.texture_id(renderer, gpu.device());
                        let avail = ui.available_size();
                        let aspect = crate::viewer::VIEWER_WIDTH as f32 / crate::viewer::VIEWER_HEIGHT as f32;
                        let w = avail.x.min(avail.y * aspect);
                        let h = w / aspect;
                        ui.allocate_ui_with_layout(
                            egui::vec2(avail.x, h),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                let (rect, _) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::hover());
                                ui.painter().image(
                                    id,
                                    rect,
                                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                                    egui::Color32::WHITE,
                                );
                            },
                        );
                    } else {
                        ui.label("no viewer");
                    }
                    if let Some(err) = error_toast.as_ref() {
                        ui.colored_label(egui::Color32::from_rgb(255, 120, 120), err);
                    }
                    for err in reload.errors() {
                        ui.colored_label(egui::Color32::from_rgb(255, 160, 90), err);
                    }
                });

            egui::Panel::bottom("log_panel")
                .resizable(true)
                .default_size(80.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("Log");
                        if ui.small_button("Clear").clicked() {
                            log.clear();
                        }
                    });
                    egui::ScrollArea::vertical()
                        .stick_to_bottom(true)
                        .max_height(60.0)
                        .show(ui, |ui| {
                            for line in log.iter() {
                                ui.monospace(line);
                            }
                        });
                });

            let node_errors: HashMap<NodeId, String> = doc
                .nodes
                .iter()
                .filter_map(|n| runtime.node_error(n.id).map(|e| (n.id, e)))
                .collect();
            egui::CentralPanel::default().show(ui, |ui| {
                let outcome = canvas::canvas_ui(ui, doc, registry, view, canvas, &node_errors);
                if let Some(err) = outcome.error {
                    *error_toast = Some(err);
                }
                for cmd in outcome.commands {
                    apply_cmd(undo, doc, root, active_path, registry, runtime, cmd, error_toast);
                    *dirty = true;
                }
                if let Some(comp_id) = outcome.enter_comp {
                    if let Some(children) = doc
                        .nodes
                        .iter()
                        .find(|n| n.id == comp_id)
                        .and_then(|n| n.children.as_deref().cloned())
                    {
                        store_current(root, active_path, doc);
                        active_path.push(comp_id);
                        *doc = children;
                        undo.clear();
                        canvas.selected = None;
                        canvas.pending_link = None;
                    }
                }
                if ui.input(|i| i.key_pressed(egui::Key::Delete)) {
                    if let Some(sel) = canvas.selected {
                        if let Some(cmd) = canvas::delete_node_command(doc, sel) {
                            apply_cmd(undo, doc, root, active_path, registry, runtime, cmd, error_toast);
                            *dirty = true;
                        }
                        canvas.selected = None;
                    }
                }
            });
        });

        let title = format!(
            "DesignEngine — {}{}",
            self.path_field,
            if self.dirty { " *" } else { "" }
        );
        if self.last_title != title {
            window.set_title(&title);
            self.last_title = title;
        }
        state.handle_platform_output(window.as_ref(), full_output.platform_output);
        let ppp = full_output.pixels_per_point;
        let paint_jobs = egui_ctx.tessellate(full_output.shapes, ppp);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [config.width, config.height],
            pixels_per_point: ppp,
        };
        let mut textures_delta = full_output.textures_delta;
        for (id, deltas) in &textures_delta.set {
            for image_delta in deltas {
                renderer.update_texture(gpu.device(), gpu.queue(), *id, image_delta);
            }
        }

        let surface_frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                textures_delta.clear();
                surface.configure(gpu.device(), config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                textures_delta.clear();
                return;
            }
            _ => {
                textures_delta.clear();
                return;
            }
        };
        let view_tex = surface_frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("editor frame encoder"),
        });
        let cmds = renderer.update_buffers(gpu.device(), gpu.queue(), &mut encoder, &paint_jobs, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view_tex,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = pass.forget_lifetime();
            renderer.render(&mut pass, &paint_jobs, &screen);
        }
        let mut all_cmds: Vec<wgpu::CommandBuffer> = cmds;
        all_cmds.push(encoder.finish());
        gpu.queue().submit(all_cmds);
        gpu.queue().present(surface_frame);
        for id in &textures_delta.free {
            renderer.free_texture(id);
        }
        textures_delta.clear();
        window.request_redraw();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_engine_frame_parts(
    runtime: &mut GraphRuntime,
    doc: &Document,
    target: PresentTarget,
    frame_id: &mut u64,
    last_frame: &mut Instant,
    start: &Instant,
    pending_capture: &mut bool,
    error_toast: &mut Option<String>,
    log: &mut Vec<String>,
    preview_request: Option<(NodeId, &str)>,
    preview_out: &mut Option<Result<TextureRef, String>>,
) -> bool {
    let now = Instant::now();
    let delta = now.duration_since(*last_frame).as_secs_f64();
    *last_frame = now;
    *frame_id += 1;
    let frame = FrameContext {
        frame_id: *frame_id,
        presentation_time_sec: start.elapsed().as_secs_f64(),
        delta_sec: delta,
    };
    runtime.begin_frame(&frame);
    let mut painted = false;
    // Display flag selects the presented output node; only `core.output` can
    // present in v0, so fall back to the first output when another node is flagged.
    let out_id = doc
        .display_node()
        .filter(|id| {
            doc.nodes
                .iter()
                .any(|n| n.id == *id && n.kind == "core.output")
        })
        .or_else(|| {
            doc.nodes
                .iter()
                .find(|n| n.kind == "core.output")
                .map(|n| n.id)
        });
    if let Some(out_id) = out_id {
        let mut sink = SinkCtx {
            present: Some(target),
        };
        match runtime.request_sink(out_id, &frame, &mut sink) {
            Ok(()) => {
                *error_toast = None;
                painted = true;
            }
            Err(e) => {
                let msg = format!("{e}");
                if error_toast.as_deref() != Some(msg.as_str()) {
                    eprintln!("editor: cook error: {msg}");
                    if log.last().map(|s| s.as_str()) != Some(msg.as_str()) {
                        log.push(msg.clone());
                        if log.len() > 100 {
                            log.remove(0);
                        }
                    }
                }
                *error_toast = Some(msg);
            }
        }
    }
    if *pending_capture {
        // Capture triggers resolve top-level networks only in v0.
        let capture_ids: Vec<NodeId> = doc
            .nodes
            .iter()
            .filter(|n| n.kind == "core.capture")
            .map(|n| n.id)
            .collect();
        if capture_ids.is_empty() {
            *pending_capture = false;
        } else {
            let mut ok = true;
            for cid in capture_ids {
                let mut sink = SinkCtx::new();
                if let Err(e) = runtime.trigger_capture(cid) {
                    *error_toast = Some(e.to_string());
                    ok = false;
                    continue;
                }
                if let Err(e) = runtime.request_sink(cid, &frame, &mut sink) {
                    *error_toast = Some(e.to_string());
                    ok = false;
                }
            }
            if ok {
                *pending_capture = false;
            }
        }
    }
    *preview_out = preview_request.map(|(node, layer)| {
        runtime
            .request_preview_layer(node, layer, &frame)
            .map_err(|e| e.to_string())
    });
    painted
}

fn store_current(root: &mut Document, active_path: &[NodeId], current: &Document) {
    if let Some(net) = root.network_mut(active_path) {
        *net = current.clone();
    }
}

fn save_doc(
    path: &str,
    root: &mut Document,
    doc: &Document,
    active_path: &[NodeId],
    error_toast: &mut Option<String>,
) -> bool {
    store_current(root, active_path, doc);
    let p = PathBuf::from(path);
    match root.save(&p) {
        Ok(()) => {
            *error_toast = None;
            true
        }
        Err(e) => {
            *error_toast = Some(format!("save: {e}"));
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn open_doc(
    path: &str,
    root: &mut Document,
    doc: &mut Document,
    active_path: &mut Vec<NodeId>,
    registry: &NodeRegistry,
    undo: &mut UndoStack,
    runtime: &mut GraphRuntime,
    error_toast: &mut Option<String>,
) -> bool {
    let p = PathBuf::from(path);
    match Document::load(&p) {
        Ok(loaded) => {
            if let Err(e) = loaded.validate(registry) {
                *error_toast = Some(format!("load: invalid graph: {e}"));
                return false;
            }
            let previous = root.clone();
            *root = loaded;
            if let Err(e) = runtime.sync(root) {
                *root = previous;
                let _ = runtime.sync(root);
                *error_toast = Some(format!("sync: {e}"));
                return false;
            }
            runtime.reset_all();
            active_path.clear();
            *doc = root.clone();
            undo.clear();
            *error_toast = None;
            true
        }
        Err(e) => {
            *error_toast = Some(format!("load: {e}"));
            false
        }
    }
}

fn sync_after_edit(root: &Document, runtime: &mut GraphRuntime, error_toast: &mut Option<String>) {
    if let Err(e) = runtime.sync(root) {
        *error_toast = Some(format!("sync: {e}"));
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_cmd(
    undo: &mut UndoStack,
    doc: &mut Document,
    root: &mut Document,
    active_path: &[NodeId],
    registry: &NodeRegistry,
    runtime: &mut GraphRuntime,
    cmd: Command,
    error_toast: &mut Option<String>,
) {
    match undo.apply(doc, registry, cmd) {
        Ok(()) => {
            store_current(root, active_path, doc);
            sync_after_edit(root, runtime, error_toast);
        }
        Err(e) => *error_toast = Some(e.to_string()),
    }
}

impl ApplicationHandler for EditorApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            self.init_graphics(event_loop);
            if self.start_perform && self.window.is_some() {
                self.set_perform(true);
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(window) = self.window.clone() else {
            return;
        };
        if let Some(state) = self.egui_state.as_mut() {
            let _ = state.on_window_event(window.as_ref(), &event);
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let (Some(surface), Some(config), Some(gpu)) =
                    (self.surface.as_ref(), self.surface_config.as_mut(), self.gpu.as_ref())
                {
                    if size.width > 0 && size.height > 0 {
                        config.width = size.width;
                        config.height = size.height;
                        surface.configure(gpu.device(), config);
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::F11) | PhysicalKey::Code(KeyCode::Tab)
                        if !event.repeat =>
                    {
                        let on = !self.perform.active();
                        self.set_perform(on);
                    }
                    PhysicalKey::Code(KeyCode::Escape) if self.perform.active() => {
                        self.set_perform(false);
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                self.poll_shaders();
                self.tick_fps();
                self.render(&window);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = self.window.as_ref() {
            w.request_redraw();
        }
    }
}

