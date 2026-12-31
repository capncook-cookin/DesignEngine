use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use design_engine::graph::document::Document;
use design_engine::graph::node::{FrameContext, SinkCtx};
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::runtime::GraphRuntime;
use design_engine::gpu::context::{GpuConfig, GpuContext};
use design_engine::ops::register_core_ops;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::window::{Window, WindowId};

use crate::canvas::{self, CanvasInteraction, ViewTransform};
use crate::inspector;
use crate::viewer::Viewer;

pub struct EditorApp {
    graph_path: Option<PathBuf>,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    gpu: Option<GpuContext>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    egui_renderer: Option<egui_wgpu::Renderer>,
    registry: Arc<NodeRegistry>,
    doc: Document,
    runtime: GraphRuntime,
    viewer: Option<Viewer>,
    view: ViewTransform,
    canvas: CanvasInteraction,
    pending_capture: bool,
    error_toast: Option<String>,
    frame_id: u64,
    last_frame: Instant,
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
    pub fn new(graph_path: Option<PathBuf>) -> Self {
        let mut registry = NodeRegistry::new();
        if let Err(e) = register_core_ops(&mut registry) {
            eprintln!("failed to register core ops: {e}");
        }
        let registry = Arc::new(registry);
        let doc = match &graph_path {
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
        let runtime = GraphRuntime::new(registry.clone(), None);
        Self {
            graph_path,
            window: None,
            surface: None,
            surface_config: None,
            gpu: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            egui_renderer: None,
            registry,
            doc,
            runtime,
            viewer: None,
            view: ViewTransform::default(),
            canvas: CanvasInteraction::default(),
            pending_capture: false,
            error_toast: None,
            frame_id: 0,
            last_frame: Instant::now(),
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
        let gpu_runtime = GpuContext::from_device(device, queue, info, GpuConfig::default());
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
        let mut runtime = GraphRuntime::new(self.registry.clone(), Some(gpu_runtime));
        if let Err(e) = runtime.sync(&self.doc) {
            self.error_toast = Some(format!("graph sync failed: {e}"));
        }
        self.runtime = runtime;
        self.viewer = viewer;
        self.gpu = Some(gpu);
        self.egui_renderer = Some(egui_renderer);
        self.egui_state = Some(egui_state);
        self.surface = Some(surface);
        self.surface_config = Some(config);
        self.window = Some(window);
    }

    fn run_engine_frame(&mut self) {
        let output = self
            .doc
            .nodes
            .iter()
            .find(|n| n.kind == "core.output")
            .map(|n| n.id);
        let Some(out_id) = output else {
            return;
        };
        let Some(viewer) = self.viewer.as_ref() else {
            return;
        };
        let now = Instant::now();
        let delta = now.duration_since(self.last_frame).as_secs_f64();
        self.last_frame = now;
        self.frame_id += 1;
        let frame = FrameContext {
            frame_id: self.frame_id,
            presentation_time_sec: now.elapsed().as_secs_f64(),
            delta_sec: delta,
        };
        self.runtime.begin_frame(&frame);
        let mut sink = SinkCtx {
            present: Some(viewer.present_target()),
        };
        if let Err(e) = self.runtime.request_sink(out_id, &frame, &mut sink) {
            self.error_toast = Some(format!("cook: {e}"));
        } else if self.pending_capture {
            if let Err(e) = self.runtime.trigger_capture(out_id) {
                self.error_toast = Some(format!("capture: {e}"));
            }
            self.pending_capture = false;
        }
    }

    fn render(&mut self, window: &Arc<Window>) {
        let Self {
            surface,
            surface_config,
            gpu,
            egui_ctx,
            egui_state,
            egui_renderer,
            registry,
            doc,
            runtime,
            viewer,
            view,
            canvas,
            error_toast,
            graph_path,
            pending_capture,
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
            egui::Panel::top("toolbar").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("DesignEngine");
                    ui.separator();
                    // Add node menu
                    egui::ComboBox::from_id_salt("add_node")
                        .selected_text("Add node")
                        .show_ui(ui, |ui| {
                            for kind in registry.kinds() {
                                if ui.selectable_label(false, kind).clicked() {
                                    let center = view.screen_to_graph([400.0, 300.0]);
                                    match canvas::add_node(doc, registry, kind, center) {
                                        Ok(id) => {
                                            canvas.selected = Some(id);
                                            if let Err(e) = runtime.sync(doc) {
                                                *error_toast = Some(format!("sync: {e}"));
                                            }
                                        }
                                        Err(e) => *error_toast = Some(e.to_string()),
                                    }
                                }
                            }
                        });
                    if ui.button("Save").clicked() {
                        if let Some(p) = graph_path.as_ref() {
                            match doc.save(p) {
                                Ok(()) => *error_toast = None,
                                Err(e) => *error_toast = Some(format!("save: {e}")),
                            }
                        } else {
                            let p = PathBuf::from("graph.dgraph");
                            match doc.save(&p) {
                                Ok(()) => {
                                    *graph_path = Some(p);
                                    *error_toast = None;
                                }
                                Err(e) => *error_toast = Some(format!("save: {e}")),
                            }
                        }
                    }
                    if ui.button("Load").clicked() {
                        if let Some(p) = graph_path.as_ref() {
                            match Document::load(p) {
                                Ok(loaded) => {
                                    *doc = loaded;
                                    if let Err(e) = runtime.sync(doc) {
                                        *error_toast = Some(format!("sync: {e}"));
                                    } else {
                                        *error_toast = None;
                                    }
                                }
                                Err(e) => *error_toast = Some(format!("load: {e}")),
                            }
                        }
                    }
                    if let Some(sel) = canvas.selected {
                        if let Some(nd) = doc.nodes.iter_mut().find(|n| n.id == sel) {
                            if ui.checkbox(&mut nd.bypass, "Bypass").changed() {
                                if let Err(e) = runtime.sync(doc) {
                                    *error_toast = Some(format!("sync: {e}"));
                                }
                            }
                            if ui.button("Delete").clicked() {
                                canvas::delete_node(doc, sel);
                                canvas.selected = None;
                                if let Err(e) = runtime.sync(doc) {
                                    *error_toast = Some(format!("sync: {e}"));
                                }
                            }
                        }
                    }
                    if ui.button("Capture").clicked() {
                        *pending_capture = true;
                    }
                    ui.separator();
                    ui.label(format!("vram {:.1} MiB", runtime.stats().cached_texture_bytes as f64 / (1024.0 * 1024.0)));
                });
            });

            egui::Panel::left("inspector")
                .resizable(true)
                .default_size(280.0)
                .show(ui, |ui| {
                    if let Some((node, key, value)) = inspector::inspector_ui(ui, doc, registry, canvas.selected) {
                        match inspector::set_param(doc, registry, node, &key, value) {
                            Ok(()) => {
                                if let Err(e) = runtime.sync(doc) {
                                    *error_toast = Some(format!("sync: {e}"));
                                }
                            }
                            Err(e) => *error_toast = Some(e.to_string()),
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
                });

            egui::CentralPanel::default().show(ui, |ui| {
                let outcome = canvas::canvas_ui(ui, doc, registry, view, canvas);
                if let Some(err) = outcome.error {
                    *error_toast = Some(err);
                }
                if outcome.changed {
                    if let Err(e) = runtime.sync(doc) {
                        *error_toast = Some(format!("sync: {e}"));
                    }
                }
                if ui.input(|i| i.key_pressed(egui::Key::Delete)) {
                    if let Some(sel) = canvas.selected {
                        canvas::delete_node(doc, sel);
                        canvas.selected = None;
                        if let Err(e) = runtime.sync(doc) {
                            *error_toast = Some(format!("sync: {e}"));
                        }
                    }
                }
            });
        });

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

impl ApplicationHandler for EditorApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            self.init_graphics(event_loop);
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
            WindowEvent::RedrawRequested => {
                self.run_engine_frame();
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

