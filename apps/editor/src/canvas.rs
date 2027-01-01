use design_engine::error::GraphError;
use design_engine::graph::document::{
    node_ports, Document, NodeDoc, Wire, FORMAT_VERSION, KIND_COMP,
};
use design_engine::graph::node::PortSpec;
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::value::{NodeId, PortType};

use crate::commands::Command;

pub const NODE_SIZE: [f32; 2] = [180.0, 60.0];
const PORT_HIT_RADIUS: f32 = 7.0;
const PORT_SPACING: f32 = 16.0;
const PORT_Y_OFFSET: f32 = 14.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewTransform {
    pub pan: [f32; 2],
    pub zoom: f32,
}

impl Default for ViewTransform {
    fn default() -> Self {
        Self {
            pan: [40.0, 40.0],
            zoom: 1.0,
        }
    }
}

impl ViewTransform {
    pub fn graph_to_screen(&self, g: [f32; 2]) -> [f32; 2] {
        [
            g[0] * self.zoom + self.pan[0],
            g[1] * self.zoom + self.pan[1],
        ]
    }

    pub fn screen_to_graph(&self, s: [f32; 2]) -> [f32; 2] {
        [
            (s[0] - self.pan[0]) / self.zoom,
            (s[1] - self.pan[1]) / self.zoom,
        ]
    }

    pub fn zoom_at(&mut self, anchor_screen: [f32; 2], factor: f32) {
        let anchor_graph = self.screen_to_graph(anchor_screen);
        self.zoom = (self.zoom * factor).clamp(0.1, 8.0);
        self.pan = [
            anchor_screen[0] - anchor_graph[0] * self.zoom,
            anchor_screen[1] - anchor_graph[1] * self.zoom,
        ];
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Hit {
    Node(NodeId),
    OutputPort(NodeId, String),
    InputPort(NodeId, String),
}

fn port_xy(base: [f32; 2], idx: usize, is_output: bool) -> [f32; 2] {
    let x = if is_output {
        base[0] + NODE_SIZE[0]
    } else {
        base[0]
    };
    [x, base[1] + PORT_Y_OFFSET + idx as f32 * PORT_SPACING]
}

pub fn output_port_pos(
    reg: &NodeRegistry,
    doc: &Document,
    node: NodeId,
    port: &str,
) -> Option<[f32; 2]> {
    let nd = doc.nodes.iter().find(|n| n.id == node)?;
    let (_, outputs) = node_ports(doc, reg, nd).ok()?;
    let idx = outputs.iter().position(|p| p.name == port)?;
    Some(port_xy(nd.pos, idx, true))
}

pub fn input_port_pos(
    reg: &NodeRegistry,
    doc: &Document,
    node: NodeId,
    port: &str,
) -> Option<[f32; 2]> {
    let nd = doc.nodes.iter().find(|n| n.id == node)?;
    let (inputs, _) = node_ports(doc, reg, nd).ok()?;
    let idx = inputs.iter().position(|p| p.name == port)?;
    Some(port_xy(nd.pos, idx, false))
}

pub fn hit_test(
    doc: &Document,
    reg: &NodeRegistry,
    view: &ViewTransform,
    screen: [f32; 2],
) -> Option<Hit> {
    let g = view.screen_to_graph(screen);
    for nd in doc.nodes.iter().rev() {
        let Ok((inputs, outputs)) = node_ports(doc, reg, nd) else {
            continue;
        };
        if let Some((name, _)) = nearest_port(&outputs, nd, true, g, PORT_HIT_RADIUS) {
            return Some(Hit::OutputPort(nd.id, name));
        }
        if let Some((name, _)) = nearest_port(&inputs, nd, false, g, PORT_HIT_RADIUS) {
            return Some(Hit::InputPort(nd.id, name));
        }
        if g[0] >= nd.pos[0]
            && g[0] <= nd.pos[0] + NODE_SIZE[0]
            && g[1] >= nd.pos[1]
            && g[1] <= nd.pos[1] + NODE_SIZE[1]
        {
            return Some(Hit::Node(nd.id));
        }
    }
    None
}

fn nearest_port(
    ports: &[PortSpec],
    nd: &NodeDoc,
    outputs: bool,
    g: [f32; 2],
    radius: f32,
) -> Option<(String, [f32; 2])> {
    let mut best: Option<(f32, String, [f32; 2])> = None;
    for (idx, p) in ports.iter().enumerate() {
        let c = port_xy(nd.pos, idx, outputs);
        let dx = g[0] - c[0];
        let dy = g[1] - c[1];
        let d = (dx * dx + dy * dy).sqrt();
        if d <= radius && best.as_ref().is_none_or(|(bd, _, _)| d < *bd) {
            best = Some((d, p.name.clone(), c));
        }
    }
    best.map(|(_, name, c)| (name, c))
}

fn find_node<'a>(doc: &'a Document, id: NodeId) -> Result<&'a NodeDoc, GraphError> {
    doc.nodes
        .iter()
        .find(|n| n.id == id)
        .ok_or(GraphError::UnknownNode(id))
}

pub fn try_connect(
    doc: &Document,
    reg: &NodeRegistry,
    from: (NodeId, &str),
    to: (NodeId, &str),
) -> Result<Wire, GraphError> {
    let from_node = find_node(doc, from.0)?;
    let to_node = find_node(doc, to.0)?;
    let (_, from_outputs) = node_ports(doc, reg, from_node)?;
    let (to_inputs, _) = node_ports(doc, reg, to_node)?;
    let out_port = from_outputs
        .iter()
        .find(|p| p.name == from.1)
        .ok_or_else(|| GraphError::UnknownPort {
            node: from.0,
            port: from.1.to_string(),
        })?;
    let in_port = to_inputs
        .iter()
        .find(|p| p.name == to.1)
        .ok_or_else(|| GraphError::UnknownPort {
            node: to.0,
            port: to.1.to_string(),
        })?;
    if out_port.ty != in_port.ty {
        return Err(GraphError::PortTypeMismatch {
            node: to.0,
            port: to.1.to_string(),
            expected: in_port.ty,
            got: out_port.ty,
        });
    }
    let wire = Wire {
        from_node: from.0,
        from_port: from.1.to_string(),
        to_node: to.0,
        to_port: to.1.to_string(),
    };
    let mut probe = doc.clone();
    probe.wires.push(wire.clone());
    probe.validate(reg)?;
    Ok(wire)
}

pub fn add_node_doc(
    doc: &Document,
    reg: &NodeRegistry,
    kind: &str,
    pos: [f32; 2],
) -> Result<NodeDoc, GraphError> {
    let spec = reg
        .get(kind)
        .ok_or_else(|| GraphError::UnknownKind(kind.to_string()))?;
    let next = doc.nodes.iter().map(|n| n.id.0).max().unwrap_or(0) + 1;
    let id = NodeId(next);
    let params = spec
        .params
        .specs()
        .iter()
        .map(|s| (s.key.clone(), s.default.clone()))
        .collect();
    let mut nd = NodeDoc::new(id, kind.to_string(), spec.display_name.clone(), pos, params);
    nd.kind_version = spec.version;
    if kind == KIND_COMP {
        nd.children = Some(Box::new(Document {
            format_version: FORMAT_VERSION,
            nodes: vec![],
            wires: vec![],
        }));
    }
    Ok(nd)
}

pub fn add_node(
    doc: &mut Document,
    reg: &NodeRegistry,
    kind: &str,
    pos: [f32; 2],
) -> Result<NodeId, GraphError> {
    let nd = add_node_doc(doc, reg, kind, pos)?;
    let id = nd.id;
    doc.nodes.push(nd);
    Ok(id)
}

pub fn delete_node_command(doc: &Document, id: NodeId) -> Option<Command> {
    let node = doc.nodes.iter().find(|n| n.id == id)?.clone();
    let wires: Vec<Wire> = doc
        .wires
        .iter()
        .filter(|w| w.from_node == id || w.to_node == id)
        .cloned()
        .collect();
    Some(Command::RemoveNode { node, wires })
}

pub fn delete_node(doc: &mut Document, id: NodeId) {
    doc.nodes.retain(|n| n.id != id);
    doc.wires.retain(|w| w.from_node != id && w.to_node != id);
}

pub fn move_node(doc: &mut Document, id: NodeId, pos: [f32; 2]) {
    if let Some(nd) = doc.nodes.iter_mut().find(|n| n.id == id) {
        nd.pos = pos;
    }
}

pub fn set_bypass(doc: &mut Document, id: NodeId, bypass: bool) {
    if let Some(nd) = doc.nodes.iter_mut().find(|n| n.id == id) {
        nd.bypass = bypass;
    }
}

#[derive(Clone, Copy)]
struct DragState {
    node: NodeId,
    grab: [f32; 2],
    start: [f32; 2],
    delta: [f32; 2],
}

#[derive(Default)]
pub struct CanvasInteraction {
    pub selected: Option<NodeId>,
    pub pending_link: Option<(NodeId, String)>,
    dragging: Option<DragState>,
    panning: Option<[f32; 2]>,
}

pub struct CanvasOutcome {
    pub changed: bool,
    pub error: Option<String>,
    pub commands: Vec<Command>,
    pub enter_comp: Option<NodeId>,
}

pub fn canvas_ui(
    ui: &mut egui::Ui,
    doc: &Document,
    reg: &NodeRegistry,
    view: &mut ViewTransform,
    state: &mut CanvasInteraction,
    node_errors: &std::collections::HashMap<NodeId, String>,
) -> CanvasOutcome {
    let mut outcome = CanvasOutcome {
        changed: false,
        error: None,
        commands: Vec::new(),
        enter_comp: None,
    };
    let rect = ui.available_rect_before_wrap();
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(24, 24, 28));

    let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
    let origin = rect.min;
    let local = |p: egui::Pos2| -> [f32; 2] { [p.x - origin.x, p.y - origin.y] };

    // Pan with primary drag on empty space or middle button drag.
    let pointer = response.interact_pointer_pos().map(local);
    if response.dragged_by(egui::PointerButton::Middle) {
        let d = response.drag_delta();
        view.pan[0] += d.x;
        view.pan[1] += d.y;
    }

    if response.drag_started_by(egui::PointerButton::Primary) {
        if let Some(p) = response.interact_pointer_pos().map(local) {
            match hit_test(doc, reg, view, p) {
                Some(Hit::Node(id)) => {
                    let nd_pos = doc.nodes.iter().find(|n| n.id == id).map(|n| n.pos).unwrap_or_default();
                    let g = view.screen_to_graph(p);
                    state.dragging = Some(DragState {
                        node: id,
                        grab: [g[0] - nd_pos[0], g[1] - nd_pos[1]],
                        start: nd_pos,
                        delta: [0.0, 0.0],
                    });
                }
                None => state.panning = Some(p),
                _ => {}
            }
        }
    }
    if response.dragged_by(egui::PointerButton::Primary) {
        if let Some(drag) = state.dragging {
            if let Some(p) = pointer {
                let g = view.screen_to_graph(p);
                state.dragging = Some(DragState {
                    delta: [g[0] - drag.grab[0] - drag.start[0], g[1] - drag.grab[1] - drag.start[1]],
                    ..drag
                });
            }
        } else if let Some(last) = state.panning {
            if let Some(p) = pointer {
                view.pan[0] += p[0] - last[0];
                view.pan[1] += p[1] - last[1];
                state.panning = Some(p);
            }
        }
    }
    if response.drag_stopped() {
        if let Some(drag) = state.dragging.take() {
            if drag.delta != [0.0, 0.0] {
                outcome.commands.push(Command::MoveNode {
                    node: drag.node,
                    from: drag.start,
                    to: [drag.start[0] + drag.delta[0], drag.start[1] + drag.delta[1]],
                });
                outcome.changed = true;
            }
        }
        state.panning = None;
    }

    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
    if scroll.abs() > 0.0 && response.hovered() {
        if let Some(p) = ui.input(|i| i.pointer.hover_pos()).map(local) {
            view.zoom_at(p, (scroll * 0.0015).exp());
        }
    }

    if response.double_clicked_by(egui::PointerButton::Primary) {
        if let Some(p) = response.interact_pointer_pos().map(local) {
            if let Some(Hit::Node(id)) = hit_test(doc, reg, view, p) {
                if doc
                    .nodes
                    .iter()
                    .any(|n| n.id == id && n.kind == KIND_COMP)
                {
                    outcome.enter_comp = Some(id);
                }
            }
        }
    }
    if response.clicked_by(egui::PointerButton::Primary) {
        if let Some(p) = response.interact_pointer_pos().map(local) {
            match hit_test(doc, reg, view, p) {
                Some(Hit::OutputPort(id, port)) => {
                    state.pending_link = Some((id, port));
                    state.selected = Some(id);
                }
                Some(Hit::InputPort(id, port)) => {
                    state.selected = Some(id);
                    if let Some((from_node, from_port)) = state.pending_link.clone() {
                        match try_connect(doc, reg, (from_node, &from_port), (id, &port)) {
                            Ok(w) => {
                                outcome.commands.push(Command::Connect(w));
                                outcome.changed = true;
                            }
                            Err(e) => outcome.error = Some(e.to_string()),
                        }
                        state.pending_link = None;
                    }
                }
                Some(Hit::Node(id)) => {
                    state.selected = Some(id);
                    state.pending_link = None;
                }
                None => {
                    state.selected = None;
                    state.pending_link = None;
                }
            }
        }
    }

    // Draw wires.
    for w in &doc.wires {
        let (Some(a), Some(b)) = (
            output_port_pos(reg, doc, w.from_node, &w.from_port),
            input_port_pos(reg, doc, w.to_node, &w.to_port),
        ) else {
            continue;
        };
        let a = view.graph_to_screen(a);
        let b = view.graph_to_screen(b);
        let pa = egui::pos2(origin.x + a[0], origin.y + a[1]);
        let pb = egui::pos2(origin.x + b[0], origin.y + b[1]);
        let mid_x = (pa.x + pb.x) * 0.5;
        let c1 = egui::pos2(mid_x, pa.y);
        let c2 = egui::pos2(mid_x, pb.y);
        let curve = egui::epaint::CubicBezierShape::from_points_stroke(
            [pa, c1, c2, pb],
            false,
            egui::Color32::TRANSPARENT,
            egui::Stroke::new(2.0, egui::Color32::from_rgb(150, 160, 180)),
        );
        painter.add(curve);
    }

    // Draw nodes and ports.
    for nd in &doc.nodes {
        let Ok((in_ports, out_ports)) = node_ports(doc, reg, nd) else {
            continue;
        };
        let pos = match state.dragging {
            Some(d) if d.node == nd.id => {
                [nd.pos[0] + d.delta[0], nd.pos[1] + d.delta[1]]
            }
            _ => nd.pos,
        };
        let tl = view.graph_to_screen(pos);
        let br = view.graph_to_screen([pos[0] + NODE_SIZE[0], pos[1] + NODE_SIZE[1]]);
        let r = egui::Rect::from_min_max(
            egui::pos2(origin.x + tl[0], origin.y + tl[1]),
            egui::pos2(origin.x + br[0], origin.y + br[1]),
        );
        let selected = state.selected == Some(nd.id);
        let err = node_errors.get(&nd.id);
        let fill = if nd.bypass {
            egui::Color32::from_rgb(48, 44, 40)
        } else {
            egui::Color32::from_rgb(40, 44, 54)
        };
        painter.rect_filled(r, 6.0, fill);
        let stroke_color = if err.is_some() {
            egui::Color32::from_rgb(255, 90, 90)
        } else if selected {
            egui::Color32::from_rgb(120, 180, 255)
        } else {
            egui::Color32::from_rgb(90, 96, 110)
        };
        let stroke_width = if err.is_some() || selected { 2.5 } else { 1.0 };
        painter.rect_stroke(
            r,
            6.0,
            egui::Stroke::new(stroke_width, stroke_color),
            egui::StrokeKind::Inside,
        );
        painter.text(
            egui::pos2(r.min.x + 8.0, r.min.y + 6.0),
            egui::Align2::LEFT_TOP,
            &nd.name,
            egui::FontId::proportional(13.0),
            egui::Color32::from_gray(220),
        );
        if let Some(msg) = err {
            let short: String = msg.chars().take(24).collect();
            painter.text(
                egui::pos2(r.min.x + 8.0, r.max.y - 6.0),
                egui::Align2::LEFT_BOTTOM,
                format!("ERR: {short}"),
                egui::FontId::proportional(11.0),
                egui::Color32::from_rgb(255, 110, 110),
            );
        }
        for (idx, p) in in_ports.iter().enumerate() {
            let c = view.graph_to_screen(port_xy(pos, idx, false));
            let center = egui::pos2(origin.x + c[0], origin.y + c[1]);
            painter.circle_filled(center, 4.0, port_color(p.ty));
        }
        for (idx, p) in out_ports.iter().enumerate() {
            let c = view.graph_to_screen(port_xy(pos, idx, true));
            let center = egui::pos2(origin.x + c[0], origin.y + c[1]);
            painter.circle_filled(center, 4.0, port_color(p.ty));
        }
        if nd.display {
            painter.circle_filled(
                egui::pos2(r.max.x - 10.0, r.min.y + 10.0),
                4.0,
                egui::Color32::from_rgb(120, 230, 140),
            );
        }
        if nd.kind == KIND_COMP {
            painter.text(
                egui::pos2(r.max.x - 8.0, r.min.y + 6.0),
                egui::Align2::RIGHT_TOP,
                "comp",
                egui::FontId::proportional(10.0),
                egui::Color32::from_gray(150),
            );
        }
    }

    outcome
}

fn port_color(ty: PortType) -> egui::Color32 {
    match ty {
        PortType::Texture => egui::Color32::from_rgb(110, 200, 255),
        PortType::Tracks => egui::Color32::from_rgb(200, 160, 255),
        PortType::Control => egui::Color32::from_rgb(150, 230, 150),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use design_engine::error::GraphError;
    use design_engine::graph::document::{Document, NodeDoc, Wire};
    use design_engine::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
    use design_engine::graph::param::{ParamSchema, ParamValues};
    use design_engine::graph::registry::NodeRegistry;
    use design_engine::graph::value::{ControlValue, NodeId, PortType, Value};

    struct NoopNode;
    impl Node for NoopNode {
        fn reset(&mut self) {}
        fn cook(
            &mut self,
            _ctx: &mut NodeCookCtx<'_>,
        ) -> Result<Outputs, design_engine::error::CookError> {
            Ok(vec![Value::Control(ControlValue::Scalar(0.0))])
        }
    }

    fn spec(kind: &str, inputs: Vec<(&str, PortType)>, outputs: Vec<(&str, PortType)>) -> NodeSpec {
        NodeSpec {
            kind: kind.into(),
            version: 1,
            display_name: kind.into(),
            inputs: inputs
                .into_iter()
                .map(|(n, ty)| PortSpec { name: n.into(), ty })
                .collect(),
            outputs: outputs
                .into_iter()
                .map(|(n, ty)| PortSpec { name: n.into(), ty })
                .collect(),
            params: ParamSchema::new(vec![]),
            time_dependent: false,
            factory: |_| Box::new(NoopNode),
        }
    }

    fn registry() -> NodeRegistry {
        let mut r = NodeRegistry::new();
        r.register(spec(
            "t.pass",
            vec![("in", PortType::Control), ("mask", PortType::Tracks)],
            vec![("out", PortType::Control)],
        ))
        .unwrap();
        r.register(spec(
            "t.img",
            vec![],
            vec![("out", PortType::Texture)],
        ))
        .unwrap();
        r.register(spec(
            "t.sink",
            vec![("in", PortType::Control), ("tex", PortType::Texture)],
            vec![],
        ))
        .unwrap();
        r.register(NodeSpec {
            kind: KIND_COMP.into(),
            version: 1,
            display_name: "Component".into(),
            inputs: vec![],
            outputs: vec![],
            params: ParamSchema::new(vec![]),
            time_dependent: false,
            factory: |_| Box::new(NoopNode),
        })
        .unwrap();
        r.register(NodeSpec {
            kind: "core.comp_in".into(),
            version: 1,
            display_name: "In".into(),
            inputs: vec![],
            outputs: vec![PortSpec {
                name: "image".into(),
                ty: PortType::Texture,
            }],
            params: ParamSchema::new(vec![]),
            time_dependent: false,
            factory: |_| Box::new(NoopNode),
        })
        .unwrap();
        r.register(NodeSpec {
            kind: "core.comp_out".into(),
            version: 1,
            display_name: "Out".into(),
            inputs: vec![PortSpec {
                name: "image".into(),
                ty: PortType::Texture,
            }],
            outputs: vec![],
            params: ParamSchema::new(vec![]),
            time_dependent: false,
            factory: |_| Box::new(NoopNode),
        })
        .unwrap();
        r
    }

    fn node(id: u64, kind: &str, pos: [f32; 2]) -> NodeDoc {
        NodeDoc {
            id: NodeId(id),
            kind: kind.into(),
            kind_version: 1,
            name: format!("{kind}{id}"),
            pos,
            params: Default::default(),
            bypass: false,
            display: false,
            children: None,
        }
    }

    fn doc() -> Document {
        Document {
            format_version: 1,
            nodes: vec![
                node(1, "t.pass", [100.0, 100.0]),
                node(2, "t.img", [400.0, 100.0]),
                node(3, "t.sink", [700.0, 100.0]),
            ],
            wires: vec![],
        }
    }

    #[test]
    fn view_transform_roundtrip_and_zoom_anchor() {
        let mut view = ViewTransform {
            pan: [10.0, 20.0],
            zoom: 2.0,
        };
        let s = view.graph_to_screen([3.0, 4.0]);
        assert_eq!(s, [16.0, 28.0]);
        let g = view.screen_to_graph(s);
        assert!((g[0] - 3.0).abs() < 1e-4 && (g[1] - 4.0).abs() < 1e-4);

        let anchor = [50.0, 60.0];
        let before = view.screen_to_graph(anchor);
        view.zoom_at(anchor, 1.5);
        let after = view.screen_to_graph(anchor);
        assert!((before[0] - after[0]).abs() < 1e-3);
        assert!((before[1] - after[1]).abs() < 1e-3);
        assert!((view.zoom - 3.0).abs() < 1e-6);
    }

    #[test]
    fn hit_test_node_and_ports_with_zoom_pan() {
        let reg = registry();
        let d = doc();
        let view = ViewTransform {
            pan: [30.0, -12.0],
            zoom: 1.5,
        };
        let pos = d.nodes[0].pos;

        let center_screen = view.graph_to_screen([pos[0] + NODE_SIZE[0] / 2.0, pos[1] + 30.0]);
        assert_eq!(
            hit_test(&d, &reg, &view, center_screen),
            Some(Hit::Node(NodeId(1)))
        );

        let out_pos = output_port_pos(&reg, &d, NodeId(1), "out").unwrap();
        let out_screen = view.graph_to_screen(out_pos);
        assert_eq!(
            hit_test(&d, &reg, &view, out_screen),
            Some(Hit::OutputPort(NodeId(1), "out".into()))
        );

        let in_pos = input_port_pos(&reg, &d, NodeId(1), "mask").unwrap();
        let in_screen = view.graph_to_screen(in_pos);
        assert_eq!(
            hit_test(&d, &reg, &view, in_screen),
            Some(Hit::InputPort(NodeId(1), "mask".into()))
        );

        assert_eq!(hit_test(&d, &reg, &view, [2000.0, 2000.0]), None);
    }

    #[test]
    fn try_connect_valid_and_rejects_type_mismatch_and_multiple_incoming() {
        let reg = registry();
        let mut d = doc();
        let wire = try_connect(&d, &reg, (NodeId(1), "out"), (NodeId(3), "in")).unwrap();
        assert_eq!(wire.from_node, NodeId(1));
        assert_eq!(wire.from_port, "out");
        assert_eq!(wire.to_node, NodeId(3));
        assert_eq!(wire.to_port, "in");
        assert!(d.wires.is_empty(), "try_connect must not mutate doc");

        let mismatch = try_connect(&d, &reg, (NodeId(2), "out"), (NodeId(3), "in")).unwrap_err();
        assert!(matches!(mismatch, GraphError::PortTypeMismatch { .. }), "got {mismatch:?}");

        let missing = try_connect(&d, &reg, (NodeId(1), "nope"), (NodeId(3), "in")).unwrap_err();
        assert!(matches!(missing, GraphError::UnknownPort { .. }));

        // First wire valid; second wire to same input rejected, and doc only has first after push.
        d.wires.push(wire);
        let dup = try_connect(&d, &reg, (NodeId(1), "out"), (NodeId(3), "in")).unwrap_err();
        assert!(matches!(dup, GraphError::MultipleIncoming { .. }), "got {dup:?}");
    }

    #[test]
    fn try_connect_rejects_cycle() {
        let reg = registry();
        let mut d = doc();
        let w1 = try_connect(&d, &reg, (NodeId(1), "out"), (NodeId(3), "in")).unwrap();
        d.wires.push(w1);
        // Self-loop on node 1: out -> in is a cycle.
        let cyc = try_connect(&d, &reg, (NodeId(1), "out"), (NodeId(1), "in")).unwrap_err();
        assert!(matches!(cyc, GraphError::Cycle(_)), "got {cyc:?}");
    }

    #[test]
    fn add_and_delete_node_use_next_id_and_remove_wires() {
        let reg = registry();
        let mut d = doc();
        let assigned = add_node(&mut d, &reg, "t.pass", [50.0, 60.0]).unwrap();
        assert_eq!(assigned, NodeId(4));
        assert_eq!(d.nodes.iter().find(|n| n.id == assigned).unwrap().pos, [50.0, 60.0]);

        let unknown = add_node(&mut d, &reg, "nope", [0.0, 0.0]).unwrap_err();
        assert!(matches!(unknown, GraphError::UnknownKind(_)));

        let existing = try_connect(&d, &reg, (NodeId(1), "out"), (NodeId(1), "in")).ok();
        assert!(existing.is_none(), "self loop never valid");
        let w = try_connect(&d, &reg, (NodeId(2), "out"), (NodeId(3), "tex")).unwrap();
        d.wires.push(w);

        delete_node(&mut d, NodeId(2));
        assert!(!d.nodes.iter().any(|n| n.id == NodeId(2)));
        assert!(!d.wires.iter().any(|w| w.from_node == NodeId(2) || w.to_node == NodeId(2)));

        delete_node(&mut d, NodeId(3));
        assert!(d.nodes.iter().all(|n| n.id != NodeId(3)));
    }

    #[test]
    fn comp_node_gets_children_and_derives_ports_from_boundary_nodes() {
        let reg = registry();
        let mut d = doc();
        let comp_id = add_node(&mut d, &reg, KIND_COMP, [0.0, 0.0]).unwrap();
        let comp = d.nodes.iter_mut().find(|n| n.id == comp_id).unwrap();
        let children = comp.children.as_deref_mut().expect("comp has children");
        children.nodes.push(NodeDoc::new(
            NodeId(10),
            "core.comp_in".into(),
            "src".into(),
            [0.0, 0.0],
            Default::default(),
        ));
        children.nodes.push(NodeDoc::new(
            NodeId(11),
            "core.comp_out".into(),
            "dst".into(),
            [100.0, 0.0],
            Default::default(),
        ));
        children.wires.push(Wire {
            from_node: NodeId(10),
            from_port: "image".into(),
            to_node: NodeId(11),
            to_port: "image".into(),
        });
        d.validate(&reg).unwrap();

        assert!(input_port_pos(&reg, &d, comp_id, "src").is_some());
        assert!(output_port_pos(&reg, &d, comp_id, "dst").is_some());
        assert!(output_port_pos(&reg, &d, comp_id, "missing").is_none());

        // Wire through the component to a sink using its dynamic ports.
        let w = try_connect(&d, &reg, (NodeId(2), "out"), (comp_id, "src")).unwrap();
        d.wires.push(w);
        let w2 = try_connect(&d, &reg, (comp_id, "dst"), (NodeId(3), "tex")).unwrap();
        d.wires.push(w2);
        d.validate(&reg).unwrap();
    }

    #[test]
    fn bypass_and_move_update_selected_node() {
        let mut d = doc();
        move_node(&mut d, NodeId(1), [222.0, 333.0]);
        assert_eq!(d.nodes[0].pos, [222.0, 333.0]);
        set_bypass(&mut d, NodeId(1), true);
        assert!(d.nodes[0].bypass);
        set_bypass(&mut d, NodeId(1), false);
        assert!(!d.nodes[0].bypass);
        let _ = ParamValues::from_overrides;
        let _ = Wire {
            from_node: NodeId(0),
            from_port: String::new(),
            to_node: NodeId(0),
            to_port: String::new(),
        };
    }
}
