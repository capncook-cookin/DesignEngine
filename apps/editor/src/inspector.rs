use std::path::Path;
use std::sync::OnceLock;

use design_engine::error::GraphError;
use design_engine::graph::document::Document;
use design_engine::graph::param::{ParamSpec, ParamType, ParamValue};
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::value::NodeId;

pub fn set_param(
    doc: &mut Document,
    reg: &NodeRegistry,
    node: NodeId,
    key: &str,
    value: ParamValue,
) -> Result<(), GraphError> {
    let nd = doc
        .nodes
        .iter_mut()
        .find(|n| n.id == node)
        .ok_or(GraphError::UnknownNode(node))?;
    let spec = reg
        .get(&nd.kind)
        .ok_or_else(|| GraphError::UnknownKind(nd.kind.clone()))?;
    spec.params
        .validate(key, &value)
        .map_err(|e| GraphError::Param(e.to_string()))?;
    nd.params.insert(key.to_string(), value);
    Ok(())
}

pub fn node_param_specs<'a>(
    doc: &Document,
    reg: &'a NodeRegistry,
    node: NodeId,
) -> Result<&'a [ParamSpec], GraphError> {
    let nd = doc
        .nodes
        .iter()
        .find(|n| n.id == node)
        .ok_or(GraphError::UnknownNode(node))?;
    let spec = reg
        .get(&nd.kind)
        .ok_or_else(|| GraphError::UnknownKind(nd.kind.clone()))?;
    Ok(spec.params.specs())
}

fn camera_names() -> &'static [String] {
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    NAMES.get_or_init(design_engine::io::camera::list_camera_names)
}

fn browse_param(path_key: &str, current: &str) -> Option<String> {
    let start_dir = Path::new(current)
        .parent()
        .filter(|p| p.is_dir())
        .map(|p| p.to_path_buf());
    let mut dlg = rfd::FileDialog::new();
    if let Some(dir) = start_dir {
        dlg = dlg.set_directory(dir);
    }
    dlg = if path_key.contains("model") {
        dlg.add_filter("ONNX model", &["onnx"])
    } else {
        dlg.add_filter("Image", &["png", "jpg", "jpeg", "webp", "bmp"])
    };
    dlg.pick_file()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
}

/// Draws the inspector for the selected node. Returns `Some(edit)` for the app to apply.
pub fn inspector_ui(
    ui: &mut egui::Ui,
    doc: &Document,
    reg: &NodeRegistry,
    selected: Option<NodeId>,
) -> Option<(NodeId, String, ParamValue)> {
    let Some(node_id) = selected else {
        ui.label("No node selected");
        return None;
    };
    let Some(nd) = doc.nodes.iter().find(|n| n.id == node_id) else {
        ui.label("Selected node missing");
        return None;
    };
    let Some(spec) = reg.get(&nd.kind) else {
        ui.label("Unknown kind");
        return None;
    };
    ui.strong(format!("{} ({})", nd.name, nd.kind));
    ui.separator();
    let mut edit: Option<(NodeId, String, ParamValue)> = None;
    egui::ScrollArea::vertical().show(ui, |ui| {
        for p in spec.params.specs() {
            let current = nd.params.get(&p.key).cloned().unwrap_or_else(|| p.default.clone());
            ui.horizontal(|ui| {
                ui.label(&p.label);
                match &p.ty {
                    ParamType::Bool => {
                        let mut v = matches!(current, ParamValue::Bool(true));
                        if ui.checkbox(&mut v, "").changed() {
                            edit = Some((node_id, p.key.clone(), ParamValue::Bool(v)));
                        }
                    }
                    ParamType::Int { min, max } => {
                        let mut v = match current {
                            ParamValue::Int(i) => i,
                            _ => 0,
                        };
                        if nd.kind == "core.camera" && p.key == "device_index" {
                            let names = camera_names();
                            if names.is_empty() {
                                if ui
                                    .add(egui::DragValue::new(&mut v).range(*min..=*max).speed(1.0))
                                    .changed()
                                {
                                    edit = Some((node_id, p.key.clone(), ParamValue::Int(v)));
                                }
                            } else {
                                let label = names
                                    .get(v as usize)
                                    .map(|n| format!("{v}: {n}"))
                                    .unwrap_or_else(|| format!("{v}: (unknown)"));
                                egui::ComboBox::from_id_salt((node_id.0, &p.key))
                                    .selected_text(label)
                                    .show_ui(ui, |ui| {
                                        for (i, name) in names.iter().enumerate() {
                                            let i = i as i64;
                                            if ui.selectable_value(&mut v, i, format!("{i}: {name}")).changed() {
                                                edit = Some((node_id, p.key.clone(), ParamValue::Int(v)));
                                            }
                                        }
                                    });
                            }
                        } else if ui
                            .add(egui::DragValue::new(&mut v).range(*min..=*max).speed(1.0))
                            .changed()
                        {
                            edit = Some((node_id, p.key.clone(), ParamValue::Int(v)));
                        }
                    }
                    ParamType::Float { min, max, step } => {
                        let mut v = match current {
                            ParamValue::Float(f) => f,
                            _ => 0.0,
                        };
                        if ui
                            .add(
                                egui::DragValue::new(&mut v)
                                    .range(*min..=*max)
                                    .speed(*step),
                            )
                            .changed()
                        {
                            edit = Some((node_id, p.key.clone(), ParamValue::Float(v)));
                        }
                    }
                    ParamType::Enum { choices } => {
                        let mut v = match current {
                            ParamValue::Enum(s) => s,
                            _ => choices.first().cloned().unwrap_or_default(),
                        };
                        egui::ComboBox::from_id_salt((node_id.0, &p.key))
                            .selected_text(v.clone())
                            .show_ui(ui, |ui| {
                                for c in choices {
                                    if ui.selectable_value(&mut v, c.clone(), c).changed() {
                                        edit = Some((node_id, p.key.clone(), ParamValue::Enum(v.clone())));
                                    }
                                }
                            });
                    }
                    ParamType::Str => {
                        let mut v = match current {
                            ParamValue::Str(s) => s,
                            _ => String::new(),
                        };
                        if ui.text_edit_singleline(&mut v).changed() {
                            edit = Some((node_id, p.key.clone(), ParamValue::Str(v.clone())));
                        }
                        if p.key == "path" || p.key == "model_path" {
                            if ui.small_button("…").clicked() {
                                if let Some(picked) = browse_param(&p.key, &v) {
                                    edit = Some((node_id, p.key.clone(), ParamValue::Str(picked)));
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    edit
}

#[cfg(test)]
mod tests {
    use super::*;
    use design_engine::error::GraphError;
    use design_engine::graph::document::{Document, NodeDoc};
    use design_engine::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
    use design_engine::graph::param::{ParamSpec, ParamSchema, ParamType, ParamValue};
    use design_engine::graph::registry::NodeRegistry;
    use design_engine::graph::value::{NodeId, PortType, Value};

    struct NoopNode;
    impl Node for NoopNode {
        fn reset(&mut self) {}
        fn cook(
            &mut self,
            _ctx: &mut NodeCookCtx<'_>,
        ) -> Result<Outputs, design_engine::error::CookError> {
            Ok(vec![])
        }
    }

    fn registry() -> NodeRegistry {
        let mut r = NodeRegistry::new();
        r.register(NodeSpec {
            kind: "t.p".into(),
            version: 1,
            display_name: "P".into(),
            inputs: vec![],
            outputs: vec![PortSpec {
                name: "out".into(),
                ty: PortType::Control,
            }],
            params: ParamSchema::new(vec![
                ParamSpec {
                    key: "gain".into(),
                    label: "Gain".into(),
                    ty: ParamType::Float {
                        min: 0.0,
                        max: 1.0,
                        step: 0.01,
                    },
                    default: ParamValue::Float(0.5),
                },
                ParamSpec {
                    key: "count".into(),
                    label: "Count".into(),
                    ty: ParamType::Int { min: 1, max: 10 },
                    default: ParamValue::Int(2),
                },
                ParamSpec {
                    key: "enabled".into(),
                    label: "Enabled".into(),
                    ty: ParamType::Bool,
                    default: ParamValue::Bool(false),
                },
                ParamSpec {
                    key: "mode".into(),
                    label: "Mode".into(),
                    ty: ParamType::Enum {
                        choices: vec!["a".into(), "b".into()],
                    },
                    default: ParamValue::Enum("a".into()),
                },
                ParamSpec {
                    key: "path".into(),
                    label: "Path".into(),
                    ty: ParamType::Str,
                    default: ParamValue::Str(String::new()),
                },
            ]),
            time_dependent: false,
            factory: |_| Box::new(NoopNode),
        })
        .unwrap();
        r
    }

    fn doc() -> Document {
        Document {
            format_version: 1,
            nodes: vec![NodeDoc {
                id: NodeId(1),
                kind: "t.p".into(),
                kind_version: 1,
                name: "P".into(),
                pos: [0.0, 0.0],
                params: Default::default(),
                bypass: false,
                display: false,
                children: None,
            }],
            wires: vec![],
        }
    }

    fn param(d: &Document, key: &str) -> ParamValue {
        d.nodes[0].params.get(key).cloned().unwrap()
    }

    #[test]
    fn set_param_valid_values_roundtrip() {
        let reg = registry();
        let mut d = doc();
        set_param(&mut d, &reg, NodeId(1), "gain", ParamValue::Float(0.25)).unwrap();
        assert_eq!(param(&d, "gain"), ParamValue::Float(0.25));
        set_param(&mut d, &reg, NodeId(1), "count", ParamValue::Int(5)).unwrap();
        assert_eq!(param(&d, "count"), ParamValue::Int(5));
        set_param(&mut d, &reg, NodeId(1), "enabled", ParamValue::Bool(true)).unwrap();
        assert_eq!(param(&d, "enabled"), ParamValue::Bool(true));
        set_param(&mut d, &reg, NodeId(1), "mode", ParamValue::Enum("b".into())).unwrap();
        assert_eq!(param(&d, "mode"), ParamValue::Enum("b".into()));
        set_param(&mut d, &reg, NodeId(1), "path", ParamValue::Str("x.png".into())).unwrap();
        assert_eq!(param(&d, "path"), ParamValue::Str("x.png".into()));
    }

    #[test]
    fn set_param_rejects_invalid_and_leaves_doc_unchanged() {
        let reg = registry();
        let mut d = doc();
        set_param(&mut d, &reg, NodeId(1), "gain", ParamValue::Float(0.25)).unwrap();

        let e = set_param(&mut d, &reg, NodeId(1), "gain", ParamValue::Float(2.5)).unwrap_err();
        assert!(matches!(e, GraphError::Param(_)), "got {e:?}");
        assert_eq!(param(&d, "gain"), ParamValue::Float(0.25));

        let nan = set_param(&mut d, &reg, NodeId(1), "gain", ParamValue::Float(f64::NAN));
        assert!(nan.is_err());
        assert_eq!(param(&d, "gain"), ParamValue::Float(0.25));

        let bad_enum = set_param(&mut d, &reg, NodeId(1), "mode", ParamValue::Enum("zzz".into()));
        assert!(bad_enum.is_err());
        assert!(!d.nodes[0].params.contains_key("mode"));

        let bad_int = set_param(&mut d, &reg, NodeId(1), "count", ParamValue::Int(99));
        assert!(bad_int.is_err());
        assert!(!d.nodes[0].params.contains_key("count"));
    }

    #[test]
    fn set_param_unknown_key_or_node_rejected() {
        let reg = registry();
        let mut d = doc();
        let e = set_param(&mut d, &reg, NodeId(1), "nope", ParamValue::Bool(true)).unwrap_err();
        assert!(matches!(e, GraphError::Param(_)), "got {e:?}");
        let e2 = set_param(&mut d, &reg, NodeId(9), "gain", ParamValue::Float(0.1)).unwrap_err();
        assert!(matches!(e2, GraphError::UnknownNode(NodeId(9))), "got {e2:?}");
    }

    #[test]
    fn node_param_specs_expose_schema() {
        let reg = registry();
        let d = doc();
        let specs = node_param_specs(&d, &reg, NodeId(1)).unwrap();
        assert_eq!(specs.len(), 5);
        assert_eq!(specs[0].key, "gain");
        let _ = Value::Control(design_engine::graph::value::ControlValue::Scalar(0.0));
    }
}
