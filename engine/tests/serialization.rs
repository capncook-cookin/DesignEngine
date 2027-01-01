use std::collections::BTreeMap;

use design_engine::error::{FormatError, GraphError};
use design_engine::graph::document::{Document, NodeDoc, Wire};
use design_engine::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use design_engine::graph::param::{ParamSchema, ParamSpec, ParamType, ParamValue};
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::value::{NodeId, PortType, Value};

struct PassNode;

impl Node for PassNode {
    fn reset(&mut self) {}

    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, design_engine::error::CookError> {
        Ok(vec![ctx.inputs[0].clone().unwrap_or(Value::Control(
            design_engine::graph::value::ControlValue::Scalar(0.0),
        ))])
    }
}

fn spec(kind: &str, in_ty: PortType, out_ty: PortType) -> NodeSpec {
    NodeSpec {
        kind: kind.into(),
        version: 1,
        display_name: kind.into(),
        inputs: vec![PortSpec {
            name: "in".into(),
            ty: in_ty,
        }],
        outputs: vec![PortSpec {
            name: "out".into(),
            ty: out_ty,
        }],
        params: ParamSchema::new(vec![ParamSpec {
            key: "gain".into(),
            label: "Gain".into(),
            ty: ParamType::Float {
                min: 0.0,
                max: 10.0,
                step: 0.1,
            },
            default: ParamValue::Float(1.0),
        }]),
        time_dependent: false,
        factory: |_| Box::new(PassNode),
    }
}

fn registry() -> NodeRegistry {
    let mut r = NodeRegistry::new();
    r.register(spec("test.pass", PortType::Control, PortType::Control))
        .unwrap();
    r.register(spec("test.tex", PortType::Texture, PortType::Texture))
        .unwrap();
    r
}

fn sample_doc() -> Document {
    let mut overrides = BTreeMap::new();
    overrides.insert("gain".into(), ParamValue::Float(2.0));
    Document {
        format_version: 1,
        nodes: vec![
            NodeDoc {
                id: NodeId(1),
                kind: "test.pass".into(),
                kind_version: 1,
                name: "A".into(),
                params: overrides,
                pos: [10.0, 20.0],
                bypass: true,
                display: false,
                children: None,
            },
            NodeDoc::new(NodeId(2), "test.pass".into(), "B".into(), [30.0, 40.0], BTreeMap::new()),
        ],
        wires: vec![Wire {
            from_node: NodeId(1),
            from_port: "out".into(),
            to_node: NodeId(2),
            to_port: "in".into(),
        }],
    }
}

#[test]
fn roundtrip_preserves_doc() {
    let doc = sample_doc();
    let json = doc.to_json().unwrap();
    let loaded = Document::from_json(&json).unwrap();
    assert_eq!(loaded.format_version, 1);
    assert_eq!(loaded, doc);
}

#[test]
fn format_version_2_rejected() {
    let mut doc = sample_doc();
    doc.format_version = 2;
    let json = serde_json::to_string(&doc).unwrap();
    assert!(matches!(
        Document::from_json(&json),
        Err(FormatError::UnsupportedVersion(2))
    ));
}

#[test]
fn malformed_json_rejected() {
    assert!(matches!(
        Document::from_json("{not json"),
        Err(FormatError::Json(_))
    ));
}

#[test]
fn validate_rejects_unknown_kind_and_port_type_and_ports() {
    let reg = registry();

    let mut bad_kind = sample_doc();
    bad_kind.nodes[0].kind = "nope".into();
    assert!(matches!(
        bad_kind.validate(&reg),
        Err(GraphError::UnknownKind(_))
    ));

    let mut bad_port = sample_doc();
    bad_port.wires[0].from_port = "nope".into();
    let err = bad_port.validate(&reg).unwrap_err();
    assert!(err.to_string().contains("nope"), "{err}");

    let mut bad_type = sample_doc();
    bad_type.nodes[1].kind = "test.tex".into();
    let err = bad_type.validate(&reg).unwrap_err();
    assert!(matches!(err, GraphError::PortTypeMismatch { .. }));
    assert!(err.to_string().contains("in"), "{err}");

    let mut bad_param = sample_doc();
    bad_param.nodes[0].params.insert("gain".into(), ParamValue::Float(99.0));
    let err = bad_param.validate(&reg).unwrap_err();
    assert!(err.to_string().contains("1"), "{err}");
}

#[test]
fn validate_rejects_cycles() {
    let reg = registry();
    let mut doc = sample_doc();
    doc.wires.push(Wire {
        from_node: NodeId(2),
        from_port: "out".into(),
        to_node: NodeId(1),
        to_port: "in".into(),
    });
    assert!(matches!(doc.validate(&reg), Err(GraphError::Cycle(_))));

    let mut self_loop = sample_doc();
    self_loop.wires.clear();
    self_loop.wires.push(Wire {
        from_node: NodeId(1),
        from_port: "out".into(),
        to_node: NodeId(1),
        to_port: "in".into(),
    });
    assert!(matches!(self_loop.validate(&reg), Err(GraphError::Cycle(_))));
}

#[test]
fn atomic_save_and_load() {
    let dir = std::env::temp_dir().join(format!("design_engine_serde_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test.dgraph");
    let doc = sample_doc();
    doc.save(&path).unwrap();
    let loaded = Document::load(&path).unwrap();
    assert_eq!(loaded, doc);
    assert!(doc.validate(&registry()).is_ok());
    std::fs::remove_dir_all(&dir).ok();
}
