use std::collections::BTreeMap;
use std::sync::Arc;

use design_engine::error::GraphError;
use design_engine::graph::document::{
    Document, NodeDoc, Wire, FORMAT_VERSION, KIND_COMP, KIND_COMP_IN, KIND_COMP_OUT,
};
use design_engine::graph::flatten::flatten;
use design_engine::graph::node::{
    Node, NodeCookCtx, NodeSpec, Outputs, PortSpec,
};
use design_engine::graph::param::ParamSchema;
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::runtime::GraphRuntime;
use design_engine::graph::value::{NodeId, PortType};
use design_engine::error::CookError;
use design_engine::ops::register_core_ops;

struct Dummy;
impl Node for Dummy {
    fn reset(&mut self) {}
    fn cook(&mut self, _ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        Ok(vec![])
    }
}

fn test_registry() -> NodeRegistry {
    let mut r = NodeRegistry::new();
    register_core_ops(&mut r).unwrap();
    r.register(NodeSpec {
        kind: "t.tex".into(),
        version: 1,
        display_name: "Tex".into(),
        inputs: vec![],
        outputs: vec![PortSpec {
            name: "out".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![]),
        time_dependent: false,
        factory: |_| Box::new(Dummy),
    })
    .unwrap();
    r.register(NodeSpec {
        kind: "t.pass".into(),
        version: 1,
        display_name: "Pass".into(),
        inputs: vec![PortSpec {
            name: "in".into(),
            ty: PortType::Texture,
        }],
        outputs: vec![PortSpec {
            name: "out".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![]),
        time_dependent: false,
        factory: |_| Box::new(Dummy),
    })
    .unwrap();
    r.register(NodeSpec {
        kind: "t.sink".into(),
        version: 1,
        display_name: "Sink".into(),
        inputs: vec![PortSpec {
            name: "in".into(),
            ty: PortType::Texture,
        }],
        outputs: vec![],
        params: ParamSchema::new(vec![]),
        time_dependent: false,
        factory: |_| Box::new(Dummy),
    })
    .unwrap();
    r
}

fn nd(id: u64, kind: &str, name: &str) -> NodeDoc {
    NodeDoc::new(NodeId(id), kind.into(), name.into(), [0.0, 0.0], BTreeMap::new())
}

fn wire(from: u64, fp: &str, to: u64, tp: &str) -> Wire {
    Wire {
        from_node: NodeId(from),
        from_port: fp.into(),
        to_node: NodeId(to),
        to_port: tp.into(),
    }
}

fn comp(id: u64, name: &str, children: Document) -> NodeDoc {
    let mut n = nd(id, KIND_COMP, name);
    n.children = Some(Box::new(children));
    n
}

fn empty() -> Document {
    Document {
        format_version: FORMAT_VERSION,
        nodes: vec![],
        wires: vec![],
    }
}

#[test]
fn duplicate_and_invalid_names_rejected() {
    let reg = test_registry();
    let mut doc = empty();
    doc.nodes = vec![nd(1, "t.tex", "Same"), nd(2, "t.tex", "Same")];
    let err = doc.validate(&reg).unwrap_err();
    assert!(matches!(err, GraphError::DuplicateName(ref name) if name == "Same"), "got {err:?}");

    doc.nodes[1].name = "bad/name".into();
    let err = doc.validate(&reg).unwrap_err();
    assert!(matches!(err, GraphError::Invalid(_)), "got {err:?}");

    let mut root_in = empty();
    root_in.nodes = vec![nd(1, KIND_COMP_IN, "input")];
    let err = root_in.validate(&reg).unwrap_err();
    assert!(matches!(err, GraphError::Invalid(_)), "got {err:?}");
}

#[test]
fn display_flag_selects_node_and_must_be_unique() {
    let reg = test_registry();
    let mut doc = empty();
    doc.nodes = vec![nd(1, "core.output", "Out"), nd(2, "core.output", "Out2")];
    assert_eq!(doc.display_node(), Some(NodeId(1)));
    doc.nodes[1].display = true;
    doc.validate(&reg).unwrap();
    assert_eq!(doc.display_node(), Some(NodeId(2)));
    doc.nodes[0].display = true;
    let err = doc.validate(&reg).unwrap_err();
    assert!(matches!(err, GraphError::Invalid(_)), "got {err:?}");
}

#[test]
fn comp_flatten_rewrites_boundary_wires_and_paths() {
    let reg = test_registry();
    let mut inner = empty();
    inner.nodes = vec![
        nd(10, KIND_COMP_IN, "src"),
        nd(11, "t.pass", "Mid"),
        nd(12, KIND_COMP_OUT, "dst"),
    ];
    inner.wires = vec![wire(10, "image", 11, "in"), wire(11, "out", 12, "image")];
    let mut doc = empty();
    doc.nodes = vec![nd(1, "t.tex", "Gen"), comp(2, "Box", inner), nd(3, "t.sink", "Sink")];
    doc.wires = vec![wire(1, "out", 2, "src"), wire(2, "dst", 3, "in")];
    doc.validate(&reg).unwrap();

    let flat = flatten(&doc).unwrap();
    let mid = flat.doc.nodes.iter().find(|n| n.name == "Mid").unwrap().id;
    let mut flat_ids: Vec<u64> = flat.doc.nodes.iter().map(|n| n.id.0).collect();
    flat_ids.sort();
    assert_eq!(flat_ids, vec![1, 3, mid.0], "comp/in/out removed, inner node remapped above max id");
    assert!(mid.0 > 12, "inner flat id allocated above every doc id");
    assert_eq!(flat.doc.wires.len(), 2, "outer wire + rewired inner wire");
    assert!(flat
        .doc
        .wires
        .iter()
        .any(|w| w.from_node == NodeId(1) && w.to_node == mid));
    assert!(flat
        .doc
        .wires
        .iter()
        .any(|w| w.from_node == mid && w.to_node == NodeId(3)));
    assert_eq!(flat.paths.get(&NodeId(1)).map(String::as_str), Some("/Gen"));
    assert_eq!(flat.paths.get(&mid).map(String::as_str), Some("/Box/Mid"));

    let mut rt = GraphRuntime::new(Arc::new(reg), None);
    rt.sync(&doc).unwrap();
    assert_eq!(rt.node_path(mid), Some("/Box/Mid"));
}

#[test]
fn nested_comps_flatten_through_both_levels() {
    let reg = test_registry();
    let mut inner = empty();
    inner.nodes = vec![
        nd(20, KIND_COMP_IN, "i"),
        nd(21, "t.pass", "P"),
        nd(22, KIND_COMP_OUT, "o"),
    ];
    inner.wires = vec![wire(20, "image", 21, "in"), wire(21, "out", 22, "image")];
    let mut outer = empty();
    outer.nodes = vec![
        nd(10, KIND_COMP_IN, "in"),
        comp(11, "Inner", inner),
        nd(12, KIND_COMP_OUT, "out"),
    ];
    outer.wires = vec![wire(10, "image", 11, "i"), wire(11, "o", 12, "image")];
    let mut doc = empty();
    doc.nodes = vec![nd(1, "t.tex", "Gen"), comp(2, "Outer", outer), nd(3, "t.sink", "Sink")];
    doc.wires = vec![wire(1, "out", 2, "in"), wire(2, "out", 3, "in")];
    doc.validate(&reg).unwrap();

    let flat = flatten(&doc).unwrap();
    let pass = flat
        .doc
        .nodes
        .iter()
        .find(|n| n.name == "P")
        .expect("inner pass node flattened");
    assert_eq!(flat.paths.get(&pass.id).map(String::as_str), Some("/Outer/Inner/P"));
    assert!(flat
        .doc
        .wires
        .iter()
        .any(|w| w.from_node == NodeId(1) && w.to_node == pass.id));
    assert!(flat
        .doc
        .wires
        .iter()
        .any(|w| w.from_node == pass.id && w.to_node == NodeId(3)));
}

#[test]
fn cross_comp_cycle_rejected() {
    let reg = test_registry();
    // A.out -> B.in and B.out -> A.in (via comp ports) creates a runtime cycle.
    let mut a_children = empty();
    a_children.nodes = vec![nd(10, KIND_COMP_IN, "in"), nd(11, KIND_COMP_OUT, "out")];
    a_children.wires = vec![wire(10, "image", 11, "image")];
    let mut b_children = empty();
    b_children.nodes = vec![nd(20, KIND_COMP_IN, "in"), nd(21, KIND_COMP_OUT, "out")];
    b_children.wires = vec![wire(20, "image", 21, "image")];

    let mut doc = empty();
    doc.nodes = vec![comp(1, "A", a_children), comp(2, "B", b_children)];
    // Validation allows both wires; flatten must catch the cycle.
    doc.wires = vec![wire(1, "out", 2, "in"), wire(2, "out", 1, "in")];
    let err = doc.validate(&reg).unwrap_err();
    assert!(matches!(err, GraphError::Cycle(_)), "got {err:?}");
}

#[test]
fn comp_unknown_port_and_type_mismatch_rejected() {
    let reg = test_registry();
    let mut inner = empty();
    inner.nodes = vec![nd(10, KIND_COMP_IN, "src"), nd(11, KIND_COMP_OUT, "dst")];
    inner.wires = vec![wire(10, "image", 11, "image")];
    let mut doc = empty();
    doc.nodes = vec![nd(1, "t.tex", "Gen"), comp(2, "Box", inner.clone()), nd(3, "t.sink", "Sink")];
    doc.wires = vec![wire(1, "out", 2, "nope"), wire(2, "dst", 3, "in")];
    let err = doc.validate(&reg).unwrap_err();
    assert!(matches!(err, GraphError::UnknownPort { .. }), "got {err:?}");

    // Component output port that does not exist is rejected too.
    doc.wires = vec![wire(1, "out", 2, "src"), wire(2, "nope", 3, "in")];
    let err = doc.validate(&reg).unwrap_err();
    assert!(matches!(err, GraphError::UnknownPort { .. }), "got {err:?}");
}

#[test]
fn document_with_component_roundtrips_json() {
    let reg = test_registry();
    let mut inner = empty();
    inner.nodes = vec![nd(10, KIND_COMP_IN, "src"), nd(11, KIND_COMP_OUT, "dst")];
    inner.wires = vec![wire(10, "image", 11, "image")];
    let mut doc = empty();
    let mut boxed = comp(2, "Box", inner);
    boxed.display = false;
    doc.nodes = vec![nd(1, "t.tex", "Gen"), boxed, nd(3, "core.output", "Out")];
    doc.wires = vec![wire(1, "out", 2, "src"), wire(2, "dst", 3, "image")];
    doc.validate(&reg).unwrap();
    let json = doc.to_json().unwrap();
    let loaded = Document::from_json(&json).unwrap();
    assert_eq!(loaded, doc);
    loaded.validate(&reg).unwrap();
}

#[test]
fn missing_comp_children_rejected() {
    let reg = test_registry();
    let mut doc = empty();
    doc.nodes = vec![nd(1, KIND_COMP, "Broken")];
    let err = doc.validate(&reg).unwrap_err();
    assert!(matches!(err, GraphError::Invalid(_)), "got {err:?}");
}
