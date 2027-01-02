use std::path::PathBuf;

use design_engine::graph::document::Document;
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::value::NodeId;
use design_engine::ops::register_core_ops;

fn photobooth_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("examples")
        .join("photobooth")
        .join("photobooth.dgraph")
}

#[test]
fn photobooth_graph_validates() {
    let path = photobooth_path();
    let doc = Document::load(&path).expect("photobooth.dgraph must parse");
    let mut registry = NodeRegistry::new();
    register_core_ops(&mut registry).unwrap();
    doc.validate(&registry).expect("photobooth graph must validate against core ops");

    let kind_of = |id: NodeId| {
        doc.nodes
            .iter()
            .find(|n| n.id == id)
            .unwrap_or_else(|| panic!("missing node {id:?}"))
            .kind
            .as_str()
    };
    for id in [NodeId(1), NodeId(2), NodeId(3), NodeId(4), NodeId(5), NodeId(6), NodeId(7), NodeId(8)] {
        kind_of(id);
    }
    let has_kinds: Vec<&str> = doc.nodes.iter().map(|n| n.kind.as_str()).collect();
    for required in [
        "core.camera",
        "core.matte",
        "core.transform",
        "core.image",
        "core.composite",
        "core.color",
        "core.output",
    ] {
        assert!(has_kinds.contains(&required), "missing kind {required}");
    }

    let has_wire = |from: NodeId, fp: &str, to: NodeId, tp: &str| {
        doc.wires.iter().any(|w| {
            w.from_node == from && w.from_port == fp && w.to_node == to && w.to_port == tp
        })
    };
    assert!(has_wire(NodeId(1), "image", NodeId(2), "image"));
    assert!(has_wire(NodeId(2), "foreground", NodeId(3), "image"));
    assert!(has_wire(NodeId(3), "image", NodeId(5), "foreground"));
    assert!(has_wire(NodeId(4), "image", NodeId(8), "image"));
    assert!(has_wire(NodeId(8), "image", NodeId(5), "background"));
    assert!(has_wire(NodeId(5), "image", NodeId(6), "image"));
    assert!(has_wire(NodeId(6), "image", NodeId(7), "image"));

    let matte = doc.nodes.iter().find(|n| n.kind == "core.matte").unwrap();
    assert!(matte.params.get("model_path").is_some());
    let image = doc.nodes.iter().find(|n| n.kind == "core.image").unwrap();
    assert!(image.params.get("path").is_some());
}

fn hand_demo_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("examples")
        .join("hand_demo")
        .join("hand_demo.dgraph")
}

#[test]
fn hand_demo_graph_validates() {
    let path = hand_demo_path();
    let doc = Document::load(&path).expect("hand_demo.dgraph must parse");
    let mut registry = NodeRegistry::new();
    register_core_ops(&mut registry).unwrap();
    doc.validate(&registry).expect("hand_demo graph must validate");

    let has_wire = |from: NodeId, fp: &str, to: NodeId, tp: &str| {
        doc.wires.iter().any(|w| {
            w.from_node == from && w.from_port == fp && w.to_node == to && w.to_port == tp
        })
    };
    assert!(has_wire(NodeId(1), "image", NodeId(2), "image"));
    assert!(has_wire(NodeId(2), "tracks", NodeId(3), "tracks"));
    assert!(has_wire(NodeId(2), "tracks", NodeId(4), "tracks"));
    assert!(has_wire(NodeId(3), "value", NodeId(6), "move"));
    assert!(has_wire(NodeId(2), "preview", NodeId(7), "a"));
    assert!(has_wire(NodeId(6), "image", NodeId(7), "b"));
    assert!(has_wire(NodeId(4), "value", NodeId(7), "select"));
    assert!(has_wire(NodeId(7), "image", NodeId(8), "image"));
    let kinds: Vec<&str> = doc.nodes.iter().map(|n| n.kind.as_str()).collect();
    for required in [
        "core.camera",
        "core.hand_tracking",
        "core.tracks_channel",
        "core.switch",
        "core.transform",
        "core.output",
    ] {
        assert!(kinds.contains(&required), "missing kind {required}");
    }
}
