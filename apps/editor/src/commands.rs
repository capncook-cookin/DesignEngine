use design_engine::error::EngineError;
use design_engine::graph::document::{Document, NodeDoc, Wire};
use design_engine::graph::param::ParamValue;
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::value::NodeId;

#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    AddNode(NodeDoc),
    RemoveNode { node: NodeDoc, wires: Vec<Wire> },
    Connect(Wire),
    Disconnect(Wire),
    SetParam {
        node: NodeId,
        key: String,
        old: Option<ParamValue>,
        new: ParamValue,
    },
    MoveNode {
        node: NodeId,
        from: [f32; 2],
        to: [f32; 2],
    },
    RenameNode {
        node: NodeId,
        from: String,
        to: String,
    },
    SetBypass {
        node: NodeId,
        from: bool,
        to: bool,
    },
    SetDisplay {
        node: NodeId,
        from: bool,
        to: bool,
    },
}

impl Command {
    fn apply(&self, doc: &mut Document) -> Result<(), EngineError> {
        match self {
            Command::AddNode(nd) => doc.nodes.push(nd.clone()),
            Command::RemoveNode { node, .. } => {
                doc.nodes.retain(|n| n.id != node.id);
                doc.wires.retain(|w| w.from_node != node.id && w.to_node != node.id);
            }
            Command::Connect(w) => doc.wires.push(w.clone()),
            Command::Disconnect(w) => {
                doc.wires.retain(|x| x != w);
            }
            Command::SetParam { node, key, new, .. } => {
                let nd = doc
                    .nodes
                    .iter_mut()
                    .find(|n| n.id == *node)
                    .ok_or(EngineError::Graph(
                        design_engine::error::GraphError::UnknownNode(*node),
                    ))?;
                nd.params.insert(key.clone(), new.clone());
            }
            Command::MoveNode { node, to, .. } => {
                let nd = doc.nodes.iter_mut().find(|n| n.id == *node).ok_or(
                    EngineError::Graph(design_engine::error::GraphError::UnknownNode(*node)),
                )?;
                nd.pos = *to;
            }
            Command::RenameNode { node, to, .. } => {
                let nd = doc.nodes.iter_mut().find(|n| n.id == *node).ok_or(
                    EngineError::Graph(design_engine::error::GraphError::UnknownNode(*node)),
                )?;
                nd.name = to.clone();
            }
            Command::SetBypass { node, to, .. } => {
                let nd = doc.nodes.iter_mut().find(|n| n.id == *node).ok_or(
                    EngineError::Graph(design_engine::error::GraphError::UnknownNode(*node)),
                )?;
                nd.bypass = *to;
            }
            Command::SetDisplay { node, to, .. } => {
                if *to {
                    for other in doc.nodes.iter_mut() {
                        if other.id != *node {
                            other.display = false;
                        }
                    }
                }
                let nd = doc.nodes.iter_mut().find(|n| n.id == *node).ok_or(
                    EngineError::Graph(design_engine::error::GraphError::UnknownNode(*node)),
                )?;
                nd.display = *to;
            }
        }
        Ok(())
    }

    fn revert(&self, doc: &mut Document) -> Result<(), EngineError> {
        match self {
            Command::AddNode(nd) => doc.nodes.retain(|n| n.id != nd.id),
            Command::RemoveNode { node, wires } => {
                doc.nodes.push(node.clone());
                doc.wires.extend(wires.iter().cloned());
            }
            Command::Connect(w) => doc.wires.retain(|x| x != w),
            Command::Disconnect(w) => doc.wires.push(w.clone()),
            Command::SetParam { node, key, old, .. } => {
                let nd = doc
                    .nodes
                    .iter_mut()
                    .find(|n| n.id == *node)
                    .ok_or(EngineError::Graph(
                        design_engine::error::GraphError::UnknownNode(*node),
                    ))?;
                match old {
                    Some(v) => {
                        nd.params.insert(key.clone(), v.clone());
                    }
                    None => {
                        nd.params.remove(key);
                    }
                }
            }
            Command::MoveNode { node, from, .. } => {
                let nd = doc.nodes.iter_mut().find(|n| n.id == *node).ok_or(
                    EngineError::Graph(design_engine::error::GraphError::UnknownNode(*node)),
                )?;
                nd.pos = *from;
            }
            Command::RenameNode { node, from, .. } => {
                let nd = doc.nodes.iter_mut().find(|n| n.id == *node).ok_or(
                    EngineError::Graph(design_engine::error::GraphError::UnknownNode(*node)),
                )?;
                nd.name = from.clone();
            }
            Command::SetBypass { node, from, .. } => {
                let nd = doc.nodes.iter_mut().find(|n| n.id == *node).ok_or(
                    EngineError::Graph(design_engine::error::GraphError::UnknownNode(*node)),
                )?;
                nd.bypass = *from;
            }
            Command::SetDisplay { node, from, .. } => {
                let nd = doc.nodes.iter_mut().find(|n| n.id == *node).ok_or(
                    EngineError::Graph(design_engine::error::GraphError::UnknownNode(*node)),
                )?;
                nd.display = *from;
            }
        }
        Ok(())
    }
}

pub struct UndoStack {
    done: Vec<Command>,
    undone: Vec<Command>,
    past: Vec<Document>,
    future: Vec<Document>,
    limit: usize,
}

impl Default for UndoStack {
    fn default() -> Self {
        Self::new()
    }
}

impl UndoStack {
    pub fn new() -> Self {
        Self::with_limit(100)
    }

    pub fn with_limit(limit: usize) -> Self {
        Self {
            done: Vec::new(),
            undone: Vec::new(),
            past: Vec::new(),
            future: Vec::new(),
            limit: limit.max(1),
        }
    }

    pub fn apply(
        &mut self,
        doc: &mut Document,
        registry: &NodeRegistry,
        cmd: Command,
    ) -> Result<(), EngineError> {
        let before = doc.clone();
        let mut next = before.clone();
        cmd.apply(&mut next)?;
        next.validate(registry)?;
        let mut reverted = next.clone();
        cmd.revert(&mut reverted)?;
        reverted.validate(registry)?;
        *doc = next;
        self.done.push(cmd);
        self.past.push(before);
        self.undone.clear();
        self.future.clear();
        while self.done.len() > self.limit {
            self.done.remove(0);
            self.past.remove(0);
        }
        Ok(())
    }

    pub fn undo(&mut self, doc: &mut Document, _registry: &NodeRegistry) {
        let Some(prev) = self.past.pop() else {
            return;
        };
        let Some(cmd) = self.done.pop() else {
            self.past.push(prev);
            return;
        };
        let current = std::mem::replace(doc, prev);
        self.future.push(current);
        self.undone.push(cmd);
    }

    pub fn redo(&mut self, doc: &mut Document, _registry: &NodeRegistry) {
        let Some(next) = self.future.pop() else {
            return;
        };
        let Some(cmd) = self.undone.pop() else {
            self.future.push(next);
            return;
        };
        let current = std::mem::replace(doc, next);
        self.past.push(current);
        self.done.push(cmd);
    }

    pub fn can_undo(&self) -> bool {
        !self.past.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }

    pub fn clear(&mut self) {
        self.done.clear();
        self.undone.clear();
        self.past.clear();
        self.future.clear();
    }

    #[cfg(test)]
    fn done_len(&self) -> usize {
        self.done.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use design_engine::error::EngineError;
    use design_engine::graph::document::{Document, NodeDoc, Wire};
    use design_engine::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
    use design_engine::graph::param::{ParamSchema, ParamSpec, ParamType, ParamValue};
    use design_engine::graph::registry::NodeRegistry;
    use design_engine::graph::value::{NodeId, PortType};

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

    fn spec(kind: &str, inputs: Vec<(&str, PortType)>, outputs: Vec<(&str, PortType)>, params: Vec<ParamSpec>) -> NodeSpec {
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
            params: ParamSchema::new(params),
            time_dependent: false,
            factory: |_| Box::new(NoopNode),
        }
    }

    fn registry() -> NodeRegistry {
        let mut r = NodeRegistry::new();
        r.register(spec(
            "t.a",
            vec![("in", PortType::Control)],
            vec![("out", PortType::Control)],
            vec![ParamSpec {
                key: "gain".into(),
                label: "Gain".into(),
                ty: ParamType::Float { min: 0.0, max: 1.0, step: 0.01 },
                default: ParamValue::Float(0.5),
            }],
        ))
        .unwrap();
        r.register(spec(
            "t.b",
            vec![("in", PortType::Control)],
            vec![],
            vec![],
        ))
        .unwrap();
        r
    }

    fn node(id: u64, kind: &str, pos: [f32; 2]) -> NodeDoc {
        NodeDoc {
            id: NodeId(id),
            kind: kind.into(),
            kind_version: 1,
            name: kind.into(),
            pos,
            params: Default::default(),
            bypass: false,
            display: false,
            children: None,
        }
    }

    fn base_doc() -> Document {
        Document {
            format_version: 1,
            nodes: vec![node(1, "t.a", [10.0, 10.0]), node(2, "t.b", [200.0, 10.0])],
            wires: vec![],
        }
    }

    #[test]
    fn apply_undo_redo_each_command_restores_exact_document() {
        let reg = registry();
        let mut doc = base_doc();

        // Connect
        let w = Wire { from_node: NodeId(1), from_port: "out".into(), to_node: NodeId(2), to_port: "in".into() };
        let mut st = UndoStack::new();
        let before = doc.clone();
        st.apply(&mut doc, &reg, Command::Connect(w.clone())).unwrap();
        assert_eq!(doc.wires.len(), 1);
        st.undo(&mut doc, &reg);
        assert_eq!(doc, before);
        st.redo(&mut doc, &reg);
        assert_eq!(doc.wires.len(), 1);

        // SetParam with old None and with old Some
        let before = doc.clone();
        st.apply(&mut doc, &reg, Command::SetParam { node: NodeId(1), key: "gain".into(), old: None, new: ParamValue::Float(0.25) }).unwrap();
        assert_eq!(doc.nodes[0].params.get("gain"), Some(&ParamValue::Float(0.25)));
        st.undo(&mut doc, &reg);
        assert_eq!(doc, before);
        st.redo(&mut doc, &reg);
        let before = doc.clone();
        st.apply(&mut doc, &reg, Command::SetParam { node: NodeId(1), key: "gain".into(), old: Some(ParamValue::Float(0.25)), new: ParamValue::Float(0.75) }).unwrap();
        st.undo(&mut doc, &reg);
        assert_eq!(doc, before);

        // MoveNode / RenameNode / SetBypass
        let before = doc.clone();
        st.apply(&mut doc, &reg, Command::MoveNode { node: NodeId(1), from: [10.0, 10.0], to: [99.0, 88.0] }).unwrap();
        assert_eq!(doc.nodes[0].pos, [99.0, 88.0]);
        st.apply(&mut doc, &reg, Command::RenameNode { node: NodeId(1), from: "t.a".into(), to: "Renamed".into() }).unwrap();
        st.apply(&mut doc, &reg, Command::SetBypass { node: NodeId(1), from: false, to: true }).unwrap();
        assert!(doc.nodes[0].bypass);
        st.undo(&mut doc, &reg);
        assert!(!doc.nodes[0].bypass);
        st.undo(&mut doc, &reg);
        assert_eq!(doc.nodes[0].name, "t.a");
        st.undo(&mut doc, &reg);
        assert_eq!(doc, before);

        // Disconnect
        let before = doc.clone();
        st.apply(&mut doc, &reg, Command::Disconnect(w.clone())).unwrap();
        assert!(doc.wires.is_empty());
        st.undo(&mut doc, &reg);
        assert_eq!(doc, before);

        // RemoveNode restores wires and order
        let before = doc.clone();
        let removed = doc.nodes.iter().find(|n| n.id == NodeId(1)).unwrap().clone();
        let wires: Vec<Wire> = doc.wires.iter().filter(|x| x.from_node == NodeId(1) || x.to_node == NodeId(1)).cloned().collect();
        st.apply(&mut doc, &reg, Command::RemoveNode { node: removed.clone(), wires: wires.clone() }).unwrap();
        assert!(!doc.nodes.iter().any(|n| n.id == NodeId(1)));
        assert!(doc.wires.is_empty());
        st.undo(&mut doc, &reg);
        assert_eq!(doc, before);

        // AddNode
        let before = doc.clone();
        let mut added = node(3, "t.b", [300.0, 300.0]);
        added.name = "t.b2".into();
        st.apply(&mut doc, &reg, Command::AddNode(added)).unwrap();
        assert_eq!(doc.nodes.len(), 3);
        st.undo(&mut doc, &reg);
        assert_eq!(doc, before);
    }

    #[test]
    fn new_command_clears_redo_and_limit_drops_oldest() {
        let reg = registry();
        let mut doc = base_doc();
        let mut st = UndoStack::with_limit(3);
        st.apply(&mut doc, &reg, Command::MoveNode { node: NodeId(1), from: [10.0, 10.0], to: [1.0, 0.0] }).unwrap();
        st.undo(&mut doc, &reg);
        assert!(st.can_undo() == false && st.can_redo());
        st.apply(&mut doc, &reg, Command::MoveNode { node: NodeId(1), from: [10.0, 10.0], to: [2.0, 0.0] }).unwrap();
        assert!(!st.can_redo());
        st.apply(&mut doc, &reg, Command::MoveNode { node: NodeId(1), from: [2.0, 0.0], to: [3.0, 0.0] }).unwrap();
        st.apply(&mut doc, &reg, Command::MoveNode { node: NodeId(1), from: [3.0, 0.0], to: [4.0, 0.0] }).unwrap();
        st.apply(&mut doc, &reg, Command::MoveNode { node: NodeId(1), from: [4.0, 0.0], to: [5.0, 0.0] }).unwrap();
        assert_eq!(st.done_len(), 3);
        // Undo 3 times reaches state after first preserved command (pos [2,0]).
        st.undo(&mut doc, &reg);
        st.undo(&mut doc, &reg);
        st.undo(&mut doc, &reg);
        assert_eq!(doc.nodes[0].pos, [2.0, 0.0]);
        assert!(!st.can_undo());
    }

    #[test]
    fn invalid_command_returns_error_and_leaves_doc_unchanged() {
        let reg = registry();
        let mut doc = base_doc();
        let mut st = UndoStack::new();
        // Cycle: connect node1 -> node2, then node2 has no output; use node1 self-loop via t.a out -> t.a in.
        let before = doc.clone();
        let cyc = Wire { from_node: NodeId(1), from_port: "out".into(), to_node: NodeId(1), to_port: "in".into() };
        let err = st.apply(&mut doc, &reg, Command::Connect(cyc)).unwrap_err();
        assert!(matches!(err, EngineError::Graph(_)));
        assert_eq!(doc, before);
        assert!(!st.can_undo());

        // Unknown node param
        let err2 = st.apply(&mut doc, &reg, Command::SetParam { node: NodeId(9), key: "gain".into(), old: None, new: ParamValue::Float(0.1) });
        assert!(err2.is_err());
        assert_eq!(doc, before);
    }

    #[test]
    fn save_load_roundtrip() {
        let reg = registry();
        let mut doc = base_doc();
        let mut st = UndoStack::new();
        let w = Wire { from_node: NodeId(1), from_port: "out".into(), to_node: NodeId(2), to_port: "in".into() };
        st.apply(&mut doc, &reg, Command::Connect(w)).unwrap();
        let dir = std::env::temp_dir().join(format!("de_save_load_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rt.dgraph");
        doc.save(&path).unwrap();
        let loaded = Document::load(&path).unwrap();
        assert_eq!(loaded, doc);
        std::fs::remove_dir_all(&dir).ok();
    }
}
