use std::collections::{HashMap, HashSet};

use crate::error::GraphError;
use crate::graph::document::{
    check_wire_cycles, Document, NodeDoc, Wire, FORMAT_VERSION, KIND_COMP, KIND_COMP_IN,
    KIND_COMP_OUT,
};
use crate::graph::value::NodeId;

#[derive(Clone, Debug)]
pub struct FlatGraph {
    pub doc: Document,
    /// Flat node id -> network path like `/Webcam` or `/Photo Booth/Matte`.
    pub paths: HashMap<NodeId, String>,
    /// (network path, node id in that document) -> flat runtime node id.
    pub flat_of: HashMap<(Vec<NodeId>, NodeId), NodeId>,
}

type Src = (NodeId, String);

/// Expand `core.comp` networks into one flat network. Top-level node ids are
/// preserved; nodes inside components get fresh ids above every id in the tree.
/// Component inputs/outputs become direct wires between the outer source and
/// inner consumer; components themselves are not instantiated.
pub fn flatten(root: &Document) -> Result<FlatGraph, GraphError> {
    let max_id = max_node_id(root);
    let mut f = Flattener {
        next_id: max_id + 1,
        nodes: Vec::new(),
        wires: Vec::new(),
        paths: HashMap::new(),
        flat_of: HashMap::new(),
        memo: HashMap::new(),
        visiting: HashSet::new(),
    };
    f.alloc_doc(root, &[], "");
    f.emit_doc(root, root, &[])?;
    check_wire_cycles(&f.nodes, &f.wires)?;
    Ok(FlatGraph {
        doc: Document {
            format_version: FORMAT_VERSION,
            nodes: f.nodes,
            wires: f.wires,
        },
        paths: f.paths,
        flat_of: f.flat_of,
    })
}

fn max_node_id(doc: &Document) -> u64 {
    let mut max = 0;
    for n in &doc.nodes {
        max = max.max(n.id.0);
        if let Some(children) = n.children.as_deref() {
            max = max.max(max_node_id(children));
        }
    }
    max
}

fn doc_at<'a>(root: &'a Document, path: &[NodeId]) -> Option<&'a Document> {
    root.network(path)
}

struct Flattener {
    next_id: u64,
    nodes: Vec<NodeDoc>,
    wires: Vec<Wire>,
    paths: HashMap<NodeId, String>,
    flat_of: HashMap<(Vec<NodeId>, NodeId), NodeId>,
    memo: HashMap<(Vec<NodeId>, NodeId, String), Option<Src>>,
    visiting: HashSet<(Vec<NodeId>, NodeId, String)>,
}

impl Flattener {
    fn alloc_doc(&mut self, doc: &Document, path: &[NodeId], prefix: &str) {
        for nd in &doc.nodes {
            match nd.kind.as_str() {
                KIND_COMP => {
                    if let Some(children) = nd.children.as_deref() {
                        let mut child_path = path.to_vec();
                        child_path.push(nd.id);
                        let child_prefix = if prefix.is_empty() {
                            format!("/{}", nd.name)
                        } else {
                            format!("{prefix}/{}", nd.name)
                        };
                        self.alloc_doc(children, &child_path, &child_prefix);
                    }
                }
                KIND_COMP_IN | KIND_COMP_OUT => {}
                _ => {
                    let flat_id = if path.is_empty() {
                        nd.id
                    } else {
                        let id = NodeId(self.next_id);
                        self.next_id += 1;
                        id
                    };
                    self.flat_of.insert((path.to_vec(), nd.id), flat_id);
                    let mut copy = nd.clone();
                    copy.id = flat_id;
                    copy.children = None;
                    self.nodes.push(copy);
                    self.paths.insert(flat_id, format!("{prefix}/{}", nd.name));
                }
            }
        }
    }

    /// Resolve a source expression `(path, node, port)` to a flat `(node, port)`.
    /// Returns `None` when the expression passes through an unwired component input.
    fn resolve(
        &mut self,
        root: &Document,
        path: &[NodeId],
        node: NodeId,
        port: &str,
    ) -> Result<Option<Src>, GraphError> {
        let key = (path.to_vec(), node, port.to_string());
        if let Some(hit) = self.memo.get(&key) {
            return Ok(hit.clone());
        }
        if !self.visiting.insert(key.clone()) {
            return Err(GraphError::Cycle(node));
        }
        let doc = doc_at(root, path).ok_or(GraphError::UnknownNode(node))?;
        let nd = doc
            .nodes
            .iter()
            .find(|n| n.id == node)
            .ok_or(GraphError::UnknownNode(node))?;
        let result = match nd.kind.as_str() {
            KIND_COMP => {
                let children = nd.children.as_deref().ok_or_else(|| {
                    GraphError::Invalid(format!("component '{}' has no children network", nd.name))
                })?;
                let out_node = children
                    .nodes
                    .iter()
                    .find(|n| n.kind == KIND_COMP_OUT && n.name == port)
                    .ok_or_else(|| GraphError::UnknownPort {
                        node,
                        port: port.to_string(),
                    })?;
                let mut child_path = path.to_vec();
                child_path.push(node);
                let wire = children
                    .wires
                    .iter()
                    .find(|w| w.to_node == out_node.id && w.to_port == "image");
                match wire {
                    Some(w) => self.resolve(root, &child_path, w.from_node, &w.from_port)?,
                    None => None,
                }
            }
            KIND_COMP_IN => {
                if path.is_empty() {
                    return Err(GraphError::UnknownNode(node));
                }
                let comp_id = path[path.len() - 1];
                let parent_path = &path[..path.len() - 1];
                let parent = doc_at(root, parent_path).ok_or(GraphError::UnknownNode(comp_id))?;
                let wire = parent
                    .wires
                    .iter()
                    .find(|w| w.to_node == comp_id && w.to_port == nd.name);
                match wire {
                    Some(w) => self.resolve(root, parent_path, w.from_node, &w.from_port)?,
                    None => None,
                }
            }
            _ => {
                let flat = self
                    .flat_of
                    .get(&(path.to_vec(), node))
                    .copied()
                    .ok_or(GraphError::UnknownNode(node))?;
                Some((flat, port.to_string()))
            }
        };
        self.visiting.remove(&key);
        self.memo.insert(key, result.clone());
        Ok(result)
    }

    fn emit_doc(
        &mut self,
        root: &Document,
        doc: &Document,
        path: &[NodeId],
    ) -> Result<(), GraphError> {
        for w in &doc.wires {
            let to_node = doc
                .nodes
                .iter()
                .find(|n| n.id == w.to_node)
                .ok_or(GraphError::UnknownNode(w.to_node))?;
            if to_node.kind == KIND_COMP
                || to_node.kind == KIND_COMP_IN
                || to_node.kind == KIND_COMP_OUT
            {
                continue;
            }
            let Some(flat_to) = self.flat_of.get(&(path.to_vec(), w.to_node)).copied() else {
                continue;
            };
            if let Some((from_node, from_port)) =
                self.resolve(root, path, w.from_node, &w.from_port)?
            {
                self.wires.push(Wire {
                    from_node,
                    from_port,
                    to_node: flat_to,
                    to_port: w.to_port.clone(),
                });
            }
        }
        for nd in &doc.nodes {
            if nd.kind == KIND_COMP {
                if let Some(children) = nd.children.as_deref() {
                    let mut child_path = path.to_vec();
                    child_path.push(nd.id);
                    self.emit_doc(root, children, &child_path)?;
                }
            }
        }
        Ok(())
    }
}
