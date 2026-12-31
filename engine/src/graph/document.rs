use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{FormatError, GraphError};
use crate::graph::node::PortSpec;
use crate::graph::param::{ParamValue, ParamValues};
use crate::graph::registry::NodeRegistry;
use crate::graph::value::NodeId;
use crate::graph::serialize;

pub const FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Document {
    pub format_version: u32,
    pub nodes: Vec<NodeDoc>,
    pub wires: Vec<Wire>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeDoc {
    pub id: NodeId,
    pub kind: String,
    pub kind_version: u32,
    pub name: String,
    pub params: BTreeMap<String, ParamValue>,
    pub pos: [f32; 2],
    #[serde(default)]
    pub bypass: bool,
}

impl NodeDoc {
    pub fn new(
        id: NodeId,
        kind: String,
        name: String,
        pos: [f32; 2],
        params: BTreeMap<String, ParamValue>,
    ) -> Self {
        Self {
            id,
            kind,
            kind_version: 1,
            name,
            params,
            pos,
            bypass: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Wire {
    pub from_node: NodeId,
    pub from_port: String,
    pub to_node: NodeId,
    pub to_port: String,
}

impl Document {
    pub fn to_json(&self) -> Result<String, FormatError> {
        serialize::to_json(self)
    }

    pub fn from_json(s: &str) -> Result<Document, FormatError> {
        serialize::parse_document(s)
    }

    pub fn save(&self, path: &Path) -> Result<(), FormatError> {
        let json = self.to_json()?;
        let tmp: PathBuf = path.with_extension("tmp");
        std::fs::write(&tmp, json.as_bytes()).map_err(|e| FormatError::Io(e.to_string()))?;
        std::fs::rename(&tmp, path).map_err(|e| {
            std::fs::remove_file(&tmp).ok();
            FormatError::Io(e.to_string())
        })
    }

    pub fn load(path: &Path) -> Result<Document, FormatError> {
        let s = std::fs::read_to_string(path).map_err(|e| FormatError::Io(e.to_string()))?;
        Self::from_json(&s)
    }

    pub fn validate(&self, registry: &NodeRegistry) -> Result<(), GraphError> {
        let mut by_id: HashMap<NodeId, &NodeDoc> = HashMap::new();
        for node in &self.nodes {
            if by_id.insert(node.id, node).is_some() {
                return Err(GraphError::DuplicateNodeId(node.id));
            }
            let spec = registry
                .get(&node.kind)
                .ok_or_else(|| GraphError::UnknownKind(node.kind.clone()))?;
            if node.kind_version != spec.version {
                return Err(GraphError::UnknownKindVersion {
                    kind: node.kind.clone(),
                    version: node.kind_version,
                });
            }
            ParamValues::from_overrides(&spec.params, &node.params)
                .map_err(|e| GraphError::Param(format!("node {}: {}", node.id.0, e)))?;
        }

        let mut incoming: HashSet<(NodeId, String)> = HashSet::new();
        let mut adj: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        for w in &self.wires {
            let from = by_id
                .get(&w.from_node)
                .ok_or(GraphError::UnknownNode(w.from_node))?;
            let to = by_id
                .get(&w.to_node)
                .ok_or(GraphError::UnknownNode(w.to_node))?;
            let from_spec = registry.get(&from.kind).unwrap();
            let to_spec = registry.get(&to.kind).unwrap();
            let out_port = find_port(&from_spec.outputs, &w.from_port, w.from_node)?;
            let in_port = find_port(&to_spec.inputs, &w.to_port, w.to_node)?;
            if out_port.ty != in_port.ty {
                return Err(GraphError::PortTypeMismatch {
                    node: w.to_node,
                    port: w.to_port.clone(),
                    expected: in_port.ty,
                    got: out_port.ty,
                });
            }
            if !incoming.insert((w.to_node, w.to_port.clone())) {
                return Err(GraphError::MultipleIncoming {
                    node: w.to_node,
                    port: w.to_port.clone(),
                });
            }
            adj.entry(w.from_node).or_default().push(w.to_node);
        }

        check_cycles(&by_id, &adj)
    }
}

fn find_port<'a>(ports: &'a [PortSpec], name: &str, node: NodeId) -> Result<&'a PortSpec, GraphError> {
    ports
        .iter()
        .find(|p| p.name == name)
        .ok_or_else(|| GraphError::UnknownPort {
            node,
            port: name.to_string(),
        })
}

fn check_cycles(
    nodes: &HashMap<NodeId, &NodeDoc>,
    adj: &HashMap<NodeId, Vec<NodeId>>,
) -> Result<(), GraphError> {
    // 0 = unvisited, 1 = visiting, 2 = done
    let mut state: HashMap<NodeId, u8> = HashMap::new();
    let ids: Vec<NodeId> = {
        let mut v: Vec<NodeId> = nodes.keys().copied().collect();
        v.sort_by_key(|n| n.0);
        v
    };
    for id in ids {
        dfs(id, adj, &mut state)?;
    }
    Ok(())
}

fn dfs(
    node: NodeId,
    adj: &HashMap<NodeId, Vec<NodeId>>,
    state: &mut HashMap<NodeId, u8>,
) -> Result<(), GraphError> {
    match state.get(&node).copied().unwrap_or(0) {
        1 => return Err(GraphError::Cycle(node)),
        2 => return Ok(()),
        _ => {}
    }
    state.insert(node, 1);
    if let Some(next) = adj.get(&node) {
        let mut sorted = next.clone();
        sorted.sort_by_key(|n| n.0);
        for n in sorted {
            dfs(n, adj, state)?;
        }
    }
    state.insert(node, 2);
    Ok(())
}
