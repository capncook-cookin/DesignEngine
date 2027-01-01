use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{FormatError, GraphError};
use crate::graph::node::PortSpec;
use crate::graph::param::{ParamValue, ParamValues};
use crate::graph::registry::NodeRegistry;
use crate::graph::value::{NodeId, PortType};
use crate::graph::serialize;

pub const FORMAT_VERSION: u32 = 1;
pub const KIND_COMP: &str = "core.comp";
pub const KIND_COMP_IN: &str = "core.comp_in";
pub const KIND_COMP_OUT: &str = "core.comp_out";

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
    /// Exactly one node per network may carry the display flag (viewer source).
    #[serde(default)]
    pub display: bool,
    /// Children network for `core.comp`; `None` for every other kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub children: Option<Box<Document>>,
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
            display: false,
            children: None,
        }
    }

    pub fn is_comp(&self) -> bool {
        self.kind == KIND_COMP
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Wire {
    pub from_node: NodeId,
    pub from_port: String,
    pub to_node: NodeId,
    pub to_port: String,
}

/// Ports a node exposes in its containing network. Components derive their
/// ports from `core.comp_in` / `core.comp_out` children; all other kinds use
/// their registry spec. v0 component boundary ports are Texture-only.
pub fn node_ports(
    _doc: &Document,
    registry: &NodeRegistry,
    node: &NodeDoc,
) -> Result<(Vec<PortSpec>, Vec<PortSpec>), GraphError> {
    if node.kind == KIND_COMP {
        let children = node
            .children
            .as_deref()
            .ok_or_else(|| GraphError::Invalid(format!("component {} has no children network", node.id.0)))?;
        let inputs = children
            .nodes
            .iter()
            .filter(|n| n.kind == KIND_COMP_IN)
            .map(|n| PortSpec {
                name: n.name.clone(),
                ty: PortType::Texture,
            })
            .collect();
        let outputs = children
            .nodes
            .iter()
            .filter(|n| n.kind == KIND_COMP_OUT)
            .map(|n| PortSpec {
                name: n.name.clone(),
                ty: PortType::Texture,
            })
            .collect();
        return Ok((inputs, outputs));
    }
    let spec = registry
        .get(&node.kind)
        .ok_or_else(|| GraphError::UnknownKind(node.kind.clone()))?;
    Ok((spec.inputs.clone(), spec.outputs.clone()))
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

    /// Network selected by the display flag, else the first `core.output`.
    pub fn display_node(&self) -> Option<NodeId> {
        self.nodes
            .iter()
            .find(|n| n.display)
            .or_else(|| self.nodes.iter().find(|n| n.kind == "core.output"))
            .map(|n| n.id)
    }

    /// Descend into components by node ids. Empty slice yields the root network.
    pub fn network(&self, path: &[NodeId]) -> Option<&Document> {
        let mut cur = self;
        for id in path {
            let node = cur.nodes.iter().find(|n| n.id == *id)?;
            cur = node.children.as_deref()?;
        }
        Some(cur)
    }

    pub fn network_mut(&mut self, path: &[NodeId]) -> Option<&mut Document> {
        let mut cur = self;
        for id in path {
            let node = cur.nodes.iter_mut().find(|n| n.id == *id)?;
            cur = node.children.as_deref_mut()?;
        }
        Some(cur)
    }

    /// Full network path of a node in this network, e.g. `/Webcam`.
    pub fn path_of(&self, id: NodeId) -> Option<String> {
        self.nodes
            .iter()
            .find(|n| n.id == id)
            .map(|n| format!("/{}", n.name))
    }

    pub fn validate(&self, registry: &NodeRegistry) -> Result<(), GraphError> {
        self.validate_network(registry, false)
    }

    fn validate_network(&self, registry: &NodeRegistry, inside_comp: bool) -> Result<(), GraphError> {
        let mut by_id: HashMap<NodeId, &NodeDoc> = HashMap::new();
        let mut names: HashSet<String> = HashSet::new();
        let mut comp_in_names: HashSet<String> = HashSet::new();
        let mut comp_out_names: HashSet<String> = HashSet::new();
        let mut display_count = 0usize;
        for node in &self.nodes {
            if by_id.insert(node.id, node).is_some() {
                return Err(GraphError::DuplicateNodeId(node.id));
            }
            if node.name.contains('/') {
                return Err(GraphError::Invalid(format!(
                    "node {} name '{}' must not contain '/'",
                    node.id.0, node.name
                )));
            }
            if !node.name.is_empty() && !names.insert(node.name.clone()) {
                return Err(GraphError::DuplicateName(node.name.clone()));
            }
            if node.display {
                display_count += 1;
            }
            match node.kind.as_str() {
                KIND_COMP => {
                    let children = node.children.as_deref().ok_or_else(|| {
                        GraphError::Invalid(format!("component '{}' has no children network", node.name))
                    })?;
                    children.validate_network(registry, true)?;
                }
                KIND_COMP_IN => {
                    if !inside_comp {
                        return Err(GraphError::Invalid(format!(
                            "component input '{}' is only valid inside a component",
                            node.name
                        )));
                    }
                    if node.name.is_empty() {
                        return Err(GraphError::Invalid("component input must have a name".into()));
                    }
                    if node.children.is_some() {
                        return Err(GraphError::Invalid(format!(
                            "node '{}' must not have children",
                            node.name
                        )));
                    }
                    comp_in_names.insert(node.name.clone());
                }
                KIND_COMP_OUT => {
                    if !inside_comp {
                        return Err(GraphError::Invalid(format!(
                            "component output '{}' is only valid inside a component",
                            node.name
                        )));
                    }
                    if node.name.is_empty() {
                        return Err(GraphError::Invalid("component output must have a name".into()));
                    }
                    if node.children.is_some() {
                        return Err(GraphError::Invalid(format!(
                            "node '{}' must not have children",
                            node.name
                        )));
                    }
                    comp_out_names.insert(node.name.clone());
                }
                _ => {
                    if node.children.is_some() {
                        return Err(GraphError::Invalid(format!(
                            "node '{}' of kind {} must not have children",
                            node.name, node.kind
                        )));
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
            }
        }
        if display_count > 1 {
            return Err(GraphError::Invalid(
                "at most one node per network may have the display flag".into(),
            ));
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
            let (_, from_outputs) = node_ports(self, registry, from)?;
            let (to_inputs, _) = node_ports(self, registry, to)?;
            let out_port = find_port(&from_outputs, &w.from_port, w.from_node)?;
            let in_port = find_port(&to_inputs, &w.to_port, w.to_node)?;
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
        // Referenced so unused-name warnings are not emitted; both sets document
        // the boundary namespace (duplicates already rejected via `names`).
        let _ = (&comp_in_names, &comp_out_names);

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

pub(crate) fn check_wire_cycles(nodes: &[NodeDoc], wires: &[Wire]) -> Result<(), GraphError> {
    let by_id: HashMap<NodeId, NodeDoc> = nodes.iter().map(|n| (n.id, n.clone())).collect();
    let mut adj: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for w in wires {
        adj.entry(w.from_node).or_default().push(w.to_node);
    }
    let map: HashMap<NodeId, &NodeDoc> = by_id.iter().map(|(k, v)| (*k, v)).collect();
    check_cycles(&map, &adj)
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
