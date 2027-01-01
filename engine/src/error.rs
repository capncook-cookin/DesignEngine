use thiserror::Error;

use crate::graph::value::NodeId;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("graph: {0}")]
    Graph(#[from] GraphError),
    #[error("param: {0}")]
    Param(#[from] ParamError),
    #[error("serialization: {0}")]
    Serialization(#[from] FormatError),
    #[error("cook: {0}")]
    Cook(#[from] CookError),
    #[error("gpu: {0}")]
    Gpu(#[from] GpuError),
    #[error("io: {0}")]
    Io(#[from] IoError),
    #[error("inference: {0}")]
    Inference(#[from] InferenceError),
}

#[derive(Debug, Error)]
pub enum GraphError {
    #[error("duplicate node kind: {0}")]
    DuplicateKind(String),
    #[error("unknown node kind: {0}")]
    UnknownKind(String),
    #[error("unknown kind version: {kind} v{version}")]
    UnknownKindVersion { kind: String, version: u32 },
    #[error("duplicate node id: {0:?}")]
    DuplicateNodeId(NodeId),
    #[error("duplicate node name: {0}")]
    DuplicateName(String),
    #[error("invalid graph: {0}")]
    Invalid(String),
    #[error("unknown node: {0:?}")]
    UnknownNode(NodeId),
    #[error("unknown port: node {node:?} port {port}")]
    UnknownPort { node: NodeId, port: String },
    #[error("port type mismatch: node {node:?} port {port} expected {expected:?} got {got:?}")]
    PortTypeMismatch {
        node: NodeId,
        port: String,
        expected: crate::graph::value::PortType,
        got: crate::graph::value::PortType,
    },
    #[error("cycle detected at node {0:?}")]
    Cycle(NodeId),
    #[error("multiple incoming wires to node {node:?} port {port}")]
    MultipleIncoming { node: NodeId, port: String },
    #[error("param: {0}")]
    Param(String),
}

#[derive(Debug, Error)]
pub enum ParamError {
    #[error("unknown parameter: {0}")]
    UnknownKey(String),
    #[error("wrong type for parameter {key}: expected {expected} got {got}")]
    WrongType {
        key: String,
        expected: String,
        got: String,
    },
    #[error("out of range: {key} = {value}")]
    OutOfRange { key: String, value: String },
    #[error("invalid enum choice: {key} = {value}")]
    InvalidEnum { key: String, value: String },
}

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("unsupported format version: {0}")]
    UnsupportedVersion(u32),
    #[error("json parse error: {0}")]
    Json(String),
    #[error("io error: {0}")]
    Io(String),
}

#[derive(Debug, Clone)]
pub enum CookError {
    NotReady,
    Upstream {
        node: NodeId,
        path: Option<String>,
        cause: String,
    },
    Error(String),
}

impl std::fmt::Display for CookError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CookError::NotReady => write!(f, "not ready"),
            CookError::Upstream { node, path, cause } => match path {
                Some(p) => write!(f, "upstream: node {p}: {cause}"),
                None => write!(f, "upstream: node {node:?}: {cause}"),
            },
            CookError::Error(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for CookError {}

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no adapter available")]
    NoAdapter,
    #[error("budget exceeded: requested {requested} bytes, budget {budget} bytes")]
    BudgetExceeded { requested: u64, budget: u64 },
    #[error("{0}")]
    Other(String),
}

#[derive(Debug, Error)]
pub enum IoError {
    #[error("{0}")]
    Other(String),
}

#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("model load: {0}: {1}")]
    ModelLoad(String, String),
    #[error("inference run: {0}")]
    Run(String),
    #[error("{0}")]
    Other(String),
}
