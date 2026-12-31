use std::collections::HashMap;

use crate::error::GraphError;
use crate::graph::node::NodeSpec;

#[derive(Default)]
pub struct NodeRegistry {
    specs: HashMap<String, NodeSpec>,
}

impl NodeRegistry {
    pub fn new() -> Self {
        Self {
            specs: HashMap::new(),
        }
    }

    pub fn register(&mut self, spec: NodeSpec) -> Result<(), GraphError> {
        if self.specs.contains_key(&spec.kind) {
            return Err(GraphError::DuplicateKind(spec.kind.clone()));
        }
        self.specs.insert(spec.kind.clone(), spec);
        Ok(())
    }

    pub fn get(&self, kind: &str) -> Option<&NodeSpec> {
        self.specs.get(kind)
    }

    pub fn kinds(&self) -> Vec<&str> {
        let mut kinds: Vec<&str> = self.specs.keys().map(String::as_str).collect();
        kinds.sort();
        kinds
    }
}
