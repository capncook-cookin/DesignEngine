use crate::error::CookError;
use crate::graph::document::{KIND_COMP, KIND_COMP_IN, KIND_COMP_OUT};
use crate::graph::node::{Node, NodeCookCtx, NodeSpec, Outputs, PortSpec};
use crate::graph::param::ParamSchema;
use crate::graph::value::PortType;

/// Placeholder factory for component nodes. The runtime flattens components
/// before instantiating ops, so these nodes are never cooked.
struct CompPlaceholder;

impl Node for CompPlaceholder {
    fn reset(&mut self) {}

    fn cook(&mut self, _ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        Err(CookError::Error(
            "component structure is expanded by the runtime and cannot be cooked directly".into(),
        ))
    }
}

/// `core.comp`: container whose ports come from its `core.comp_in`/`core.comp_out` children.
pub fn comp_spec() -> NodeSpec {
    NodeSpec {
        kind: KIND_COMP.into(),
        version: 1,
        display_name: "Component".into(),
        inputs: vec![],
        outputs: vec![],
        params: ParamSchema::new(vec![]),
        time_dependent: false,
        factory: |_| Box::new(CompPlaceholder),
    }
}

/// `core.comp_in`: exposes one component input port named after this node.
pub fn comp_in_spec() -> NodeSpec {
    NodeSpec {
        kind: KIND_COMP_IN.into(),
        version: 1,
        display_name: "In".into(),
        inputs: vec![],
        outputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        params: ParamSchema::new(vec![]),
        time_dependent: false,
        factory: |_| Box::new(CompPlaceholder),
    }
}

/// `core.comp_out`: exposes one component output port named after this node.
pub fn comp_out_spec() -> NodeSpec {
    NodeSpec {
        kind: KIND_COMP_OUT.into(),
        version: 1,
        display_name: "Out".into(),
        inputs: vec![PortSpec {
            name: "image".into(),
            ty: PortType::Texture,
        }],
        outputs: vec![],
        params: ParamSchema::new(vec![]),
        time_dependent: false,
        factory: |_| Box::new(CompPlaceholder),
    }
}
