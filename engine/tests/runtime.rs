use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use design_engine::error::{CookError, EngineError, GraphError};
use design_engine::graph::document::{Document, NodeDoc, Wire};
use design_engine::graph::node::{
    FrameContext, Node, NodeCookCtx, NodeSpec, Outputs, PortSpec, SinkCtx,
};
use design_engine::graph::param::{ParamSchema, ParamSpec, ParamType, ParamValue};
use design_engine::graph::registry::NodeRegistry;
use design_engine::graph::runtime::GraphRuntime;
use design_engine::graph::value::{ControlValue, NodeId, PortType, Value};

#[derive(Default)]
struct TestState {
    cooks: HashMap<NodeId, usize>,
    resets: HashMap<NodeId, usize>,
    capture_seen: Vec<(NodeId, bool)>,
}

thread_local! {
    static STATE: RefCell<TestState> = RefCell::new(TestState::default());
}

fn bump_cook(id: NodeId) {
    STATE.with(|s| *s.borrow_mut().cooks.entry(id).or_default() += 1);
}

fn bump_reset(id: NodeId) {
    STATE.with(|s| *s.borrow_mut().resets.entry(id).or_default() += 1);
}

fn cook_count(id: NodeId) -> usize {
    STATE.with(|s| s.borrow().cooks.get(&id).copied().unwrap_or(0))
}

fn reset_count(id: NodeId) -> usize {
    STATE.with(|s| s.borrow().resets.get(&id).copied().unwrap_or(0))
}

fn last_capture() -> Option<bool> {
    STATE.with(|s| s.borrow().capture_seen.last().map(|(_, c)| *c))
}

struct GenNode(NodeId);
impl Node for GenNode {
    fn reset(&mut self) {
        bump_reset(self.0);
    }
    fn cook(&mut self, _ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        bump_cook(self.0);
        Ok(vec![Value::Control(ControlValue::Scalar(1.0))])
    }
}

struct PassNode(NodeId);
impl Node for PassNode {
    fn reset(&mut self) {
        bump_reset(self.0);
    }
    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        bump_cook(self.0);
        let v = ctx.inputs[0]
            .clone()
            .unwrap_or(Value::Control(ControlValue::Scalar(0.0)));
        Ok(vec![v])
    }
}

struct TimeNode(NodeId);
impl Node for TimeNode {
    fn reset(&mut self) {
        bump_reset(self.0);
    }
    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        bump_cook(self.0);
        Ok(vec![Value::Control(ControlValue::Scalar(
            ctx.frame.frame_id as f32,
        ))])
    }
}

struct FlakyNode(NodeId);
impl Node for FlakyNode {
    fn reset(&mut self) {
        bump_reset(self.0);
    }
    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        bump_cook(self.0);
        if ctx.params.bool("fail").unwrap() {
            return Err(CookError::NotReady);
        }
        let v = ctx.inputs[0]
            .clone()
            .unwrap_or(Value::Control(ControlValue::Scalar(0.0)));
        Ok(vec![v])
    }
}

struct OnceFailNode {
    failed: bool,
}
impl Node for OnceFailNode {
    fn reset(&mut self) {
        self.failed = false;
    }
    fn cook(&mut self, _ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        if !self.failed {
            self.failed = true;
            return Err(CookError::Error("transient failure".into()));
        }
        Ok(vec![Value::Control(ControlValue::Scalar(5.0))])
    }
}

struct CounterNode {
    n: u32,
}
impl Node for CounterNode {
    fn reset(&mut self) {
        self.n = 0;
    }
    fn cook(&mut self, _ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        self.n += 1;
        Ok(vec![Value::Control(ControlValue::Scalar(self.n as f32))])
    }
}

struct SinkNode(NodeId);
impl Node for SinkNode {
    fn reset(&mut self) {
        bump_reset(self.0);
    }
    fn cook(&mut self, ctx: &mut NodeCookCtx<'_>) -> Result<Outputs, CookError> {
        bump_cook(self.0);
        STATE.with(|s| {
            s.borrow_mut()
                .capture_seen
                .push((self.0, ctx.capture_triggered))
        });
        Ok(vec![])
    }
}

fn control_in() -> Vec<PortSpec> {
    vec![PortSpec {
        name: "in".into(),
        ty: PortType::Control,
    }]
}

fn control_out() -> Vec<PortSpec> {
    vec![PortSpec {
        name: "out".into(),
        ty: PortType::Control,
    }]
}

fn gain_schema() -> ParamSchema {
    ParamSchema::new(vec![ParamSpec {
        key: "gain".into(),
        label: "Gain".into(),
        ty: ParamType::Float {
            min: 0.0,
            max: 10.0,
            step: 0.1,
        },
        default: ParamValue::Float(1.0),
    }])
}

fn registry() -> NodeRegistry {
    let mut r = NodeRegistry::new();
    r.register(NodeSpec {
        kind: "test.gen".into(),
        version: 1,
        display_name: "Gen".into(),
        inputs: vec![],
        outputs: control_out(),
        params: gain_schema(),
        time_dependent: false,
        factory: |id| Box::new(GenNode(id)),
    })
    .unwrap();
    r.register(NodeSpec {
        kind: "test.pass".into(),
        version: 1,
        display_name: "Pass".into(),
        inputs: control_in(),
        outputs: control_out(),
        params: gain_schema(),
        time_dependent: false,
        factory: |id| Box::new(PassNode(id)),
    })
    .unwrap();
    r.register(NodeSpec {
        kind: "test.time".into(),
        version: 1,
        display_name: "Time".into(),
        inputs: vec![],
        outputs: control_out(),
        params: ParamSchema::new(vec![]),
        time_dependent: true,
        factory: |id| Box::new(TimeNode(id)),
    })
    .unwrap();
    r.register(NodeSpec {
        kind: "test.flaky".into(),
        version: 1,
        display_name: "Flaky".into(),
        inputs: control_in(),
        outputs: control_out(),
        params: ParamSchema::new(vec![ParamSpec {
            key: "fail".into(),
            label: "Fail".into(),
            ty: ParamType::Bool,
            default: ParamValue::Bool(true),
        }]),
        time_dependent: false,
        factory: |id| Box::new(FlakyNode(id)),
    })
    .unwrap();
    r.register(NodeSpec {
        kind: "test.oncefail".into(),
        version: 1,
        display_name: "OnceFail".into(),
        inputs: vec![],
        outputs: control_out(),
        params: ParamSchema::new(vec![]),
        time_dependent: false,
        factory: |_| Box::new(OnceFailNode { failed: false }),
    })
    .unwrap();
    r.register(NodeSpec {
        kind: "test.counter".into(),
        version: 1,
        display_name: "Counter".into(),
        inputs: vec![],
        outputs: control_out(),
        params: ParamSchema::new(vec![]),
        time_dependent: false,
        factory: |_| Box::new(CounterNode { n: 0 }),
    })
    .unwrap();
    r.register(NodeSpec {
        kind: "test.sink".into(),
        version: 1,
        display_name: "Sink".into(),
        inputs: control_in(),
        outputs: vec![],
        params: ParamSchema::new(vec![]),
        time_dependent: false,
        factory: |id| Box::new(SinkNode(id)),
    })
    .unwrap();
    r
}

fn node(id: u64, kind: &str) -> NodeDoc {
    NodeDoc::new(NodeId(id), kind.into(), format!("{kind}{id}"), [0.0, 0.0], BTreeMap::new())
}

fn wire(from: u64, from_port: &str, to: u64, to_port: &str) -> Wire {
    Wire {
        from_node: NodeId(from),
        from_port: from_port.into(),
        to_node: NodeId(to),
        to_port: to_port.into(),
    }
}

fn frame(id: u64) -> FrameContext {
    FrameContext {
        frame_id: id,
        presentation_time_sec: id as f64 / 60.0,
        delta_sec: 1.0 / 60.0,
    }
}

fn runtime(doc: &Document) -> GraphRuntime {
    let mut rt = GraphRuntime::new(Arc::new(registry()), None);
    rt.sync(doc).unwrap();
    rt
}

fn chain_doc() -> Document {
    Document {
        format_version: 1,
        nodes: vec![
            node(1, "test.gen"),
            node(2, "test.pass"),
            node(3, "test.pass"),
            node(4, "test.gen"),
        ],
        wires: vec![wire(1, "out", 2, "in"), wire(2, "out", 3, "in")],
    }
}

#[test]
fn lazy_pull_cooks_only_requested_branch() {
    let doc = chain_doc();
    let mut rt = runtime(&doc);
    let f = frame(1);
    rt.request_output(NodeId(3), "out", &f).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 3);
    assert_eq!(cook_count(NodeId(4)), 0);
}

#[test]
fn cache_hit_does_not_cook_again() {
    let doc = chain_doc();
    let mut rt = runtime(&doc);
    rt.request_output(NodeId(3), "out", &frame(1)).unwrap();
    rt.begin_frame(&frame(2));
    rt.request_output(NodeId(3), "out", &frame(2)).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 0);
}

#[test]
fn param_change_invalidates_only_downstream() {
    let mut doc = chain_doc();
    let mut rt = runtime(&doc);
    rt.request_output(NodeId(3), "out", &frame(1)).unwrap();
    rt.begin_frame(&frame(2));

    doc.nodes[1]
        .params
        .insert("gain".into(), ParamValue::Float(2.0));
    rt.sync(&doc).unwrap();
    rt.request_output(NodeId(3), "out", &frame(2)).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 2);
    assert_eq!(cook_count(NodeId(1)), 1);
}

#[test]
fn time_dependent_recooks_on_new_frame_cached_does_not() {
    let doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.time"), node(2, "test.gen")],
        wires: vec![],
    };
    let mut rt = runtime(&doc);
    rt.request_output(NodeId(1), "out", &frame(1)).unwrap();
    rt.request_output(NodeId(2), "out", &frame(1)).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 2);

    rt.begin_frame(&frame(2));
    let v = rt.request_output(NodeId(1), "out", &frame(2)).unwrap();
    rt.request_output(NodeId(2), "out", &frame(2)).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 1);
    assert_eq!(v.port_type(), PortType::Control);
}

#[test]
fn input_version_change_invalidates_downstream() {
    let mut doc = chain_doc();
    let mut rt = runtime(&doc);
    rt.request_output(NodeId(3), "out", &frame(1)).unwrap();
    rt.begin_frame(&frame(2));

    doc.nodes[0]
        .params
        .insert("gain".into(), ParamValue::Float(3.0));
    rt.sync(&doc).unwrap();
    rt.request_output(NodeId(3), "out", &frame(2)).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 3);
}

#[test]
fn error_propagates_and_clears_after_fix() {
    let mut doc = Document {
        format_version: 1,
        nodes: vec![
            node(1, "test.gen"),
            node(2, "test.flaky"),
            node(3, "test.pass"),
        ],
        wires: vec![wire(1, "out", 2, "in"), wire(2, "out", 3, "in")],
    };
    let mut rt = runtime(&doc);
    let err = rt.request_output(NodeId(3), "out", &frame(1)).unwrap_err();
    match err {
        EngineError::Cook(CookError::Upstream { node, .. }) => assert_eq!(node, NodeId(2)),
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(rt.node_error(NodeId(2)).is_some());

    doc.nodes[1]
        .params
        .insert("fail".into(), ParamValue::Bool(false));
    rt.sync(&doc).unwrap();
    rt.request_output(NodeId(3), "out", &frame(1)).unwrap();
    assert!(rt.node_error(NodeId(2)).is_none());
}

#[test]
fn output_version_unchanged_when_cook_fails() {
    let mut doc = Document {
        format_version: 1,
        nodes: vec![
            node(1, "test.gen"),
            node(2, "test.flaky"),
            node(3, "test.pass"),
        ],
        wires: vec![wire(1, "out", 2, "in"), wire(2, "out", 3, "in")],
    };
    doc.nodes[1]
        .params
        .insert("fail".into(), ParamValue::Bool(false));
    let mut rt = runtime(&doc);
    rt.request_output(NodeId(3), "out", &frame(1)).unwrap();
    let before = rt
        .output_version(NodeId(2), "out")
        .expect("flaky node has an output version");
    doc.nodes[1]
        .params
        .insert("fail".into(), ParamValue::Bool(true));
    rt.sync(&doc).unwrap();
    assert!(rt.request_output(NodeId(3), "out", &frame(2)).is_err());
    assert_eq!(rt.output_version(NodeId(2), "out"), Some(before));

    doc.nodes[1]
        .params
        .insert("fail".into(), ParamValue::Bool(false));
    rt.sync(&doc).unwrap();
    rt.request_output(NodeId(3), "out", &frame(3)).unwrap();
    assert_ne!(rt.output_version(NodeId(2), "out"), Some(before));
}

#[test]
fn cycle_rejected_at_sync() {
    let doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.pass"), node(2, "test.pass")],
        wires: vec![wire(1, "out", 2, "in"), wire(2, "out", 1, "in")],
    };
    let mut rt = GraphRuntime::new(Arc::new(registry()), None);
    assert!(matches!(
        rt.sync(&doc),
        Err(EngineError::Graph(GraphError::Cycle(_)))
    ));
}

#[test]
fn reset_node_resets_self_and_downstream_and_clears_cache() {
    let doc = chain_doc();
    let mut rt = runtime(&doc);
    rt.request_output(NodeId(3), "out", &frame(1)).unwrap();
    rt.reset_node(NodeId(2));
    assert!(reset_count(NodeId(2)) >= 1);
    assert!(reset_count(NodeId(3)) >= 1);
    assert_eq!(reset_count(NodeId(1)), 0);
    let before = cook_count(NodeId(2));
    rt.request_output(NodeId(3), "out", &frame(1)).unwrap();
    assert!(cook_count(NodeId(2)) > before);
}

#[test]
fn cache_evicted_for_unrequested_nodes_keeps_requested() {
    let doc = chain_doc();
    let mut rt = runtime(&doc);
    rt.request_output(NodeId(3), "out", &frame(1)).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 3);

    rt.begin_frame(&frame(2));
    rt.request_output(NodeId(4), "out", &frame(2)).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 1);

    rt.begin_frame(&frame(3));
    rt.request_output(NodeId(3), "out", &frame(3)).unwrap();
    assert_eq!(rt.stats().cooked_this_frame, 3);

    let d_before = cook_count(NodeId(4));
    rt.request_output(NodeId(4), "out", &frame(3)).unwrap();
    assert_eq!(cook_count(NodeId(4)), d_before);
}

#[test]
fn sink_pulls_input_and_consumes_capture_trigger_once() {
    let doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.gen"), node(2, "test.sink")],
        wires: vec![wire(1, "out", 2, "in")],
    };
    let mut rt = runtime(&doc);
    let mut sink = SinkCtx::new();
    rt.trigger_capture(NodeId(2)).unwrap();
    rt.request_sink(NodeId(2), &frame(1), &mut sink).unwrap();
    assert_eq!(cook_count(NodeId(1)), 1);
    assert_eq!(last_capture(), Some(true));

    rt.request_sink(NodeId(2), &frame(1), &mut sink).unwrap();
    assert_eq!(last_capture(), Some(false));

    assert!(rt.trigger_capture(NodeId(99)).is_err());
}

#[test]
fn non_dependent_error_retries_until_fixed_without_param_change() {
    let doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.oncefail")],
        wires: vec![],
    };
    let mut rt = GraphRuntime::new(Arc::new(registry()), None);
    rt.sync(&doc).unwrap();
    let f = frame(1);
    rt.begin_frame(&f);
    assert!(rt.request_output(NodeId(1), "out", &f).is_err());
    assert!(rt.node_error(NodeId(1)).is_some());
    let val = rt
        .request_output(NodeId(1), "out", &f)
        .expect("second pull in same frame must retry and succeed");
    assert!(matches!(val, Value::Control(ControlValue::Scalar(x)) if x == 5.0));
    assert!(rt.node_error(NodeId(1)).is_none());
}

#[test]
fn invalidate_all_recooks_cached_non_dependent_nodes() {
    let doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.counter")],
        wires: vec![],
    };
    let mut rt = GraphRuntime::new(Arc::new(registry()), None);
    rt.sync(&doc).unwrap();
    let f = frame(1);
    rt.begin_frame(&f);
    let v1 = rt.request_output(NodeId(1), "out", &f).unwrap();
    assert!(matches!(v1, Value::Control(ControlValue::Scalar(x)) if x == 1.0));
    let v1c = rt.request_output(NodeId(1), "out", &f).unwrap();
    assert!(matches!(v1c, Value::Control(ControlValue::Scalar(x)) if x == 1.0), "cached");
    rt.invalidate_all();
    let v2 = rt.request_output(NodeId(1), "out", &f).unwrap();
    assert!(matches!(v2, Value::Control(ControlValue::Scalar(x)) if x == 2.0), "recooked after invalidate");
}

#[test]
fn reset_all_resets_node_state_and_cache() {
    let doc = Document {
        format_version: 1,
        nodes: vec![node(1, "test.counter")],
        wires: vec![],
    };
    let mut rt = GraphRuntime::new(Arc::new(registry()), None);
    rt.sync(&doc).unwrap();
    let f = frame(1);
    rt.begin_frame(&f);
    rt.request_output(NodeId(1), "out", &f).unwrap();
    rt.request_output(NodeId(1), "out", &f).unwrap();
    rt.reset_all();
    let v = rt.request_output(NodeId(1), "out", &f).unwrap();
    assert!(matches!(v, Value::Control(ControlValue::Scalar(x)) if x == 1.0), "state reset to fresh node");
}
