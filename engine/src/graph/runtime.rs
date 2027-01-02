use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::error::{CookError, EngineError, GraphError};
use crate::gpu::context::GpuContext;
use crate::graph::document::Document;
use crate::graph::flatten::{flatten, FlatGraph};
use crate::graph::node::{
    FrameContext, Node, NodeCookCtx, NodeSpec, Outputs, PortSpec, SinkCtx,
};
use crate::graph::param::{ParamSchema, ParamValue, ParamValues};
use crate::graph::registry::NodeRegistry;
use crate::graph::value::{NodeId, PortType, TextureRef, Value};
use crate::profile::FrameStats;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CookKey {
    param_version: u64,
    input_versions: Vec<u64>,
    topology_generation: u64,
    time_key: Option<u64>,
}

struct NodeRuntime {
    kind: String,
    kind_version: u32,
    node: Box<dyn Node>,
    params: ParamValues,
    bypass: bool,
    param_version: u64,
    topology_generation: u64,
    time_dependent: bool,
    last_cook_key: Option<CookKey>,
    cached_outputs: Option<Outputs>,
    output_versions: Vec<u64>,
    cached_error: Option<(CookKey, CookError)>,
    node_error: Option<String>,
    requested_this_frame: bool,
    last_input_sig: Option<Vec<Option<(u32, u32, wgpu::TextureFormat)>>>,
}

impl NodeRuntime {
    fn clear_cache(&mut self) {
        self.last_cook_key = None;
        self.cached_outputs = None;
        self.cached_error = None;
    }
}

struct SpecParts {
    version: u32,
    inputs: Vec<PortSpec>,
    outputs: Vec<PortSpec>,
    params: ParamSchema,
    time_dependent: bool,
    factory: fn(NodeId) -> Box<dyn Node>,
}

pub struct GraphRuntime {
    registry: Arc<NodeRegistry>,
    gpu: Option<GpuContext>,
    nodes: HashMap<NodeId, NodeRuntime>,
    incoming: HashMap<NodeId, HashMap<String, (NodeId, String)>>,
    outgoing: HashMap<NodeId, Vec<NodeId>>,
    paths: HashMap<NodeId, String>,
    flat_of: HashMap<(Vec<NodeId>, NodeId), NodeId>,
    stats: FrameStats,
    frame_active: bool,
    pending_capture: HashSet<NodeId>,
}

impl GraphRuntime {
    pub fn new(registry: Arc<NodeRegistry>, gpu: Option<GpuContext>) -> Self {
        Self {
            registry,
            gpu,
            nodes: HashMap::new(),
            incoming: HashMap::new(),
            outgoing: HashMap::new(),
            paths: HashMap::new(),
            flat_of: HashMap::new(),
            stats: FrameStats::default(),
            frame_active: false,
            pending_capture: HashSet::new(),
        }
    }

    fn spec_parts(&self, kind: &str) -> Result<SpecParts, GraphError> {
        let spec: &NodeSpec = self
            .registry
            .get(kind)
            .ok_or_else(|| GraphError::UnknownKind(kind.to_string()))?;
        Ok(SpecParts {
            version: spec.version,
            inputs: spec.inputs.clone(),
            outputs: spec.outputs.clone(),
            params: spec.params.clone(),
            time_dependent: spec.time_dependent,
            factory: spec.factory,
        })
    }

    pub fn sync(&mut self, doc: &Document) -> Result<(), EngineError> {
        doc.validate(&self.registry)?;
        let FlatGraph {
            doc: flat_doc,
            paths,
            flat_of,
        } = flatten(doc)?;
        let doc = &flat_doc;
        self.paths = paths;
        self.flat_of = flat_of;

        let mut new_incoming: HashMap<NodeId, HashMap<String, (NodeId, String)>> = HashMap::new();
        let mut new_outgoing: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        for w in &doc.wires {
            new_incoming
                .entry(w.to_node)
                .or_default()
                .insert(w.to_port.clone(), (w.from_node, w.from_port.clone()));
            new_outgoing.entry(w.from_node).or_default().push(w.to_node);
        }
        let old_incoming = self.incoming.clone();

        let doc_ids: HashSet<NodeId> = doc.nodes.iter().map(|n| n.id).collect();
        self.nodes.retain(|id, _| doc_ids.contains(id));

        for nd in &doc.nodes {
            let parts = self.spec_parts(&nd.kind)?;
            let replace = match self.nodes.get(&nd.id) {
                Some(rt) => rt.kind != nd.kind || rt.kind_version != nd.kind_version,
                None => false,
            };
            if replace || !self.nodes.contains_key(&nd.id) {
                let params = ParamValues::from_overrides(&parts.params, &nd.params)
                    .map_err(|e| GraphError::Param(format!("node {}: {}", nd.id.0, e)))?;
                let node = (parts.factory)(nd.id);
                let mut rt = NodeRuntime {
                    kind: nd.kind.clone(),
                    kind_version: parts.version,
                    node,
                    param_version: params.version(),
                    params,
                    bypass: nd.bypass,
                    topology_generation: 0,
                    time_dependent: parts.time_dependent,
                    last_cook_key: None,
                    cached_outputs: None,
                    output_versions: vec![0; parts.outputs.len()],
                    cached_error: None,
                    node_error: None,
                    requested_this_frame: false,
                    last_input_sig: None,
                };
                if replace {
                    rt.node.reset();
                }
                self.nodes.insert(nd.id, rt);
                continue;
            }

            let fresh = ParamValues::from_overrides(&parts.params, &nd.params)
                .map_err(|e| GraphError::Param(format!("node {}: {}", nd.id.0, e)))?;
            let rt = self.nodes.get_mut(&nd.id).unwrap();
            let mut changed = false;
            for ps in parts.params.specs() {
                let new_val: ParamValue = fresh.get(&ps.key).cloned().unwrap();
                if rt.params.get(&ps.key) != Some(&new_val) {
                    rt.params
                        .set(&parts.params, &ps.key, new_val)
                        .map_err(|e| GraphError::Param(format!("node {}: {}", nd.id.0, e)))?;
                    changed = true;
                }
            }
            rt.param_version = rt.params.version();
            if changed {
                rt.clear_cache();
            }
            if rt.bypass != nd.bypass {
                rt.bypass = nd.bypass;
                rt.topology_generation += 1;
                rt.clear_cache();
            }
            rt.time_dependent = parts.time_dependent;
        }

        for (id, rt) in self.nodes.iter_mut() {
            if old_incoming.get(id) != new_incoming.get(id) {
                rt.topology_generation += 1;
                rt.clear_cache();
            }
        }

        self.incoming = new_incoming;
        self.outgoing = new_outgoing;
        self.recompute_cached_texture_bytes();
        Ok(())
    }

    pub fn begin_frame(&mut self, frame: &FrameContext) {
        if self.frame_active {
            for rt in self.nodes.values_mut() {
                if !rt.requested_this_frame {
                    rt.clear_cache();
                }
                rt.requested_this_frame = false;
            }
        } else {
            self.frame_active = true;
        }
        self.stats.frame_id = frame.frame_id;
        self.stats.last_frame_id = frame.frame_id;
        self.stats.cooked_this_frame = 0;
        self.stats.cpu_prepare_us = 0;
        self.stats.cpu_submit_us = 0;
        self.stats.cpu_wait_us = 0;
        self.stats.gpu_execution_us = None;
        self.stats.dropped_frames = 0;
        if let Some(gpu) = self.gpu.as_ref() {
            let (upload, readback) = gpu.take_io_counters();
            let (submit_us, wait_us) = gpu.take_phase_micros();
            self.stats.upload_bytes = upload;
            self.stats.readback_bytes = readback;
            self.stats.cpu_submit_us = submit_us;
            self.stats.cpu_wait_us = wait_us;
            gpu.poll();
            self.stats.gpu_execution_us = gpu.resolve_timers();
            self.stats.texture_bytes = gpu.bytes_used();
        } else {
            self.stats.upload_bytes = 0;
            self.stats.readback_bytes = 0;
            self.stats.gpu_execution_us = None;
            self.stats.texture_bytes = 0;
        }
        self.recompute_cached_texture_bytes();
    }

    pub fn report_dropped_frames(&mut self, count: u64) {
        self.stats.dropped_frames += count;
    }

    fn flush_gpu_phase_stats(&mut self) {
        if let Some(gpu) = self.gpu.as_ref() {
            let (submit_us, wait_us) = gpu.take_phase_micros();
            self.stats.cpu_submit_us += submit_us;
            self.stats.cpu_wait_us += wait_us;
            let (upload, readback) = gpu.take_io_counters();
            self.stats.upload_bytes += upload;
            self.stats.readback_bytes += readback;
            self.stats.texture_bytes = gpu.bytes_used();
        }
    }

    fn ensure_frame(&mut self, frame: &FrameContext) {
        if !self.frame_active || self.stats.frame_id != frame.frame_id {
            self.begin_frame(frame);
        }
    }

    fn recompute_cached_texture_bytes(&mut self) {
        let mut total = 0u64;
        for rt in self.nodes.values() {
            if let Some(outs) = &rt.cached_outputs {
                for v in outs {
                    if let Value::Texture(t) = v {
                        total += t.handle.bytes();
                    }
                }
            }
        }
        self.stats.cached_texture_bytes = total;
    }

    pub fn request_output(
        &mut self,
        node: NodeId,
        port: &str,
        frame: &FrameContext,
    ) -> Result<Value, EngineError> {
        let kind = self
            .nodes
            .get(&node)
            .ok_or(GraphError::UnknownNode(node))?
            .kind
            .clone();
        let parts = self.spec_parts(&kind)?;
        if !parts.outputs.iter().any(|p| p.name == port) {
            return Err(GraphError::UnknownPort {
                node,
                port: port.to_string(),
            }
            .into());
        }
        let (value, _) = self.pull_output(node, port, frame)?;
        Ok(value)
    }

    pub fn request_sink(
        &mut self,
        node: NodeId,
        frame: &FrameContext,
        sink: &mut SinkCtx,
    ) -> Result<(), EngineError> {
        let kind = self
            .nodes
            .get(&node)
            .ok_or(GraphError::UnknownNode(node))?
            .kind
            .clone();
        let parts = self.spec_parts(&kind)?;
        self.ensure_frame(frame);
        if let Some(rt) = self.nodes.get_mut(&node) {
            rt.requested_this_frame = true;
        }
        let wires = self.incoming.get(&node).cloned().unwrap_or_default();

        let mut inputs: Vec<Option<Value>> = Vec::with_capacity(parts.inputs.len());
        for p in &parts.inputs {
            let val = match wires.get(&p.name) {
                Some((from_node, from_port)) => match self.pull_output(*from_node, from_port, frame) {
                    Ok((v, _)) => Some(v),
                    Err(e) => {
                        let err = self.propagate_upstream(*from_node, e);
                        if let Some(rt) = self.nodes.get_mut(&node) {
                            rt.node_error = Some(err.to_string());
                        }
                        return Err(EngineError::Cook(err));
                    }
                },
                None => None,
            };
            inputs.push(val);
        }

        let capture = self.pending_capture.contains(&node);
        let t0 = std::time::Instant::now();
        let result = {
            let gpu = self.gpu.as_mut();
            let rt = self.nodes.get_mut(&node).unwrap();
            rt.node.cook(&mut NodeCookCtx {
                frame,
                inputs: &inputs,
                params: &rt.params,
                gpu,
                sink: Some(sink),
                capture_triggered: capture,
            })
        };
        self.stats.cpu_prepare_us += t0.elapsed().as_micros() as u64;
        self.flush_gpu_phase_stats();
        self.stats.cook_count += 1;
        self.stats.cooked_this_frame += 1;
        match result {
            Ok(outputs) => {
                if outputs.len() != parts.outputs.len() {
                    let err = CookError::Error(format!(
                        "node {} returned {} outputs, expected {}",
                        node.0,
                        outputs.len(),
                        parts.outputs.len()
                    ));
                    if let Some(rt) = self.nodes.get_mut(&node) {
                        rt.node_error = Some(err.to_string());
                    }
                    return Err(EngineError::Cook(err));
                }
                if let Some(rt) = self.nodes.get_mut(&node) {
                    rt.node_error = None;
                    rt.cached_error = None;
                    rt.cached_outputs = Some(outputs);
                    rt.last_cook_key = None;
                }
                if capture {
                    self.pending_capture.remove(&node);
                }
                Ok(())
            }
            Err(e) => {
                if let Some(rt) = self.nodes.get_mut(&node) {
                    rt.node_error = Some(e.to_string());
                }
                Err(EngineError::Cook(e))
            }
        }
    }

    pub fn trigger_capture(&mut self, node: NodeId) -> Result<(), EngineError> {
        if !self.nodes.contains_key(&node) {
            return Err(GraphError::UnknownNode(node).into());
        }
        self.pending_capture.insert(node);
        Ok(())
    }

    /// Clears all cached outputs/errors and bumps param versions so every node recooks
    /// on its next pull (used after external resources like shader files change).
    /// Node state (feedback, pairing, camera streams) is preserved.
    pub fn invalidate_all(&mut self) {
        for rt in self.nodes.values_mut() {
            rt.clear_cache();
            rt.node_error = None;
            rt.last_input_sig = None;
            rt.param_version += 1;
        }
        self.recompute_cached_texture_bytes();
    }

    /// Calls `Node::reset` on every node and clears caches (used after loading a new document).
    pub fn reset_all(&mut self) {
        for rt in self.nodes.values_mut() {
            rt.node.reset();
            rt.clear_cache();
            rt.node_error = None;
            rt.last_input_sig = None;
            rt.param_version += 1;
        }
        self.recompute_cached_texture_bytes();
    }

    pub fn reset_node(&mut self, node: NodeId) {
        if !self.nodes.contains_key(&node) {
            return;
        }
        let mut stack = vec![node];
        let mut seen: HashSet<NodeId> = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Some(rt) = self.nodes.get_mut(&id) {
                rt.node.reset();
                rt.clear_cache();
                rt.node_error = None;
                rt.topology_generation += 1;
                rt.last_input_sig = None;
                for v in &mut rt.output_versions {
                    *v = 0;
                }
            }
            if let Some(next) = self.outgoing.get(&id) {
                stack.extend(next.iter().copied());
            }
        }
        self.recompute_cached_texture_bytes();
    }

    pub fn node_error(&self, node: NodeId) -> Option<String> {
        self.nodes.get(&node).and_then(|r| r.node_error.clone())
    }

    pub fn stats(&self) -> &FrameStats {
        &self.stats
    }

    pub fn gpu(&self) -> Option<&GpuContext> {
        self.gpu.as_ref()
    }

    /// Path of a flat runtime node (e.g. `/Photo Booth/Matte`) when known.
    pub fn node_path(&self, node: NodeId) -> Option<&str> {
        self.paths.get(&node).map(String::as_str)
    }

    /// Maps a node id in the document at `network_path` (empty for top level)
    /// to its flat runtime node id.
    pub fn flat_node_id(&self, network_path: &[NodeId], node: NodeId) -> Option<NodeId> {
        self.flat_of
            .get(&(network_path.to_vec(), node))
            .copied()
            .filter(|id| self.nodes.contains_key(id))
    }

    /// Cooks `node` (if needed) and returns one view-only preview layer.
    /// Layer ids that match a Texture output port return that output; other
    /// ids are produced by `Node::preview_layer` (e.g. `tracks`, `gate`).
    pub fn request_preview_layer(
        &mut self,
        node: NodeId,
        layer: &str,
        frame: &FrameContext,
    ) -> Result<TextureRef, EngineError> {
        let kind = self
            .nodes
            .get(&node)
            .ok_or(GraphError::UnknownNode(node))?
            .kind
            .clone();
        let parts = self.spec_parts(&kind)?;
        if let Some(port) = parts
            .outputs
            .iter()
            .find(|p| p.name == layer && p.ty == PortType::Texture)
        {
            let (value, _) = self.pull_output(node, &port.name, frame)?;
            return match value {
                Value::Texture(t) => Ok(t),
                other => Err(CookError::Error(format!(
                    "preview layer '{layer}' on node {} is not a texture ({:?})",
                    node.0,
                    other.port_type()
                ))
                .into()),
            };
        }
        // Internal layer: the node must be cooked for this frame first.
        let first_tex = parts
            .outputs
            .iter()
            .find(|p| p.ty == PortType::Texture)
            .map(|p| p.name.clone())
            .ok_or_else(|| {
                CookError::Error(format!("node {} has no texture outputs for preview", node.0))
            })?;
        self.pull_output(node, &first_tex, frame)?;
        let outputs = self
            .nodes
            .get(&node)
            .and_then(|rt| rt.cached_outputs.clone())
            .ok_or_else(|| CookError::Error(format!("node {} produced no outputs", node.0)))?;
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| CookError::Error("GPU context unavailable".into()))?;
        let rt = self.nodes.get_mut(&node).unwrap();
        match rt.node.preview_layer(gpu, layer, &outputs)? {
            Some(tex) => Ok(tex),
            None => Err(CookError::Error(format!(
                "preview layer '{layer}' unavailable on {}",
                rt.kind
            ))
            .into()),
        }
    }

    fn propagate_upstream(&self, from_node: NodeId, e: CookError) -> CookError {
        match e {
            CookError::Upstream { node, path, cause } => CookError::Upstream {
                node,
                path: path.or_else(|| self.paths.get(&node).cloned()),
                cause,
            },
            other => CookError::Upstream {
                node: from_node,
                path: self.paths.get(&from_node).cloned(),
                cause: other.to_string(),
            },
        }
    }

    pub fn output_version(&self, node: NodeId, port: &str) -> Option<u64> {
        let rt = self.nodes.get(&node)?;
        let spec = self.registry.get(&rt.kind)?;
        let idx = spec.outputs.iter().position(|p| p.name == port)?;
        rt.output_versions.get(idx).copied()
    }

    fn pull_output(
        &mut self,
        node: NodeId,
        port: &str,
        frame: &FrameContext,
    ) -> Result<(Value, u64), CookError> {
        self.ensure_frame(frame);

        let kind = match self.nodes.get(&node) {
            Some(rt) => rt.kind.clone(),
            None => return Err(CookError::Error(format!("unknown node {}", node.0))),
        };
        let parts = self
            .spec_parts(&kind)
            .map_err(|e| CookError::Error(e.to_string()))?;
        let port_idx = parts
            .outputs
            .iter()
            .position(|p| p.name == port)
            .ok_or_else(|| CookError::Error(format!("unknown port {port} on node {}", node.0)))?;

        if let Some(rt) = self.nodes.get_mut(&node) {
            rt.requested_this_frame = true;
        }
        let wires = self.incoming.get(&node).cloned().unwrap_or_default();

        let mut inputs: Vec<Option<Value>> = Vec::with_capacity(parts.inputs.len());
        let mut input_versions: Vec<u64> = Vec::with_capacity(parts.inputs.len());
        let mut first_err: Option<CookError> = None;

        for p in &parts.inputs {
            match wires.get(&p.name) {
                Some((from_node, from_port)) => match self.pull_output(*from_node, from_port, frame) {
                    Ok((val, ver)) => {
                        inputs.push(Some(val));
                        input_versions.push(ver);
                    }
                    Err(e) => {
                        let err = self.propagate_upstream(*from_node, e);
                        let ver = self.output_version(*from_node, from_port).unwrap_or(0);
                        input_versions.push(ver);
                        inputs.push(None);
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                },
                None => {
                    inputs.push(None);
                    input_versions.push(0);
                }
            }
        }

        let (param_version, topology_generation, bypass, time_dep, prior_sig) = {
            let rt = self.nodes.get(&node).unwrap();
            (
                rt.param_version,
                rt.topology_generation,
                rt.bypass,
                rt.time_dependent || parts.time_dependent,
                rt.last_input_sig.clone(),
            )
        };
        let key = CookKey {
            param_version,
            input_versions,
            topology_generation,
            time_key: if time_dep { Some(frame.frame_id) } else { None },
        };
        let versions = make_versions(node, parts.outputs.len(), &key);

        if let Some(err) = first_err {
            let rt = self.nodes.get_mut(&node).unwrap();
            rt.last_cook_key = None;
            rt.cached_outputs = None;
            rt.node_error = Some(err.to_string());
            self.recompute_cached_texture_bytes();
            return Err(err);
        }

        if bypass {
            let mut outs: Vec<Option<Value>> = Vec::with_capacity(parts.outputs.len());
            for out_p in &parts.outputs {
                let picked = parts
                    .inputs
                    .iter()
                    .zip(inputs.iter())
                    .find_map(|(ps, v)| {
                        if ps.ty == out_p.ty {
                            v.clone()
                        } else {
                            None
                        }
                    });
                outs.push(picked);
            }
            let chosen = outs.get(port_idx).cloned().flatten();
            let rt = self.nodes.get_mut(&node).unwrap();
            match chosen {
                Some(val) => {
                    if outs.iter().all(|o| o.is_some()) {
                        let values: Vec<Value> = outs.into_iter().map(|o| o.unwrap()).collect();
                        rt.output_versions = versions.clone();
                        rt.last_cook_key = Some(key);
                        rt.cached_outputs = Some(values);
                        rt.cached_error = None;
                        rt.node_error = None;
                        rt.last_input_sig = Some(input_signature(&inputs));
                    }
                    self.recompute_cached_texture_bytes();
                    Ok((val, versions[port_idx]))
                }
                None => {
                    let err = CookError::Error(format!(
                        "node {} bypass: no input matching port {port}",
                        node.0
                    ));
                    rt.last_cook_key = None;
                    rt.cached_outputs = None;
                    rt.node_error = Some(err.to_string());
                    self.recompute_cached_texture_bytes();
                    Err(err)
                }
            }
        } else {
            {
                let rt = self.nodes.get_mut(&node).unwrap();
                if rt.last_cook_key.as_ref() == Some(&key) {
                    if let Some(outs) = &rt.cached_outputs {
                        if let Some(v) = outs.get(port_idx) {
                            let ver = rt.output_versions.get(port_idx).copied().unwrap_or(versions[port_idx]);
                            return Ok((v.clone(), ver));
                        }
                    }
                }
            }

            let sig = input_signature(&inputs);
            {
                let rt = self.nodes.get_mut(&node).unwrap();
                if prior_sig.as_ref().is_some_and(|old| old != &sig) {
                    rt.node.reset();
                    rt.last_cook_key = None;
                    rt.cached_outputs = None;
                    rt.cached_error = None;
                }
            }

            let t0 = std::time::Instant::now();
            let cook_result: Result<Outputs, CookError> = {
                let gpu = self.gpu.as_mut();
                let rt = self.nodes.get_mut(&node).unwrap();
                rt.node.cook(&mut NodeCookCtx {
                    frame,
                    inputs: &inputs,
                    params: &rt.params,
                    gpu,
                    sink: None,
                    capture_triggered: false,
                })
            };
            self.stats.cpu_prepare_us += t0.elapsed().as_micros() as u64;
            self.flush_gpu_phase_stats();
            self.stats.cook_count += 1;
            self.stats.cooked_this_frame += 1;

            match cook_result {
                Ok(outputs) if outputs.len() == parts.outputs.len() => {
                    let value = outputs[port_idx].clone();
                    let ver = versions[port_idx];
                    let rt = self.nodes.get_mut(&node).unwrap();
                    rt.last_cook_key = Some(key);
                    rt.cached_outputs = Some(outputs);
                    rt.output_versions = versions;
                    rt.cached_error = None;
                    rt.node_error = None;
                    rt.last_input_sig = Some(sig);
                    self.recompute_cached_texture_bytes();
                    Ok((value, ver))
                }
                Ok(outputs) => {
                    let err = CookError::Error(format!(
                        "node {} returned {} outputs, expected {}",
                        node.0,
                        outputs.len(),
                        parts.outputs.len()
                    ));
                    let rt = self.nodes.get_mut(&node).unwrap();
                    rt.last_cook_key = None;
                    rt.cached_outputs = None;
                    rt.node_error = Some(err.to_string());
                    rt.last_input_sig = Some(sig);
                    self.recompute_cached_texture_bytes();
                    Err(err)
                }
                Err(e) => {
                    let rt = self.nodes.get_mut(&node).unwrap();
                    rt.last_cook_key = None;
                    rt.cached_outputs = None;
                    rt.node_error = Some(e.to_string());
                    rt.last_input_sig = Some(sig);
                    self.recompute_cached_texture_bytes();
                    Err(e)
                }
            }
        }
    }
}

fn input_signature(inputs: &[Option<Value>]) -> Vec<Option<(u32, u32, wgpu::TextureFormat)>> {
    inputs
        .iter()
        .map(|v| match v {
            Some(Value::Texture(t)) => Some((
                t.handle.desc().width,
                t.handle.desc().height,
                t.handle.desc().format,
            )),
            _ => None,
        })
        .collect()
}

fn make_versions(node: NodeId, count: usize, key: &CookKey) -> Vec<u64> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut h = DefaultHasher::new();
        node.0.hash(&mut h);
        i.hash(&mut h);
        key.hash(&mut h);
        out.push(h.finish());
    }
    out
}

