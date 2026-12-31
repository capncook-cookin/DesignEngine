use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::error::GpuError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderError {
    pub name: String,
    pub path: PathBuf,
    pub message: String,
}

pub fn hash_source(source: &str) -> u64 {
    let mut h = DefaultHasher::new();
    source.hash(&mut h);
    h.finish()
}

pub fn compile_wgsl(
    device: &wgpu::Device,
    label: &str,
    source: &str,
) -> Result<wgpu::ShaderModule, String> {
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.to_string().into()),
    });
    let scope_err = pollster::block_on(guard.pop());
    if let Some(err) = scope_err {
        return Err(err.to_string());
    }
    let info = pollster::block_on(module.get_compilation_info());
    let messages: Vec<String> = info
        .messages
        .into_iter()
        .filter(|m| m.message_type == wgpu::CompilationMessageType::Error)
        .map(|m| m.message)
        .collect();
    if !messages.is_empty() {
        return Err(messages.join("\n"));
    }
    Ok(module)
}

pub struct ReloadState<M> {
    modules: HashMap<String, M>,
    hashes: HashMap<String, u64>,
    errors: HashMap<String, ShaderError>,
    mtimes: HashMap<String, Option<SystemTime>>,
}

impl<M> Default for ReloadState<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M> ReloadState<M> {
    pub fn new() -> Self {
        Self {
            modules: HashMap::new(),
            hashes: HashMap::new(),
            errors: HashMap::new(),
            mtimes: HashMap::new(),
        }
    }

    pub fn get(&self, name: &str) -> Option<&M> {
        self.modules.get(name)
    }

    pub fn hash(&self, name: &str) -> Option<u64> {
        self.hashes.get(name).copied()
    }

    pub fn error(&self, name: &str) -> Option<&ShaderError> {
        self.errors.get(name)
    }

    pub fn errors(&self) -> Vec<ShaderError> {
        let mut errs: Vec<ShaderError> = self.errors.values().cloned().collect();
        errs.sort_by(|a, b| a.name.cmp(&b.name));
        errs
    }
}

pub fn reload_with<M, F: FnMut(&str) -> Result<M, String>>(
    state: &mut ReloadState<M>,
    dir: &Path,
    mut compile: F,
) -> Vec<ShaderError> {
    let mut out = Vec::new();
    let read_dir = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => {
            let err = ShaderError {
                name: "<dir>".into(),
                path: dir.to_path_buf(),
                message: e.to_string(),
            };
            state.errors.insert("<dir>".into(), err.clone());
            out.push(err);
            return out;
        }
    };

    let mut paths: Vec<PathBuf> = read_dir
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wgsl"))
        .collect();
    paths.sort();

    for path in paths {
        let Some(name) = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::to_owned)
        else {
            continue;
        };
        let mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
        if state.mtimes.get(&name) == Some(&mtime) {
            continue;
        }
        state.mtimes.insert(name.clone(), mtime);

        let source = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => {
                let err = ShaderError {
                    name: name.clone(),
                    path: path.clone(),
                    message: e.to_string(),
                };
                state.errors.insert(name, err.clone());
                out.push(err);
                continue;
            }
        };

        match compile(&source) {
            Ok(module) => {
                state.hashes.insert(name.clone(), hash_source(&source));
                state.modules.insert(name.clone(), module);
                state.errors.remove(&name);
            }
            Err(message) => {
                let err = ShaderError {
                    name: name.clone(),
                    path: path.clone(),
                    message,
                };
                state.errors.insert(name, err.clone());
                out.push(err);
            }
        }
    }

    out
}

pub struct ShaderSet {
    state: ReloadState<wgpu::ShaderModule>,
    dir: PathBuf,
}

impl ShaderSet {
    pub fn load_dir(device: &wgpu::Device, dir: &Path) -> Result<Self, GpuError> {
        if !dir.is_dir() {
            return Err(GpuError::Other(format!(
                "shader directory missing: {}",
                dir.display()
            )));
        }
        let mut set = Self {
            state: ReloadState::new(),
            dir: dir.to_path_buf(),
        };
        set.reload_changed(device);
        Ok(set)
    }

    pub fn load_builtin(device: &wgpu::Device) -> Result<Self, GpuError> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        Self::load_dir(device, &dir)
    }

    pub fn get(&self, name: &str) -> Option<&wgpu::ShaderModule> {
        self.state.get(name)
    }

    pub fn hash(&self, name: &str) -> Option<u64> {
        self.state.hash(name)
    }

    pub fn error(&self, name: &str) -> Option<&ShaderError> {
        self.state.error(name)
    }

    pub fn errors(&self) -> Vec<ShaderError> {
        self.state.errors()
    }

    pub fn reload_changed(&mut self, device: &wgpu::Device) -> Vec<ShaderError> {
        let dir = self.dir.clone();
        reload_with(&mut self.state, &dir, |source| {
            compile_wgsl(device, "reloaded shader", source)
        })
    }
}
