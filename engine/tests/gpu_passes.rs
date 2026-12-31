mod common;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use common::gpu_or_skip;
use design_engine::gpu::context::GpuContext;
use design_engine::gpu::shader::{ReloadState, ShaderSet, reload_with};
use design_engine::gpu::texture::{OwnerTag, TextureDesc, TextureHandle};

fn rgba_desc(w: u32, h: u32) -> TextureDesc {
    TextureDesc {
        width: w,
        height: h,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        mip_levels: 1,
        sample_count: 1,
    }
}

fn dst_desc(w: u32, h: u32) -> TextureDesc {
    TextureDesc {
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC,
        ..rgba_desc(w, h)
    }
}

fn alloc_dst(gpu: &GpuContext, w: u32, h: u32) -> TextureHandle {
    gpu.pool()
        .allocate(gpu.device(), gpu.queue(), dst_desc(w, h), OwnerTag::Pool)
        .unwrap()
}

#[test]
fn blit_copies_pixels() {
    let Some(gpu) = gpu_or_skip() else { return };
    let data: Vec<u8> = (0..4 * 4 * 4).map(|i| (i * 11 % 240) as u8).collect();
    let src = gpu.upload_rgba8(rgba_desc(4, 4), &data).unwrap();
    let dst = alloc_dst(&gpu, 4, 4);

    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("blit test") });
    gpu.blit(&mut encoder, &src, &dst).unwrap();
    gpu.submit_marked(encoder, &[&src, &dst]);

    let back = gpu.readback_rgba8(&dst).unwrap();
    assert_eq!(back.len(), data.len());
    for (a, b) in back.iter().zip(data.iter()) {
        assert!((*a as i32 - *b as i32).abs() <= 1, "got {a} expected {b}");
    }
}

#[test]
fn blit_size_mismatch_errors() {
    let Some(gpu) = gpu_or_skip() else { return };
    let src = gpu.upload_rgba8(rgba_desc(4, 4), &[128u8; 64]).unwrap();
    let dst = alloc_dst(&gpu, 8, 8);
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("blit mismatch") });
    assert!(gpu.blit(&mut encoder, &src, &dst).is_err());
}

#[test]
fn hot_reload_keeps_old_on_compile_error() {
    let dir = std::env::temp_dir().join(format!(
        "design_engine_reload_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ok.wgsl");
    std::fs::write(&path, "version one").unwrap();

    let mut state: ReloadState<String> = ReloadState::new();
    let compile = |src: &str| -> Result<String, String> {
        if src.contains("BAD") {
            Err("synthetic compile error".into())
        } else {
            Ok(src.to_string())
        }
    };

    let errs = reload_with(&mut state, &dir, compile);
    assert!(errs.is_empty());
    assert_eq!(state.get("ok").map(String::as_str), Some("version one"));
    let h1 = state.hash("ok").unwrap();

    std::thread::sleep(Duration::from_millis(25));
    std::fs::write(&path, "BAD syntax").unwrap();
    let errs = reload_with(&mut state, &dir, compile);
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].name, "ok");
    assert_eq!(state.get("ok").map(String::as_str), Some("version one"));
    assert_eq!(state.hash("ok"), Some(h1));
    assert!(state.error("ok").is_some());

    std::thread::sleep(Duration::from_millis(25));
    std::fs::write(&path, "version two").unwrap();
    let errs = reload_with(&mut state, &dir, compile);
    assert!(errs.is_empty());
    assert_eq!(state.get("ok").map(String::as_str), Some("version two"));
    assert_ne!(state.hash("ok"), Some(h1));
    assert!(state.error("ok").is_none());

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn shader_set_gpu_hot_reload_keeps_last_good_module() {
    let Some(gpu) = gpu_or_skip() else { return };
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "design_engine_shader_set_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("myshader.wgsl");
    let good = include_str!("../shaders/blit.wgsl");
    std::fs::write(&path, good).unwrap();

    let mut set = ShaderSet::load_dir(gpu.device(), &dir).unwrap();
    assert!(set.get("myshader").is_some(), "errors: {:?}", set.errors());
    let hash_before = set.hash("myshader").unwrap();

    std::thread::sleep(Duration::from_millis(25));
    std::fs::write(&path, "@fragment fn broken( {").unwrap();
    let errs = set.reload_changed(gpu.device());
    assert!(!errs.is_empty(), "expected shader compile errors");
    assert!(set.get("myshader").is_some());
    assert_eq!(set.hash("myshader"), Some(hash_before));

    std::thread::sleep(Duration::from_millis(25));
    std::fs::write(&path, good).unwrap();
    let errs = set.reload_changed(gpu.device());
    assert!(errs.is_empty(), "expected clean reload: {errs:?}");
    assert!(set.error("myshader").is_none());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn timer_not_cpu() {
    let Some(gpu) = gpu_or_skip() else { return };
    if !gpu.device().features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        assert!(gpu.begin_timer().is_none());
        assert!(gpu.resolve_timers().is_none());
        return;
    }

    let src = gpu.upload_rgba8(rgba_desc(64, 64), &[90u8; 64 * 64 * 4]).unwrap();
    let dst = alloc_dst(&gpu, 64, 64);

    // CPU stall happens before GPU timestamp encoding: must not show up in GPU time.
    let wall_start = Instant::now();
    std::thread::sleep(Duration::from_millis(150));

    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("timer pass") });
    let token = gpu.begin_timer().expect("timestamp supported");
    gpu.blit_timed(&mut encoder, &src, &dst, Some(&token)).unwrap();
    gpu.end_timer(&mut encoder, token);
    gpu.submit_marked(encoder, &[&src, &dst]);
    let wall_elapsed_ms = wall_start.elapsed().as_millis();

    let mut measured = None;
    for _ in 0..200 {
        if let Some(us) = gpu.resolve_timers() {
            measured = Some(us);
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let us = measured.expect("timestamp query should resolve");
    assert!(wall_elapsed_ms >= 150);
    assert!(us < 100_000, "gpu time {us}us looks like CPU stall");
}
