mod common;

use common::gpu_or_skip;
use design_engine::error::GpuError;
use design_engine::gpu::context::{GpuConfig, GpuContext};
use design_engine::gpu::texture::{OwnerTag, TextureDesc};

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

fn r8_desc(w: u32, h: u32) -> TextureDesc {
    TextureDesc {
        format: wgpu::TextureFormat::R8Unorm,
        ..rgba_desc(w, h)
    }
}

#[test]
fn texture_upload_readback_roundtrip() {
    let Some(gpu) = gpu_or_skip() else { return };
    let desc = rgba_desc(8, 8);
    let data: Vec<u8> = (0..64 * 4).map(|i| (i * 7 % 251) as u8).collect();
    let handle = gpu.upload_rgba8(desc.clone(), &data).unwrap();
    let back = gpu.readback_rgba8(&handle).unwrap();
    assert_eq!(back, data);

    let r8d = r8_desc(8, 8);
    let r8data: Vec<u8> = (0..64).map(|i| (i * 3) as u8).collect();
    let h8 = gpu.upload_r8(r8d, &r8data).unwrap();
    let b8 = gpu.readback_r8(&h8).unwrap();
    assert_eq!(b8, r8data);

    let (u, r) = gpu.take_io_counters();
    assert_eq!(u, (256 + 64) as u64);
    assert_eq!(r, (256 + 64) as u64);
    assert_eq!(gpu.take_io_counters(), (0, 0));
}

#[test]
fn budget_exceeded() {
    let cfg = GpuConfig {
        texture_budget_bytes: 1024,
    };
    let Ok(gpu) = GpuContext::new_headless_with_config(cfg) else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let desc = TextureDesc {
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        ..r8_desc(32, 32)
    };
    assert_eq!(desc.bytes(), 1024);

    let h1 = gpu
        .pool()
        .allocate(gpu.device(), gpu.queue(), desc.clone(), OwnerTag::Pool)
        .unwrap();
    let id1 = h1.id();
    assert_eq!(gpu.bytes_used(), 1024);

    let err = gpu
        .pool()
        .allocate(gpu.device(), gpu.queue(), desc.clone(), OwnerTag::Pool)
        .unwrap_err();
    assert!(matches!(err, GpuError::BudgetExceeded { .. }));

    drop(h1);
    gpu.wait_all();
    gpu.pool().collect(gpu.device());
    let h2 = gpu
        .pool()
        .allocate(gpu.device(), gpu.queue(), desc, OwnerTag::Pool)
        .unwrap();
    assert_eq!(h2.id(), id1);
    assert_eq!(gpu.pool().live_count(), 1);
    assert_eq!(gpu.bytes_used(), 1024);
}

#[test]
fn dropped_handle_not_reused_until_completed_or_last_clone() {
    let Some(gpu) = gpu_or_skip() else { return };
    let desc = r8_desc(32, 32);
    let data = vec![7u8; 1024];
    let h1 = gpu.upload_r8(desc.clone(), &data).unwrap();
    let id1 = h1.id();
    let keep = h1.clone();
    drop(h1);
    gpu.wait_all();
    gpu.pool().collect(gpu.device());

    let h2 = gpu
        .pool()
        .allocate(gpu.device(), gpu.queue(), desc.clone(), OwnerTag::Pool)
        .unwrap();
    assert_ne!(h2.id(), id1);
    drop(h2);
    drop(keep);
    gpu.wait_all();
    gpu.pool().collect(gpu.device());

    let mut handles = Vec::new();
    for _ in 0..4 {
        handles.push(
            gpu.pool()
                .allocate(gpu.device(), gpu.queue(), desc.clone(), OwnerTag::Pool)
                .unwrap(),
        );
    }
    let mut ids: Vec<u64> = handles.iter().map(|h| h.id().0).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 4);
}

#[test]
fn live_ids_never_duplicate() {
    let Some(gpu) = gpu_or_skip() else { return };
    let desc = r8_desc(32, 32);
    let mut handles = Vec::new();
    for _ in 0..4 {
        let h = gpu
            .pool()
            .allocate(gpu.device(), gpu.queue(), desc.clone(), OwnerTag::Pool)
            .unwrap();
        handles.push(h);
    }
    let mut ids: Vec<_> = handles.iter().map(|h| h.id()).collect();
    ids.sort_by_key(|i| i.0);
    ids.dedup();
    assert_eq!(ids.len(), 4);
    drop(handles);
    gpu.wait_all();
    gpu.pool().collect(gpu.device());

    let data = vec![1u8; 1024];
    let a = gpu.upload_r8(desc.clone(), &data).unwrap();
    let a_id = a.id();
    let b = gpu.upload_r8(desc, &data).unwrap();
    assert_ne!(a.id(), b.id());
    drop(a);
    drop(b);
    gpu.wait_all();
    gpu.pool().collect(gpu.device());
    assert!(gpu.pool().free_count() >= 2);
    let _ = a_id;
}

#[test]
fn no_per_frame_readback() {
    let Some(gpu) = gpu_or_skip() else { return };
    let _ = gpu.take_io_counters();
    let desc = r8_desc(8, 8);
    let h = gpu.pool().allocate(gpu.device(), gpu.queue(), desc.clone(), OwnerTag::Pool).unwrap();
    assert_eq!(gpu.take_io_counters().1, 0);
    let u = gpu.upload_r8(desc, &[1u8; 64]).unwrap();
    drop(u);
    drop(h);
    assert_eq!(gpu.take_io_counters().1, 0);
}

#[test]
fn shared_budget_spans_two_contexts() {
    let cfg = GpuConfig {
        texture_budget_bytes: 2048,
    };
    let Ok(gpu_a) = GpuContext::new_headless_with_config(cfg.clone()) else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let counter = gpu_a.shared_budget_counter();
    let gpu_b = GpuContext::from_device_sharing_budget(
        gpu_a.device_arc(),
        gpu_a.queue_arc(),
        gpu_a.info().clone(),
        cfg,
        counter,
    );
    let desc = TextureDesc {
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        ..r8_desc(32, 32)
    };
    assert_eq!(desc.bytes(), 1024);
    let _a = gpu_a
        .pool()
        .allocate(gpu_a.device(), gpu_a.queue(), desc.clone(), OwnerTag::Pool)
        .unwrap();
    let _b = gpu_b
        .pool()
        .allocate(gpu_b.device(), gpu_b.queue(), desc.clone(), OwnerTag::Pool)
        .unwrap();
    assert_eq!(gpu_a.shared_allocated_bytes(), 2048);
    let err = gpu_b
        .pool()
        .allocate(gpu_b.device(), gpu_b.queue(), desc, OwnerTag::Pool)
        .unwrap_err();
    assert!(matches!(err, GpuError::BudgetExceeded { .. }));
}
