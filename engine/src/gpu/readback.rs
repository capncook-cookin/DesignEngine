use crate::error::GpuError;
use crate::gpu::context::GpuContext;
use crate::gpu::texture::{OwnerTag, TextureDesc, TextureHandle};

fn align256(n: u32) -> u32 {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    ((n + align - 1) / align) * align
}

pub(crate) fn upload_bytes(
    gpu: &GpuContext,
    desc: TextureDesc,
    data: &[u8],
    expected_bpp: u32,
) -> Result<TextureHandle, GpuError> {
    upload_bytes_ex(gpu, desc, data, expected_bpp, false)
}

pub(crate) fn upload_bytes_ex(
    gpu: &GpuContext,
    mut desc: TextureDesc,
    data: &[u8],
    expected_bpp: u32,
    mirror_x: bool,
) -> Result<TextureHandle, GpuError> {
    let bpp = desc.format.block_copy_size(None).unwrap_or(0);
    if bpp != expected_bpp {
        return Err(GpuError::Other(format!(
            "format {:?} block size {} != expected {}",
            desc.format, bpp, expected_bpp
        )));
    }
    let row_bytes = desc.width as u64 * bpp as u64;
    let expected_len = row_bytes * desc.height as u64;
    if data.len() as u64 != expected_len {
        return Err(GpuError::Other(format!(
            "upload data length {} != expected {}",
            data.len(),
            expected_len
        )));
    }
    desc.usage |= wgpu::TextureUsages::COPY_DST;
    let handle = gpu
        .pool
        .allocate(&gpu.device, &gpu.queue, desc.clone(), OwnerTag::Pool)?;

    let unpadded_row = row_bytes as u32;
    let padded_row = align256(unpadded_row);
    let buffer_size = u64::from(padded_row) * u64::from(desc.height);
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("upload staging"),
        size: buffer_size,
        usage: wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    {
        let mut mapped = staging
            .get_mapped_range_mut(..)
            .map_err(|e| GpuError::Other(format!("map upload: {e}")))?;
        for row in 0..desc.height as usize {
            let src = &data[row * unpadded_row as usize..(row + 1) * unpadded_row as usize];
            let start = row * padded_row as usize;
            if mirror_x {
                let px = expected_bpp as usize;
                for (x, chunk) in src.chunks_exact(px).enumerate() {
                    let dx = start + (desc.width as usize - 1 - x) * px;
                    mapped
                        .slice(dx..dx + px)
                        .copy_from_slice(chunk);
                }
            } else {
                mapped
                    .slice(start..start + src.len())
                    .copy_from_slice(src);
            }
        }
    }
    staging.unmap();

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("upload encoder"),
        });
    encoder.copy_buffer_to_texture(
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(desc.height),
            },
        },
        wgpu::TexelCopyTextureInfo {
            texture: handle.texture(),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::Extent3d {
            width: desc.width,
            height: desc.height,
            depth_or_array_layers: 1,
        },
    );
    let t_submit = std::time::Instant::now();
    let sub = gpu.queue.submit([encoder.finish()]);
    gpu.add_submit_micros(t_submit.elapsed().as_micros() as u64);
    handle.mark_submission(sub);
    gpu.add_upload_bytes(data.len() as u64);
    Ok(handle)
}

pub(crate) fn readback_bytes(
    gpu: &GpuContext,
    handle: &TextureHandle,
    expected_bpp: u32,
) -> Result<Vec<u8>, GpuError> {
    let desc = handle.desc();
    if !desc.usage.contains(wgpu::TextureUsages::COPY_SRC) {
        return Err(GpuError::Other(
            "readback requires COPY_SRC texture usage".into(),
        ));
    }
    let bpp = desc.format.block_copy_size(None).unwrap_or(0);
    if bpp != expected_bpp {
        return Err(GpuError::Other(format!(
            "format {:?} block size {} != expected {}",
            desc.format, bpp, expected_bpp
        )));
    }
    let unpadded_row = desc.width * bpp;
    let padded_row = align256(unpadded_row);
    let size = u64::from(padded_row) * u64::from(desc.height);

    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback staging"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback encoder"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: handle.texture(),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(desc.height),
            },
        },
        wgpu::Extent3d {
            width: desc.width,
            height: desc.height,
            depth_or_array_layers: 1,
        },
    );
    let t_submit = std::time::Instant::now();
    let sub = gpu.queue.submit([encoder.finish()]);
    gpu.add_submit_micros(t_submit.elapsed().as_micros() as u64);
    handle.mark_submission(sub.clone());

    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    let t_wait = std::time::Instant::now();
    let _ = gpu.device.poll(wgpu::PollType::Wait {
        submission_index: Some(sub),
        timeout: None,
    });
    gpu.add_wait_micros(t_wait.elapsed().as_micros() as u64);
    rx.recv()
        .map_err(|e| GpuError::Other(format!("readback channel: {e}")))?
        .map_err(|e| GpuError::Other(format!("readback map: {e}")))?;

    let mut out = vec![0u8; (unpadded_row * desc.height) as usize];
    {
        let view = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| GpuError::Other(format!("map readback: {e}")))?;
        for row in 0..desc.height as usize {
            let src = &view[row * padded_row as usize..row * padded_row as usize + unpadded_row as usize];
            out[row * unpadded_row as usize..(row + 1) * unpadded_row as usize]
                .copy_from_slice(src);
        }
    }
    staging.unmap();
    gpu.add_readback_bytes(out.len() as u64);
    Ok(out)
}
