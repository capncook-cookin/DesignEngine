use std::sync::mpsc::{Receiver, TryRecvError};

use crate::gpu::context::GpuContext;

pub struct GpuTimerToken {
    pub(crate) query_set: wgpu::QuerySet,
}

impl GpuTimerToken {
    pub fn timestamp_writes(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        }
    }
}

pub struct GpuTimer {
    query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
    period_ns: f64,
    mapping: Option<Receiver<Result<(), wgpu::BufferAsyncError>>>,
    ready_to_map: bool,
    active: bool,
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gpu timer query set"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu timer resolve buffer"),
            size: 256,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu timer readback buffer"),
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Some(Self {
            query_set,
            resolve_buffer,
            readback_buffer,
            period_ns: queue.get_timestamp_period() as f64,
            mapping: None,
            ready_to_map: false,
            active: false,
        })
    }

    pub fn prepare(&mut self) -> Option<GpuTimerToken> {
        if self.active || self.mapping.is_some() || self.ready_to_map {
            return None;
        }
        self.active = true;
        Some(GpuTimerToken {
            query_set: self.query_set.clone(),
        })
    }

    pub fn end(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.resolve_query_set(&self.query_set, 0..2, &self.resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(&self.resolve_buffer, 0, &self.readback_buffer, 0, 16);
        self.active = false;
        self.ready_to_map = true;
    }

    pub fn resolve(&mut self, device: &wgpu::Device) -> Option<u64> {
        if self.mapping.is_none() && self.ready_to_map {
            let (tx, rx) = std::sync::mpsc::channel();
            self.readback_buffer
                .slice(0..16)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            self.mapping = Some(rx);
            self.ready_to_map = false;
        }
        let rx = self.mapping.as_ref()?;
        let _ = device.poll(wgpu::PollType::Poll);
        match rx.try_recv() {
            Ok(Ok(())) => {
                let mut result = None;
                if let Ok(view) = self.readback_buffer.slice(0..16).get_mapped_range() {
                    let start = u64::from_le_bytes(view[0..8].try_into().unwrap());
                    let end = u64::from_le_bytes(view[8..16].try_into().unwrap());
                    let ns = end.saturating_sub(start) as f64 * self.period_ns;
                    result = Some((ns / 1000.0).round() as u64);
                }
                self.readback_buffer.unmap();
                self.mapping = None;
                result
            }
            Ok(Err(_)) => {
                self.mapping = None;
                None
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                self.mapping = None;
                None
            }
        }
    }
}

impl GpuContext {
    pub fn begin_timer(&self) -> Option<GpuTimerToken> {
        self.timer.borrow_mut().as_mut()?.prepare()
    }

    pub fn end_timer(&self, encoder: &mut wgpu::CommandEncoder, _token: GpuTimerToken) {
        if let Some(timer) = self.timer.borrow_mut().as_mut() {
            timer.end(encoder);
        }
    }

    pub fn resolve_timers(&self) -> Option<u64> {
        self.timer
            .borrow_mut()
            .as_mut()
            .and_then(|t| t.resolve(&self.device))
    }
}
