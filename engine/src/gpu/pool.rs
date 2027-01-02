use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::Duration;

use crate::error::GpuError;
use crate::gpu::texture::{OwnerTag, Reclaimed, TextureDesc, TextureHandle, TextureId};

type PoolKey = (u32, u32, wgpu::TextureFormat, wgpu::TextureUsages, u32, u32);

struct FreeEntry {
    id: TextureId,
    texture: wgpu::Texture,
    desc: TextureDesc,
    last_submission: Option<wgpu::SubmissionIndex>,
}

#[derive(Default)]
struct PoolInner {
    next_id: u64,
    allocated_bytes: u64,
    live_handles: usize,
    free: HashMap<PoolKey, Vec<FreeEntry>>,
    pending: Vec<Reclaimed>,
}

pub struct TexturePool {
    inner: Arc<Mutex<PoolInner>>,
    budget: u64,
    /// Bytes allocated across every pool sharing one GPU context budget.
    shared_allocated: Arc<AtomicU64>,
}

impl TexturePool {
    pub fn new(budget_bytes: u64) -> Self {
        Self::with_shared_budget(budget_bytes, Arc::new(AtomicU64::new(0)))
    }

    /// Creates a pool whose allocations count against a caller-owned shared
    /// counter (used by the editor's runtime + viewer contexts).
    pub fn with_shared_budget(budget_bytes: u64, shared_allocated: Arc<AtomicU64>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(PoolInner {
                next_id: 1,
                ..PoolInner::default()
            })),
            budget: budget_bytes,
            shared_allocated,
        }
    }

    /// Reserves `needed` bytes from the shared budget; false if the total
    /// across attached pools would exceed the budget.
    fn try_reserve(&self, needed: u64) -> bool {
        let mut reserved = false;
        let _ = self.shared_allocated.try_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |cur| {
                if cur.saturating_add(needed) <= self.budget {
                    reserved = true;
                    Some(cur + needed)
                } else {
                    None
                }
            },
        );
        reserved
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    fn lock_inner(&self) -> MutexGuard<'_, PoolInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn key_of(desc: &TextureDesc) -> PoolKey {
        (
            desc.width,
            desc.height,
            desc.format,
            desc.usage,
            desc.mips(),
            desc.samples(),
        )
    }

    fn recycle_hook(&self) -> Arc<dyn Fn(Reclaimed) + Send + Sync> {
        let weak: Weak<Mutex<PoolInner>> = Arc::downgrade(&self.inner);
        Arc::new(move |r: Reclaimed| {
            if let Some(inner) = weak.upgrade() {
                let mut g = inner.lock().unwrap_or_else(|e| e.into_inner());
                g.live_handles = g.live_handles.saturating_sub(1);
                g.pending.push(r);
            }
        })
    }

    fn pop_free(
        &self,
        g: &mut PoolInner,
        key: &PoolKey,
        owner: &OwnerTag,
    ) -> Option<TextureHandle> {
        let entry = g.free.get_mut(key)?.pop()?;
        g.live_handles += 1;
        Some(TextureHandle::from_pool(
            entry.id,
            entry.texture,
            entry.desc,
            owner.clone(),
            entry.last_submission,
            Some(self.recycle_hook()),
        ))
    }

    fn submission_done(device: &wgpu::Device, idx: &wgpu::SubmissionIndex) -> bool {
        match device.poll(wgpu::PollType::Wait {
            submission_index: Some(idx.clone()),
            timeout: Some(Duration::ZERO),
        }) {
            Ok(status) => status.wait_finished(),
            Err(wgpu::PollError::Timeout) => false,
            Err(_) => false,
        }
    }

    fn collect_locked(&self, device: &wgpu::Device, g: &mut PoolInner) {
        let _ = device.poll(wgpu::PollType::Poll);
        let mut still_pending = Vec::with_capacity(g.pending.len());
        for r in g.pending.drain(..) {
            let done = match &r.last_submission {
                None => true,
                Some(idx) => Self::submission_done(device, idx),
            };
            if done {
                let key = Self::key_of(&r.desc);
                g.free.entry(key).or_default().push(FreeEntry {
                    id: r.id,
                    texture: r.texture,
                    desc: r.desc,
                    last_submission: r.last_submission,
                });
            } else {
                still_pending.push(r);
            }
        }
        g.pending = still_pending;
    }

    pub fn allocate(
        &self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        desc: TextureDesc,
        owner: OwnerTag,
    ) -> Result<TextureHandle, GpuError> {
        if desc.width == 0 || desc.height == 0 || desc.usage.is_empty() {
            return Err(GpuError::Other(
                "texture width, height and usage must be non-zero".into(),
            ));
        }
        let key = Self::key_of(&desc);
        let needed = desc.bytes();

        {
            let mut g = self.lock_inner();
            self.collect_locked(device, &mut g);
            if let Some(h) = self.pop_free(&mut g, &key, &owner) {
                return Ok(h);
            }
            if !self.try_reserve(needed) {
                // Pending fences may return a free texture; otherwise the
                // shared budget across pools is exhausted.
                let oldest = g.pending.iter().filter_map(|p| p.last_submission.clone()).next();
                if let Some(idx) = oldest {
                    let _ = device.poll(wgpu::PollType::Wait {
                        submission_index: Some(idx),
                        timeout: None,
                    });
                }
                self.collect_locked(device, &mut g);
                if let Some(h) = self.pop_free(&mut g, &key, &owner) {
                    return Ok(h);
                }
                if !self.try_reserve(needed) {
                    return Err(GpuError::BudgetExceeded {
                        requested: needed,
                        budget: self.budget,
                    });
                }
            }
        }

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pool texture"),
            size: wgpu::Extent3d {
                width: desc.width,
                height: desc.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: desc.mips(),
            sample_count: desc.samples(),
            dimension: wgpu::TextureDimension::D2,
            format: desc.format,
            usage: desc.usage,
            view_formats: &[],
        });

        let id = {
            let mut g = self.lock_inner();
            g.allocated_bytes += needed;
            g.live_handles += 1;
            let id = TextureId(g.next_id);
            g.next_id += 1;
            id
        };

        Ok(TextureHandle::from_pool(
            id,
            tex,
            desc,
            owner,
            None,
            Some(self.recycle_hook()),
        ))
    }

    pub fn used_bytes(&self) -> u64 {
        self.lock_inner().allocated_bytes
    }

    pub fn shared_allocated(&self) -> u64 {
        self.shared_allocated.load(Ordering::Acquire)
    }

    pub fn shared_counter(&self) -> Arc<AtomicU64> {
        self.shared_allocated.clone()
    }

    pub fn live_count(&self) -> usize {
        self.lock_inner().live_handles
    }

    pub fn free_count(&self) -> usize {
        self.lock_inner().free.values().map(Vec::len).sum()
    }

    pub fn pending_count(&self) -> usize {
        self.lock_inner().pending.len()
    }

    pub fn collect(&self, device: &wgpu::Device) {
        let mut g = self.lock_inner();
        self.collect_locked(device, &mut g);
    }
}

impl std::fmt::Debug for TexturePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TexturePool")
            .field("budget", &self.budget)
            .finish()
    }
}
