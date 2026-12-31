use std::sync::{Arc, Mutex};

use crate::graph::value::NodeId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureId(pub u64);

#[derive(Clone, Debug)]
pub enum OwnerTag {
    Node(NodeId),
    Pool,
    Transient,
    Viewer,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureDesc {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub usage: wgpu::TextureUsages,
    pub mip_levels: u32,
    pub sample_count: u32,
}

impl TextureDesc {
    pub fn bytes(&self) -> u64 {
        let block_size = self.format.block_copy_size(None).unwrap_or(4) as u64;
        let mut total = 0u64;
        for i in 0..self.mip_levels.max(1) {
            let w = u64::from(self.width >> i).max(1);
            let h = u64::from(self.height >> i).max(1);
            total += w * h * block_size;
        }
        total
    }

    pub fn mips(&self) -> u32 {
        self.mip_levels.max(1)
    }

    pub fn samples(&self) -> u32 {
        self.sample_count.max(1)
    }
}

pub struct Reclaimed {
    pub id: TextureId,
    pub texture: wgpu::Texture,
    pub desc: TextureDesc,
    pub last_submission: Option<wgpu::SubmissionIndex>,
}

pub struct PooledTexture {
    pub id: TextureId,
    pub texture: Option<wgpu::Texture>,
    pub desc: TextureDesc,
    pub owner: OwnerTag,
    pub last_submission: Mutex<Option<wgpu::SubmissionIndex>>,
    pub recycle: Option<Arc<dyn Fn(Reclaimed) + Send + Sync>>,
}

impl Drop for PooledTexture {
    fn drop(&mut self) {
        let last_submission = self
            .last_submission
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let (Some(texture), Some(recycle)) = (self.texture.take(), self.recycle.take()) {
            recycle(Reclaimed {
                id: self.id,
                texture,
                desc: self.desc.clone(),
                last_submission,
            });
        }
    }
}

#[derive(Clone)]
pub struct TextureHandle(Arc<PooledTexture>);

impl TextureHandle {
    pub fn new(
        texture: wgpu::Texture,
        desc: TextureDesc,
        owner: OwnerTag,
        recycle: Option<Arc<dyn Fn(Reclaimed) + Send + Sync>>,
    ) -> Self {
        Self::from_pool(TextureId(0), texture, desc, owner, None, recycle)
    }

    pub fn from_pool(
        id: TextureId,
        texture: wgpu::Texture,
        desc: TextureDesc,
        owner: OwnerTag,
        last_submission: Option<wgpu::SubmissionIndex>,
        recycle: Option<Arc<dyn Fn(Reclaimed) + Send + Sync>>,
    ) -> Self {
        Self(Arc::new(PooledTexture {
            id,
            texture: Some(texture),
            desc,
            owner,
            last_submission: Mutex::new(last_submission),
            recycle,
        }))
    }

    pub fn id(&self) -> TextureId {
        self.0.id
    }

    pub fn texture(&self) -> &wgpu::Texture {
        self.0.texture.as_ref().expect("texture already dropped")
    }

    pub fn desc(&self) -> &TextureDesc {
        &self.0.desc
    }

    pub fn bytes(&self) -> u64 {
        self.0.desc.bytes()
    }

    pub fn owner(&self) -> &OwnerTag {
        &self.0.owner
    }

    pub fn mark_submission(&self, index: wgpu::SubmissionIndex) {
        *self
            .0
            .last_submission
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(index);
    }

    pub fn last_submission(&self) -> Option<wgpu::SubmissionIndex> {
        self.0
            .last_submission
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

impl std::fmt::Debug for TextureHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextureHandle")
            .field("id", &self.0.id)
            .field("desc", &self.0.desc)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_texture_sizes() {
        let rgba = TextureDesc {
            width: 1920,
            height: 1080,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            mip_levels: 1,
            sample_count: 1,
        };
        let r8 = TextureDesc {
            format: wgpu::TextureFormat::R8Unorm,
            ..rgba.clone()
        };
        let f16 = TextureDesc {
            format: wgpu::TextureFormat::Rgba16Float,
            ..rgba.clone()
        };
        assert_eq!(r8.bytes(), 2_073_600);
        assert_eq!(rgba.bytes(), 8_294_400);
        assert_eq!(f16.bytes(), 16_588_800);
    }
}
