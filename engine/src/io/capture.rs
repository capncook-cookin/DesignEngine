use std::fs;
use std::path::Path;

use image::ImageEncoder;

use crate::error::IoError;

pub fn save_png_rgba8(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), IoError> {
    let expected = width as u64 * height as u64 * 4;
    if width == 0 || height == 0 || rgba.len() as u64 != expected {
        return Err(IoError::Other(format!(
            "invalid RGBA8 buffer size {} for {}x{} at {}",
            rgba.len(),
            width,
            height,
            path.display()
        )));
    }
    let tmp = path.with_extension("tmp");
    let write_result = (|| -> Result<(), String> {
        let file = fs::File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        let encoder = image::codecs::png::PngEncoder::new(file);
        encoder
            .write_image(rgba, width, height, image::ExtendedColorType::Rgba8)
            .map_err(|e| format!("encode PNG {}: {e}", tmp.display()))?;
        fs::rename(&tmp, path)
            .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))?;
        Ok(())
    })();

    if let Err(msg) = write_result {
        std::fs::remove_file(&tmp).ok();
        return Err(IoError::Other(msg));
    }
    Ok(())
}
