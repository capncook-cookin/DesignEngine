use std::collections::VecDeque;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::error::IoError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawFrame {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

pub trait FrameSource: Send {
    fn next_frame(&mut self, timeout: Duration) -> Result<Option<RawFrame>, IoError>;
}

struct StreamState {
    queue: VecDeque<(u64, RawFrame)>,
    total_accepted: u64,
    closed: bool,
    last_error: Option<String>,
}

pub struct CaptureStream {
    state: Arc<Mutex<StreamState>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl CaptureStream {
    pub fn new(source: Box<dyn FrameSource>) -> Self {
        Self::from_shared(Arc::new(Mutex::new(source)))
    }

    pub fn from_shared(source: Arc<Mutex<Box<dyn FrameSource>>>) -> Self {
        let state = Arc::new(Mutex::new(StreamState {
            queue: VecDeque::new(),
            total_accepted: 0,
            closed: false,
            last_error: None,
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let thread_state = state.clone();
        let thread_stop = stop.clone();

        let handle = thread::spawn(move || {
            let mut next_id = 1u64;
            while !thread_stop.load(Ordering::SeqCst) {
                let result = {
                    let mut src = source.lock().unwrap_or_else(|e| e.into_inner());
                    src.next_frame(Duration::from_millis(50))
                };
                if thread_stop.load(Ordering::SeqCst) {
                    break;
                }
                match result {
                    Ok(Some(raw)) => {
                        let mut st = thread_state.lock().unwrap_or_else(|e| e.into_inner());
                        st.queue.push_back((next_id, raw));
                        while st.queue.len() > 2 {
                            st.queue.pop_front();
                        }
                        st.total_accepted += 1;
                        next_id += 1;
                    }
                    Ok(None) => {}
                    Err(e) => {
                        let mut st = thread_state.lock().unwrap_or_else(|e| e.into_inner());
                        st.closed = true;
                        st.last_error = Some(e.to_string());
                        break;
                    }
                }
            }
        });

        Self {
            state,
            stop,
            handle: Some(handle),
        }
    }

    pub fn try_latest(&self) -> Option<(u64, RawFrame)> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let newest = st.queue.pop_back();
        st.queue.clear();
        newest
    }

    pub fn total_accepted(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_accepted
    }

    pub fn queued_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .queue
            .len()
    }

    pub fn is_closed(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed
    }

    pub fn status_error(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_error
            .clone()
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for CaptureStream {
    fn drop(&mut self) {
        self.shutdown();
    }
}

thread_local! {
    static NOKHWA_CAMERAS: RefCell<HashMap<u64, nokhwa::Camera>> = RefCell::new(HashMap::new());
}

static NEXT_NOKHWA_SLOT: AtomicU64 = AtomicU64::new(1);

/// Human-readable names of camera devices in index order (empty if enumeration fails).
pub fn list_camera_names() -> Vec<String> {
    nokhwa::query(nokhwa::utils::ApiBackend::MediaFoundation)
        .map(|cams| cams.into_iter().map(|c| c.human_name()).collect())
        .unwrap_or_default()
}

/// Holds only Send configuration; the non-Send `nokhwa::Camera` is created and
/// owned inside the capture worker thread's TLS (dropped when that thread exits).
pub struct NokhwaFrameSource {
    slot: u64,
    device_index: u32,
    width: u32,
    height: u32,
    consecutive_errors: u32,
}

impl NokhwaFrameSource {
    pub fn open(device_index: u32, width: u32, height: u32) -> Result<Self, IoError> {
        if width == 0 || height == 0 {
            return Err(IoError::Other("camera width/height must be positive".into()));
        }
        Ok(Self {
            slot: NEXT_NOKHWA_SLOT.fetch_add(1, Ordering::Relaxed),
            device_index,
            width,
            height,
            consecutive_errors: 0,
        })
    }
}

impl FrameSource for NokhwaFrameSource {
    fn next_frame(&mut self, _timeout: Duration) -> Result<Option<RawFrame>, IoError> {
        NOKHWA_CAMERAS.with(|cell| -> Result<Option<RawFrame>, IoError> {
            if !cell.borrow().contains_key(&self.slot) {
                // Many webcams expose 720p as NV12/MJPEG; forcing YUYV makes
                // MSMF fall back to a slow converter (~1-4 fps observed).
                let mut most_err: Option<String> = None;
                let mut opened: Option<nokhwa::Camera> = None;
                for fmt in [
                    nokhwa::utils::FrameFormat::NV12,
                    nokhwa::utils::FrameFormat::MJPEG,
                    nokhwa::utils::FrameFormat::YUYV,
                ] {
                    let req = nokhwa::utils::RequestedFormat::new::<nokhwa::pixel_format::RgbAFormat>(
                        nokhwa::utils::RequestedFormatType::Closest(
                            nokhwa::utils::CameraFormat::new_from(self.width, self.height, fmt, 30),
                        ),
                    );
                    let mut camera = match nokhwa::Camera::new(
                        nokhwa::utils::CameraIndex::Index(self.device_index),
                        req,
                    ) {
                        Ok(c) => c,
                        Err(e) => {
                            most_err = Some(format!("open device {} failed: {e}", self.device_index));
                            continue;
                        }
                    };
                    if !camera.is_stream_open() {
                        if let Err(e) = camera.open_stream() {
                            most_err = Some(format!(
                                "open stream for device {} failed: {e}",
                                self.device_index
                            ));
                            continue;
                        }
                    }
                    opened = Some(camera);
                    break;
                }
                let camera = opened.ok_or_else(|| {
                    IoError::Other(most_err.unwrap_or_else(|| "no camera format available".into()))
                })?;
                cell.borrow_mut().insert(self.slot, camera);
            }

            let mut map = cell.borrow_mut();
            let camera = map.get_mut(&self.slot).unwrap();
            match camera.frame() {
                Ok(buf) => {
                    self.consecutive_errors = 0;
                    let mut w = buf.resolution().width_x;
                    let mut h = buf.resolution().height_y;
                    let rgba8 = if buf.source_frame_format() == nokhwa::utils::FrameFormat::MJPEG {
                        let img = image::load_from_memory_with_format(
                            buf.buffer(),
                            image::ImageFormat::Jpeg,
                        )
                        .map_err(|e| IoError::Other(format!("MJPEG decode: {e}")))?;
                        let rgba = img.to_rgba8();
                        w = rgba.width();
                        h = rgba.height();
                        rgba.into_raw()
                    } else {
                        buf.decode_image::<nokhwa::pixel_format::RgbAFormat>()
                            .map_err(|e| IoError::Other(format!("frame decode: {e}")))?
                            .into_raw()
                    };
                    Ok(Some(RawFrame {
                        width: w,
                        height: h,
                        rgba8,
                    }))
                }
                Err(nokhwa::NokhwaError::ReadFrameError(_)) => {
                    self.consecutive_errors += 1;
                    if self.consecutive_errors > 120 {
                        return Err(IoError::Other(
                            "camera closed or unresponsive after repeated read errors".into(),
                        ));
                    }
                    drop(map);
                    thread::sleep(Duration::from_millis(5));
                    Ok(None)
                }
                Err(e) => Err(IoError::Other(format!("camera frame error: {e}"))),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    struct FakeSource {
        queue: Arc<Mutex<VecDeque<RawFrame>>>,
        calls: Arc<AtomicUsize>,
        closed: Arc<AtomicUsize>,
    }

    impl FrameSource for FakeSource {
        fn next_frame(&mut self, timeout: Duration) -> Result<Option<RawFrame>, IoError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.closed.load(Ordering::SeqCst) != 0 {
                return Err(IoError::Other("fake camera closed".into()));
            }
            let next = self.queue.lock().unwrap().pop_front();
            match next {
                Some(f) => Ok(Some(f)),
                None => {
                    thread::sleep(Duration::from_millis(4).min(timeout));
                    Ok(None)
                }
            }
        }
    }

    fn solid(w: u32, h: u32, rgba: [u8; 4]) -> RawFrame {
        RawFrame {
            width: w,
            height: h,
            rgba8: rgba.to_vec().repeat((w * h) as usize),
        }
    }

    #[test]
    fn capture_stream_bounded_latest_wins_and_skips_older() {
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let calls = Arc::new(AtomicUsize::new(0));
        let closed = Arc::new(AtomicUsize::new(0));
        {
            let mut q = queue.lock().unwrap();
            for i in 0..8u8 {
                q.push_back(solid(4, 4, [i, 0, 0, 255]));
            }
        }
        let src = FakeSource {
            queue: queue.clone(),
            calls: calls.clone(),
            closed: closed.clone(),
        };
        let mut stream = CaptureStream::new(Box::new(src));

        // Producer pushes faster than consumer; wait until all 8 accepted.
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if stream.total_accepted() >= 8 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(stream.total_accepted(), 8);
        assert!(stream.queued_count() <= 2, "queue must stay bounded at 2");

        let (id, frame) = stream.try_latest().expect("latest frame available");
        assert_eq!(id, 8, "latest-wins skips older queued frames");
        assert_eq!(frame.rgba8[0], 7);
        assert_eq!(stream.try_latest(), None, "older frames were dropped");

        // Fresh frame gets monotonically increasing id.
        queue.lock().unwrap().push_back(solid(4, 4, [99, 0, 0, 255]));
        let deadline = Instant::now() + Duration::from_secs(2);
        while stream.total_accepted() < 9 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        let (id2, f2) = stream.try_latest().unwrap();
        assert_eq!(id2, 9);
        assert_eq!(f2.rgba8[0], 99);

        stream.shutdown();
        let c1 = calls.load(Ordering::SeqCst);
        thread::sleep(Duration::from_millis(50));
        let c2 = calls.load(Ordering::SeqCst);
        assert_eq!(c1, c2, "shutdown stops capture thread");
        // shutdown is idempotent.
        stream.shutdown();
    }

    #[test]
    fn capture_stream_reports_closed_on_source_error() {
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let calls = Arc::new(AtomicUsize::new(0));
        let closed = Arc::new(AtomicUsize::new(1));
        let src = FakeSource {
            queue,
            calls,
            closed: closed.clone(),
        };
        let mut stream = CaptureStream::new(Box::new(src));
        let deadline = Instant::now() + Duration::from_secs(2);
        while !stream.is_closed() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(stream.is_closed());
        assert!(stream.status_error().unwrap().contains("fake camera closed"));
        stream.shutdown();
    }
}
