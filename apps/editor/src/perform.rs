#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentationTarget {
    OffscreenViewer,
    SwapchainDirect,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct PerformState {
    active: bool,
}

impl PerformState {
    pub fn new() -> Self {
        Self { active: false }
    }

    pub fn active(&self) -> bool {
        self.active
    }

    pub fn wants_ui(&self) -> bool {
        !self.active
    }

    pub fn target(&self) -> PresentationTarget {
        if self.active {
            PresentationTarget::SwapchainDirect
        } else {
            PresentationTarget::OffscreenViewer
        }
    }

    pub fn enter(&mut self) {
        self.active = true;
    }

    pub fn exit(&mut self) {
        self.active = false;
    }

    pub fn toggle(&mut self) {
        self.active = !self.active;
    }
}

pub const RELOAD_INTERVAL_SEC: f64 = 0.5;

pub struct HotReloadState {
    last_poll_sec: Option<f64>,
    errors: Vec<String>,
}

impl Default for HotReloadState {
    fn default() -> Self {
        Self::new()
    }
}

impl HotReloadState {
    pub fn new() -> Self {
        Self {
            last_poll_sec: None,
            errors: Vec::new(),
        }
    }

    pub fn due(&mut self, now_sec: f64) -> bool {
        if now_sec < 0.0 {
            return false;
        }
        match self.last_poll_sec {
            Some(last) if now_sec - last < RELOAD_INTERVAL_SEC => false,
            _ => {
                self.last_poll_sec = Some(now_sec);
                true
            }
        }
    }

    pub fn record(&mut self, errors: Vec<String>) {
        self.errors = errors;
    }

    pub fn errors(&self) -> &[String] {
        &self.errors
    }
}

/// Log lines and toast produced when the hot-reload error set changes.
/// Returns (new log lines, optional toast text); empty when unchanged.
pub fn reload_error_change(prev: &[String], errs: &[String]) -> (Vec<String>, Option<String>) {
    if prev == errs {
        return (Vec::new(), None);
    }
    if errs.is_empty() {
        return (vec!["shader reload: ok".into()], None);
    }
    let lines = errs
        .iter()
        .map(|e| format!("shader reload error: {e}"))
        .collect();
    (lines, errs.first().map(|e| format!("shader reload error: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perform_state_toggles_and_chooses_target() {
        let mut p = PerformState::new();
        assert!(!p.active());
        assert_eq!(p.target(), PresentationTarget::OffscreenViewer);
        assert!(p.wants_ui());

        p.toggle();
        assert!(p.active());
        assert_eq!(p.target(), PresentationTarget::SwapchainDirect);
        assert!(!p.wants_ui());

        p.exit();
        assert!(!p.active());
        assert_eq!(p.target(), PresentationTarget::OffscreenViewer);

        p.enter();
        assert!(p.active());
        p.toggle();
        assert!(!p.active());
    }

    #[test]
    fn hot_reload_polls_at_most_once_per_500ms() {
        let mut h = HotReloadState::new();
        assert!(h.due(0.0));
        assert!(!h.due(0.1));
        assert!(!h.due(0.49));
        assert!(h.due(0.5));
        assert!(!h.due(0.7));
        assert!(h.due(1.0));
    }

    #[test]
    fn reload_error_change_logs_only_on_change() {
        let prev = vec!["color.wgsl: bad".to_string()];
        let (lines, toast) = reload_error_change(&prev, &prev);
        assert!(lines.is_empty() && toast.is_none());
        let next = vec!["color.wgsl: worse".to_string()];
        let (lines, toast) = reload_error_change(&prev, &next);
        assert_eq!(lines, vec!["shader reload error: color.wgsl: worse".to_string()]);
        assert_eq!(toast.unwrap(), "shader reload error: color.wgsl: worse");
        let (lines, toast) = reload_error_change(&next, &[]);
        assert_eq!(lines, vec!["shader reload: ok".to_string()]);
        assert!(toast.is_none());
    }

    #[test]
    fn hot_reload_errors_retained_until_success() {
        let mut h = HotReloadState::new();
        assert!(h.errors().is_empty());
        h.record(vec!["color.wgsl: syntax error".into()]);
        assert_eq!(h.errors(), &["color.wgsl: syntax error".to_string()]);
        h.record(vec!["color.wgsl: still broken".into()]);
        assert_eq!(h.errors(), &["color.wgsl: still broken".to_string()]);
        h.record(vec![]);
        assert!(h.errors().is_empty());
    }
}
