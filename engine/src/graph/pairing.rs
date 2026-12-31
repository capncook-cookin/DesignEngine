use std::time::{Duration, Instant};

pub const DEFAULT_STALL_TIMEOUT: Duration = Duration::from_millis(500);

#[derive(Default, Debug)]
pub struct PairingState<T, C = T> {
    in_flight: Option<(u64, T)>,
    pending: Option<(u64, T)>,
    completed: Option<(u64, C)>,
}

impl<T, C> PairingState<T, C> {
    pub fn new() -> Self {
        Self {
            in_flight: None,
            pending: None,
            completed: None,
        }
    }

    pub fn offer(&mut self, id: u64, value: T) -> bool {
        if self.in_flight.as_ref().is_some_and(|(k, _)| *k == id)
            || self.pending.as_ref().is_some_and(|(k, _)| *k == id)
            || self.completed.as_ref().is_some_and(|(k, _)| *k == id)
        {
            return false;
        }
        self.pending = Some((id, value));
        true
    }

    pub fn begin_job(&mut self) -> Option<u64> {
        if self.in_flight.is_none() {
            if let Some(p) = self.pending.take() {
                self.in_flight = Some(p);
            }
        }
        self.in_flight_id()
    }

    pub fn complete(&mut self, id: u64, matched: C) -> bool {
        if self.in_flight.as_ref().is_some_and(|(k, _)| *k == id) {
            self.in_flight = None;
            self.completed = Some((id, matched));
            true
        } else {
            false
        }
    }

    pub fn completed(&self) -> Option<(u64, &C)> {
        self.completed.as_ref().map(|(k, v)| (*k, v))
    }

    pub fn in_flight_value(&self) -> Option<&T> {
        self.in_flight.as_ref().map(|(_, v)| v)
    }

    pub fn abort_in_flight(&mut self) {
        self.in_flight = None;
    }

    pub fn in_flight_id(&self) -> Option<u64> {
        self.in_flight.as_ref().map(|(k, _)| *k)
    }

    pub fn pending_id(&self) -> Option<u64> {
        self.pending.as_ref().map(|(k, _)| *k)
    }

    /// Pinned sources (`in_flight` + `pending`); completed output is separate.
    pub fn pinned_len(&self) -> usize {
        usize::from(self.in_flight.is_some()) + usize::from(self.pending.is_some())
    }

    pub fn clear(&mut self) {
        self.in_flight = None;
        self.pending = None;
        self.completed = None;
    }
}

#[derive(Debug)]
pub struct StallDetector {
    timeout: Duration,
    last_frame_at: Option<Instant>,
}

impl Default for StallDetector {
    fn default() -> Self {
        Self::new(DEFAULT_STALL_TIMEOUT)
    }
}

impl StallDetector {
    pub fn new(timeout: Duration) -> Self {
        Self {
            timeout,
            last_frame_at: None,
        }
    }

    pub fn observe(&mut self, now: Instant) -> bool {
        let stalled = self
            .last_frame_at
            .map(|prev| now.saturating_duration_since(prev) > self.timeout)
            .unwrap_or(false);
        self.last_frame_at = Some(now);
        stalled
    }

    pub fn reset(&mut self) {
        self.last_frame_at = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn pairing_pins_in_flight_and_replaces_pending() {
        let mut p = PairingState::new();
        assert!(p.offer(1, "one"));
        assert_eq!(p.pending_id(), Some(1));
        assert_eq!(p.begin_job(), Some(1));
        assert_eq!(p.in_flight_id(), Some(1));
        assert_eq!(p.pending_id(), None);

        assert!(p.offer(2, "two"));
        assert!(p.offer(3, "three"));
        assert_eq!(p.pending_id(), Some(3));
        assert_eq!(p.pinned_len(), 2);
        assert!(!p.offer(3, "three-again"));
        assert!(!p.offer(1, "one-again"));

        assert!(p.complete(1, "matched-one"));
        assert_eq!(p.completed(), Some((1, &"matched-one")));
        assert_eq!(p.in_flight_id(), None);

        assert_eq!(p.begin_job(), Some(3));
        assert!(!p.complete(2, "stale-two"));
        assert_eq!(p.in_flight_id(), Some(3));

        p.clear();
        assert_eq!(p.pinned_len(), 0);
        assert_eq!(p.completed(), None);
        assert_eq!(p.in_flight_id(), None);
        assert_eq!(p.pending_id(), None);
    }

    #[test]
    fn in_flight_never_evicted_by_new_offers() {
        let mut p = PairingState::new();
        assert_eq!(p.begin_job(), None);
        p.offer(1, 1usize);
        p.begin_job();
        for id in 2..50 {
            p.offer(id, id as usize);
            assert_eq!(p.in_flight_id(), Some(1));
            assert!(p.pinned_len() <= 2);
        }
        assert_eq!(p.pending_id(), Some(49));
        assert!(p.complete(1, 100));
        assert!(!p.complete(25, 25));
        assert_eq!(p.completed(), Some((1, &100)));
        assert!(!p.offer(1, 101));
        assert_eq!(p.begin_job(), Some(49));
        assert_eq!(p.in_flight_id(), Some(49));
    }

    #[test]
    fn stall_detector_threshold_and_reset() {
        let mut d = StallDetector::default();
        let t0 = Instant::now();
        assert!(!d.observe(t0));
        assert!(!d.observe(t0 + Duration::from_millis(500)));
        assert!(!d.observe(t0 + Duration::from_millis(800)));
        assert!(d.observe(t0 + Duration::from_millis(1301)));
        // timer reset on each observation
        assert!(!d.observe(t0 + Duration::from_millis(1500)));
        assert!(d.observe(t0 + Duration::from_millis(2001)));

        d.reset();
        assert!(!d.observe(t0 + Duration::from_millis(5000)));
    }

    #[test]
    fn default_stall_timeout_is_500ms() {
        assert_eq!(DEFAULT_STALL_TIMEOUT, Duration::from_millis(500));
    }
}
