//! Hand topology and landmark helpers shared by tracking nodes.

use crate::graph::value::{Landmark, SubjectKind, TrackedSubject};

pub const HAND_LANDMARK_COUNT: usize = 21;

/// MediaPipe hand connections (21 bones).
pub const HAND_CONNECTIONS: [(usize, usize); 21] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4), // thumb
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8), // index
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12), // middle
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16), // ring
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20), // pinky
    (0, 17),  // palm edge
];

/// Finger-base landmarks averaged for the palm center.
pub const PALM_BASE_INDICES: [usize; 4] = [5, 9, 13, 17];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandLandmarkSpec {
    Index(usize),
    Palm,
}

/// Resolves a landmark name or numeric index (0..=20).
pub fn parse_hand_landmark(raw: &str) -> Option<HandLandmarkSpec> {
    let s = raw.trim();
    let named = match s {
        "wrist" => Some(0),
        "thumb_tip" => Some(4),
        "index_tip" => Some(8),
        "middle_tip" => Some(12),
        "ring_tip" => Some(16),
        "pinky_tip" => Some(20),
        _ => None,
    };
    if let Some(i) = named {
        return Some(HandLandmarkSpec::Index(i));
    }
    if s.eq_ignore_ascii_case("palm") {
        return Some(HandLandmarkSpec::Palm);
    }
    s.parse::<usize>()
        .ok()
        .filter(|i| *i < HAND_LANDMARK_COUNT)
        .map(HandLandmarkSpec::Index)
}

pub fn hand_landmark_name(index: usize) -> Option<&'static str> {
    match index {
        0 => Some("wrist"),
        4 => Some("thumb_tip"),
        8 => Some("index_tip"),
        12 => Some("middle_tip"),
        16 => Some("ring_tip"),
        20 => Some("pinky_tip"),
        _ => None,
    }
}

/// Mean of the four finger-base landmarks; `None` if the hand is malformed.
pub fn palm_center(landmarks: &[Landmark]) -> Option<Landmark> {
    if landmarks.len() < HAND_LANDMARK_COUNT {
        return None;
    }
    let mut x = 0.0;
    let mut y = 0.0;
    let mut z = 0.0;
    for &i in &PALM_BASE_INDICES {
        x += landmarks[i].x;
        y += landmarks[i].y;
        z += landmarks[i].z;
    }
    let n = PALM_BASE_INDICES.len() as f32;
    Some(Landmark {
        x: x / n,
        y: y / n,
        z: z / n,
        visibility: None,
    })
}

/// Resolves a landmark spec against a hand subject.
pub fn resolve_hand_landmark(hand: &TrackedSubject, spec: HandLandmarkSpec) -> Option<Landmark> {
    if hand.kind != SubjectKind::Hand {
        return None;
    }
    match spec {
        HandLandmarkSpec::Index(i) => hand.landmarks.get(i).copied(),
        HandLandmarkSpec::Palm => palm_center(&hand.landmarks),
    }
}

/// Hand subjects ordered by confidence descending (stable).
pub fn sorted_hands(tracks: &crate::graph::value::Tracks) -> Vec<&TrackedSubject> {
    let mut hands: Vec<&TrackedSubject> = tracks
        .subjects
        .iter()
        .filter(|s| s.kind == SubjectKind::Hand)
        .collect();
    hands.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hands
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lm(x: f32, y: f32) -> Landmark {
        Landmark {
            x,
            y,
            z: 0.0,
            visibility: None,
        }
    }

    #[test]
    fn landmark_names_and_indices_resolve() {
        assert_eq!(parse_hand_landmark("wrist"), Some(HandLandmarkSpec::Index(0)));
        assert_eq!(
            parse_hand_landmark("index_tip"),
            Some(HandLandmarkSpec::Index(8))
        );
        assert_eq!(parse_hand_landmark(" pinky_tip "), Some(HandLandmarkSpec::Index(20)));
        assert_eq!(parse_hand_landmark("palm"), Some(HandLandmarkSpec::Palm));
        assert_eq!(parse_hand_landmark("12"), Some(HandLandmarkSpec::Index(12)));
        assert_eq!(parse_hand_landmark("21"), None);
        assert_eq!(parse_hand_landmark("nose"), None);
        assert_eq!(hand_landmark_name(8), Some("index_tip"));
        assert_eq!(hand_landmark_name(3), None);
    }

    #[test]
    fn palm_center_averages_finger_bases() {
        let mut landmarks = vec![lm(0.0, 0.0); 21];
        landmarks[5] = lm(0.2, 0.4);
        landmarks[9] = lm(0.4, 0.4);
        landmarks[13] = lm(0.6, 0.4);
        landmarks[17] = lm(0.8, 0.4);
        let p = palm_center(&landmarks).unwrap();
        assert!((p.x - 0.5).abs() < 1e-6);
        assert!((p.y - 0.4).abs() < 1e-6);
        assert!(palm_center(&landmarks[..20]).is_none());
    }
}
