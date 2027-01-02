//! Editor-facing layer previews for nodes that expose masks/overlays.
//!
//! A preview layer is a view-only texture (never a graph output): tracking
//! nodes show their landmarks on black, matte shows mask layers over black.
//! The editor lists these layers under the node params and renders the chosen
//! one into a thumbnail.

/// How the editor composes one preview layer onto black.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewLayerMode {
    /// RGB image shown as-is (alpha ignored) over black.
    RgbOverBlack,
    /// Single-channel mask (R8) shown as white on black (`textureSample().r`).
    Mask,
    /// RGBA image alpha-composited over black (`rgb * a`).
    AlphaOverBlack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreviewLayer {
    /// Layer id accepted by `GraphRuntime::request_preview_layer`.
    pub id: &'static str,
    /// Human label shown in the editor dropdown.
    pub label: &'static str,
    /// How the editor renders the returned texture.
    pub mode: PreviewLayerMode,
}

pub const HAND_TRACKING_LAYERS: &[PreviewLayer] = &[PreviewLayer {
    id: "tracks",
    label: "Tracks (on black)",
    mode: PreviewLayerMode::RgbOverBlack,
}];

pub const MATTE_LAYERS: &[PreviewLayer] = &[
    PreviewLayer {
        id: "matte",
        label: "Matte",
        mode: PreviewLayerMode::Mask,
    },
    PreviewLayer {
        id: "gate",
        label: "Gate",
        mode: PreviewLayerMode::Mask,
    },
    PreviewLayer {
        id: "foreground",
        label: "Foreground",
        mode: PreviewLayerMode::AlphaOverBlack,
    },
    PreviewLayer {
        id: "source",
        label: "Source",
        mode: PreviewLayerMode::RgbOverBlack,
    },
];

/// Preview layers for a node kind, in dropdown order. Empty for nodes without
/// layer previews.
pub fn layers_for_kind(kind: &str) -> &'static [PreviewLayer] {
    match kind {
        "core.hand_tracking" => HAND_TRACKING_LAYERS,
        "core.matte" => MATTE_LAYERS,
        _ => &[],
    }
}

/// Label for one layer id, if the kind exposes it.
pub fn layer_for_kind(kind: &str, id: &str) -> Option<&'static PreviewLayer> {
    layers_for_kind(kind).iter().find(|l| l.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracking_and_matte_expose_expected_layers() {
        let hand = layers_for_kind("core.hand_tracking");
        assert_eq!(hand.len(), 1);
        assert_eq!(hand[0].id, "tracks");
        assert_eq!(hand[0].mode, PreviewLayerMode::RgbOverBlack);

        let matte = layers_for_kind("core.matte");
        let ids: Vec<&str> = matte.iter().map(|l| l.id).collect();
        assert_eq!(ids, vec!["matte", "gate", "foreground", "source"]);
        assert_eq!(
            layer_for_kind("core.matte", "gate").map(|l| l.mode),
            Some(PreviewLayerMode::Mask)
        );
        assert_eq!(
            layer_for_kind("core.matte", "foreground").map(|l| l.mode),
            Some(PreviewLayerMode::AlphaOverBlack)
        );
        assert!(layers_for_kind("core.color").is_empty());
        assert!(layer_for_kind("core.hand_tracking", "missing").is_none());
    }
}
