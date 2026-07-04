//! Shared value types used across the index, fusion, and search layers.

use serde::{Deserialize, Serialize};

/// A half-open time interval `[start, end)` in seconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TimeSpan {
    pub start: f64,
    pub end: f64,
}

impl TimeSpan {
    pub fn new(start: f64, end: f64) -> Self {
        Self { start, end }
    }

    pub fn duration(&self) -> f64 {
        self.end - self.start
    }

    pub fn center(&self) -> f64 {
        (self.start + self.end) / 2.0
    }

    /// True if the two spans share any time.
    pub fn overlaps(&self, other: &TimeSpan) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// The three independent signals we index and fuse over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    Video,
    Audio,
    Speech,
}

/// How much a single channel contributed to a result (in z-score units).
#[derive(Debug, Clone, Copy)]
pub struct ChannelScore {
    pub channel: Channel,
    pub z: f64,
    /// Effective fusion weight applied to this channel for this query, after the
    /// activation gate (`base_weight × confidence_multiplier`). ~0 means the
    /// channel was gated out as having no relevant signal for the query.
    pub weight: f64,
}

/// One search result: a time range plus why it matched.
#[derive(Debug, Clone)]
pub struct SearchHit {
    /// The matched range `[start, end]`.
    pub span: TimeSpan,
    /// A concrete seek timestamp within the range (center of the peak window).
    pub peak: f64,
    /// Fused (weighted z-score) score used for ranking.
    pub score: f64,
    /// Per-channel contributions at the peak window.
    pub attribution: Vec<ChannelScore>,
    /// Transcript text when the speech channel contributed.
    pub snippet: Option<String>,
}

/// Format seconds as `HH:MM:SS`.
pub fn format_timestamp(seconds: f64) -> String {
    let total = seconds.max(0.0) as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_and_geometry() {
        let a = TimeSpan::new(0.0, 4.0);
        let b = TimeSpan::new(2.0, 6.0);
        let c = TimeSpan::new(4.0, 8.0);
        assert!(a.overlaps(&b));
        assert!(!a.overlaps(&c)); // half-open: touching at 4.0 does not overlap
        assert_eq!(a.duration(), 4.0);
        assert_eq!(a.center(), 2.0);
    }

    #[test]
    fn timestamp_formatting() {
        assert_eq!(format_timestamp(0.0), "00:00:00");
        assert_eq!(format_timestamp(65.0), "00:01:05");
        assert_eq!(format_timestamp(3661.4), "01:01:01");
    }
}
