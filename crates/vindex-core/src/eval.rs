//! Benchmark metrics for video moment retrieval (VMR / temporal sentence
//! grounding). Pure math — no inference, no I/O — so it's unit-tested directly.
//!
//! The standard VMR metric is **R@n, IoU=m**: a query "hits" at `(n, m)` if any
//! of its top-`n` predicted `[start, end]` spans overlaps a ground-truth span
//! with temporal IoU ≥ `m`. We also report **mean top-1 IoU** (mIoU). This is
//! the metric used by Charades-STA, ActivityNet-Captions, TACoS and DiDeMo
//! (one ground-truth span per query); for benchmarks with multiple ground-truth
//! windows per query (e.g. QVHighlights) we take the best IoU against *any*
//! ground-truth span, which reduces to the standard rule in the single-span case.

use crate::types::TimeSpan;

/// Temporal intersection-over-union of two spans (0 when disjoint).
pub fn iou(a: TimeSpan, b: TimeSpan) -> f64 {
    let inter = (a.end.min(b.end) - a.start.max(b.start)).max(0.0);
    let union = a.duration() + b.duration() - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Best IoU achieved by any of the top-`n` predictions against any ground truth.
pub fn best_iou_at_n(preds: &[TimeSpan], gts: &[TimeSpan], n: usize) -> f64 {
    preds
        .iter()
        .take(n)
        .flat_map(|p| gts.iter().map(move |g| iou(*p, *g)))
        .fold(0.0, f64::max)
}

/// Which `(n, IoU=m)` cells to report.
#[derive(Debug, Clone)]
pub struct RecallConfig {
    /// Recall-at cutoffs (the `n` in R@n).
    pub ns: Vec<usize>,
    /// IoU thresholds (the `m` in IoU=m).
    pub thresholds: Vec<f64>,
}

impl Default for RecallConfig {
    fn default() -> Self {
        Self {
            ns: vec![1, 5],
            thresholds: vec![0.3, 0.5, 0.7],
        }
    }
}

/// Running tally of recall hits and top-1 IoU across queries.
#[derive(Debug)]
pub struct RecallTally {
    cfg: RecallConfig,
    /// `hit[ni][ti]` = number of queries hitting at `(ns[ni], thresholds[ti])`.
    hit: Vec<Vec<u64>>,
    miou_sum: f64,
    n_queries: u64,
}

impl RecallTally {
    pub fn new(cfg: RecallConfig) -> Self {
        let hit = vec![vec![0; cfg.thresholds.len()]; cfg.ns.len()];
        Self {
            cfg,
            hit,
            miou_sum: 0.0,
            n_queries: 0,
        }
    }

    /// Record one query's ranked predictions against its ground-truth span(s).
    pub fn add(&mut self, preds: &[TimeSpan], gts: &[TimeSpan]) {
        self.n_queries += 1;
        self.miou_sum += best_iou_at_n(preds, gts, 1);
        for (ni, &n) in self.cfg.ns.iter().enumerate() {
            let best = best_iou_at_n(preds, gts, n);
            for (ti, &m) in self.cfg.thresholds.iter().enumerate() {
                if best >= m {
                    self.hit[ni][ti] += 1;
                }
            }
        }
    }

    pub fn n_queries(&self) -> u64 {
        self.n_queries
    }

    /// Mean top-1 IoU over all recorded queries.
    pub fn miou(&self) -> f64 {
        if self.n_queries == 0 {
            0.0
        } else {
            self.miou_sum / self.n_queries as f64
        }
    }

    /// R@n,IoU=m as a fraction in `[0, 1]`. Returns 0 for unknown `(n, m)`.
    pub fn recall(&self, n: usize, m: f64) -> f64 {
        if self.n_queries == 0 {
            return 0.0;
        }
        let ni = self.cfg.ns.iter().position(|&x| x == n);
        let ti = self
            .cfg
            .thresholds
            .iter()
            .position(|&x| (x - m).abs() < 1e-9);
        match (ni, ti) {
            (Some(ni), Some(ti)) => self.hit[ni][ti] as f64 / self.n_queries as f64,
            _ => 0.0,
        }
    }

    /// Iterate `(n, m, recall)` over every configured cell, row-major by `n`.
    pub fn cells(&self) -> impl Iterator<Item = (usize, f64, f64)> + '_ {
        self.cfg.ns.iter().flat_map(move |&n| {
            self.cfg
                .thresholds
                .iter()
                .map(move |&m| (n, m, self.recall(n, m)))
        })
    }

    pub fn config(&self) -> &RecallConfig {
        &self.cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(s: f64, e: f64) -> TimeSpan {
        TimeSpan::new(s, e)
    }

    #[test]
    fn iou_basic() {
        // [0,10] vs [5,15]: inter=5, union=15 → 1/3
        assert!((iou(span(0.0, 10.0), span(5.0, 15.0)) - 1.0 / 3.0).abs() < 1e-9);
        // identical → 1
        assert!((iou(span(2.0, 6.0), span(2.0, 6.0)) - 1.0).abs() < 1e-9);
        // disjoint → 0
        assert_eq!(iou(span(0.0, 1.0), span(5.0, 6.0)), 0.0);
        // touching at a point → 0 (no overlap)
        assert_eq!(iou(span(0.0, 5.0), span(5.0, 10.0)), 0.0);
    }

    #[test]
    fn best_iou_respects_n_cutoff() {
        let gts = vec![span(10.0, 20.0)];
        // A bad top-1 and a perfect 2nd prediction.
        let preds = vec![span(0.0, 2.0), span(10.0, 20.0)];
        assert_eq!(best_iou_at_n(&preds, &gts, 1), 0.0); // only the bad one counts
        assert_eq!(best_iou_at_n(&preds, &gts, 5), 1.0); // the perfect one is in top-5
    }

    #[test]
    fn best_iou_over_multiple_gts() {
        // QVHighlights-style: prediction matches the second of two gt windows.
        let preds = vec![span(30.0, 40.0)];
        let gts = vec![span(0.0, 5.0), span(30.0, 40.0)];
        assert_eq!(best_iou_at_n(&preds, &gts, 1), 1.0);
    }

    #[test]
    fn tally_counts_recall_and_miou() {
        let cfg = RecallConfig {
            ns: vec![1, 5],
            thresholds: vec![0.5, 0.7],
        };
        let mut t = RecallTally::new(cfg);

        // Query A: top-1 perfect → hits every cell, IoU 1.0.
        t.add(&[span(0.0, 10.0)], &[span(0.0, 10.0)]);
        // Query B: top-1 IoU=0.5 (hits 0.5, misses 0.7); a perfect span at rank 3
        // → R@5 hits both thresholds, R@1 only 0.5.
        // [0,10] vs [5,15] = IoU 1/3, not 0.5; use [0,10] vs [0,5]=1/2.
        t.add(
            &[span(0.0, 5.0), span(99.0, 100.0), span(0.0, 10.0)],
            &[span(0.0, 10.0)],
        );

        assert_eq!(t.n_queries(), 2);
        // R@1,IoU=0.5: A hits (1.0≥.5), B hits (0.5≥.5) → 2/2
        assert!((t.recall(1, 0.5) - 1.0).abs() < 1e-9);
        // R@1,IoU=0.7: A hits, B misses (0.5<0.7) → 1/2
        assert!((t.recall(1, 0.7) - 0.5).abs() < 1e-9);
        // R@5,IoU=0.7: A hits, B hits (perfect span at rank 3) → 2/2
        assert!((t.recall(5, 0.7) - 1.0).abs() < 1e-9);
        // mIoU = (1.0 + 0.5) / 2
        assert!((t.miou() - 0.75).abs() < 1e-9);
        // Unknown cell → 0
        assert_eq!(t.recall(10, 0.9), 0.0);
    }
}
