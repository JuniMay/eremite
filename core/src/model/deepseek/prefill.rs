//! Causal dependency plan for pruned DeepSeek decoder prefills.

use core::ffi::c_int;
use core::ops::Range;

use super::types::{AHEAD, BULK_ROWS, MB, SUB_KEEP};

/// Rows of a prompt chunk executed by the decoder layers during a pruned prefill.
///
/// The decoder executes `[prefix_begin, prefix_end)` around a saved prefix end
/// and `[tail_begin, count)` through the end of the chunk.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PrefillPrune {
    /// First chunk-relative row kept for the saved prefix region.
    pub prefix_begin: c_int,
    /// Exclusive chunk-relative end row kept for the saved prefix region.
    pub prefix_end: c_int,
    /// First chunk-relative row kept for the trailing suffix region.
    pub tail_begin: c_int,
    /// Total number of kept rows in both regions combined.
    pub kept: c_int,
    /// Number of kept rows in `[tail_begin, count)`.
    pub suffix_rows: c_int,
}

impl PrefillPrune {
    /// Returns the smallest contiguous feed-forward batch supplying the next layer.
    /// Final logits use only the last prompt row. Attention still updates the full window.
    pub(super) fn output_rows(
        self,
        batch: Range<c_int>,
        first: c_int,
        last: Option<c_int>,
    ) -> Range<c_int> {
        if let Some(row) = last {
            return if batch.contains(&row) {
                row..row + 1
            } else {
                0..0
            };
        }
        let [prefix, tail] = self.in_batch(batch.clone(), first);
        let begin = if prefix.is_empty() {
            tail.start
        } else {
            prefix.start
        };
        let end = if tail.is_empty() {
            prefix.end
        } else {
            tail.end
        };
        if end <= begin {
            return 0..0;
        }
        batch.start + begin..batch.start + end
    }

    /// Returns the next layer's live prefix and tail relative to this batch.
    pub(super) fn in_batch(self, batch: Range<c_int>, first: c_int) -> [Range<c_int>; 2] {
        let local = |p: c_int| p.max(first).clamp(batch.start, batch.end) - batch.start;
        [
            local(self.prefix_begin)..local(self.prefix_end),
            local(self.tail_begin)..batch.end - batch.start,
        ]
    }
}

/// The next layer's expert reads for one prompt batch.
pub(super) enum PromptAhead {
    /// No later row in this batch needs experts.
    None,
    /// A dense prompt reads every expert without predicting routes.
    All,
    /// The number of predictions per live row and the two batch-relative regions.
    Predict(c_int, [Range<c_int>; 2]),
}

impl PromptAhead {
    /// Selects the same rows for prediction and for consuming the results.
    pub(super) fn new(next: PrefillPrune, batch: Range<c_int>, first: c_int, approx: bool) -> Self {
        let rows = next.in_batch(batch, first);
        if rows.iter().all(Range::is_empty) {
            Self::None
        } else if !approx && next.kept > BULK_ROWS && next.kept <= MB {
            // Only a single dense batch has no second chance to forecast.
            Self::All
        } else {
            // Limit speculative reads to the strongest ranks. Every selected
            // expert missing at the next layer is still loaded on demand.
            Self::Predict(if approx { SUB_KEEP } else { AHEAD }, rows)
        }
    }
}

/// Parameters defining one chunk's causal prefill pruning window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PruneParams {
    /// First global token position in the chunk.
    pub start: c_int,
    /// Number of token rows in the chunk.
    pub count: c_int,
    /// Exclusive global end position of the full prompt.
    pub end: c_int,
    /// Exclusive global end position of the saved prefix, or `-1` when absent.
    pub prefix: c_int,
    /// Remaining decoder layers after the current layer.
    pub stages: c_int,
    /// Sliding attention window size in tokens.
    pub window: c_int,
    /// Rewind margin retained beyond the sliding window.
    pub rewind: c_int,
    /// Batch alignment block size in rows.
    pub block: c_int,
}

/// Computes the block-aligned decoder rows kept for a prompt chunk described by `p`.
///
/// The last layer needs its window and rewind keys. Each later layer
/// adds `window - 1` earlier inputs to this layer's requirements. Round
/// both ends out to whole matrix tiles for the prompt and the saved prefix.
pub const fn prefill_prune_plan(p: PruneParams) -> PrefillPrune {
    if p.count <= 0 {
        return PrefillPrune {
            prefix_begin: 0,
            prefix_end: 0,
            tail_begin: 0,
            kept: 0,
            suffix_rows: 0,
        };
    }
    if p.stages < 0 || p.window < 1 || p.rewind < 0 || p.block < 1 {
        return PrefillPrune {
            prefix_begin: 0,
            prefix_end: 0,
            tail_begin: 0,
            kept: p.count,
            suffix_rows: p.count,
        };
    }
    let block = p.block as i64;
    let count = p.count as i64;
    let halo = p.window as i64 + p.rewind as i64 + p.stages as i64 * (p.window as i64 - 1);
    let tail = p.end as i64 - halo - p.start as i64;
    let saved = p.prefix as i64 - p.start as i64;
    let before = saved - halo;

    let mut first = if tail <= 0 {
        0
    } else if tail >= count {
        p.count
    } else {
        (tail / block * block) as c_int
    };

    let mut last = if p.prefix < 0 || saved <= 0 {
        0
    } else if saved >= count {
        p.count
    } else {
        ((saved + block - 1) / block * block) as c_int
    };
    if last > p.count {
        last = p.count;
    }

    let mut begin = if last == 0 || before <= 0 {
        0
    } else if before >= count {
        p.count
    } else {
        (before / block * block) as c_int
    };
    if begin == last {
        begin = 0;
        last = 0;
    }
    if last != 0 && last >= first {
        if begin < first {
            first = begin;
        }
        begin = 0;
        last = 0;
    }

    PrefillPrune {
        prefix_begin: begin,
        prefix_end: last,
        tail_begin: first,
        kept: last - begin + p.count - first,
        suffix_rows: p.count - first,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prompt read limits apply only to predicted experts on live rows.
    #[test]
    fn prompt_predictions_respect_live_rows() {
        let plan = PrefillPrune {
            kept: 2,
            tail_begin: 2,
            suffix_rows: 2,
            ..PrefillPrune::default()
        };
        assert!(matches!(
            PromptAhead::new(plan, 0..2, 0, false),
            PromptAhead::None
        ));
        for (approx, expected) in [(false, AHEAD), (true, SUB_KEEP)] {
            let PromptAhead::Predict(width, rows) = PromptAhead::new(plan, 0..4, 0, approx) else {
                panic!("live rows need a forecast");
            };
            assert_eq!(width, expected);
            assert_eq!(rows, [0..0, 2..4]);
        }
        let multiple = PrefillPrune {
            kept: MB + 1,
            ..plan
        };
        assert!(matches!(
            PromptAhead::new(multiple, 0..4, 0, false),
            PromptAhead::Predict(AHEAD, _)
        ));
        let dense = PrefillPrune {
            kept: BULK_ROWS + 1,
            ..plan
        };
        assert!(matches!(
            PromptAhead::new(dense, 0..4, 0, false),
            PromptAhead::All
        ));
    }

    /// Read-ahead covers only live rows, including disjoint prefix and suffix batches.
    #[test]
    fn prediction_intersections_follow_pruning_and_replay() {
        let plan = PrefillPrune {
            prefix_begin: 2,
            prefix_end: 5,
            tail_begin: 9,
            kept: 6,
            suffix_rows: 3,
        };
        for first in 0..=12 {
            for begin in 0..12 {
                for end in begin + 1..=12 {
                    let predicted = plan.in_batch(begin..end, first).into_iter().flatten();
                    let expected = (begin..end)
                        .filter(|&r| r >= first && ((2..5).contains(&r) || r >= 9))
                        .map(|r| r - begin);
                    assert!(predicted.eq(expected));
                    let live = plan.output_rows(begin..end, first, None);
                    for r in plan.in_batch(begin..end, first).into_iter().flatten() {
                        assert!(live.contains(&(r + begin)));
                    }
                    let output = plan.output_rows(begin..end, first, Some(11));
                    assert!(output.eq((begin..end).filter(|&r| r == 11)));
                }
            }
        }
    }

    /// An early batch has no output after its window keys are stored.
    #[test]
    fn output_trims_alignment_rows_and_skips_dead_batches() {
        let plan = PrefillPrune {
            tail_begin: 12,
            kept: 4,
            suffix_rows: 4,
            ..Default::default()
        };
        assert!(plan.output_rows(0..8, 0, None).is_empty());
        assert_eq!(plan.output_rows(8..16, 0, None), 12..16);
        assert_eq!(plan.output_rows(8..16, 14, None), 14..16);
        assert_eq!(plan.output_rows(8..16, 0, Some(15)), 15..16);
    }

    /// Only later layers extend the window needed at the prefix and prompt ends.
    #[test]
    fn final_layer_keeps_one_window_plus_rewind() {
        // Separate the two regions and remove matrix tile padding.
        let p = PruneParams {
            start: 0,
            count: 64,
            end: 64,
            prefix: 32,
            stages: 0,
            window: 8,
            rewind: 2,
            block: 1,
        };
        let ring = p.window + p.rewind;
        for stages in 0..=2 {
            let plan = prefill_prune_plan(PruneParams { stages, ..p });
            let needed = ring + stages * (p.window - 1);
            assert_eq!(plan.suffix_rows, needed);
            assert_eq!(plan.prefix_begin, p.prefix - needed);
            assert_eq!(plan.prefix_end, p.prefix);
            assert_eq!(plan.kept, 2 * needed);
        }
    }

    /// Maximum simulated layers plus input row slot (`0..=5`).
    const MAX_GRAPH_LAYERS: usize = 6;
    /// Maximum simulated token positions in one exhaustive causal graph case.
    const MAX_GRAPH_POS: usize = 256;

    /// Verifies causal dependencies and block alignment across exhaustive graph shapes.
    #[test]
    fn prefill_prune_preserves_causal_dependencies() {
        let mut cases = 0u64;
        let mut pruned = 0u64;
        let mut malformed = 0u64;
        let mut broken = 0u64;

        for schedule in 0..2 {
            for layers in 1..=5 {
                for window in 1..=8 {
                    for rewind in 0..=3 {
                        for block in [1, 2, 4] {
                            for chunks in [1, 3] {
                                for start in [0, 9] {
                                    for n in (1..=127).step_by(7) {
                                        for which in 0..3 {
                                            let end = start + n;
                                            let prefix = if which != 0 {
                                                start + n * which / 3
                                            } else {
                                                -1
                                            };
                                            let chunk = block * chunks;
                                            let mut kept = 0;
                                            let mut output =
                                                [[0u8; MAX_GRAPH_POS]; MAX_GRAPH_LAYERS];
                                            let mut key = [[0u8; MAX_GRAPH_POS]; MAX_GRAPH_LAYERS];
                                            let mut run = [[0u8; MAX_GRAPH_POS]; MAX_GRAPH_LAYERS];
                                            output[0].fill(1);

                                            for l in 1..=layers {
                                                let mut p = start;
                                                while p < end {
                                                    let size = (end - p).min(chunk);
                                                    let stages = if schedule != 0 {
                                                        layers - l
                                                    } else {
                                                        layers
                                                    };
                                                    let plan = prefill_prune_plan(PruneParams {
                                                        start: p,
                                                        count: size,
                                                        end,
                                                        prefix,
                                                        stages,
                                                        window,
                                                        rewind,
                                                        block,
                                                    });
                                                    let bad = plan.prefix_begin < 0
                                                        || plan.prefix_begin > plan.prefix_end
                                                        || plan.prefix_end > plan.tail_begin
                                                        || plan.tail_begin > size
                                                        || plan.kept
                                                            != plan.prefix_end - plan.prefix_begin
                                                                + size
                                                                - plan.tail_begin
                                                        || (plan.prefix_begin != size
                                                            && plan.prefix_begin % block != 0)
                                                        || (plan.prefix_end != size
                                                            && plan.prefix_end % block != 0)
                                                        || (plan.tail_begin != size
                                                            && plan.tail_begin % block != 0);
                                                    if bad {
                                                        malformed += 1;
                                                    }
                                                    kept += plan.kept;
                                                    for r in 0..size {
                                                        let active = (r >= plan.prefix_begin
                                                            && r < plan.prefix_end)
                                                            || r >= plan.tail_begin;
                                                        run[l as usize][(p + r) as usize] =
                                                            u8::from(active);
                                                    }
                                                    p += chunk;
                                                }
                                            }

                                            for l in 1..=layers as usize {
                                                for p in 0..end as usize {
                                                    if (p as c_int) < start {
                                                        key[l][p] = 1;
                                                        output[l][p] = 1;
                                                        continue;
                                                    }
                                                    if run[l][p] == 0 {
                                                        continue;
                                                    }
                                                    key[l][p] = output[l - 1][p];
                                                    output[l][p] = output[l - 1][p];
                                                    let first =
                                                        (p as c_int - window + 1).max(0) as usize;
                                                    for &kval in &key[l][first..=p] {
                                                        output[l][p] &= kval;
                                                    }
                                                }
                                            }

                                            let mut valid =
                                                output[layers as usize][(end - 1) as usize];
                                            for l in 1..=layers as usize {
                                                let first = (end - window - rewind).max(0) as usize;
                                                for &kval in &key[l][first..end as usize] {
                                                    valid &= kval;
                                                }
                                                if prefix > start {
                                                    let pfirst =
                                                        (prefix - window - rewind).max(0) as usize;
                                                    for &kval in &key[l][pfirst..prefix as usize] {
                                                        valid &= kval;
                                                    }
                                                    valid &= output[l][(prefix - 1) as usize];
                                                }
                                            }
                                            if valid == 0 {
                                                broken += 1;
                                            }
                                            cases += 1;
                                            if kept < n * layers {
                                                pruned += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        assert!(cases > 0);
        assert_eq!(
            malformed, 0,
            "every plan's regions are ordered, aligned to blocks, and counted"
        );
        assert_eq!(
            broken, 0,
            "the final rows and saved prefix keep every dependency"
        );
        assert!(pruned > 0, "some graphs are pruned");

        let p1 = prefill_prune_plan(PruneParams {
            start: 0,
            count: 16_384,
            end: 16_384,
            prefix: 1024,
            stages: 19,
            window: 128,
            rewind: 15,
            block: 2048,
        });
        assert_eq!(p1.prefix_begin, 0);
        assert_eq!(p1.prefix_end, 2048);
        assert_eq!(p1.tail_begin, 12_288);
        assert_eq!(p1.kept, 6144);
        assert_eq!(p1.suffix_rows, 4096);

        let p2 = prefill_prune_plan(PruneParams {
            start: 0,
            count: 16_384,
            end: 16_384,
            prefix: 8192,
            stages: 19,
            window: 128,
            rewind: 15,
            block: 2048,
        });
        assert_eq!(p2.prefix_begin, 4096);
        assert_eq!(p2.prefix_end, 8192);
        assert_eq!(p2.tail_begin, 12_288);
        assert_eq!(p2.kept, 8192);
    }
}
