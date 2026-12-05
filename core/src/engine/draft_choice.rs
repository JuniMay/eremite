//! Adaptive draft-count selection for speculative verification passes.
//!
//! Picks the draft count with the highest expected tokens per second.
//! Expected tokens equal one plus the cumulative rate at which drafts `1..=j`
//! were all kept, for each `j` up to the candidate count. Each count is
//! measured `DRAFT_CHOICE_WARM` times in descending rounds before selection
//! starts, and every `DRAFT_CHOICE_EXPLORE`-th chosen pass probes a neighbor
//! count so measurements track changing text.

use core::ffi::{c_double, c_int};
use core::ptr;

use crate::bytes::{DraftCount, MAX_DRAFT_CEILING, MaxDrafts};

/// Maximum number of drafts considered for one verification pass.
pub const DRAFT_CHOICE_MAX: usize = MAX_DRAFT_CEILING as usize;
/// Number of indexed entries in measurement arrays (`0..=DRAFT_CHOICE_MAX`).
pub const DRAFT_CHOICE_SLOTS: usize = DRAFT_CHOICE_MAX + 1;
/// Measurements collected per count before throughput selection starts.
pub const DRAFT_CHOICE_WARM: c_int = 3;
/// Interval in chosen passes between neighbor exploration probes.
pub const DRAFT_CHOICE_EXPLORE: c_int = 8;
/// Maximum observation weight retained by each running average.
pub const DRAFT_CHOICE_MEMORY: c_int = 8;

/// Running pass measurements used to choose verification draft counts.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DraftChoice {
    /// Rate at which drafts 1 through `j` were all kept, indexed by `j` from 1.
    pub kept: [c_double; DRAFT_CHOICE_SLOTS],
    /// Measured duration in seconds of a pass running `k` drafts.
    pub seconds: [c_double; DRAFT_CHOICE_SLOTS],
    /// Observation counts behind each kept rate, capped at `DRAFT_CHOICE_MEMORY`.
    pub kept_n: [c_int; DRAFT_CHOICE_SLOTS],
    /// Observation counts behind each pass duration, capped at `DRAFT_CHOICE_MEMORY`.
    pub seconds_n: [c_int; DRAFT_CHOICE_SLOTS],
    /// Number of post-warmup selections returned so far.
    pub passes: c_int,
}

/// Updates a running mean for the first `DRAFT_CHOICE_MEMORY` samples, then an
/// exponential moving average with that fixed weight.
fn update_running_mean(value: &mut f64, count: &mut c_int, sample: f64) {
    if *count < DRAFT_CHOICE_MEMORY {
        *count += 1;
    }
    *value += (sample - *value) / f64::from(*count);
}

impl DraftChoice {
    /// Creates an empty measurement state with zero recorded passes.
    pub const fn new() -> Self {
        Self {
            kept: [0.0; DRAFT_CHOICE_SLOTS],
            seconds: [0.0; DRAFT_CHOICE_SLOTS],
            kept_n: [0; DRAFT_CHOICE_SLOTS],
            seconds_n: [0; DRAFT_CHOICE_SLOTS],
            passes: 0,
        }
    }

    /// Clears all recorded measurements and resets the pass counter.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns the draft count for the next pass in `0..=most`, capped at `DRAFT_CHOICE_MAX`.
    pub fn next_count(&mut self, most: c_int) -> c_int {
        let limit = most.min(DRAFT_CHOICE_MAX as c_int);
        if limit <= 0 {
            return 0;
        }
        for round in 1..=DRAFT_CHOICE_WARM {
            for k in (0..=limit).rev() {
                if self.seconds_n[k as usize] < round {
                    return k;
                }
            }
        }
        let mut best: c_int = 0;
        let mut tokens = 1.0_f64;
        let mut best_rate = 1.0_f64 / self.seconds[0];
        for k in 1..=limit {
            let idx = k as usize;
            tokens += self.kept[idx];
            let candidate = tokens / self.seconds[idx];
            if candidate > best_rate {
                best = k;
                best_rate = candidate;
            }
        }
        self.passes += 1;
        if self.passes % DRAFT_CHOICE_EXPLORE != 0 {
            return best;
        }
        let step_up = (self.passes / DRAFT_CHOICE_EXPLORE) % 2 != 0;
        if step_up {
            if best < limit { best + 1 } else { best - 1 }
        } else if best > 0 {
            best - 1
        } else {
            best + 1
        }
    }

    /// Returns a bounded draft count for the next pass under a family ceiling.
    pub fn next_draft_count(&mut self, limit: MaxDrafts) -> DraftCount {
        let chosen = self.next_count(c_int::from(limit.get()));
        limit.clamp_count(chosen as u8)
    }

    /// Records that a pass with `count` drafts kept the first `kept` drafts in `seconds`.
    pub fn record_pass(&mut self, count: c_int, kept: c_int, seconds: c_double) {
        let max_count = DRAFT_CHOICE_MAX as c_int;
        if !(0..=max_count).contains(&count)
            || !(0..=count).contains(&kept)
            || seconds.is_nan()
            || seconds <= 0.0
        {
            return;
        }
        let count_idx = count as usize;
        update_running_mean(
            &mut self.seconds[count_idx],
            &mut self.seconds_n[count_idx],
            seconds,
        );
        for j in 1..=count_idx {
            let kept_all = if kept as usize >= j { 1.0 } else { 0.0 };
            update_running_mean(&mut self.kept[j], &mut self.kept_n[j], kept_all);
        }
    }
}

/// Initializes a draft choice state with no measurements.
///
/// # Safety
/// `choice` must be non-null, properly aligned, and writable for one `DraftChoice`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn draft_choice_init(choice: *mut DraftChoice) {
    // SAFETY: Caller supplies a valid writable destination, which may be uninitialized.
    unsafe { ptr::write(choice, DraftChoice::new()) };
}

/// Returns the draft count for the next verification pass in `0..=most`.
///
/// # Safety
/// `choice` must point to a live, initialized `DraftChoice`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn draft_choice_next_count(choice: *mut DraftChoice, most: c_int) -> c_int {
    // SAFETY: Caller supplies a live, exclusively accessed `DraftChoice`.
    unsafe { (*choice).next_count(most) }
}

/// Records one completed verification pass's draft count, kept prefix, and elapsed seconds.
///
/// # Safety
/// `choice` must point to a live, initialized `DraftChoice`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn draft_choice_record_pass(
    choice: *mut DraftChoice,
    count: c_int,
    kept: c_int,
    seconds: c_double,
) {
    // SAFETY: Caller supplies a live, exclusively accessed `DraftChoice`.
    unsafe { (*choice).record_pass(count, kept, seconds) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::MaybeUninit;

    #[test]
    fn warmup_selection_adaptation_and_exploration_match_policy() {
        let mut raw = MaybeUninit::<DraftChoice>::uninit();
        let c = raw.as_mut_ptr();
        // SAFETY: `raw` is stack-allocated and valid for writing one `DraftChoice`.
        unsafe {
            draft_choice_init(c);
            let total_warm = (4 * DRAFT_CHOICE_WARM) as usize;
            let mut order = [0 as c_int; 4 * DRAFT_CHOICE_WARM as usize];
            for slot in &mut order {
                let k = draft_choice_next_count(c, 3);
                *slot = k;
                draft_choice_record_pass(c, k, k, 0.04 + 0.01 * f64::from(k));
            }
            for (i, &k) in order.iter().enumerate().take(total_warm) {
                assert_eq!(k, 3 - (i as c_int) % 4);
            }
            assert_eq!(draft_choice_next_count(c, 3), 3);
            assert_eq!(draft_choice_next_count(c, 2), 2);

            for _ in 0..64 {
                draft_choice_record_pass(c, 3, 0, 0.07);
            }
            assert_eq!(draft_choice_next_count(c, 3), 0);
            assert!((*c).kept[1] < 0.01);
            assert_eq!((*c).kept_n[1], DRAFT_CHOICE_MEMORY);

            draft_choice_init(c);
            for _ in 0..DRAFT_CHOICE_WARM {
                for k in 0..=3 {
                    draft_choice_record_pass(c, k, k, 0.04 + 0.01 * f64::from(k));
                }
            }
            let choices = 4 * DRAFT_CHOICE_EXPLORE;
            let mut explored = 0;
            for _ in 0..choices {
                if draft_choice_next_count(c, 3) != 3 {
                    explored += 1;
                }
            }
            assert_eq!(explored, choices / DRAFT_CHOICE_EXPLORE);
        }
    }

    #[test]
    fn invalid_feedback_and_zero_room_are_handled() {
        let mut choice = DraftChoice::new();
        choice.record_pass(2, 3, 0.05);
        choice.record_pass(16, 0, 0.05);
        choice.record_pass(-1, 0, 0.05);
        choice.record_pass(1, -1, 0.05);
        choice.record_pass(1, 0, 0.0);
        choice.record_pass(1, 0, -0.1);
        choice.record_pass(1, 0, f64::NAN);
        assert_eq!(choice.seconds_n[1], 0);
        assert_eq!(choice.seconds_n[2], 0);
        assert_eq!(choice.kept_n[1], 0);
        assert_eq!(choice.next_count(0), 0);
        assert_eq!(choice.next_count(-5), 0);
        assert_eq!(choice.next_draft_count(MaxDrafts::NONE).get(), 0);
    }

    #[test]
    fn exploration_alternates_above_and_below_interior_best() {
        let mut choice = DraftChoice::new();
        for _ in 0..DRAFT_CHOICE_WARM {
            choice.record_pass(0, 0, 0.10);
            choice.record_pass(1, 1, 0.05);
            choice.record_pass(2, 1, 0.20);
        }
        let mut probes = Vec::new();
        for step in 1..=(2 * DRAFT_CHOICE_EXPLORE) {
            let pick = choice.next_count(2);
            if step % DRAFT_CHOICE_EXPLORE == 0 {
                probes.push(pick);
            } else {
                assert_eq!(pick, 1);
            }
        }
        assert_eq!(probes, [2, 0]);
    }
}
