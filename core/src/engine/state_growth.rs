//! Configurable capacity growth rules for sequence-indexed state buffers.
//!
//! Capacities grow geometrically from `start_cap` until a single increment
//! would exceed `max_step`, then grow linearly by `max_step` up to `max_cap`.

use core::ffi::c_int;

/// Default geometric growth multiplier when a policy sets `factor` below two.
const DEFAULT_GROWTH_FACTOR: c_int = 2;

/// Capacity growth parameters for one model family or buffer layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StateGrowthPolicy {
    /// Initial capacity allocated for a fresh state, in positions.
    pub start_cap: c_int,
    /// Multiplicative factor applied during geometric growth; values below 2 use 2.
    pub factor: c_int,
    /// Maximum positions added in one growth step; 0 leaves doubling uncapped.
    pub max_step: c_int,
    /// Rounding granularity for capacities above `start_cap`; values up to 1 disable alignment.
    pub align: c_int,
    /// Maximum permitted capacity, in positions; 0 leaves capacity uncapped.
    pub max_cap: c_int,
}

/// Rounds `value` up to the next multiple of `align`, clamped to `max_cap` when positive.
const fn align_up(mut value: i64, align: c_int, max_cap: c_int) -> i64 {
    if align <= 1 {
        return value;
    }
    let align64 = align as i64;
    let rem = value % align64;
    if rem != 0 {
        value += align64 - rem;
    }
    let max64 = max_cap as i64;
    if max_cap > 0 && value > max64 {
        value = max64;
    }
    value
}

impl StateGrowthPolicy {
    /// Returns the next capacity holding at least `needed` positions starting from `current`,
    /// or `None` when `needed` is negative or exceeds `max_cap`.
    pub const fn next_capacity(&self, current: c_int, needed: c_int) -> Option<c_int> {
        if needed < 0 {
            return None;
        }
        let max_cap = self.max_cap;
        if max_cap > 0 && needed > max_cap {
            return None;
        }
        let mut start = if self.start_cap > 0 {
            self.start_cap
        } else {
            1
        };
        if max_cap > 0 && start > max_cap {
            start = max_cap;
        }
        if current > 0 && needed <= current {
            return Some(current);
        }

        let mut cap = if current > 0 {
            current as i64
        } else {
            start as i64
        };
        let factor = if self.factor >= DEFAULT_GROWTH_FACTOR {
            self.factor
        } else {
            DEFAULT_GROWTH_FACTOR
        };
        let max_step = self.max_step as i64;
        let needed64 = needed as i64;
        let max_cap64 = max_cap as i64;
        let int_max64 = c_int::MAX as i64;

        while cap < needed64 {
            let mut inc = cap * (factor - 1) as i64;
            if max_step > 0 && inc > max_step {
                inc = max_step;
            }
            if inc < 1 {
                inc = 1;
            }
            let next = cap + inc;
            if max_cap > 0 && next >= max_cap64 {
                cap = max_cap64;
                break;
            }
            if next > int_max64 {
                return Some(if max_cap > 0 { max_cap } else { c_int::MAX });
            }
            cap = next;
        }

        if self.align > 1 && cap > start as i64 {
            cap = align_up(cap, self.align, max_cap);
        }
        if max_cap > 0 && cap > max_cap64 {
            cap = max_cap64;
        }
        Some(cap as c_int)
    }

    /// Builds a policy whose linear step fits within `max_step_bytes` for buffers taking
    /// `bytes_per_pos` bytes per position, floored at `min_step` and rounded down to `align`.
    pub fn for_bytes(
        start_cap: c_int,
        bytes_per_pos: usize,
        max_step_bytes: usize,
        min_step: c_int,
        align: c_int,
        max_cap: c_int,
    ) -> Self {
        let start = if start_cap > 0 { start_cap } else { 1 };
        let step = if max_step_bytes > 0 && bytes_per_pos > 0 {
            let mut raw = max_step_bytes / bytes_per_pos;
            if align > 1 {
                let unit = align as usize;
                raw = (raw / unit) * unit;
            }
            let floor_step = if min_step > 0 { min_step } else { start } as usize;
            raw.clamp(floor_step, c_int::MAX as usize) as c_int
        } else if min_step > 0 {
            min_step
        } else {
            0
        };
        Self {
            start_cap: start,
            factor: DEFAULT_GROWTH_FACTOR,
            max_step: step,
            align,
            max_cap,
        }
    }
}

/// Returns the next capacity holding at least `needed` positions, or `-1` on invalid input.
///
/// # Safety
/// `policy` must be null or point to a live, initialized `StateGrowthPolicy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn state_growth_next(
    policy: *const StateGrowthPolicy,
    current: c_int,
    needed: c_int,
) -> c_int {
    if policy.is_null() {
        return -1;
    }
    // SAFETY: Caller supplies a non-null, initialized `StateGrowthPolicy`.
    unsafe { (*policy).next_capacity(current, needed).unwrap_or(-1) }
}

/// Builds a byte-budgeted state growth policy with geometric doubling capped at a linear step.
#[unsafe(no_mangle)]
pub extern "C" fn state_growth_policy_for_bytes(
    start_cap: c_int,
    bytes_per_pos: usize,
    max_step_bytes: usize,
    min_step: c_int,
    align: c_int,
    max_cap: c_int,
) -> StateGrowthPolicy {
    StateGrowthPolicy::for_bytes(
        start_cap,
        bytes_per_pos,
        max_step_bytes,
        min_step,
        align,
        max_cap,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr;

    /// Bytes per token in BF16 for the 128 MiB linear-step test geometry.
    const BYTES_PER_TOKEN_BF16: usize = 32_768;
    /// Linear growth budget of 128 MiB yielding a 4096-token step at 32 KiB/token.
    const MAX_STEP_BYTES: usize = 128 << 20;
    /// Starting capacity in tokens for the standard test policy.
    const START_CAP: c_int = 256;
    /// Token alignment granularity for the standard test policy.
    const ALIGN_TOKENS: c_int = 256;
    /// Maximum context capacity in tokens for the standard test policy.
    const MAX_CTX: c_int = 131_072;

    #[test]
    fn byte_budgeted_geometric_then_linear_growth() {
        let p = state_growth_policy_for_bytes(
            START_CAP,
            BYTES_PER_TOKEN_BF16,
            MAX_STEP_BYTES,
            START_CAP,
            ALIGN_TOKENS,
            MAX_CTX,
        );
        assert_eq!(p.start_cap, START_CAP);
        assert_eq!(p.max_step, 4096);
        assert_eq!(p.align, ALIGN_TOKENS);
        assert_eq!(p.max_cap, MAX_CTX);

        // SAFETY: `&raw const p` points to a live stack policy.
        unsafe {
            assert_eq!(state_growth_next(&raw const p, 0, 1), 256);
            assert_eq!(state_growth_next(&raw const p, 256, 256), 256);
            assert_eq!(state_growth_next(&raw const p, 256, 257), 512);
            assert_eq!(state_growth_next(&raw const p, 2048, 2049), 4096);
            assert_eq!(state_growth_next(&raw const p, 4096, 4097), 8192);
            assert_eq!(state_growth_next(&raw const p, 8192, 8193), 12_288);
            assert_eq!(state_growth_next(&raw const p, 65_536, 65_537), 69_632);
            assert_eq!(state_growth_next(&raw const p, 0, 65_537), 69_632);
            assert_eq!(state_growth_next(&raw const p, 126_976, 131_000), 131_072);
            assert_eq!(state_growth_next(&raw const p, 131_072, 131_073), -1);
            assert_eq!(state_growth_next(&raw const p, 0, -1), -1);
            assert_eq!(state_growth_next(ptr::null(), 0, 1), -1);
        }
    }

    #[test]
    fn uncapped_doubling_and_small_context_clamping() {
        let uncapped = StateGrowthPolicy {
            start_cap: 256,
            factor: 2,
            max_step: 0,
            align: 0,
            max_cap: 0,
        };
        assert_eq!(uncapped.next_capacity(65_536, 65_537), Some(131_072));

        let small_ctx = StateGrowthPolicy {
            start_cap: 16_384,
            factor: 2,
            max_step: 32_768,
            align: 0,
            max_cap: 4096,
        };
        assert_eq!(small_ctx.next_capacity(0, 1), Some(4096));
    }

    #[test]
    fn edge_cases_handle_zero_budgets_and_int_max() {
        let fallback = state_growth_policy_for_bytes(0, 0, 0, 512, 64, 0);
        assert_eq!(fallback.start_cap, 1);
        assert_eq!(fallback.max_step, 512);

        let huge = StateGrowthPolicy {
            start_cap: 1 << 30,
            factor: 2,
            max_step: 0,
            align: 0,
            max_cap: 0,
        };
        assert_eq!(huge.next_capacity(1 << 30, (1 << 30) + 1), Some(c_int::MAX));
    }
}
