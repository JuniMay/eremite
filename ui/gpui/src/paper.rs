//! Size and sampling settings for the dial, chart grid and meter bars.
use super::*;
use crate::properties::{ConfigError, Properties};

/// Meter divisions for each chart family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeterSpec {
    /// Number of segments in a column.
    pub steps: usize,
    /// Columns in a level or dot plot.
    pub columns: usize,
    /// Rows in a dot plot.
    pub rows: usize,
    /// Number of ticks on the meter scale.
    pub ticks: usize,
    /// Number of vertical divisions in the chart.
    pub grid: usize,
}
/// The same arc controls hit testing and painting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DialSpec {
    /// Angle covered by the control in degrees.
    pub sweep: f32,
    /// Intervals between ticks.
    pub intervals: usize,
    /// Frequency of longer ticks.
    pub major_every: usize,
}
/// Shared defaults for reading instrument values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Readout grid.
    pub meter: MeterSpec,
    /// Circular input scale.
    pub dial: DialSpec,
}
impl Settings {
    /// Read the subdivisions and the sweep from the same style used by the controls.
    pub(crate) fn read(p: &mut Properties, base: Option<Self>) -> Result<Self, ConfigError> {
        // Bound the two-dimensional dot grid to 256² cells before allocating paths.
        let mut count = |key: &str, old: Option<usize>| {
            let n = p.read(key, old)?;
            if !(1..=256).contains(&n) {
                return Err(ConfigError::new(key, "expected an integer in 1..=256"));
            }
            Ok(n)
        };
        Ok(Self {
            meter: MeterSpec {
                steps: count("meter.steps", base.map(|s| s.meter.steps))?,
                columns: count("meter.columns", base.map(|s| s.meter.columns))?,
                rows: count("meter.rows", base.map(|s| s.meter.rows))?,
                ticks: count("meter.ticks", base.map(|s| s.meter.ticks))?,
                grid: count("meter.grid", base.map(|s| s.meter.grid))?,
            },
            dial: DialSpec {
                intervals: count("dial.intervals", base.map(|s| s.dial.intervals))?,
                major_every: count("dial.major_every", base.map(|s| s.dial.major_every))?,
                sweep: p.number("dial.sweep", base.map(|s| s.dial.sweep), 1., 360.)?,
            },
        })
    }
}
/// Color of a separator in the current theme.
pub fn line(d: Design) -> u32 {
    renderer::packed(renderer::theme(d).border)
}
/// Convert an adjustment into a multiplier of its configured default.
pub(super) fn relative(d: Design, key: crate::design::Param) -> f32 {
    d[key] / crate::Style::default().get(key).max(f32::EPSILON)
}
