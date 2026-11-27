//! What the views' column charts share: where a column's edges fall. Edges lie
//! on whole points, so that neighbouring columns touch without a seam.

use eremite_status_view::samples::CHART_COLUMNS;
use gpui::{Bounds, Pixels};

/// Returns the left edge of `column` of a chart of CHART_COLUMNS columns in
/// `bounds`, on a whole point. The column after the last one gives the
/// chart's right edge.
pub fn find_column_edge(bounds: Bounds<Pixels>, column: usize) -> Pixels {
    (bounds.origin.x + bounds.size.width * (column as f32 / CHART_COLUMNS as f32)).round()
}
