//! The Overview tab: the work and the memory of the whole system. Its
//! figures are the terminal UI's Overview's, from the same samples.

use eremite_status_view::samples::{
    Sample, Samples, find_gpu_busy_since_start, find_ssd_read_since_start,
};
use eremite_status_view::status::ModelStatus;
use gpui::{
    AnyElement, Bounds, FontWeight, IntoElement, ParentElement, Pixels, SharedString, Styled,
    canvas, div, fill, point, relative, rgb, rgba, size,
};

use crate::feed::ServerStatus;
use crate::theme;

/// The columns of a tile's chart: the history window's samples, as the
/// terminal UI's history charts hold them.
const CHART_COLUMNS: usize = 120;
/// The bytes of a GiB.
const GIB: f64 = (1u64 << 30) as f64;
/// The share of a chart column's width that its bar fills; the rest is the
/// gap to the next column.
const COLUMN_FILL: f32 = 0.8;

/// Returns the Overview of `status`, with the figures of `samples`.
pub fn render_overview(status: &ServerStatus, samples: &Samples) -> AnyElement {
    let statuses: Vec<ModelStatus> = status.models.iter().map(|m| m.status.clone()).collect();
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .px(theme::MARGIN)
        .pb(theme::MARGIN)
        .child(section_label("System"))
        .child(
            div()
                .flex()
                .gap(theme::GAP)
                .child(render_rate_tile(
                    "GPU busy",
                    samples,
                    |sample| sample.gpu_busy,
                    find_gpu_busy_since_start(&statuses),
                    (format_percent, ""),
                    theme::ACCENT,
                ))
                .child(render_rate_tile(
                    "SSD read",
                    samples,
                    |sample| sample.ssd_read,
                    find_ssd_read_since_start(&statuses),
                    (|rate| format!("{rate:.1}"), " GB/s"),
                    theme::SSD,
                ))
                .child(render_memory_tile(status))
                .child(render_states_tile(status)),
        )
        .into_any_element()
}

/// Returns a section's label, in small capitals.
fn section_label(text: &'static str) -> impl IntoElement {
    div()
        .text_size(theme::LABEL_SIZE)
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(rgb(theme::INK_TERTIARY))
        .child(text.to_uppercase())
}

/// Returns a tile of the system: its name and `note` on its first line, its
/// main figure, and `body` under them.
fn tile(name: &'static str, note: String, figure: String, body: AnyElement) -> impl IntoElement {
    div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap_1p5()
        .p_3()
        .rounded(theme::TILE_RADIUS)
        .bg(rgb(theme::PANEL))
        .child(
            div()
                .flex()
                .gap_2()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(theme::INK_TERTIARY))
                .child(div().flex_none().child(name))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_right()
                        .child(SharedString::from(note)),
                ),
        )
        .child(
            div()
                .text_size(theme::FIGURE_SIZE)
                .font_weight(FontWeight::SEMIBOLD)
                .child(SharedString::from(figure)),
        )
        .child(body)
}

/// Returns the tile of a rate: its mean over the now window as the figure,
/// with `unit`; the recent mean and the mean since the start as the note,
/// without it, so that the note fits; and a chart of the history window's
/// samples in `color`. `show` writes a rate's number.
fn render_rate_tile(
    name: &'static str,
    samples: &Samples,
    of: fn(&Sample) -> Option<f64>,
    since_start: Option<f64>,
    (show, unit): (fn(f64) -> String, &'static str),
    color: u32,
) -> impl IntoElement {
    let windows = samples.windows;
    let shown = |value: Option<f64>| value.map_or("—".to_string(), show);
    let note = format!(
        "recent {} · start {}",
        shown(samples.find_mean(windows.recent, of)),
        shown(since_start)
    );
    let figure = samples
        .find_mean(windows.now, of)
        .map_or("—".to_string(), |rate| format!("{}{unit}", show(rate)));
    let newest = samples.samples.len().saturating_sub(CHART_COLUMNS);
    let values: Vec<Option<f64>> = samples.samples.iter().skip(newest).map(of).collect();
    tile(
        name,
        note,
        figure,
        render_columns(values, color).into_any_element(),
    )
}

/// Returns a chart of `values`, the newest at the right, as columns in
/// `color` from the bottom, each as high as its value against the largest.
/// Columns not sampled yet stay blank.
fn render_columns(values: Vec<Option<f64>>, color: u32) -> impl IntoElement {
    canvas(
        |_, _, _| {},
        move |bounds: Bounds<Pixels>, _, window, _| {
            window.paint_quad(fill(bounds, rgba(theme::TRACK)));
            let largest = values.iter().flatten().fold(0.0f64, |a, &b| a.max(b));
            if largest <= 0.0 {
                return;
            }
            let width = bounds.size.width / CHART_COLUMNS as f32;
            let blank = CHART_COLUMNS - values.len();
            for (i, value) in values.iter().enumerate() {
                let Some(value) = value else { continue };
                let height = bounds.size.height * (value / largest) as f32;
                let x = bounds.origin.x + width * (blank + i) as f32;
                let y = bounds.origin.y + bounds.size.height - height;
                let column = Bounds::new(point(x, y), size(width * COLUMN_FILL, height));
                window.paint_quad(fill(column, rgb(color)));
            }
        },
    )
    .w_full()
    .h(theme::SPARK_HEIGHT)
}

/// Returns a bar of `parts`, each a share of the whole in its color, on the
/// track.
fn render_bar(parts: Vec<(f64, u32)>) -> impl IntoElement {
    div()
        .flex()
        .h(theme::BAR_HEIGHT)
        .rounded_full()
        .overflow_hidden()
        .bg(rgba(theme::TRACK))
        .children(parts.into_iter().map(|(share, color)| {
            div()
                .h_full()
                .w(relative(share.clamp(0.0, 1.0) as f32))
                .bg(rgb(color))
        }))
}

/// Returns the tile of the GPU's memory: in use by all programs against its
/// limit, with all models' experts, their weights and the rest as its parts,
/// as the terminal UI's GPU row has them; the note is the server's own
/// memory.
fn render_memory_tile(status: &ServerStatus) -> impl IntoElement {
    let Some(first) = status.models.first() else {
        return tile(
            "GPU memory",
            String::new(),
            "—".into(),
            div().into_any_element(),
        );
    };
    let memory = &first.status.engine_counters.memory;
    let experts: u64 = status
        .models
        .iter()
        .map(|model| model.status.engine_counters.mapped_expert_bytes)
        .sum();
    let weights: u64 = first.status.model_memory.iter().map(|m| m.weights).sum();
    let other = memory.gpu_in_use.saturating_sub(experts + weights);
    let limit = memory.gpu_limit.unwrap_or(memory.total).max(1) as f64;
    let figure = match memory.gpu_limit {
        Some(limit) => format!(
            "{} of {} GiB",
            format_gib(memory.gpu_in_use),
            format_gib(limit)
        ),
        None => format!("{} GiB", format_gib(memory.gpu_in_use)),
    };
    let bar = render_bar(vec![
        (experts as f64 / limit, theme::model_color(0)),
        (weights as f64 / limit, theme::PREFILL),
        (other as f64 / limit, theme::INK_TERTIARY),
    ]);
    tile(
        "GPU memory",
        format!("eremite {} GiB", format_gib(memory.footprint)),
        figure,
        bar.into_any_element(),
    )
}

/// Returns the tile of the states: every model's states in memory against
/// their budget, each model in its color, and the saved states on the SSD.
fn render_states_tile(status: &ServerStatus) -> impl IntoElement {
    let total: f64 = status.models.iter().map(|m| m.status.state_cache_gib).sum();
    let budget = status
        .models
        .first()
        .map_or(0.0, |model| model.status.state_cache_limit_gib)
        .max(f64::MIN_POSITIVE);
    let parts = status
        .models
        .iter()
        .enumerate()
        .map(|(i, model)| (model.status.state_cache_gib / budget, theme::model_color(i)))
        .collect();
    let disk = status
        .models
        .first()
        .and_then(|model| model.status.state_disk.as_ref())
        .map_or("no saved states".to_string(), |disk| {
            format!("SSD {:.1} of {:.0} GiB", disk.gib, disk.limit_gib)
        });
    tile(
        "States",
        disk,
        format!("{total:.1} GiB"),
        render_bar(parts).into_any_element(),
    )
}

/// Returns `share` as a whole percent.
fn format_percent(share: f64) -> String {
    format!("{:.0}%", share * 100.0)
}

/// Returns `bytes` in GiB with one decimal.
fn format_gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / GIB)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shares read as whole percents; bytes read in GiB.
    #[test]
    fn figures_read_as_the_terminal_ui_writes_them() {
        assert_eq!(format_percent(0.874), "87%");
        assert_eq!(format_gib(3 << 29), "1.5");
    }
}
