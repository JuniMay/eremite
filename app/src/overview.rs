//! The Overview tab: the work and the memory of the whole system, the
//! requests that run or wait, and the server's log. Its figures are the
//! terminal UI's Overview's, from the same samples.

use eremite_status_view::samples::{
    CHART_COLUMNS, Sample, Samples, find_draft_acceptance_since_start,
    find_draft_counts_since_start, find_gpu_busy_since_start, find_kept_per_pass,
    find_ssd_read_since_start,
};
use eremite_status_view::status::{Activity, ModelStatus, Request, SystemMemory};
use gpui::{
    AnyElement, Bounds, Context, FontWeight, IntoElement, ParentElement, Pixels, ScrollHandle,
    SharedString, Styled, canvas, div, fill, point, prelude::*, px, rgb, rgba, size,
};

use crate::bar::{BarPart, PartLabel, render_bar, render_labeled_bar};
use crate::chart::find_column_edge;
use crate::feed::ServerStatus;
use crate::log_view::{LogView, render_log};
use crate::scroll_bar::{keep_scroll_handle, render_scroll_bar};
use crate::smooth::{SmoothLook, render_smooth_ground};
use crate::text::{format_count, format_gib, format_percent, section_label};
use crate::theme;
use crate::tooltip::show_on_hover;

/// Returns the Overview of `status`, with the figures of `samples` and the
/// window's log, which a click changes through `log_of` in the window's view
/// `V`.
pub fn render_overview<V: 'static>(
    status: &ServerStatus,
    samples: &Samples,
    log: (&LogView, fn(&mut V) -> &mut LogView),
    cx: &mut Context<V>,
) -> AnyElement {
    let statuses: Vec<ModelStatus> = status.models.iter().map(|m| m.status.clone()).collect();
    let status_refs: Vec<&ModelStatus> = statuses.iter().collect();
    let show_draft = statuses
        .iter()
        .any(|model| model.drafts > 0 || model.speculation.draft_offered > 0);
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
                .children(show_draft.then(|| render_draft_tile(samples, &status_refs)))
                .child(render_memory_tile(status))
                .child(render_states_tile(status)),
        )
        .child(section_label("Requests"))
        .child(render_requests(
            status,
            samples,
            keep_scroll_handle("requests", cx),
        ))
        .child(render_log(status, log, cx))
        .into_any_element()
}

/// The widths of the requests' columns, in their order: the number, the
/// model, the session, the status, the progress, the speed and the amount.
/// Each holds its widest likely text, as the system font measures it at the
/// text size: "#123456" 53 points, a model's dot and "deepseek-v4.1-flash" 128,
/// "session 12345" 82, the status's badge 84, "1,234.5 tok/s" 73 and
/// "1,048,576 tokens" 97. The progress, its bar and "layer 31 of 43" 207 at
/// least, takes the room that the others leave. The columns add up to the
/// narrowest window's room.
const COLUMN_WIDTHS: [f32; 7] = [56.0, 150.0, 88.0, 96.0, 234.0, 90.0, 106.0];
/// The column of the progress, which takes the room that the others leave.
const PROGRESS_COLUMN: usize = 4;
/// The height of the requests' header row.
const HEAD_HEIGHT: f32 = 22.0;
/// The request rows that show before the list scrolls, so that the log
/// under it keeps its room.
const REQUEST_ROWS_SHOWN: f32 = 5.0;
/// The height of a request's status.
const STATUS_HEIGHT: f32 = 20.0;

/// Returns the requests that run or wait, of every model: a header, then a
/// row per request. The list scrolls with `scroll`, under a scroll bar.
fn render_requests(
    status: &ServerStatus,
    samples: &Samples,
    scroll: ScrollHandle,
) -> impl IntoElement {
    let latest = samples.samples.back();
    let mut rows: Vec<AnyElement> = vec![render_request_head().into_any_element()];
    for (i, model) in status.models.iter().enumerate() {
        let prefill = latest
            .and_then(|sample| sample.models.get(i))
            .and_then(|sample| sample.prefill);
        for request in &model.status.requests {
            rows.push(render_request_row(
                i,
                &model.id,
                &model.status,
                request,
                samples,
                prefill,
            ));
        }
    }
    if rows.len() == 1 {
        rows.push(
            div()
                .h(theme::ROW_HEIGHT)
                .flex()
                .items_center()
                .text_color(rgb(theme::INK_TERTIARY))
                .child("No request runs or waits.")
                .into_any_element(),
        );
    }
    div()
        .id("requests")
        .debug_selector(|| "requests".into())
        .flex_none()
        .max_h(px(
            HEAD_HEIGHT + REQUEST_ROWS_SHOWN * f32::from(theme::ROW_HEIGHT)
        ))
        .overflow_y_scroll()
        .track_scroll(&scroll)
        .mr(-theme::MARGIN)
        .pr(theme::MARGIN)
        .flex()
        .flex_col()
        .children(rows)
        .child(render_scroll_bar("requests", &scroll, theme::MARGIN))
}

/// Returns the row named `name` of `cells`, each in its column's width, the
/// progress's at least, `height` high.
fn render_row(name: SharedString, cells: [AnyElement; 7], height: Pixels) -> impl IntoElement {
    div()
        .h(height)
        .flex_none()
        .flex()
        .items_center()
        .border_b_1()
        .border_color(rgba(theme::HAIRLINE))
        .children(cells.into_iter().zip(COLUMN_WIDTHS).enumerate().map(
            |(column, (cell, width))| {
                let name = name.clone();
                let cell = div()
                    .debug_selector(move || format!("{name}-{column}"))
                    .child(cell);
                if column == PROGRESS_COLUMN {
                    cell.flex_1().min_w(px(width))
                } else {
                    cell.w(px(width)).flex_none()
                }
            },
        ))
}

/// Returns the requests' header row.
fn render_request_head() -> impl IntoElement {
    let head = |text: &'static str| {
        div()
            .text_size(theme::SMALL_TEXT_SIZE)
            .text_color(rgb(theme::INK_TERTIARY))
            .child(text)
            .into_any_element()
    };
    render_row(
        "requests-head".into(),
        [
            head("#"),
            head("Model"),
            head("Session"),
            head("Status"),
            head("Progress"),
            head("Speed"),
            head("Amount"),
        ],
        px(HEAD_HEIGHT),
    )
}

/// Returns the row of `request`, a request of the model at `index` named
/// `id` with `status`: what it does, how far it is, its speed and its amount,
/// as the terminal UI's Overview words them. `prefill` is the model's prefill
/// speed in the latest sample.
fn render_request_row(
    index: usize,
    id: &str,
    status: &ModelStatus,
    request: &Request,
    samples: &Samples,
    prefill: Option<f64>,
) -> AnyElement {
    let counters = &status.engine_counters;
    let (word, ink, tint) = match request.status {
        Activity::Waiting => ("waiting", theme::WAITING_INK, theme::WAITING_TINT),
        Activity::Prefill => ("prefill", theme::PREFILL_INK, theme::PREFILL_TINT),
        Activity::Decoding => ("decoding", theme::DECODING_INK, theme::DECODING_TINT),
        Activity::Generating => ("generating", theme::GENERATING_INK, theme::GENERATING_TINT),
    };
    let progress = match request.status {
        Activity::Prefill if counters.prefill_layer > 0 && counters.layers > 0 => {
            Some(("layer", counters.prefill_layer, counters.layers))
        }
        Activity::Generating if counters.image_step > 0 && counters.image_steps_total > 0 => {
            Some(("step", counters.image_step, counters.image_steps_total))
        }
        Activity::Generating if counters.video_step > 0 && counters.video_steps_total > 0 => {
            Some(("step", counters.video_step, counters.video_steps_total))
        }
        _ => None,
    };
    let (speed, tokens) = match request.status {
        Activity::Decoding => (
            samples
                .find_request_speed(request.id)
                .map(|speed| format!("{speed:.1} tok/s")),
            request.generated_tokens,
        ),
        Activity::Prefill => (
            prefill.map(|speed| format!("{} tok/s", format_count(speed))),
            request.prompt_tokens,
        ),
        Activity::Generating | Activity::Waiting => (None, request.prompt_tokens),
    };
    let amount = if request.images_requested > 0 {
        format!(
            "{} of {} images",
            request.generated_images, request.images_requested
        )
    } else if request.videos_requested > 0 {
        format!(
            "{} of {} videos",
            request.generated_videos, request.videos_requested
        )
    } else {
        format!("{} tokens", format_count(tokens as f64))
    };
    let text = |text: String| div().child(SharedString::from(text)).into_any_element();
    let progress_cell = match progress {
        Some((unit, done, total)) => div()
            .flex()
            .items_center()
            .gap_2p5()
            .child(div().w(theme::PROGRESS_WIDTH).child(render_bar(
                ("progress", request.id),
                vec![BarPart {
                    share: done as f64 / total as f64,
                    color: theme::PREFILL,
                    tip: None,
                }],
                None,
                theme::BAR_HEIGHT,
            )))
            .child(
                div()
                    .text_color(rgb(theme::INK_TERTIARY))
                    .child(SharedString::from(format!("{unit} {done} of {total}"))),
            )
            .into_any_element(),
        None => div().into_any_element(),
    };
    let model = div()
        .flex()
        .items_center()
        .gap_1p5()
        .child(
            div()
                .size(theme::DOT_SIZE)
                .rounded_full()
                .bg(rgb(theme::model_color(index))),
        )
        .child(SharedString::from(id.to_string()));
    let state = div()
        .w(theme::STATUS_WIDTH)
        .h(px(STATUS_HEIGHT))
        .flex()
        .items_center()
        .justify_center()
        .rounded_full()
        .bg(rgba(tint))
        .text_color(rgb(ink))
        .text_size(theme::SMALL_TEXT_SIZE)
        .font_weight(FontWeight::SEMIBOLD)
        .child(word);
    render_row(
        format!("request-{}", request.id).into(),
        [
            div()
                .font_weight(FontWeight::SEMIBOLD)
                .child(SharedString::from(format!("#{}", request.id)))
                .into_any_element(),
            model.into_any_element(),
            text(
                request
                    .session
                    .map_or(String::new(), |n| format!("session {n}")),
            ),
            state.into_any_element(),
            progress_cell,
            text(speed.unwrap_or_default()),
            text(amount),
        ],
        theme::ROW_HEIGHT,
    )
    .into_any_element()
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
        .child(render_smooth_ground(SmoothLook {
            radius: theme::TILE_RADIUS,
            fill: Some(rgb(theme::PANEL)),
            border: None,
        }))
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

/// Returns a tile summarizing token-weighted draft-head acceptance: the "now"
/// share as the figure, recent and since-start averages in the note, a 0–100%
/// history column chart, and a hover tooltip with exact counts.
fn render_draft_tile(samples: &Samples, statuses: &[&ModelStatus]) -> AnyElement {
    let windows = samples.windows;
    let shown = |value: Option<f64>| value.map_or("—".to_string(), format_percent);
    let now_share = samples.find_acceptance(windows.now, Sample::draft_counts);
    let recent_share = samples.find_acceptance(windows.recent, Sample::draft_counts);
    let start_share = find_draft_acceptance_since_start(statuses);
    let note = format!(
        "recent {} · start {}",
        shown(recent_share),
        shown(start_share)
    );
    let figure = shown(now_share);
    let newest = samples.samples.len().saturating_sub(CHART_COLUMNS);
    let values: Vec<Option<f64>> = samples
        .samples
        .iter()
        .skip(newest)
        .map(Sample::draft_acceptance)
        .collect();
    let now_counts = samples.sum_counts(windows.now, Sample::draft_counts);
    let start_counts = find_draft_counts_since_start(statuses);
    let tip = describe_draft_acceptance(now_counts, start_counts);
    div()
        .id("overview-draft-acceptance")
        .debug_selector(|| "overview-draft-acceptance".to_string())
        .flex_1()
        .min_w_0()
        .flex()
        .on_hover(show_on_hover(tip))
        .child(tile(
            "Draft accepted",
            note,
            figure,
            render_columns_with_top(values, Some(1.0), theme::PREFILL).into_any_element(),
        ))
        .into_any_element()
}

/// Formats a plain-English hover tooltip describing draft-head counts for the
/// "now" window and since the server started.
fn describe_draft_acceptance(
    (now_passes, now_offered, now_accepted): (u64, u64, u64),
    (start_passes, start_offered, start_accepted): (u64, u64, u64),
) -> String {
    let part = |label: &str, passes: u64, offered: u64, accepted: u64| {
        if offered == 0 {
            format!("no drafts offered {label}")
        } else {
            let kept = find_kept_per_pass(passes, accepted)
                .map_or(String::new(), |avg| format!(" ({avg:.1} per pass)"));
            format!(
                "{} of {} drafts kept {label}{kept}",
                format_count(accepted as f64),
                format_count(offered as f64)
            )
        }
    };
    format!(
        "{}; {}",
        part("now", now_passes, now_offered, now_accepted),
        part("since start", start_passes, start_offered, start_accepted)
    )
}

/// Returns a chart of `values`, the newest at the right, as columns in
/// `color` from the bottom, each as high as its value against the largest.
/// Columns not sampled yet stay blank.
fn render_columns(values: Vec<Option<f64>>, color: u32) -> impl IntoElement {
    render_columns_with_top(values, None, color)
}

/// Returns a chart of `values`, scaled against `fixed_top` when given or else
/// against the largest present value.
fn render_columns_with_top(
    values: Vec<Option<f64>>,
    fixed_top: Option<f64>,
    color: u32,
) -> impl IntoElement {
    canvas(
        |_, _, _| {},
        move |bounds: Bounds<Pixels>, _, window, _| {
            window.paint_quad(fill(bounds, rgba(theme::TRACK)));
            let top =
                fixed_top.unwrap_or_else(|| values.iter().flatten().fold(0.0f64, |a, &b| a.max(b)));
            if top <= 0.0 {
                return;
            }
            let blank = CHART_COLUMNS - values.len();
            let base = bounds.origin.y + bounds.size.height;
            for (i, value) in values.iter().enumerate() {
                let Some(value) = value else { continue };
                let left = find_column_edge(bounds, blank + i);
                let right = find_column_edge(bounds, blank + i + 1);
                let share = (value / top).clamp(0.0, 1.0);
                let top_y = (base - bounds.size.height * share as f32).round();
                let column = Bounds::new(point(left, top_y), size(right - left, base - top_y));
                window.paint_quad(fill(column, rgb(color)));
            }
        },
    )
    .w_full()
    .h(theme::SPARK_HEIGHT)
}

/// Returns a part of a tile's tall bar and its label: `share` of the bar in
/// `color`, with `size` in GiB inside it and `name` after the size where both
/// fit, else the size in GiB, else the size alone; resting the pointer on it
/// shows `tip`.
fn make_named_part(
    (share, color): (f64, u32),
    (name, size): (&str, String),
    tip: String,
) -> (BarPart, PartLabel) {
    let part = BarPart {
        share,
        color,
        tip: Some(tip),
    };
    let label = PartLabel {
        texts: vec![format!("{size} GiB · {name}"), format!("{size} GiB"), size],
        ink: theme::choose_ink(color),
    };
    (part, label)
}

/// Returns the figure of the GPU's memory tile for `memory`: the GPU's
/// memory in use by all programs, of its limit once the GPU has one, in
/// GiB.
pub fn format_gpu_memory(memory: &SystemMemory) -> String {
    match memory.gpu_limit {
        Some(limit) => format!(
            "{} of {} GiB",
            format_gib(memory.gpu_in_use),
            format_gib(limit)
        ),
        None => format!("{} GiB", format_gib(memory.gpu_in_use)),
    }
}

/// Returns the tile of the GPU's memory: in use by all programs against its
/// limit as its figure, the server's own memory as its note, and a bar as tall
/// as the other tiles' charts: all models' experts, their weights and the rest,
/// as the terminal UI's GPU row has them, against the limit, each named where
/// its name fits. Resting the pointer on the track tells the memory free.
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
    let limit = memory.gpu_limit.unwrap_or(memory.total).max(1);
    let figure = format_gpu_memory(memory);
    let (parts, labels): (Vec<BarPart>, Vec<PartLabel>) = [
        (experts, theme::model_color(0), "Experts", "experts"),
        (weights, theme::PREFILL, "Weights", "weights"),
        (other, theme::INK_TERTIARY, "Other", "other"),
    ]
    .into_iter()
    .map(|(bytes, color, title, name)| {
        make_named_part(
            (bytes as f64 / limit as f64, color),
            (name, format_gib(bytes)),
            format!("{title}: {} GiB", format_gib(bytes)),
        )
    })
    .unzip();
    let free = format!(
        "Free: {} GiB",
        format_gib(limit.saturating_sub(memory.gpu_in_use))
    );
    tile(
        "GPU memory",
        format!("eremite {} GiB", format_gib(memory.footprint)),
        figure,
        render_labeled_bar("gpu-memory", parts, labels, Some(free), theme::SPARK_HEIGHT)
            .into_any_element(),
    )
}

/// Returns the tile of the states: all models' states in memory as its
/// figure, the saved states on the SSD as its note, and a bar as tall as the
/// other tiles' charts: each model's states in its color, each named where its
/// name fits. The bar's whole is the largest state room of a model: the most
/// that one model's states may take. A model without states has no part.
fn render_states_tile(status: &ServerStatus) -> impl IntoElement {
    let total: f64 = status.models.iter().map(|m| m.status.state_cache_gib).sum();
    let room = status
        .models
        .iter()
        .map(|model| model.status.state_cache_limit_gib)
        .fold(total, f64::max)
        .max(f64::MIN_POSITIVE);
    let (parts, labels): (Vec<BarPart>, Vec<PartLabel>) = status
        .models
        .iter()
        .enumerate()
        .filter(|(_, model)| model.status.state_cache_gib > 0.0)
        .map(|(i, model)| {
            let (states, own_room) = (
                model.status.state_cache_gib,
                model.status.state_cache_limit_gib,
            );
            make_named_part(
                (states / room, theme::model_color(i)),
                (&model.id, format!("{states:.1}")),
                format!("{}: {states:.2} of {own_room:.2} GiB", model.id),
            )
        })
        .unzip();
    let left = format!("Room left: {:.1} GiB", (room - total).max(0.0));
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
        render_labeled_bar("states", parts, labels, Some(left), theme::SPARK_HEIGHT)
            .into_any_element(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use eremite_status_view::samples::Windows;

    /// The width of the tests' Overview: the narrowest window's.
    const VIEW_WIDTH: f32 = 860.0;
    /// The windows of the tests' samples: one sample a second.
    const WINDOWS: Windows = Windows {
        now: 2.0,
        recent: 10.0,
        history: 120.0,
    };

    /// A view of Overview's requests in the narrowest window, between the
    /// view's margins.
    struct Requests(ServerStatus, Samples);

    impl gpui::Render for Requests {
        fn render(&mut self, _: &mut gpui::Window, cx: &mut Context<Self>) -> impl IntoElement {
            div()
                .w(px(VIEW_WIDTH))
                .px(theme::MARGIN)
                .flex()
                .flex_col()
                .child(render_requests(
                    &self.0,
                    &self.1,
                    keep_scroll_handle("requests", cx),
                ))
        }
    }

    /// In the narrowest window, every row of the requests ends before the
    /// list's scroll bar gutter, so that no column is cut off, and each cell
    /// holds its text whole.
    #[gpui::test]
    fn the_requests_fit_the_narrowest_window(cx: &mut gpui::TestAppContext) {
        let status: ServerStatus = serde_json::from_str(
            r#"{"models": [
                {"id": "deepseek-v4.1-flash", "kind": "chat", "status": {"requests": [
                    {"request": 12345, "status": "decoding", "session": 1234,
                     "prompt_tokens": 50000, "generated_tokens": 12345}]}},
                {"id": "d1-2b", "kind": "decision", "status": {
                    "requests": [{"request": 12346, "status": "prefill", "session": 1235,
                                  "prompt_tokens": 123456}],
                    "engine_counters": {"layers": 43, "prefill_layer": 31}}},
                {"id": "minimax-h3-image", "kind": "image", "status": {
                    "requests": [{"request": 12347, "status": "generating",
                                  "images_requested": 4, "generated_images": 1}],
                    "engine_counters": {"image_step": 12, "image_steps_total": 30}}}]}"#,
        )
        .expect("the server's form");
        let (_, cx) = cx.add_window_view(|_, _| Requests(status, Samples::new(WINDOWS)));
        let list = cx.debug_bounds("requests").expect("the requests showed");
        let gutter_left = list.right() - theme::MARGIN;
        for last in [
            "requests-head-6",
            "request-12345-6",
            "request-12346-6",
            "request-12347-6",
        ] {
            let cell = cx.debug_bounds(last).expect(last);
            assert!(
                cell.right() <= gutter_left,
                "{last} ends at {:?}, past the gutter at {:?}",
                cell.right(),
                gutter_left
            );
        }
        let (bold, plain) = (FontWeight::SEMIBOLD, FontWeight::NORMAL);
        // The model's dot and the space after it, before its id.
        let dot = theme::DOT_SIZE + px(6.0);
        // The progress bar and the space after it, before its words.
        let bar = theme::PROGRESS_WIDTH + px(10.0);
        // Each cell, the text that it shows, that text's weight, and the room
        // before the text in the cell.
        let cells = [
            ("request-12345-0", "#12345", bold, px(0.0)),
            ("request-12345-1", "deepseek-v4.1-flash", plain, dot),
            ("request-12347-1", "minimax-h3-image", plain, dot),
            ("request-12345-2", "session 1234", plain, px(0.0)),
            ("request-12346-4", "layer 31 of 43", plain, bar),
            ("request-12347-4", "step 12 of 30", plain, bar),
            ("request-12345-6", "12,345 tokens", plain, px(0.0)),
            ("request-12346-6", "123,456 tokens", plain, px(0.0)),
            ("request-12347-6", "1 of 4 images", plain, px(0.0)),
        ];
        for (selector, shown, weight, before) in cells {
            let cell = cx.debug_bounds(selector).expect(selector);
            let whole = cx.update(|window, _| {
                let mut style = window.text_style();
                style.font_weight = weight;
                let runs = [style.to_run(shown.len())];
                window
                    .text_system()
                    .shape_line(SharedString::from(shown), theme::TEXT_SIZE, &runs, None)
                    .width
            });
            assert!(
                cell.size.width >= before + whole,
                "{selector}: {:?} of room for {:?}",
                cell.size.width,
                before + whole
            );
        }
    }

    /// Draft acceptance tooltip reports realtime and cumulative counts cleanly.
    #[test]
    fn draft_acceptance_tooltip_formats_idle_and_active_counts() {
        assert_eq!(
            describe_draft_acceptance((0, 0, 0), (0, 0, 0)),
            "no drafts offered now; no drafts offered since start"
        );
        assert_eq!(
            describe_draft_acceptance((4, 20, 12), (40, 200, 100)),
            "12 of 20 drafts kept now (3.0 per pass); 100 of 200 drafts kept since start (2.5 per pass)"
        );
    }

    /// A minimal view rendering the Overview tab for layout checks.
    struct OverviewView(ServerStatus, Samples, LogView);

    impl gpui::Render for OverviewView {
        fn render(&mut self, _: &mut gpui::Window, cx: &mut Context<Self>) -> impl IntoElement {
            div().size_full().flex().child(render_overview(
                &self.0,
                &self.1,
                (&self.2, |view: &mut Self| &mut view.2),
                cx,
            ))
        }
    }

    /// The Overview tab shows the Draft accepted tile only when a model has
    /// drafting enabled or has offered draft tokens.
    #[gpui::test]
    fn overview_shows_draft_acceptance_tile_when_active(cx: &mut gpui::TestAppContext) {
        let inactive: ServerStatus = serde_json::from_str(
            r#"{"models": [{"id": "deepseek", "kind": "chat", "status": {"drafts": 0}}]}"#,
        )
        .unwrap();
        let (_, view_cx) = cx.add_window_view(|window, cx| {
            let search = cx.new(|cx| crate::text_field::TextField::new("", "", window, cx));
            OverviewView(inactive, Samples::new(WINDOWS), LogView::new(search))
        });
        assert!(view_cx.debug_bounds("overview-draft-acceptance").is_none());

        let active: ServerStatus = serde_json::from_str(
            r#"{"models": [{"id": "deepseek", "kind": "chat", "status": {
                "drafts": 5,
                "speculation": {"draft_passes": 10, "draft_offered": 50, "draft_accepted": 32}
            }}]}"#,
        )
        .unwrap();
        let (_, view_cx) = cx.add_window_view(|window, cx| {
            let search = cx.new(|cx| crate::text_field::TextField::new("", "", window, cx));
            OverviewView(active, Samples::new(WINDOWS), LogView::new(search))
        });
        assert!(view_cx.debug_bounds("overview-draft-acceptance").is_some());
    }
}
