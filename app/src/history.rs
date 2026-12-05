//! The History tab: the decoding and prefill speeds of all models and of each
//! model, now, recently and since the start. Under them are charts over the
//! history window: the GPU's busy share, and each speed with each model
//! stacked in its color. Then a row for
//! each request in the window: where it arrived, where it prefilled and
//! decoded, and what it does now; resting the pointer on a run or a mark
//! tells what it is. Its figures are the terminal UI's History's, from the
//! same samples.

use eremite_status_view::samples::{
    CHART_COLUMNS, ModelSample, Sample, Samples, find_acceptance_share, find_chart_top,
    find_decoding_since_start, find_draft_counts_since_start, find_kept_per_pass,
    find_lookup_counts_since_start, find_prefill_since_start, find_steps_since_start,
    list_requests,
};
use eremite_status_view::status::{Activity, ModelStatus};
use gpui::{
    AnyElement, App, Bounds, FontWeight, IntoElement, ParentElement, PathBuilder, Pixels,
    ScrollHandle, SharedString, Styled, Window, canvas, div, fill, point, prelude::*, px, relative,
    rgb, rgba, size,
};

use crate::chart::find_column_edge;
use crate::feed::{Kind, ServerStatus};
use crate::scroll_bar::{keep_scroll_handle, render_scroll_bar};
use crate::text::{format_count, format_percent, section_label};
use crate::theme;
use crate::tooltip::show_on_hover;

/// The width of a figure's column in the tables. In the system font at the
/// small size, the widest column name, "recent", measures 35 points, and a
/// figure such as "1,234.5" 40 points; the rest is space before them.
const FIGURE_WIDTH: f32 = 45.0;
/// The height of a table's head.
const TABLE_HEAD_HEIGHT: f32 = 20.0;
/// The height of a row of the tables.
const TABLE_ROW_HEIGHT: f32 = 19.0;
/// The space between the tables side by side, and between their lines when
/// they have no room side by side.
const TABLE_GAP: f32 = 16.0;
/// The width of a model's dot in the tables.
const TABLE_DOT_SIZE: f32 = 8.0;
/// What a table writes where a figure has no value.
const NO_VALUE: &str = "—";
/// The width at the charts' left that holds their scales.
const LEFT_GUTTER: f32 = 150.0;
/// The width at the charts' right that holds their figures now.
const RIGHT_GUTTER: f32 = 110.0;
/// The height of a chart: the three charts and the tables fit in the window's
/// first height, with room for the requests' rows.
const CHART_HEIGHT: f32 = 48.0;
/// The height of a label of a chart's scale.
const SCALE_LABEL_HEIGHT: f32 = 14.0;
/// The space between a scale's labels and its chart.
const SCALE_GAP: f32 = 8.0;
/// The thickness of a chart's lines at its top, its middle and its base.
const RULE_THICKNESS: f32 = 1.0;
/// The most decimals of a value of a chart's scale: enough for half of a top
/// of 0.15.
const SCALE_DECIMALS: usize = 3;
/// The values that a chart's scale names, as shares of its top: the top, the
/// middle and the base.
const SCALE_SHARES: [f64; 3] = [1.0, 0.5, 0.0];
/// The lowest top of a speed's chart, in tokens per second, as the terminal
/// UI's charts have it, so that a quiet chart does not blow up its noise.
const LEAST_SPEED_TOP: f64 = 1.0;
/// The height of a request's row.
const REQUEST_ROW_HEIGHT: f32 = 26.0;
/// The height of a request's bar in its row.
const REQUEST_BAR_HEIGHT: f32 = 10.0;
/// The height of the row of the arrivals' marks above the requests' rows.
const ARRIVALS_HEIGHT: f32 = 8.0;
/// The width of an arrival's mark: a triangle that points down at its column.
const ARRIVAL_MARK_WIDTH: f32 = 8.0;
/// The height of the time axis's row.
const AXIS_HEIGHT: f32 = 16.0;
/// The time axis names the history window's start and three more quarters,
/// as the terminal UI's does.
const AXIS_MARKS: usize = 4;

/// How a row of a table looks.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RowLook {
    /// The row of all models: bold, without a dot.
    Total,
    /// A model's row: its dot, in the model's color.
    Model(u32),
    /// Another row: plain, without a dot.
    Plain,
}

/// A speed of the tables and the charts: of all models and of each model.
struct Speed {
    /// The table's name, with the speed's unit.
    name: &'static str,
    /// The chart's name.
    chart_name: &'static str,
    /// A model's speed in a sample, if it has one.
    of: fn(&ModelSample) -> Option<f64>,
    /// The speed since the start of the models given.
    since_start: fn(&[&ModelStatus]) -> Option<f64>,
    /// Writes a speed without its unit.
    show: fn(f64) -> String,
}

/// The two speeds, in tokens per second, as the terminal UI writes them.
const SPEEDS: [Speed; 2] = [
    Speed {
        name: "Decoding, tok/s",
        chart_name: "Decoding",
        of: |model| model.decoding,
        since_start: find_decoding_since_start,
        show: |speed| format!("{speed:.1}"),
    },
    Speed {
        name: "Prefill, tok/s",
        chart_name: "Prefill",
        of: |model| model.prefill,
        since_start: find_prefill_since_start,
        show: format_count,
    },
];

/// One speculative verification source shown as an acceptance table and chart.
struct AcceptanceKind {
    /// The table's name, with its unit.
    table_name: &'static str,
    /// The chart's name.
    chart_name: &'static str,
    /// The chart's column color.
    color: u32,
    /// Whether `status` should show the acceptance table.
    table_active: fn(&ModelStatus) -> bool,
    /// One model's `(passes, offered, accepted)` sample counts.
    model_counts: fn(&ModelSample) -> (u64, u64, u64),
    /// All models' `(passes, offered, accepted)` sample counts.
    sample_counts: fn(&Sample) -> (u64, u64, u64),
    /// All models' cumulative `(passes, offered, accepted)` counts since start.
    since_start: fn(&[&ModelStatus]) -> (u64, u64, u64),
}

/// Draft-head acceptance specification for History tables and charts.
const DRAFT_ACCEPTANCE: AcceptanceKind = AcceptanceKind {
    table_name: "Draft accepted, %",
    chart_name: "Draft acceptance",
    color: theme::PREFILL,
    table_active: |status| status.drafts > 0 || status.speculation.draft_offered > 0,
    model_counts: ModelSample::draft_counts,
    sample_counts: Sample::draft_counts,
    since_start: find_draft_counts_since_start,
};

/// Context-copy lookup acceptance specification for History tables and charts.
const LOOKUP_ACCEPTANCE: AcceptanceKind = AcceptanceKind {
    table_name: "Lookup accepted, %",
    chart_name: "Lookup acceptance",
    color: theme::SSD,
    table_active: |status| status.lookup_depth > 0 || status.speculation.lookup_offered > 0,
    model_counts: ModelSample::lookup_counts,
    sample_counts: Sample::lookup_counts,
    since_start: find_lookup_counts_since_start,
};

/// Returns the History tab of `status`, with the figures of `samples`.
pub fn render_history(status: &ServerStatus, samples: &Samples, cx: &mut App) -> AnyElement {
    let statuses: Vec<&ModelStatus> = status.models.iter().map(|model| &model.status).collect();
    let names: Vec<&str> = status
        .models
        .iter()
        .map(|model| model.id.as_str())
        .collect();
    let makes_jobs: Vec<bool> = status
        .models
        .iter()
        .map(|model| model.kind.makes_jobs())
        .collect();
    let show_draft_table = statuses
        .iter()
        .any(|model| (DRAFT_ACCEPTANCE.table_active)(model));
    let show_lookup_table = statuses
        .iter()
        .any(|model| (LOOKUP_ACCEPTANCE.table_active)(model));
    let show_lookup_chart = statuses
        .iter()
        .any(|model| model.speculation.lookup_offered > 0);
    let draft_table = show_draft_table
        .then(|| render_acceptance_table(&DRAFT_ACCEPTANCE, &names, &statuses, samples));
    let lookup_table = show_lookup_table
        .then(|| render_acceptance_table(&LOOKUP_ACCEPTANCE, &names, &statuses, samples));
    let counted = list_counted_models(status);
    let jobs = counted
        .contains(&true)
        .then(|| render_jobs_table(&names, &counted, &statuses, samples));
    div()
        .flex_1()
        .overflow_hidden()
        .min_h_0()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .px(theme::MARGIN)
        .pb(theme::MARGIN)
        .child(
            // A table that has no room beside the others goes on the next
            // line, rather than cutting its names.
            div()
                .flex()
                .flex_wrap()
                .gap(px(TABLE_GAP))
                .children(SPEEDS.iter().map(|speed| {
                    render_speed_table(speed, (&names, &makes_jobs), &statuses, samples)
                }))
                .children(draft_table)
                .children(lookup_table)
                .children(jobs),
        )
        .child(render_chart(make_gpu_chart(samples)))
        .children(
            SPEEDS
                .iter()
                .map(|speed| render_chart(make_speed_chart(speed, samples))),
        )
        .children(
            show_draft_table
                .then(|| render_chart(make_acceptance_chart(&DRAFT_ACCEPTANCE, samples))),
        )
        .children(
            show_lookup_chart
                .then(|| render_chart(make_acceptance_chart(&LOOKUP_ACCEPTANCE, samples))),
        )
        .child(render_requests(
            list_request_rows(samples, &names),
            list_arrivals(samples),
            samples.windows.sample_seconds(),
            keep_scroll_handle("history-requests", cx),
        ))
        .child(render_time_axis(samples.windows.history))
        .into_any_element()
}

/// Returns the samples of the charts' columns: the newest CHART_COLUMNS
/// samples, the newest at the right, and None for each column before the
/// first sample.
fn list_shown_samples(samples: &Samples) -> Vec<Option<&Sample>> {
    let newest = samples.samples.len().saturating_sub(CHART_COLUMNS);
    let shown = samples.samples.len() - newest;
    let mut columns = vec![None; CHART_COLUMNS - shown];
    columns.extend(samples.samples.iter().skip(newest).map(Some));
    columns
}

/// A chart of the history window, as History draws it.
#[derive(Debug, PartialEq)]
struct Chart {
    /// Its name.
    name: &'static str,
    /// Its columns, the oldest first: each the parts of one sample, each a
    /// value and its color, stacked from the base.
    columns: Vec<Vec<(f64, u32)>>,
    /// The value at its top.
    top: f64,
    /// The labels of its scale: at its top, its middle and its base.
    scale: [String; 3],
    /// Its figure now: the mean over the "now" window.
    figure: String,
}

/// Lists a chart's columns for the newest CHART_COLUMNS samples, the newest
/// at the right: each column the parts that `parts` gives of its sample.
/// Columns before the first sample are empty.
fn list_columns(
    samples: &Samples,
    parts: impl Fn(&Sample) -> Vec<(f64, u32)>,
) -> Vec<Vec<(f64, u32)>> {
    list_shown_samples(samples)
        .into_iter()
        .map(|sample| sample.map_or_else(Vec::new, &parts))
        .collect()
}

/// Makes the chart of the share of all models' decoding time in which the
/// GPU was busy, in the accent, from 0 to all of the time.
fn make_gpu_chart(samples: &Samples) -> Chart {
    let now = samples.find_mean(samples.windows.now, |sample| sample.gpu_busy);
    Chart {
        name: "GPU busy",
        columns: list_columns(samples, |sample| {
            sample
                .gpu_busy
                .map(|share| vec![(share, theme::ACCENT)])
                .unwrap_or_default()
        }),
        top: 1.0,
        scale: SCALE_SHARES.map(format_percent),
        figure: now.map_or(NO_VALUE.to_string(), |share| {
            format!("{} busy", format_percent(share))
        }),
    }
}

/// Makes the 0%–100% chart of `kind`'s token-weighted acceptance share across
/// the history window, with the "now" window share on its right.
fn make_acceptance_chart(kind: &AcceptanceKind, samples: &Samples) -> Chart {
    let now = samples.find_acceptance(samples.windows.now, kind.sample_counts);
    Chart {
        name: kind.chart_name,
        columns: list_columns(samples, |sample| {
            let (_, offered, accepted) = (kind.sample_counts)(sample);
            find_acceptance_share(offered, accepted)
                .map(|share| vec![(share, kind.color)])
                .unwrap_or_default()
        }),
        top: 1.0,
        scale: SCALE_SHARES.map(format_percent),
        figure: now.map_or(NO_VALUE.to_string(), |share| {
            format!("{} kept", format_percent(share))
        }),
    }
}

/// Makes the chart of `speed`: each model's speed stacked in its color, up to
/// the terminal UI's scale step that holds the highest column.
fn make_speed_chart(speed: &Speed, samples: &Samples) -> Chart {
    let columns = list_columns(samples, |sample| {
        sample
            .models
            .iter()
            .enumerate()
            .filter_map(|(i, model)| (speed.of)(model).map(|value| (value, theme::model_color(i))))
            .collect()
    });
    let highest = columns
        .iter()
        .map(|parts| parts.iter().map(|&(value, _)| value).sum::<f64>())
        .fold(LEAST_SPEED_TOP, f64::max);
    let top = find_chart_top(highest);
    let now = samples.find_mean(samples.windows.now, |sample| sample.sum_models(speed.of));
    Chart {
        name: speed.chart_name,
        columns,
        top,
        scale: SCALE_SHARES.map(|share| format_scale(top * share)),
        figure: now.map_or(NO_VALUE.to_string(), |value| {
            format!("{} tok/s", (speed.show)(value))
        }),
    }
}

/// Writes a value of a chart's scale: with commas between its thousands from
/// 10 up, else with the fewest decimals, up to SCALE_DECIMALS, that show it.
fn format_scale(value: f64) -> String {
    /// The least value written as a count.
    const LEAST_COUNT: f64 = 10.0;
    if value >= LEAST_COUNT {
        return format_count(value);
    }
    let text = format!("{value:.SCALE_DECIMALS$}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Returns `chart`: its name above its scale, its columns and its figure now.
fn render_chart(chart: Chart) -> impl IntoElement {
    let Chart {
        name,
        columns,
        top,
        scale,
        figure,
    } = chart;
    div()
        .flex()
        .flex_none()
        .flex_col()
        .gap_1()
        .child(section_label(name))
        .child(
            div()
                .flex()
                .h(px(CHART_HEIGHT))
                .flex_none()
                .child(render_scale(scale))
                .child(
                    canvas(
                        |_, _, _| {},
                        move |bounds, _, window, _| paint_columns(&columns, top, bounds, window),
                    )
                    .flex_1()
                    .h_full(),
                )
                .child(
                    div()
                        .w(px(RIGHT_GUTTER))
                        .flex_none()
                        .pl_3()
                        .text_size(theme::SMALL_TEXT_SIZE)
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(SharedString::from(figure)),
                ),
        )
}

/// Returns a chart's scale: its labels, from the top, beside the chart's
/// lines at its top, its middle and its base.
fn render_scale(labels: [String; 3]) -> impl IntoElement {
    let last = (labels.len() - 1) as f32;
    div()
        .w(px(LEFT_GUTTER))
        .flex_none()
        .h_full()
        .relative()
        .text_size(theme::SMALL_TEXT_SIZE)
        .text_color(rgb(theme::INK_TERTIARY))
        .children(labels.into_iter().enumerate().map(|(i, label)| {
            let line = (CHART_HEIGHT - RULE_THICKNESS) * i as f32 / last;
            div()
                .absolute()
                .right(px(SCALE_GAP))
                .top(px(line + RULE_THICKNESS / 2.0 - SCALE_LABEL_HEIGHT / 2.0))
                .h(px(SCALE_LABEL_HEIGHT))
                .flex()
                .items_center()
                .child(SharedString::from(label))
        }))
}

/// Paints `columns` in `bounds` over lines at the top, the middle and the
/// base: each part as high as its value against `top`, stacked from the base.
fn paint_columns(
    columns: &[Vec<(f64, u32)>],
    top: f64,
    bounds: Bounds<Pixels>,
    window: &mut Window,
) {
    let thickness = px(RULE_THICKNESS);
    for share in SCALE_SHARES {
        let y = bounds.origin.y + (bounds.size.height - thickness) * (1.0 - share) as f32;
        let rule = Bounds::new(
            point(bounds.origin.x, y),
            size(bounds.size.width, thickness),
        );
        window.paint_quad(fill(rule, rgba(theme::HAIRLINE)));
    }
    let base = bounds.origin.y + bounds.size.height;
    // The height of a share of the top, on a whole point.
    let level = |share: f64| (base - bounds.size.height * share.clamp(0.0, 1.0) as f32).round();
    for (i, parts) in columns.iter().enumerate() {
        let (left, right) = (find_column_edge(bounds, i), find_column_edge(bounds, i + 1));
        let mut below = 0.0;
        for &(value, color) in parts {
            let (bottom, top_edge) = (level(below / top), level((below + value) / top));
            below += value;
            let part = Bounds::new(point(left, top_edge), size(right - left, bottom - top_edge));
            window.paint_quad(fill(part, rgb(color)));
        }
    }
}

/// A row of a table: how it looks, its name, and its figures, written, or
/// None where a figure has no value.
#[derive(Debug, PartialEq)]
struct TableRow<const FIGURES: usize> {
    /// How the row looks.
    look: RowLook,
    /// Its name.
    name: String,
    /// Its figures.
    figures: [Option<String>; FIGURES],
}

/// A run of a request's bar: the charts' columns in which it did one thing.
#[derive(Clone, Copy, Debug, PartialEq)]
struct RequestRun {
    /// Its first column.
    first: usize,
    /// The column after its last.
    after: usize,
    /// What the request did: prefill, decoding or generating.
    activity: Activity,
    /// Its color: the prefill's, or the model's while it decoded or
    /// generated.
    color: u32,
}

/// A request's row: its number, its model, where it ran in the window, and
/// what it does now.
#[derive(Debug, PartialEq)]
struct RequestRow {
    /// The request's number.
    id: u64,
    /// Its model's name.
    model: String,
    /// The runs of the charts' columns in which it prefilled, decoded or
    /// generated.
    runs: Vec<RequestRun>,
    /// What it does now; None once it is done.
    now: Option<Activity>,
}

/// Lists the rows of the requests that ran in the charts' columns, in the
/// order that they first ran. A request's runs are in the prefill's color
/// while it prefilled, and in its model's color while it decoded or
/// generated. `names` are the models' names.
fn list_request_rows(samples: &Samples, names: &[&str]) -> Vec<RequestRow> {
    let shown = list_shown_samples(samples);
    let latest = samples.samples.back();
    list_requests(shown.iter().flatten().copied())
        .into_iter()
        .map(|(id, model)| {
            let activity_at = |column: usize| {
                shown[column]
                    .and_then(|sample| sample.find_activity(model, id))
                    .filter(|&activity| activity != Activity::Waiting)
            };
            let mut runs = Vec::new();
            let mut column = 0;
            while column < CHART_COLUMNS {
                let Some(activity) = activity_at(column) else {
                    column += 1;
                    continue;
                };
                let first = column;
                while column < CHART_COLUMNS && activity_at(column) == Some(activity) {
                    column += 1;
                }
                let color = match activity {
                    Activity::Prefill => theme::PREFILL,
                    _ => theme::model_color(model),
                };
                runs.push(RequestRun {
                    first,
                    after: column,
                    activity,
                    color,
                });
            }
            RequestRow {
                id,
                model: names.get(model).copied().unwrap_or_default().to_string(),
                runs,
                now: latest.and_then(|sample| sample.find_activity(model, id)),
            }
        })
        .collect()
}

/// Returns what a request does now, as the terminal UI writes it: done once
/// it no longer runs.
fn describe_now(now: Option<Activity>) -> &'static str {
    match now {
        Some(Activity::Prefill) => "prefill",
        Some(Activity::Decoding) => "decoding",
        Some(Activity::Generating) => "generating",
        Some(Activity::Waiting) | None => "done",
    }
}

/// Returns the tooltip of `run`, a run of `sample_seconds` a column: what the
/// request did, and for how long.
fn describe_run(run: &RequestRun, sample_seconds: f64) -> String {
    let what = match run.activity {
        Activity::Prefill => "Prefill",
        Activity::Generating => "Generating",
        Activity::Decoding | Activity::Waiting => "Decoding",
    };
    let seconds = (run.after - run.first) as f64 * sample_seconds;
    format!("{what} for {seconds:.1} s")
}

/// Lists the charts' columns in which requests began to run: each column and
/// the numbers of the requests, of all models, that began in it.
fn list_arrivals(samples: &Samples) -> Vec<(usize, Vec<u64>)> {
    list_shown_samples(samples)
        .into_iter()
        .enumerate()
        .filter_map(|(column, sample)| {
            let ids: Vec<u64> = sample?
                .models
                .iter()
                .flat_map(|model| model.arrivals.iter().copied())
                .collect();
            (!ids.is_empty()).then_some((column, ids))
        })
        .collect()
}

/// Returns the tooltip of an arrival's mark: the requests that began to run.
fn describe_arrival(ids: &[u64]) -> String {
    let numbers: Vec<String> = ids.iter().map(|id| format!("#{id}")).collect();
    match ids.len() {
        1 => format!("Request {} arrived", numbers[0]),
        _ => format!("Requests {} arrived", numbers.join(", ")),
    }
}

/// Lists the time axis's marks: for the history window's start and three
/// more quarters, its column and the seconds before now, as the terminal UI
/// writes them. `history` is the window's seconds.
fn list_axis_marks(history: f64) -> Vec<(usize, String)> {
    (0..AXIS_MARKS)
        .map(|mark| {
            let column = mark * CHART_COLUMNS / AXIS_MARKS;
            let before = history * (AXIS_MARKS - mark) as f64 / AXIS_MARKS as f64;
            let name = if before.fract() == 0.0 {
                format!("−{before:.0} s")
            } else {
                format!("−{before:.1} s")
            };
            (column, name)
        })
        .collect()
}

/// Returns the requests' part: its label, the marks of `arrivals`, and
/// `rows`, which scroll with `scroll`, under a scroll bar, when they are more
/// than the room holds. A column spans `sample_seconds`.
fn render_requests(
    rows: Vec<RequestRow>,
    arrivals: Vec<(usize, Vec<u64>)>,
    sample_seconds: f64,
    scroll: ScrollHandle,
) -> impl IntoElement {
    let targets = arrivals
        .iter()
        .map(|(column, ids)| {
            div()
                .id(("arrival", ids[0]))
                .absolute()
                .top_0()
                .bottom_0()
                .left(relative(*column as f32 / CHART_COLUMNS as f32))
                .w(relative(1.0 / CHART_COLUMNS as f32))
                .block_mouse_except_scroll()
                .on_hover(show_on_hover(describe_arrival(ids)))
        })
        .collect::<Vec<_>>();
    let columns: Vec<usize> = arrivals.into_iter().map(|(column, _)| column).collect();
    let marks = div()
        .relative()
        .flex_1()
        .h(px(ARRIVALS_HEIGHT))
        .child(
            canvas(
                |_, _, _| {},
                move |bounds, _, window, _| paint_arrivals(&columns, bounds, window),
            )
            .absolute()
            .size_full(),
        )
        .children(targets);
    let list = div()
        .id("history-requests")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .track_scroll(&scroll)
        .mr(-theme::MARGIN)
        .pr(theme::MARGIN)
        .flex()
        .flex_col()
        .children(
            rows.into_iter()
                .map(|row| render_request_row(row, sample_seconds)),
        )
        .child(render_scroll_bar(
            "history-requests",
            &scroll,
            theme::MARGIN,
        ));
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap_1()
        .child(section_label("Requests"))
        .child(
            div()
                .flex()
                .child(div().w(px(LEFT_GUTTER)).flex_none())
                .child(marks)
                .child(div().w(px(RIGHT_GUTTER)).flex_none()),
        )
        .child(list)
}

/// Paints a triangle that points down at each column of `arrivals` in
/// `bounds`.
fn paint_arrivals(arrivals: &[usize], bounds: Bounds<Pixels>, window: &mut Window) {
    let half = px(ARRIVAL_MARK_WIDTH / 2.0);
    for &column in arrivals {
        let middle =
            (find_column_edge(bounds, column) + find_column_edge(bounds, column + 1)) / 2.0;
        let mut path = PathBuilder::fill();
        path.move_to(point(middle - half, bounds.origin.y));
        path.line_to(point(middle + half, bounds.origin.y));
        path.line_to(point(middle, bounds.origin.y + bounds.size.height));
        path.close();
        // A mark that fails to build stays blank.
        if let Ok(path) = path.build() {
            window.paint_path(path, rgb(theme::INK_TERTIARY));
        }
    }
}

/// Returns `row`: the request's number and model at the left, its bar of
/// runs over the charts' columns, and what it does now at the right. A
/// column spans `sample_seconds`.
fn render_request_row(row: RequestRow, sample_seconds: f64) -> impl IntoElement {
    let RequestRow {
        id,
        model,
        runs,
        now,
    } = row;
    let now_color = match now {
        Some(_) => theme::INK,
        None => theme::INK_TERTIARY,
    };
    div()
        .h(px(REQUEST_ROW_HEIGHT))
        .flex_none()
        .flex()
        .items_center()
        .text_size(theme::SMALL_TEXT_SIZE)
        .child(
            div()
                .w(px(LEFT_GUTTER))
                .flex_none()
                .pr_2()
                .flex()
                .gap_1()
                .child(
                    div()
                        .flex_none()
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(SharedString::from(format!("#{id}"))),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_color(rgb(theme::INK_SECONDARY))
                        .child(SharedString::from(model)),
                ),
        )
        .child(
            div()
                .id(("request-runs", id))
                .relative()
                .flex_1()
                .h(px(REQUEST_BAR_HEIGHT))
                .children(runs.iter().enumerate().map(|(index, run)| {
                    div()
                        .id(index)
                        .absolute()
                        .top_0()
                        .bottom_0()
                        .left(relative(run.first as f32 / CHART_COLUMNS as f32))
                        .w(relative(
                            (run.after - run.first) as f32 / CHART_COLUMNS as f32,
                        ))
                        .block_mouse_except_scroll()
                        .on_hover(show_on_hover(describe_run(run, sample_seconds)))
                }))
                .child(
                    canvas(
                        |_, _, _| {},
                        move |bounds, _, window, _| paint_runs(&runs, bounds, window),
                    )
                    .absolute()
                    .size_full(),
                ),
        )
        .child(
            div()
                .w(px(RIGHT_GUTTER))
                .flex_none()
                .pl_3()
                .text_color(rgb(now_color))
                .child(describe_now(now)),
        )
}

/// Paints a request's bar in `bounds`: the track, and over it each of
/// `runs` in its color.
fn paint_runs(runs: &[RequestRun], bounds: Bounds<Pixels>, window: &mut Window) {
    let radius = bounds.size.height / 2.0;
    window.paint_quad(fill(bounds, rgba(theme::TRACK)).corner_radii(radius));
    for run in runs {
        let (left, right) = (
            find_column_edge(bounds, run.first),
            find_column_edge(bounds, run.after),
        );
        let piece = Bounds::new(
            point(left, bounds.origin.y),
            size(right - left, bounds.size.height),
        );
        window.paint_quad(fill(piece, rgb(run.color)).corner_radii(radius));
    }
}

/// Returns the time axis under the requests: the marks of the history
/// window's quarters, and "now" at its right end.
fn render_time_axis(history: f64) -> impl IntoElement {
    let marks = list_axis_marks(history);
    div()
        .flex()
        .h(px(AXIS_HEIGHT))
        .flex_none()
        .text_size(theme::SMALL_TEXT_SIZE)
        .text_color(rgb(theme::INK_TERTIARY))
        .child(div().w(px(LEFT_GUTTER)).flex_none())
        .child(
            div()
                .flex_1()
                .relative()
                .children(marks.into_iter().map(|(column, name)| {
                    div()
                        .absolute()
                        .left(relative(column as f32 / CHART_COLUMNS as f32))
                        .child(SharedString::from(name))
                }))
                .child(div().absolute().right_0().child("now")),
        )
        .child(div().w(px(RIGHT_GUTTER)).flex_none())
}

/// Lists the rows of `speed`'s table: its mean now, recently and since the
/// start, of all models and, with several, of each one that does not make
/// jobs. `names`, `makes_jobs` and `statuses` are the models', in the settings
/// file's order.
fn list_speed_rows(
    speed: &Speed,
    (names, makes_jobs): (&[&str], &[bool]),
    statuses: &[&ModelStatus],
    samples: &Samples,
) -> Vec<TableRow<3>> {
    let windows = samples.windows;
    let total = |sample: &Sample| sample.sum_models(speed.of);
    let all = [
        samples.find_mean(windows.now, total),
        samples.find_mean(windows.recent, total),
        (speed.since_start)(statuses),
    ];
    let mut rows = vec![TableRow {
        look: RowLook::Total,
        name: "all models".into(),
        figures: all.map(|value| value.map(speed.show)),
    }];
    let speaking = makes_jobs.iter().filter(|&&jobs| !jobs).count();
    if speaking > 1 {
        let shown = names
            .iter()
            .enumerate()
            .filter(|&(i, _)| !makes_jobs.get(i).copied().unwrap_or(false));
        for (i, name) in shown {
            let of_model = |sample: &Sample| sample.models.get(i).and_then(speed.of);
            let since_start = statuses
                .get(i)
                .and_then(|&status| (speed.since_start)(&[status]));
            let figures = [
                samples.find_mean(windows.now, of_model),
                samples.find_mean(windows.recent, of_model),
                since_start,
            ];
            rows.push(TableRow {
                look: RowLook::Model(theme::model_color(i)),
                name: name.to_string(),
                figures: figures.map(|value| value.map(speed.show)),
            });
        }
    }
    rows
}

/// Returns the table of `speed`, with the rows that list_speed_rows lists.
fn render_speed_table(
    speed: &Speed,
    models: (&[&str], &[bool]),
    statuses: &[&ModelStatus],
    samples: &Samples,
) -> AnyElement {
    let rows = list_speed_rows(speed, models, statuses, samples);
    div()
        .flex_1()
        .flex()
        .flex_col()
        .child(render_table_head(speed.name, &["now", "recent", "start"]))
        .children(rows.into_iter().map(render_table_row))
        .into_any_element()
}

/// Lists the rows of `kind`'s acceptance table: weighted acceptance share now,
/// recently, and since the start, followed by mean kept tokens per pass, plus
/// per-model rows when more than one model participates.
fn list_acceptance_rows(
    kind: &AcceptanceKind,
    names: &[&str],
    statuses: &[&ModelStatus],
    samples: &Samples,
) -> Vec<TableRow<3>> {
    let windows = samples.windows;
    let now_counts = samples.sum_counts(windows.now, kind.sample_counts);
    let recent_counts = samples.sum_counts(windows.recent, kind.sample_counts);
    let start_counts = (kind.since_start)(statuses);
    let share_of =
        |(_, offered, accepted)| find_acceptance_share(offered, accepted).map(format_percent);
    let kept_of =
        |(passes, _, accepted)| find_kept_per_pass(passes, accepted).map(|avg| format!("{avg:.1}"));
    let mut rows = vec![
        TableRow {
            look: RowLook::Total,
            name: "all models".into(),
            figures: [now_counts, recent_counts, start_counts].map(share_of),
        },
        TableRow {
            look: RowLook::Plain,
            name: "kept per pass".into(),
            figures: [now_counts, recent_counts, start_counts].map(kept_of),
        },
    ];
    let active: Vec<usize> = statuses
        .iter()
        .enumerate()
        .filter_map(|(i, status)| (kind.table_active)(status).then_some(i))
        .collect();
    if active.len() > 1 {
        for i in active {
            let of_model =
                |sample: &Sample| sample.models.get(i).map_or((0, 0, 0), kind.model_counts);
            let counts = [
                samples.sum_counts(windows.now, of_model),
                samples.sum_counts(windows.recent, of_model),
                (kind.since_start)(&[statuses[i]]),
            ];
            rows.push(TableRow {
                look: RowLook::Model(theme::model_color(i)),
                name: names.get(i).copied().unwrap_or_default().to_string(),
                figures: counts.map(share_of),
            });
        }
    }
    rows
}

/// Returns the acceptance table of `kind`.
fn render_acceptance_table(
    kind: &AcceptanceKind,
    names: &[&str],
    statuses: &[&ModelStatus],
    samples: &Samples,
) -> AnyElement {
    let rows = list_acceptance_rows(kind, names, statuses, samples);
    div()
        .flex_1()
        .flex()
        .flex_col()
        .child(render_table_head(
            kind.table_name,
            &["now", "recent", "start"],
        ))
        .children(rows.into_iter().map(render_table_row))
        .into_any_element()
}

/// Returns, for each model of `status`, whether the Jobs table counts what it
/// made: whether it makes images or videos, which the engine counts.
fn list_counted_models(status: &ServerStatus) -> Vec<bool> {
    let counted = |kind| matches!(kind, Kind::Image | Kind::Video);
    status
        .models
        .iter()
        .map(|model| counted(model.kind))
        .collect()
}

/// Lists the rows of the Jobs table: for each model that it counts, the
/// images and videos that it made now, recently and since the start, then its
/// seconds per denoising step. `names`, `counted` and `statuses` are the
/// models', in the models file's order.
fn list_job_rows(
    (names, counted): (&[&str], &[bool]),
    statuses: &[&ModelStatus],
    samples: &Samples,
) -> Vec<TableRow<3>> {
    let windows = samples.windows;
    let mut rows = Vec::new();
    for (i, name) in names.iter().enumerate() {
        if !counted.get(i).copied().unwrap_or(false) {
            continue;
        }
        // The images and videos that the model finished in the latest
        // `seconds`.
        let made_in = |seconds: f64| -> u64 {
            samples
                .samples
                .iter()
                .rev()
                .take(windows.count_samples(seconds))
                .filter_map(|sample| sample.models.get(i))
                .map(|model| model.made)
                .sum()
        };
        let counters = &statuses[i].engine_counters;
        let made = counters.generated_images + counters.generated_videos;
        rows.push(TableRow {
            look: RowLook::Model(theme::model_color(i)),
            name: name.to_string(),
            figures: [made_in(windows.now), made_in(windows.recent), made]
                .map(|count| Some(format_count(count as f64))),
        });
        let steps_of = |sample: &Sample| sample.models.get(i).and_then(|model| model.steps);
        let per_step = |steps: Option<f64>| {
            steps
                .filter(|&steps| steps > 0.0)
                .map(|steps| format!("{:.1}", 1.0 / steps))
        };
        rows.push(TableRow {
            look: RowLook::Plain,
            name: "seconds per step".into(),
            figures: [
                per_step(samples.find_mean(windows.now, steps_of)),
                per_step(samples.find_mean(windows.recent, steps_of)),
                per_step(find_steps_since_start(statuses[i])),
            ],
        });
    }
    rows
}

/// Returns the Jobs table, with the rows that list_job_rows lists.
fn render_jobs_table(
    names: &[&str],
    counted: &[bool],
    statuses: &[&ModelStatus],
    samples: &Samples,
) -> AnyElement {
    let rows = list_job_rows((names, counted), statuses, samples);
    div()
        .flex_1()
        .flex()
        .flex_col()
        .child(render_table_head("Jobs", &["now", "recent", "start"]))
        .children(rows.into_iter().map(render_table_row))
        .into_any_element()
}

/// Returns a table's head: its name in small capitals, on one line and never
/// narrower than it, then the names of its figures' columns.
fn render_table_head(name: &'static str, columns: &[&'static str]) -> impl IntoElement {
    div()
        .h(px(TABLE_HEAD_HEIGHT))
        .flex()
        .items_center()
        .child(
            div()
                .flex_1()
                .whitespace_nowrap()
                .debug_selector(move || format!("{name} head"))
                .child(section_label(name)),
        )
        .children(columns.iter().map(|&column| {
            div()
                .w(px(FIGURE_WIDTH))
                .text_right()
                .text_size(theme::SMALL_TEXT_SIZE)
                .text_color(rgb(theme::INK_TERTIARY))
                .child(column)
        }))
}

/// Returns `row` of a table, as its look says: its name and its figures, or
/// a dash where one has no value.
fn render_table_row<const FIGURES: usize>(row: TableRow<FIGURES>) -> AnyElement {
    let (bold, dot) = match row.look {
        RowLook::Total => (true, None),
        RowLook::Model(color) => (false, Some(color)),
        RowLook::Plain => (false, None),
    };
    div()
        .h(px(TABLE_ROW_HEIGHT))
        .flex()
        .items_center()
        .text_size(theme::SMALL_TEXT_SIZE)
        .when(bold, |row| row.font_weight(FontWeight::SEMIBOLD))
        .child(
            div()
                .flex_1()
                .flex()
                .items_center()
                .gap_1p5()
                .children(dot.map(|color| {
                    div()
                        .flex_none()
                        .size(px(TABLE_DOT_SIZE))
                        .rounded_full()
                        .bg(rgb(color))
                }))
                .child({
                    // On one line and never narrower than the name, so that
                    // the table makes room for its longest name.
                    let name = SharedString::from(row.name);
                    let selector = name.clone();
                    div()
                        .flex_1()
                        .whitespace_nowrap()
                        .debug_selector(move || selector.to_string())
                        .child(name)
                }),
        )
        .children(row.figures.into_iter().map(|figure| {
            let (text, color) = match figure {
                Some(text) => (text, theme::INK),
                None => (NO_VALUE.to_string(), theme::INK_TERTIARY),
            };
            div()
                .w(px(FIGURE_WIDTH))
                .text_right()
                .text_color(rgb(color))
                .child(SharedString::from(text))
        }))
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;
    use eremite_status_view::samples::Windows;

    /// The windows of the tests' samples: one sample a second.
    const WINDOWS: Windows = Windows {
        now: 2.0,
        recent: 10.0,
        history: 120.0,
    };

    /// A model's status: its generated tokens and decoding seconds since the
    /// start, and its ended requests' prompts and reused tokens.
    fn status(generated: u64, seconds: f64, prompt: u64, reused: u64) -> ModelStatus {
        let json = format!(
            r#"{{"requests": [{{"request": 1, "status": "decoding"}}],
            "totals": {{"requests": 2, "prompt_tokens": {prompt},
                "reused_tokens": {reused}, "generated_tokens": {generated}}},
            "model_decode": {{"seconds": {seconds}}}}}"#
        );
        serde_json::from_str(&json).expect("the worker's form")
    }

    #[test]
    fn the_speed_table_has_all_models_then_each_model() {
        let mut samples = Samples::new(WINDOWS);
        samples.add_sample(0.0, &[status(0, 0.0, 0, 0), status(0, 0.0, 0, 0)]);
        samples.add_sample(1.0, &[status(30, 1.0, 0, 0), status(10, 1.0, 0, 0)]);
        let (first, second) = (status(30, 1.0, 0, 0), status(10, 1.0, 0, 0));
        let statuses = [&first, &second];
        let names = ["deepseek", "qwen"];
        let rows = list_speed_rows(&SPEEDS[0], (&names, &[false, false]), &statuses, &samples);
        let names: Vec<&str> = rows.iter().map(|row| row.name.as_str()).collect();
        assert_eq!(names, ["all models", "deepseek", "qwen"]);
        assert_eq!(rows[0].look, RowLook::Total);
        assert_eq!(rows[2].look, RowLook::Model(theme::model_color(1)));
        // 30 and 10 tokens in a second: 40 of all models, now and recently
        assert_eq!(rows[0].figures[0].as_deref(), Some("40.0"));
        assert_eq!(rows[1].figures[1].as_deref(), Some("30.0"));
        assert_eq!(rows[2].figures[0].as_deref(), Some("10.0"));
        // one model's table has only the row of all models
        let one = list_speed_rows(
            &SPEEDS[0],
            (&names[..1], &[false]),
            &statuses[..1],
            &samples,
        );
        // a model that makes jobs has no row of its own
        let jobs = list_speed_rows(&SPEEDS[0], (&names, &[false, true]), &statuses, &samples);
        assert_eq!(jobs.len(), 1);
        assert_eq!(one.len(), 1);
    }

    #[test]
    fn the_charts_stack_each_model_in_its_color_up_to_the_scale_step() {
        let mut samples = Samples::new(WINDOWS);
        samples.add_sample(0.0, &[status(0, 0.0, 0, 0), status(0, 0.0, 0, 0)]);
        samples.add_sample(1.0, &[status(18, 1.0, 0, 0), status(9, 1.0, 0, 0)]);
        let chart = make_speed_chart(&SPEEDS[0], &samples);
        assert_eq!(chart.columns.len(), CHART_COLUMNS);
        // the newest sample is the rightmost column, each model in its color
        let newest = chart.columns.last().expect("a column");
        assert_eq!(
            newest,
            &[(18.0, theme::model_color(0)), (9.0, theme::model_color(1))]
        );
        // the columns before the first sample are empty
        assert!(chart.columns[..CHART_COLUMNS - 2].iter().all(Vec::is_empty));
        // 27 tokens a second in all: the scale's step that holds them is 30
        assert_eq!(chart.top, 30.0);
        assert_eq!(chart.scale, ["30", "15", "0"].map(String::from));
        assert_eq!(chart.figure, "27.0 tok/s");
        let gpu = make_gpu_chart(&samples);
        assert_eq!(gpu.scale, ["100%", "50%", "0%"].map(String::from));
        // a second of decoding with no GPU time
        assert_eq!(gpu.figure, "0% busy");
    }

    /// A model's status with `requests` that run: each a number and what it
    /// does.
    fn running(requests: &[(u64, &str)]) -> ModelStatus {
        let requests: Vec<String> = requests
            .iter()
            .map(|(id, what)| format!(r#"{{"request": {id}, "status": "{what}"}}"#))
            .collect();
        let json = format!(r#"{{"requests": [{}]}}"#, requests.join(","));
        serde_json::from_str(&json).expect("the worker's form")
    }

    #[test]
    fn each_request_has_its_runs_in_the_window_and_what_it_does_now() {
        let mut samples = Samples::new(WINDOWS);
        let steps: [&[(u64, &str)]; 4] = [
            &[(3, "prefill")],
            &[(3, "prefill")],
            &[(3, "decoding")],
            &[(5, "prefill")],
        ];
        for (at, requests) in steps.iter().enumerate() {
            samples.add_sample(at as f64, &[running(&[]), running(requests)]);
        }
        let rows = list_request_rows(&samples, &["deepseek", "qwen"]);
        let first = CHART_COLUMNS - steps.len();
        assert_eq!(
            rows,
            [
                RequestRow {
                    id: 3,
                    model: "qwen".into(),
                    runs: vec![
                        RequestRun {
                            first,
                            after: first + 2,
                            activity: Activity::Prefill,
                            color: theme::PREFILL,
                        },
                        RequestRun {
                            first: first + 2,
                            after: first + 3,
                            activity: Activity::Decoding,
                            color: theme::model_color(1),
                        },
                    ],
                    now: None,
                },
                RequestRow {
                    id: 5,
                    model: "qwen".into(),
                    runs: vec![RequestRun {
                        first: first + 3,
                        after: first + 4,
                        activity: Activity::Prefill,
                        color: theme::PREFILL,
                    }],
                    now: Some(Activity::Prefill),
                },
            ]
        );
        // request 5 arrived in the newest column; request 3 ran in the first
        // sample, which had no sample before it to arrive after
        assert_eq!(list_arrivals(&samples), [(CHART_COLUMNS - 1, vec![5])]);
        assert_eq!(describe_arrival(&[5]), "Request #5 arrived");
        assert_eq!(describe_arrival(&[5, 6]), "Requests #5, #6 arrived");
        // the test's samples are a second apart
        assert_eq!(describe_run(&rows[0].runs[0], 1.0), "Prefill for 2.0 s");
        let marks: Vec<String> = list_axis_marks(60.0)
            .into_iter()
            .map(|(_, name)| name)
            .collect();
        assert_eq!(marks, ["−60 s", "−45 s", "−30 s", "−15 s"]);
        assert_eq!(
            list_axis_marks(10.0)[1],
            (CHART_COLUMNS / 4, "−7.5 s".into())
        );
        assert_eq!(describe_now(None), "done");
    }

    #[test]
    fn a_scales_values_keep_only_the_decimals_that_they_need() {
        assert_eq!(format_scale(2500.0), "2,500");
        assert_eq!(format_scale(7.5), "7.5");
        assert_eq!(format_scale(0.15 / 2.0), "0.075");
        assert_eq!(format_scale(0.0), "0");
    }

    #[test]
    fn the_jobs_table_counts_what_a_model_made_and_its_seconds_per_step() {
        let job = |made: u64, steps: u64| -> ModelStatus {
            let json = format!(
                r#"{{"requests": [{{"request": 9, "status": "generating"}}],
                "engine_counters": {{"generated_images": {made}, "image_steps": {steps},
                    "image_seconds": {}}}}}"#,
                steps * 2
            );
            serde_json::from_str(&json).expect("the worker's form")
        };
        let mut samples = Samples::new(WINDOWS);
        samples.add_sample(0.0, &[status(0, 0.0, 0, 0), job(1, 8)]);
        samples.add_sample(1.0, &[status(0, 0.0, 0, 0), job(2, 12)]);
        let (chat, image) = (status(0, 0.0, 0, 0), job(2, 12));
        let rows = list_job_rows(
            (&["chat", "image"], &[false, true]),
            &[&chat, &image],
            &samples,
        );
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].name, "image");
        // one image in the newest second, two since the start
        assert_eq!(rows[0].figures[0].as_deref(), Some("1"));
        assert_eq!(rows[0].figures[2].as_deref(), Some("2"));
        // four steps in a second; twelve steps in 24 seconds since the start
        assert_eq!(rows[1].figures[0].as_deref(), Some("0.2"));
        assert_eq!(rows[1].figures[2].as_deref(), Some("2.0"));
        // the table counts images and videos, which the engine counts: a
        // transcription model has jobs, but no row
        let status: ServerStatus = serde_json::from_value(serde_json::json!({
            "models": [{"id": "chat", "kind": "chat"}, {"id": "image", "kind": "image"},
                {"id": "voice", "kind": "transcription"}]
        }))
        .expect("the server's form");
        assert_eq!(list_counted_models(&status), [false, true, false]);
    }

    /// The width of the tests' History view: the narrowest window's.
    const VIEW_WIDTH: f32 = 860.0;
    /// The height of the tests' History view: room for the tables and the
    /// charts.
    const VIEW_HEIGHT: f32 = 700.0;

    /// A view of History, VIEW_WIDTH wide, for the server's status.
    struct History(ServerStatus, Samples);

    impl gpui::Render for History {
        fn render(&mut self, _: &mut Window, cx: &mut gpui::Context<Self>) -> impl IntoElement {
            div()
                .w(px(VIEW_WIDTH))
                .h(px(VIEW_HEIGHT))
                .flex()
                .flex_col()
                .child(render_history(&self.0, &self.1, cx))
        }
    }

    /// In the narrowest window, every name of the tables' rows and every
    /// table's name shows whole: none is cut at its column's edge.
    #[gpui::test]
    fn the_tables_show_every_name_whole(cx: &mut gpui::TestAppContext) {
        let status: ServerStatus = serde_json::from_str(
            r#"{"models": [
                {"id": "deepseek-v4.1-flash", "kind": "chat"},
                {"id": "inkling-2-mini", "kind": "chat"},
                {"id": "d1-2b", "kind": "decision"},
                {"id": "minimax-h3-image", "kind": "image"},
                {"id": "minimax-h3-video", "kind": "video"}]}"#,
        )
        .expect("the server's form");
        let (_, cx) = cx.add_window_view(|_, _| History(status, Samples::new(WINDOWS)));
        let (label, name) = (theme::LABEL_SIZE, theme::SMALL_TEXT_SIZE);
        let (bold, plain) = (FontWeight::SEMIBOLD, FontWeight::NORMAL);
        // Each cell's name, the text that it shows, and that text's size and
        // weight.
        let cells = [
            ("Decoding, tok/s head", "DECODING, TOK/S", label, bold),
            ("Prefill, tok/s head", "PREFILL, TOK/S", label, bold),
            ("Jobs head", "JOBS", label, bold),
            ("all models", "all models", name, bold),
            ("deepseek-v4.1-flash", "deepseek-v4.1-flash", name, plain),
            ("inkling-2-mini", "inkling-2-mini", name, plain),
            ("minimax-h3-image", "minimax-h3-image", name, plain),
            ("minimax-h3-video", "minimax-h3-video", name, plain),
            ("seconds per step", "seconds per step", name, plain),
        ];
        for (selector, shown, size, weight) in cells {
            let cell = cx.debug_bounds(selector).expect(selector);
            let whole = cx.update(|window, _| {
                let mut style = window.text_style();
                style.font_weight = weight;
                let runs = [style.to_run(shown.len())];
                window
                    .text_system()
                    .shape_line(SharedString::from(shown), size, &runs, None)
                    .width
            });
            assert!(
                cell.size.width >= whole,
                "{selector}: {:?} of room for {:?} of text",
                cell.size.width,
                whole
            );
        }
    }

    /// Acceptance tables and charts show token-weighted shares and mean kept
    /// tokens per pass for active models, across all models and per model.
    #[test]
    fn acceptance_tables_and_charts_report_weighted_figures() {
        let mut samples = Samples::new(WINDOWS);
        let mk = |drafts, dp, doff, dacc, ldepth, lp, loff, lacc| ModelStatus {
            drafts,
            lookup_depth: ldepth,
            speculation: eremite_status_view::status::Speculation {
                draft_passes: dp,
                draft_offered: doff,
                draft_accepted: dacc,
                lookup_passes: lp,
                lookup_offered: loff,
                lookup_accepted: lacc,
            },
            ..ModelStatus::default()
        };
        samples.add_sample(
            0.0,
            &[mk(5, 0, 0, 0, 15, 0, 0, 0), mk(5, 0, 0, 0, 0, 0, 0, 0)],
        );
        let first = mk(5, 2, 10, 8, 15, 1, 4, 2);
        let second = mk(5, 8, 40, 12, 0, 0, 0, 0);
        samples.add_sample(0.5, &[first.clone(), second.clone()]);
        let statuses = [&first, &second];
        let rows = list_acceptance_rows(&DRAFT_ACCEPTANCE, &["a", "b"], &statuses, &samples);
        assert_eq!(rows.len(), 4);
        assert_eq!(
            rows[0].figures,
            [Some("40%".into()), Some("40%".into()), Some("40%".into())]
        );
        assert_eq!(
            rows[1].figures,
            [Some("2.0".into()), Some("2.0".into()), Some("2.0".into())]
        );
        assert_eq!(rows[2].name, "a");
        assert_eq!(rows[2].figures[0].as_deref(), Some("80%"));
        assert_eq!(rows[3].name, "b");
        assert_eq!(rows[3].figures[0].as_deref(), Some("30%"));

        let chart = make_acceptance_chart(&DRAFT_ACCEPTANCE, &samples);
        assert_eq!(chart.figure, "40% kept");
        assert_eq!(chart.top, 1.0);
        assert_eq!(chart.columns.last().unwrap(), &vec![(0.4, theme::PREFILL)]);

        let lookup_rows =
            list_acceptance_rows(&LOOKUP_ACCEPTANCE, &["a", "b"], &statuses, &samples);
        assert_eq!(lookup_rows.len(), 2);
        assert_eq!(lookup_rows[0].figures[0].as_deref(), Some("50%"));
        assert_eq!(lookup_rows[1].figures[0].as_deref(), Some("2.0"));
    }
}
