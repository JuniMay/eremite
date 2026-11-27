//! The History tab: the decoding and prefill speeds of all models and of each
//! model, now, recently and since the start, and what the ended requests
//! served. Its figures are the terminal UI's History's, from the same samples.

use eremite_status_view::samples::{
    ModelSample, Sample, Samples, find_decoding_since_start, find_prefill_since_start,
};
use eremite_status_view::status::ModelStatus;
use gpui::{
    AnyElement, FontWeight, IntoElement, ParentElement, SharedString, Styled, div, prelude::*, px,
    rgb,
};

use crate::feed::ServerStatus;
use crate::text::{format_count, format_percent, section_label};
use crate::theme;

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

/// A speed of the tables: of all models and of each model.
struct Speed {
    /// The table's name, with the speed's unit.
    name: &'static str,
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
        of: |model| model.decoding,
        since_start: find_decoding_since_start,
        show: |speed| format!("{speed:.1}"),
    },
    Speed {
        name: "Prefill, tok/s",
        of: |model| model.prefill,
        since_start: find_prefill_since_start,
        show: format_count,
    },
];

/// Returns the History tab of `status`, with the figures of `samples`.
pub fn render_history(status: &ServerStatus, samples: &Samples) -> AnyElement {
    let statuses: Vec<&ModelStatus> = status.models.iter().map(|model| &model.status).collect();
    let names: Vec<&str> = status
        .models
        .iter()
        .map(|model| model.id.as_str())
        .collect();
    div()
        .flex_1()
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
                .children(
                    SPEEDS
                        .iter()
                        .map(|speed| render_speed_table(speed, &names, &statuses, samples)),
                )
                .child(render_served_table(&statuses)),
        )
        .into_any_element()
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

/// Lists the rows of `speed`'s table: its mean now, recently and since the
/// start, of all models and, with several, of each one. `names` and
/// `statuses` are the models', in the settings file's order.
fn list_speed_rows(
    speed: &Speed,
    names: &[&str],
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
    if names.len() > 1 {
        for (i, name) in names.iter().enumerate() {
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
    names: &[&str],
    statuses: &[&ModelStatus],
    samples: &Samples,
) -> AnyElement {
    let rows = list_speed_rows(speed, names, statuses, samples);
    div()
        .flex_1()
        .flex()
        .flex_col()
        .child(render_table_head(speed.name, &["now", "recent", "start"]))
        .children(rows.into_iter().map(render_table_row))
        .into_any_element()
}

/// Lists the rows of the table of what the ended requests of all models
/// served: the requests, their prompts' tokens, the share of those that came
/// from the state cache, and the tokens that they generated.
fn list_served_rows(statuses: &[&ModelStatus]) -> Vec<TableRow<1>> {
    let (mut requests, mut prompt, mut reused, mut generated) = (0, 0, 0, 0);
    for status in statuses {
        requests += status.totals.requests;
        prompt += status.totals.prompt_tokens;
        reused += status.totals.reused_tokens;
        generated += status.totals.generated_tokens;
    }
    let reused_share = (prompt > 0).then(|| format_percent(reused as f64 / prompt as f64));
    [
        ("requests", Some(format_count(requests as f64))),
        ("prompt tokens", Some(format_count(prompt as f64))),
        ("reused from states", reused_share),
        ("generated tokens", Some(format_count(generated as f64))),
    ]
    .into_iter()
    .map(|(name, figure)| TableRow {
        look: RowLook::Plain,
        name: name.into(),
        figures: [figure],
    })
    .collect()
}

/// Returns the table of what the ended requests served, with the rows that
/// list_served_rows lists.
fn render_served_table(statuses: &[&ModelStatus]) -> AnyElement {
    div()
        .flex_1()
        .flex()
        .flex_col()
        .child(render_table_head("Served since start", &[]))
        .children(list_served_rows(statuses).into_iter().map(render_table_row))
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
        let rows = list_speed_rows(&SPEEDS[0], &["deepseek", "qwen"], &statuses, &samples);
        let names: Vec<&str> = rows.iter().map(|row| row.name.as_str()).collect();
        assert_eq!(names, ["all models", "deepseek", "qwen"]);
        assert_eq!(rows[0].look, RowLook::Total);
        assert_eq!(rows[2].look, RowLook::Model(theme::model_color(1)));
        // 30 and 10 tokens in a second: 40 of all models, now and recently
        assert_eq!(rows[0].figures[0].as_deref(), Some("40.0"));
        assert_eq!(rows[1].figures[1].as_deref(), Some("30.0"));
        assert_eq!(rows[2].figures[0].as_deref(), Some("10.0"));
        // one model's table has only the row of all models
        let one = list_speed_rows(&SPEEDS[0], &["deepseek"], &statuses[..1], &samples);
        assert_eq!(one.len(), 1);
    }

    #[test]
    fn the_served_table_sums_every_model() {
        let (first, second) = (status(100, 1.0, 1000, 300), status(20, 1.0, 1000, 0));
        let rows = list_served_rows(&[&first, &second]);
        let figures: Vec<Option<&str>> = rows.iter().map(|row| row.figures[0].as_deref()).collect();
        assert_eq!(
            figures,
            [Some("4"), Some("2,000"), Some("15%"), Some("120")]
        );
        assert_eq!(list_served_rows(&[])[2].figures[0], None);
    }
}
