//! The Models tab: one model at a time. A row of chips names each model, in
//! its color, with what it does; arrows slide the row when it holds more
//! chips than fit. Under it is the line of the chosen model's states'
//! figures.

use eremite_status_view::status::{ModelStatus, Phase};
use gpui::{
    AnyElement, ClickEvent, Context, Div, FontWeight, IntoElement, ParentElement, SharedString,
    Stateful, Styled, div, prelude::*, px, rgb, rgba,
};

use crate::feed::{ServedModel, ServerStatus};
use crate::text::{format_percent, render_message};
use crate::theme;

/// The height of a model's chip.
const CHIP_HEIGHT: f32 = 26.0;
/// The width of a model's dot in its chip.
const CHIP_DOT_SIZE: f32 = 8.0;
/// The width of an arrow button beside the chips.
const ARROW_WIDTH: f32 = 24.0;
/// The share of an arrow button's look that shows while it cannot slide the
/// chips further.
const DISABLED_OPACITY: f32 = 0.3;
/// The words of the plans of a request's start, in the order that the
/// terminal UI shows them.
const PLAN_WORDS: [&str; 5] = ["cold", "continued", "repeated", "forked", "loaded"];

/// What the Models tab chose.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ModelsChoice {
    /// The chosen model's index in the server's models.
    pub model: usize,
    /// The index of the first chip that the chip row shows.
    pub first_chip: usize,
}

/// Returns the Models tab of `status`, with what `choice` chose. A click
/// changes the choice that `choice_of` finds in the window's view `V`.
pub fn render_models<V: 'static>(
    status: &ServerStatus,
    choice: ModelsChoice,
    choice_of: fn(&mut V) -> &mut ModelsChoice,
    cx: &mut Context<V>,
) -> AnyElement {
    let Some(last) = status.models.len().checked_sub(1) else {
        return render_message("The server serves no models".into());
    };
    let model = choice.model.min(last);
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .px(theme::MARGIN)
        .pb(theme::MARGIN)
        .child(render_chips(status, choice, choice_of, cx))
        .child(render_states(&status.models[model].status))
        .into_any_element()
}

/// Returns the row of the models' chips from the first one that `choice`
/// shows, between the arrows that slide it by one chip.
fn render_chips<V: 'static>(
    status: &ServerStatus,
    choice: ModelsChoice,
    choice_of: fn(&mut V) -> &mut ModelsChoice,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let count = status.models.len();
    let first = choice.first_chip.min(count.saturating_sub(1));
    let chips: Vec<Stateful<Div>> = status
        .models
        .iter()
        .enumerate()
        .skip(first)
        .map(|(index, model)| {
            render_chip(index, model, index == choice.model).on_click(cx.listener(
                move |view, _: &ClickEvent, _, cx| {
                    choice_of(view).model = index;
                    cx.notify();
                },
            ))
        })
        .collect();
    let slide =
        |name: &'static str, glyph: &'static str, to: Option<usize>, cx: &mut Context<V>| {
            let arrow = div()
                .id(name)
                .flex_none()
                .w(px(ARROW_WIDTH))
                .h(px(CHIP_HEIGHT))
                .rounded_lg()
                .flex()
                .items_center()
                .justify_center()
                .text_size(theme::NAME_SIZE)
                .child(glyph);
            match to {
                Some(to) => arrow.bg(rgb(theme::PANEL)).on_click(cx.listener(
                    move |view, _: &ClickEvent, _, cx| {
                        choice_of(view).first_chip = to;
                        cx.notify();
                    },
                )),
                None => arrow.opacity(DISABLED_OPACITY),
            }
        };
    let earlier = slide("earlier-models", "‹", first.checked_sub(1), cx);
    let later = slide(
        "later-models",
        "›",
        (first + 1 < count).then_some(first + 1),
        cx,
    );
    div()
        .flex()
        .items_center()
        .gap_1()
        .child(earlier)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .flex()
                .gap_1p5()
                .children(chips),
        )
        .child(later)
}

/// Returns the chip of `model`, the model at `index`: its dot in its color, a
/// ring while it is not loaded; its name; and what it does. A chosen chip is
/// in the accent.
fn render_chip(index: usize, model: &ServedModel, chosen: bool) -> Stateful<Div> {
    let color = theme::model_color(index);
    let dot = div().flex_none().size(px(CHIP_DOT_SIZE)).rounded_full();
    let dot = if model.status.loaded {
        dot.bg(rgb(color))
    } else {
        dot.border_1().border_color(rgb(color))
    };
    let (name_ink, word_ink) = if chosen {
        (theme::ACCENT, theme::INK_SECONDARY)
    } else {
        (theme::INK, theme::INK_TERTIARY)
    };
    div()
        .id(("model-chip", index))
        .flex_none()
        .h(px(CHIP_HEIGHT))
        .px_3()
        .rounded_full()
        .flex()
        .items_center()
        .gap_1p5()
        .text_size(theme::SMALL_TEXT_SIZE)
        .border_1()
        .when(chosen, |chip| {
            chip.bg(rgba(theme::ACCENT_TINT))
                .border_color(rgba(theme::ACCENT_OUTLINE))
        })
        .when(!chosen, |chip| {
            chip.bg(rgb(theme::PANEL))
                .border_color(rgba(theme::HAIRLINE))
        })
        .child(dot)
        .child(
            div()
                .font_weight(if chosen {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .text_color(rgb(name_ink))
                .child(SharedString::from(model.id.clone())),
        )
        .child(
            div()
                .text_color(rgb(word_ink))
                .child(describe_model(&model.status)),
        )
}

/// Returns what a model does, for its chip: whether it loads, failed to load
/// or is not loaded, else its phase.
fn describe_model(status: &ModelStatus) -> &'static str {
    match (status.loaded, status.phase) {
        (_, Phase::Loading) => "loading",
        (false, _) if status.load_error.is_some() => "failed to load",
        (false, _) => "not loaded",
        (true, Phase::Prefill) => "prefill",
        (true, Phase::Decode) => "decoding",
        (true, Phase::Generating) => "generating",
        (true, Phase::Held) => "held",
        (true, Phase::Idle) => "idle",
    }
}

/// Returns the States of the model of `status`: the line of its states'
/// figures.
fn render_states(status: &ModelStatus) -> impl IntoElement {
    div()
        .text_size(theme::SMALL_TEXT_SIZE)
        .text_color(rgb(theme::INK_SECONDARY))
        .child(SharedString::from(describe_states(status)))
}

/// Returns the line of a model's states' figures: its sessions, the GiB that
/// the state cache counts for them, the share of the prompt tokens that came
/// from the state cache, and how many requests started with each plan.
fn describe_states(status: &ModelStatus) -> String {
    let sessions = match status.sessions.len() {
        1 => "1 session".to_string(),
        count => format!("{count} sessions"),
    };
    let totals = &status.totals;
    let reused = match totals.prompt_tokens {
        0 => "—".to_string(),
        prompt => format_percent(totals.reused_tokens as f64 / prompt as f64),
    };
    let plans: Vec<String> = PLAN_WORDS
        .iter()
        .map(|word| format!("{word} {}", status.plans.get(*word).copied().unwrap_or(0)))
        .collect();
    format!(
        "{sessions} · {:.2} GiB of states · {reused} of prompt tokens reused · {}",
        status.state_cache_gib,
        plans.join(" · ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// deepseek-v4.1-flash's status as the worker builds it: five sessions in
    /// the order of their tokens. Session 5 decodes request 5. Sessions 2, 3,
    /// 4 and 1 share their first 7 tokens, and all share 2.
    const STATUS: &str = r#"{
        "loaded": true, "phase": "decode", "state_cache_gib": 0.33,
        "requests": [{"request": 5, "status": "decoding", "session": 5,
                      "prompt_tokens": 23, "generated_tokens": 581}],
        "sessions": [
            {"session": 5, "tokens": 604, "idle_seconds": 0, "busy": true,
             "bytes": 53687091, "prompt_end": 23, "shared_with_next": 2},
            {"session": 2, "tokens": 550, "idle_seconds": 23, "busy": false,
             "bytes": 53687091, "prompt_end": 518, "shared_with_next": 7},
            {"session": 3, "tokens": 469, "idle_seconds": 30, "busy": false,
             "bytes": 53687091, "prompt_end": 437, "shared_with_next": 7},
            {"session": 4, "tokens": 434, "idle_seconds": 23, "busy": false,
             "bytes": 53687091, "prompt_end": 402, "shared_with_next": 7},
            {"session": 1, "tokens": 673, "idle_seconds": 44, "busy": false,
             "bytes": 53687091, "prompt_end": 625, "shared_with_next": 0}],
        "totals": {"requests": 4, "prompt_tokens": 1938, "reused_tokens": 12},
        "plans": {"cold": 1, "forked": 4}
    }"#;

    /// Returns the test's status.
    fn status() -> ModelStatus {
        serde_json::from_str(STATUS).expect("the worker's form")
    }

    #[test]
    fn the_figures_read_as_the_terminal_ui_reads_them() {
        let status = status();
        assert_eq!(
            describe_states(&status),
            "5 sessions · 0.33 GiB of states · 1% of prompt tokens reused · \
             cold 1 · continued 0 · repeated 0 · forked 4 · loaded 0"
        );
        assert_eq!(describe_model(&status), "decoding");
    }
}
