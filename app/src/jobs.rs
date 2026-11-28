//! The Jobs view of the Models tab, for a model that makes images, videos or
//! transcripts: the job that runs, with its stages and its steps; the jobs
//! that wait; and the model's figures since the start.

use eremite_status_view::status::{Activity, Counters, ModelStatus, Request};
use gpui::{
    AnyElement, FontWeight, IntoElement, ParentElement, SharedString, Styled, div, prelude::*, px,
    rgb, rgba,
};

use crate::feed::{Kind, ServedModel};
use crate::smooth::{SmoothLook, render_smooth_ground};
use crate::text::{format_count, render_message, section_label};
use crate::theme;
use crate::tooltip::show_on_hover;

/// The height of a stage's segment in a job's stages.
const STAGE_HEIGHT: f32 = 10.0;
/// The space between two segments of a job's stages.
const STAGE_GAP: f32 = 2.0;
/// The share of a model's color in a segment that runs, the rest white.
const RUNNING_SHARE: f32 = 0.45;
/// The engine's stage of a job that encodes its prompt.
const PROMPT_STAGE: u64 = 1;

/// What a job makes, and where the engine counts its stage and steps.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Work {
    /// The name of one thing that a job makes, and of more than one.
    names: (&'static str, &'static str),
    /// The engine's stage of the running job: 0 none, 1 the prompt, 2 the
    /// steps.
    stage: u64,
    /// The running job's step, from 1, or 0 outside its steps.
    step: u64,
    /// The running job's steps.
    steps: u64,
}

/// Returns what jobs of `kind` make, read from `counters`: images or videos,
/// with their stage and steps; transcripts have no stages.
fn find_work(kind: Kind, counters: &Counters) -> Work {
    match kind {
        Kind::Image => Work {
            names: ("image", "images"),
            stage: counters.image_stage,
            step: counters.image_step,
            steps: counters.image_steps_total,
        },
        Kind::Video => Work {
            names: ("video", "videos"),
            stage: counters.video_stage,
            step: counters.video_step,
            steps: counters.video_steps_total,
        },
        Kind::Chat | Kind::Decision | Kind::Transcription | Kind::Other => Work {
            names: ("job", "jobs"),
            stage: 0,
            step: 0,
            steps: 0,
        },
    }
}

/// Returns the Jobs view of `model`, the model at `index`: the job that runs,
/// the jobs that wait, and its figures since the start.
pub fn render_jobs(model: &ServedModel, index: usize) -> AnyElement {
    let status = &model.status;
    let work = find_work(model.kind, &status.engine_counters);
    let color = theme::model_color(index);
    let running = status
        .requests
        .iter()
        .find(|request| request.status != Activity::Waiting);
    let waiting: Vec<&Request> = status
        .requests
        .iter()
        .filter(|request| request.status == Activity::Waiting)
        .collect();
    let current = match running {
        Some(request) => render_running(request, work, color).into_any_element(),
        None => render_message("No job runs".into()),
    };
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .children(render_figures(model.kind, status, work))
        .child(div().flex_none().child(current))
        .when(!waiting.is_empty(), |view| {
            view.child(section_label("Waiting")).children(
                waiting
                    .into_iter()
                    .map(|request| render_waiting(request, work)),
            )
        })
        .into_any_element()
}

/// Returns the job that runs: its number and what it makes, its stages and
/// steps, and how many of its images or videos are done.
fn render_running(request: &Request, work: Work, color: u32) -> impl IntoElement {
    let (made, asked) = count_made(request);
    let things = if asked == 1 {
        work.names.0
    } else {
        work.names.1
    };
    div()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .child(render_smooth_ground(SmoothLook {
            radius: theme::TILE_RADIUS,
            fill: Some(rgb(theme::PANEL)),
            border: None,
        }))
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(SharedString::from(format!("#{}", request.id))),
                )
                .child(
                    div()
                        .text_color(rgb(theme::INK_SECONDARY))
                        .child(SharedString::from(format!("{made} of {asked} {things}"))),
                ),
        )
        .when(work.steps > 0 || work.stage == PROMPT_STAGE, |card| {
            card.child(render_stages(work, color))
        })
}

/// Returns the stages of the running job: the prompt, then each step, done in
/// the model's color, running in a tint of it, and to come on the track.
fn render_stages(work: Work, color: u32) -> impl IntoElement {
    let running = theme::tint(color, RUNNING_SHARE);
    // The prompt is done once the steps begin.
    let prompt = if work.stage == PROMPT_STAGE {
        running
    } else {
        color
    };
    let steps = (1..=work.steps).map(move |step| {
        let fill = match step.cmp(&work.step) {
            std::cmp::Ordering::Less => color,
            std::cmp::Ordering::Equal => running,
            std::cmp::Ordering::Greater => theme::TRACK,
        };
        (format!("Step {step} of {}", work.steps), fill)
    });
    let segments = std::iter::once(("Prompt".to_string(), prompt)).chain(steps);
    div()
        .flex()
        .gap(px(STAGE_GAP))
        .children(segments.enumerate().map(|(index, (tip, fill))| {
            let segment = div()
                .id(("stage", index))
                .flex_1()
                .h(px(STAGE_HEIGHT))
                .rounded_full()
                .block_mouse_except_scroll()
                .on_hover(show_on_hover(tip));
            if fill == theme::TRACK {
                segment.bg(rgba(fill))
            } else {
                segment.bg(rgb(fill))
            }
        }))
}

/// Returns a job that waits: its number and what it asks for.
fn render_waiting(request: &Request, work: Work) -> impl IntoElement {
    let (_, asked) = count_made(request);
    let things = if asked == 1 {
        work.names.0
    } else {
        work.names.1
    };
    div()
        .flex()
        .gap_2()
        .text_size(theme::SMALL_TEXT_SIZE)
        .child(
            div()
                .font_weight(FontWeight::SEMIBOLD)
                .child(SharedString::from(format!("#{}", request.id))),
        )
        .child(
            div()
                .text_color(rgb(theme::INK_SECONDARY))
                .child(SharedString::from(format!("{asked} {things}"))),
        )
}

/// Returns how many images or videos `request` has made, and asked for. A
/// job that makes neither counts as one.
fn count_made(request: &Request) -> (u64, u64) {
    if request.images_requested > 0 {
        (request.generated_images, request.images_requested)
    } else if request.videos_requested > 0 {
        (request.generated_videos, request.videos_requested)
    } else {
        (0, 1)
    }
}

/// Returns what a model of `kind` made since the start, as `counters` count
/// it: its images or videos, their seconds and their steps. None for a kind
/// whose work the engine does not count, such as transcripts.
fn find_made(kind: Kind, counters: &Counters) -> Option<(u64, f64, u64)> {
    match kind {
        Kind::Image => Some((
            counters.generated_images,
            counters.image_seconds,
            counters.image_steps,
        )),
        Kind::Video => Some((
            counters.generated_videos,
            counters.video_seconds,
            counters.video_steps,
        )),
        Kind::Chat | Kind::Decision | Kind::Transcription | Kind::Other => None,
    }
}

/// Returns the model's figures since the start: what it made, and its mean
/// seconds for each of them and for each step. None for a model whose work
/// the engine does not count.
fn render_figures(kind: Kind, status: &ModelStatus, work: Work) -> Option<impl IntoElement> {
    let (made, seconds, steps) = find_made(kind, &status.engine_counters)?;
    let figure = |id: &'static str, text: String, tip: String| {
        div()
            .id(id)
            .text_size(theme::SMALL_TEXT_SIZE)
            .font_weight(FontWeight::SEMIBOLD)
            .child(SharedString::from(text))
            .block_mouse_except_scroll()
            .on_hover(show_on_hover(tip))
    };
    let things = if made == 1 {
        work.names.0
    } else {
        work.names.1
    };
    let mut row = div().flex().gap_4().child(figure(
        "made",
        format!("{} {things}", format_count(made as f64)),
        format!(
            "Made since the start: {} {things}",
            format_count(made as f64)
        ),
    ));
    if made > 0 {
        let each = seconds / made as f64;
        row = row.child(figure(
            "seconds-each",
            format!("{each:.1} s each"),
            format!("Seconds for each {}, since the start", work.names.0),
        ));
    }
    if steps > 0 {
        let step = seconds / steps as f64;
        row = row.child(figure(
            "seconds-step",
            format!("{step:.1} s a step"),
            "Seconds for each step, since the start".into(),
        ));
    }
    Some(row)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_job_counts_what_it_makes_and_its_kind_gives_its_counters() {
        let request = |images: u64, videos: u64| Request {
            images_requested: images,
            generated_images: images.saturating_sub(1),
            videos_requested: videos,
            ..Request::default()
        };
        assert_eq!(count_made(&request(2, 0)), (1, 2));
        assert_eq!(count_made(&request(0, 1)), (0, 1));
        assert_eq!(count_made(&request(0, 0)), (0, 1));
        let counters = Counters {
            image_stage: 2,
            image_step: 4,
            image_steps_total: 6,
            video_stage: 1,
            ..Counters::default()
        };
        let image = find_work(Kind::Image, &counters);
        assert_eq!((image.stage, image.step, image.steps), (2, 4, 6));
        assert_eq!(image.names, ("image", "images"));
        assert_eq!(find_work(Kind::Video, &counters).stage, 1);
        assert_eq!(find_work(Kind::Transcription, &counters).steps, 0);
        // the engine counts images and videos, not transcripts
        let made = Counters {
            generated_videos: 2,
            video_seconds: 30.0,
            video_steps: 10,
            ..Counters::default()
        };
        assert_eq!(find_made(Kind::Video, &made), Some((2, 30.0, 10)));
        assert_eq!(find_made(Kind::Image, &made), Some((0, 0.0, 0)));
        assert_eq!(find_made(Kind::Transcription, &made), None);
    }
}
