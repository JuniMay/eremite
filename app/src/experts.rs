//! The Experts view of the Models tab: where the routed experts were that a
//! decoding request's latest tokens chose. Its line gives the model's hit
//! rate and read wait and the chosen request's speed, with a choice of the
//! decoding requests. The map has a row for each layer with routed experts
//! and a column for each expert. The latest token's experts show in the color
//! of where each one was, and those of the tokens before it in gray. At the
//! right, each layer's bar shares out the experts of all those tokens by where
//! each one was.

use std::rc::Rc;

use eremite_status_view::samples::Samples;
use eremite_status_view::status::{Activity, Counters, ModelStatus, Request, Route};
use gpui::{
    AnyElement, Bounds, Context, FontWeight, IntoElement, ParentElement, SharedString, Styled,
    Window, canvas, div, fill, point, prelude::*, px, relative, rgb, rgba, size,
};

use crate::bar::{BarPart, render_bar};
use crate::models::ModelsChoice;
use crate::scroll_bar::{keep_scroll_handle, render_scroll_bar};
use crate::segmented::{SegmentPick, SegmentedLook, render_segmented};
use crate::text::{format_count, format_duration, render_message};
use crate::theme;
use crate::tooltip::show_on_hover;

/// The places where an expert was when a token chose it, in the engine's
/// order: in memory, read ahead, late, substituted, from the SSD.
const SOURCES: usize = 5;
/// The place of an expert read from the SSD: the last. The map takes it for
/// a place that it does not know, as the terminal UI does.
const FROM_SSD: usize = SOURCES - 1;
/// The names of where an expert was, in the engine's order.
const SOURCE_NAMES: [&str; SOURCES] = [
    "in memory",
    "read ahead",
    "late",
    "substituted",
    "from the SSD",
];
/// The height of a layer's row: 40 layers take 400 points, as in the design.
const MAP_ROW_HEIGHT: f32 = 10.0;
/// The height of a mark of the latest token's expert: the row less a point
/// above and below, so that two rows' marks never touch.
const LATEST_MARK_HEIGHT: f32 = MAP_ROW_HEIGHT - 2.0;
/// The height of a mark of an earlier token's expert: smaller than the
/// latest's, so that the latest stands out.
const EARLIER_MARK_HEIGHT: f32 = MAP_ROW_HEIGHT - 6.0;
/// How much wider than its column a mark of the latest token is, so that a
/// thin column still shows its color.
const LATEST_MARK_SPREAD: f32 = 1.4;
/// How much narrower than its column a mark of an earlier token is, so that
/// marks side by side stay apart.
const EARLIER_MARK_GAP: f32 = 0.4;
/// The narrowest mark of an earlier token, so that a thin column still shows
/// it.
const EARLIER_MARK_LEAST_WIDTH: f32 = 1.6;
/// The inset of a row's ground above and below, so that the rows stand
/// apart.
const ROW_GROUND_INSET: f32 = 2.0;
/// The width of a line of the map's grid.
const GRID_LINE_WIDTH: f32 = 0.5;
/// The experts between two lines of the grid and two numbers along the top,
/// as in the terminal UI.
const EXPERTS_PER_MARK: usize = 64;
/// The layers between two layer labels: the first layer has one, then every
/// fifth.
const LAYERS_PER_LABEL: usize = 5;
/// The width of the layers' labels at the left: room for "layer 40" at the
/// label size.
const LAYER_LABEL_WIDTH: f32 = 56.0;
/// The width of the layers' bars at the right, as in the design.
const LAYER_BAR_WIDTH: f32 = 96.0;
/// The height of a layer's bar: the row less its ground's insets.
const LAYER_BAR_HEIGHT: f32 = MAP_ROW_HEIGHT - 2.0 * ROW_GROUND_INSET;
/// The height of the experts' numbers along the top of the map.
const AXIS_HEIGHT: f32 = 16.0;

/// The map of the experts that a decoding request's latest tokens chose.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertMap {
    /// The layers with routed experts: the map's rows.
    pub layers: usize,
    /// The experts of each such layer: the map's columns.
    pub experts: usize,
    /// The tokens whose experts the map shows.
    pub tokens: usize,
    /// The experts that the latest token chose: each its layer, its expert and
    /// where it was.
    pub latest: Vec<(usize, usize, usize)>,
    /// The experts that the tokens before the latest chose and the latest did
    /// not: each its layer and its expert.
    pub earlier: Vec<(usize, usize)>,
    /// Each layer's experts of all the tokens, counted by where each one was.
    pub tallies: Vec<[u32; SOURCES]>,
}

/// Returns whether the model whose engine counters are `counters` has routed
/// experts to show.
pub fn has_experts(counters: &Counters) -> bool {
    counters.routed_layers > 0 && counters.experts_per_layer > 0 && counters.experts_per_row > 0
}

/// Lists the experts that `route` chose in each of `layers` layers of
/// `experts` experts, `per_layer` in each layer: each its layer, its expert
/// and where it was. It leaves out an expert past the layer's experts, and
/// takes a place that it does not know for the SSD.
fn list_choices(
    route: &Route,
    layers: usize,
    per_layer: usize,
    experts: usize,
) -> Vec<(usize, usize, usize)> {
    (0..layers)
        .flat_map(|layer| (layer * per_layer..(layer + 1) * per_layer).map(move |j| (layer, j)))
        .filter_map(|(layer, j)| {
            let expert = usize::from(*route.experts.get(j)?);
            let source = usize::from(*route.sources.get(j)?).min(FROM_SSD);
            (expert < experts).then_some((layer, expert, source))
        })
        .collect()
}

/// Lays out the map of the experts that `request`'s latest tokens chose, for
/// a model whose engine counters are `counters`. Returns None for a model
/// without routed experts, and for a request whose tokens chose none yet.
pub fn lay_out_expert_map(counters: &Counters, request: &Request) -> Option<ExpertMap> {
    if !has_experts(counters) {
        return None;
    }
    let layers = counters.routed_layers as usize;
    let experts = counters.experts_per_layer as usize;
    let per_layer = counters.experts_per_row as usize / layers;
    let (latest_route, earlier_routes) = request.routes.split_last()?;
    let latest = list_choices(latest_route, layers, per_layer, experts);
    let mut earlier: Vec<(usize, usize)> = earlier_routes
        .iter()
        .flat_map(|route| list_choices(route, layers, per_layer, experts))
        .map(|(layer, expert, _)| (layer, expert))
        .filter(|&chosen| {
            !latest
                .iter()
                .any(|&(layer, expert, _)| (layer, expert) == chosen)
        })
        .collect();
    earlier.sort_unstable();
    earlier.dedup();
    let mut tallies = vec![[0; SOURCES]; layers];
    for route in &request.routes {
        for (layer, _, source) in list_choices(route, layers, per_layer, experts) {
            tallies[layer][source] += 1;
        }
    }
    Some(ExpertMap {
        layers,
        experts,
        tokens: request.routes.len(),
        latest,
        earlier,
        tallies,
    })
}

/// Describes where the latest token's experts of layer `layer` of `map` were,
/// for the row's tooltip: the layer, then each place with its experts.
fn describe_layer(map: &ExpertMap, layer: usize) -> String {
    let places: Vec<String> = (0..SOURCES)
        .filter_map(|source| {
            let experts: Vec<String> = map
                .latest
                .iter()
                .filter(|&&(at, _, from)| at == layer && from == source)
                .map(|&(_, expert, _)| expert.to_string())
                .collect();
            (!experts.is_empty())
                .then(|| format!("{} {}", experts.join(", "), SOURCE_NAMES[source]))
        })
        .collect();
    format!("Layer {}, latest token: {}", layer + 1, places.join("; "))
}

/// Returns the decoding requests of the model of `status`, with the one that
/// the Experts view shows: request `chosen` while it decodes, or else the
/// first.
pub fn find_decoding_requests(
    status: &ModelStatus,
    chosen: Option<u64>,
) -> (Vec<&Request>, Option<&Request>) {
    let requests: Vec<&Request> = status
        .requests
        .iter()
        .filter(|request| request.status == Activity::Decoding)
        .collect();
    let shown = chosen
        .and_then(|id| requests.iter().copied().find(|request| request.id == id))
        .or(requests.first().copied());
    (requests, shown)
}

/// Returns a figure of the Experts view's line: `value` in bold, then `what`,
/// with `tip` on hover.
fn render_figure(key: &'static str, value: String, what: &str, tip: String) -> impl IntoElement {
    div()
        .id(key)
        .flex_none()
        .flex()
        .gap_1()
        .text_size(theme::SMALL_TEXT_SIZE)
        .text_color(rgb(theme::INK_SECONDARY))
        .child(
            div()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(rgb(theme::INK))
                .child(SharedString::from(value)),
        )
        .child(SharedString::from(what.to_string()))
        .block_mouse_except_scroll()
        .on_hover(show_on_hover(tip))
}

/// Returns the Experts view of the model at `model` of `status`: its line of
/// figures, from `samples`, with the choice of its decoding requests, and the
/// map of the chosen request's experts. A click on a request changes the
/// choice that `choice_of` finds in the window's view `V`.
pub fn render_experts<V: 'static>(
    status: &ModelStatus,
    (samples, model): (&Samples, usize),
    (choice, choice_of): (ModelsChoice, fn(&mut V) -> &mut ModelsChoice),
    (window, cx): (&mut Window, &mut Context<V>),
) -> AnyElement {
    let recent = samples.windows.recent;
    let over = format_duration(recent as u64);
    let hit = samples.find_mean(recent, |sample| sample.models.get(model)?.hit);
    let wait = samples.find_mean(recent, |sample| sample.models.get(model)?.read_wait_ms);
    let (requests, shown) = find_decoding_requests(status, choice.request);
    let speed = shown.and_then(|request| samples.find_request_speed(request.id));
    let mut line = div()
        .flex()
        .items_center()
        .gap(theme::GAP)
        .child(render_figure(
            "expert-hit-rate",
            hit.map_or("—".into(), |share| format!("{:.1}%", 100.0 * share)),
            "hit rate",
            format!(
                "The experts in memory, read ahead or late, of those that the decoded tokens chose in the last {over}"
            ),
        ))
        .child(render_figure(
            "expert-read-wait",
            wait.map_or("—".into(), |ms| format!("{ms:.1} ms")),
            "read wait per token",
            format!("The time that each decoded token waited for expert reads in the last {over}"),
        ));
    if let Some(request) = shown {
        line = line.child(render_figure(
            "request-speed",
            speed.map_or("—".into(), |speed| format!("{speed:.1}")),
            "tok/s",
            format!("Request #{} decodes this fast", request.id),
        ));
    }
    let line = line.child(div().flex_1());
    let line = match requests.len() {
        0 => line,
        _ => {
            let labels: Vec<SharedString> = requests
                .iter()
                .map(|request| SharedString::from(format!("#{}", request.id)))
                .collect();
            let ids: Vec<u64> = requests.iter().map(|request| request.id).collect();
            let look = SegmentedLook {
                chosen: shown.and_then(|shown| ids.iter().position(|&id| id == shown.id)),
                armed: None,
            };
            let pick: SegmentPick<V> = Rc::new(move |view, place, _, cx| {
                if let Some(&id) = ids.get(place) {
                    choice_of(view).request = Some(id);
                    cx.notify();
                }
            });
            line.child(render_segmented(
                "expert-request",
                &labels,
                look,
                pick,
                (window, cx),
            ))
        }
    };
    let map = shown.and_then(|request| lay_out_expert_map(&status.engine_counters, request));
    let body = match map {
        Some(map) => render_map(map, cx),
        None if shown.is_some() => {
            render_message("The request's tokens chose no experts yet".into())
        }
        None => render_message("No request is decoding".into()),
    };
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .gap(theme::GAP)
        .child(line)
        .child(body)
        .into_any_element()
}

/// Returns the map of `map`'s experts: the experts' numbers along the top,
/// then a row for each layer, with its label at the left and its bar at the
/// right. The rows scroll when they are more than the room holds.
fn render_map(map: ExpertMap, cx: &mut gpui::App) -> AnyElement {
    let map = Rc::new(map);
    // A number starts at its grid line. The map's end has a line but no
    // number, which would run into the bars' head.
    let marks: Vec<usize> = (0..map.experts).step_by(EXPERTS_PER_MARK).collect();
    let axis = div()
        .flex()
        .flex_none()
        .h(px(AXIS_HEIGHT))
        .child(div().flex_none().w(px(LAYER_LABEL_WIDTH)))
        .child(
            div()
                .flex_1()
                .relative()
                .text_size(theme::LABEL_SIZE)
                .text_color(rgb(theme::INK_TERTIARY))
                .children(marks.into_iter().map(|expert| {
                    div()
                        .absolute()
                        .left(relative(expert as f32 / map.experts as f32))
                        .child(SharedString::from(expert.to_string()))
                })),
        )
        .child(
            div()
                .flex_none()
                .w(px(LAYER_BAR_WIDTH))
                .pl_2()
                .text_size(theme::LABEL_SIZE)
                .text_color(rgb(theme::INK_TERTIARY))
                .child(SharedString::from(format!(
                    "{} tokens",
                    format_count(map.tokens as f64)
                ))),
        );
    let rows = (0..map.layers).map(|layer| render_layer_row(&map, layer));
    let scroll = keep_scroll_handle("expert-map", cx);
    div()
        .id("expert-map")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .track_scroll(&scroll)
        .mr(-theme::MARGIN)
        .pr(theme::MARGIN)
        .flex()
        .flex_col()
        .child(axis)
        .children(rows)
        .child(render_scroll_bar("expert-map", &scroll, theme::MARGIN))
        .into_any_element()
}

/// Returns the row of layer `layer` of `map`: its label, its experts, and its
/// bar.
fn render_layer_row(map: &Rc<ExpertMap>, layer: usize) -> impl IntoElement {
    let label = (layer == 0 || (layer + 1).is_multiple_of(LAYERS_PER_LABEL))
        .then(|| SharedString::from(format!("layer {}", layer + 1)));
    let painted = map.clone();
    let experts = canvas(
        |_, _, _| (),
        move |bounds, _, window, _| paint_layer(&painted, layer, bounds, window),
    )
    .size_full();
    let total: u32 = map.tallies[layer].iter().sum();
    let parts: Vec<BarPart> = (0..SOURCES)
        .filter(|&source| map.tallies[layer][source] > 0)
        .map(|source| {
            let share = f64::from(map.tallies[layer][source]) / f64::from(total.max(1));
            BarPart {
                share,
                color: theme::EXPERT_SOURCES[source],
                tip: Some(format!("{:.0}% {}", 100.0 * share, SOURCE_NAMES[source])),
            }
        })
        .collect();
    div()
        .flex()
        .flex_none()
        .items_center()
        .h(px(MAP_ROW_HEIGHT))
        .child(
            div()
                .flex_none()
                .w(px(LAYER_LABEL_WIDTH))
                .pr_2()
                .flex()
                .justify_end()
                .text_size(theme::LABEL_SIZE)
                .text_color(rgb(theme::INK_TERTIARY))
                .children(label),
        )
        .child(
            div()
                .id(("expert-row", layer))
                .debug_selector(move || format!("expert-row-{layer}"))
                .flex_1()
                .h_full()
                .child(experts)
                .block_mouse_except_scroll()
                .on_hover(show_on_hover(describe_layer(map, layer))),
        )
        .child(
            div()
                .flex_none()
                .w(px(LAYER_BAR_WIDTH))
                .pl_2()
                .child(render_bar(
                    ("layer-bar", layer),
                    parts,
                    None,
                    px(LAYER_BAR_HEIGHT),
                )),
        )
}

/// Paints the row of layer `layer` of `map` in `bounds`: its ground, the
/// grid's lines, the earlier tokens' experts in gray, then the latest
/// token's in the colors of where each one was.
fn paint_layer(map: &ExpertMap, layer: usize, bounds: Bounds<gpui::Pixels>, window: &mut Window) {
    let column = bounds.size.width / map.experts as f32;
    let x = |expert: f32| bounds.origin.x + column * expert;
    let middle = bounds.origin.y + bounds.size.height / 2.0;
    let ground = Bounds::new(
        point(bounds.origin.x, bounds.origin.y + px(ROW_GROUND_INSET)),
        size(
            bounds.size.width,
            bounds.size.height - px(2.0 * ROW_GROUND_INSET),
        ),
    );
    window.paint_quad(fill(ground, rgba(theme::MAP_ROW)));
    for expert in (0..=map.experts).step_by(EXPERTS_PER_MARK) {
        let line = Bounds::new(
            point(
                x(expert as f32) - px(GRID_LINE_WIDTH / 2.0),
                bounds.origin.y,
            ),
            size(px(GRID_LINE_WIDTH), bounds.size.height),
        );
        window.paint_quad(fill(line, rgba(theme::MAP_GRID)));
    }
    let mark = |expert: usize, width: gpui::Pixels, height: f32| {
        Bounds::new(
            point(
                x(expert as f32 + 0.5) - width / 2.0,
                middle - px(height / 2.0),
            ),
            size(width, px(height)),
        )
    };
    let earlier_width = (column - px(EARLIER_MARK_GAP)).max(px(EARLIER_MARK_LEAST_WIDTH));
    for &(_, expert) in map.earlier.iter().filter(|&&(at, _)| at == layer) {
        let bounds = mark(expert, earlier_width, EARLIER_MARK_HEIGHT);
        let radius = earlier_width.min(px(EARLIER_MARK_HEIGHT)) / 2.0;
        window.paint_quad(fill(bounds, rgb(theme::EARLIER_EXPERT)).corner_radii(radius));
    }
    let latest_width = column + px(LATEST_MARK_SPREAD);
    for &(_, expert, source) in map.latest.iter().filter(|&&(at, _, _)| at == layer) {
        let bounds = mark(expert, latest_width, LATEST_MARK_HEIGHT);
        let radius = latest_width.min(px(LATEST_MARK_HEIGHT)) / 2.0;
        window.paint_quad(fill(bounds, rgb(theme::EXPERT_SOURCES[source])).corner_radii(radius));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up model with 3 layers of 8 experts, of which a token chooses
    /// 2 in each layer.
    fn make_counters() -> Counters {
        Counters {
            layers: 3,
            routed_layers: 3,
            experts_per_layer: 8,
            experts_per_row: 6,
            ..Counters::default()
        }
    }

    /// Returns a decoding request whose tokens chose `routes`: each the
    /// experts and where each one was.
    fn make_request(routes: &[(&[u16], &[u8])]) -> Request {
        Request {
            id: 12,
            status: Activity::Decoding,
            routes: routes
                .iter()
                .map(|&(experts, sources)| Route {
                    experts: experts.to_vec(),
                    sources: sources.to_vec(),
                })
                .collect(),
            ..Request::default()
        }
    }

    /// The map colors the latest token's experts by where each one was, keeps
    /// the earlier tokens' other experts gray, and tallies all of them by
    /// layer. It leaves out an expert past the layer's experts and takes an
    /// unknown place for the SSD.
    #[test]
    fn the_map_colors_the_latest_token_and_tallies_all_of_them() {
        let request = make_request(&[
            (&[1, 2, 3, 4, 5, 6], &[0, 1, 0, 4, 2, 9]),
            (&[1, 7, 3, 8, 0, 6], &[0, 0, 3, 0, 1, 4]),
        ]);
        let map = lay_out_expert_map(&make_counters(), &request).expect("a map");
        assert_eq!((map.layers, map.experts, map.tokens), (3, 8, 2));
        assert_eq!(
            map.latest,
            [(0, 1, 0), (0, 7, 0), (1, 3, 3), (2, 0, 1), (2, 6, 4)]
        );
        assert_eq!(map.earlier, [(0, 2), (1, 4), (2, 5)]);
        assert_eq!(
            map.tallies,
            [[3, 1, 0, 0, 0], [1, 0, 0, 1, 1], [0, 1, 1, 0, 2]]
        );
        assert_eq!(
            describe_layer(&map, 2),
            "Layer 3, latest token: 0 read ahead; 6 from the SSD"
        );
    }

    /// A model without routed experts has no map, and nor has a request whose
    /// tokens chose none yet.
    #[test]
    fn no_experts_give_no_map() {
        let request = make_request(&[(&[1, 2, 3, 4, 5, 6], &[0; 6])]);
        assert!(lay_out_expert_map(&Counters::default(), &request).is_none());
        assert!(lay_out_expert_map(&make_counters(), &make_request(&[])).is_none());
        assert!(!has_experts(&Counters::default()));
    }

    /// A window of the Experts view of a model, for the tests, with the Models
    /// tab's choice that the view's clicks change.
    struct ExpertsWindow(ModelStatus, Samples, ModelsChoice);

    impl gpui::Render for ExpertsWindow {
        fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let choice_of: fn(&mut ExpertsWindow) -> &mut ModelsChoice = |view| &mut view.2;
            div().size_full().flex().flex_col().child(render_experts(
                &self.0,
                (&self.1, 0),
                (self.2, choice_of),
                (window, cx),
            ))
        }
    }

    /// The Experts view draws a row for each layer with routed experts while a
    /// request decodes, and no map without one.
    #[gpui::test]
    fn the_view_draws_a_row_for_each_routed_layer(cx: &mut gpui::TestAppContext) {
        let windows = eremite_status_view::samples::Windows {
            now: 5.0,
            recent: 60.0,
            history: 60.0,
        };
        let request = make_request(&[(&[1, 2, 3, 4, 5, 6], &[0; 6])]);
        let mut status = ModelStatus {
            requests: vec![request],
            engine_counters: make_counters(),
            ..ModelStatus::default()
        };
        let (_, view) = cx.add_window_view(|_, _| {
            ExpertsWindow(
                status.clone(),
                Samples::new(windows),
                ModelsChoice::default(),
            )
        });
        assert!(view.debug_bounds("expert-row-0").is_some());
        assert!(view.debug_bounds("expert-row-2").is_some());
        assert!(view.debug_bounds("expert-row-3").is_none(), "3 layers only");
        status.requests.clear();
        let (_, view) = cx.add_window_view(|_, _| {
            ExpertsWindow(status, Samples::new(windows), ModelsChoice::default())
        });
        assert!(view.debug_bounds("expert-row-0").is_none());
    }

    /// The view shows the chosen request while it decodes, and else the first
    /// decoding request.
    #[test]
    fn the_view_shows_the_chosen_decoding_request_or_the_first() {
        let status: ModelStatus = serde_json::from_str(
            r#"{"requests": [
                {"request": 3, "status": "prefill"},
                {"request": 4, "status": "decoding"},
                {"request": 5, "status": "decoding"}]}"#,
        )
        .expect("the worker's form");
        let shown = |chosen| find_decoding_requests(&status, chosen).1.map(|r| r.id);
        assert_eq!(shown(None), Some(4));
        assert_eq!(shown(Some(5)), Some(5));
        assert_eq!(shown(Some(3)), Some(4), "a request that does not decode");
        assert_eq!(find_decoding_requests(&status, None).0.len(), 2);
    }
}
