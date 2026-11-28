//! A dropdown: a button that shows the chosen one of a list of choices and
//! opens the list under it, as a Mac's pop-up button does. The view that
//! holds it keeps whether it is open.

use std::rc::Rc;

use gpui::{
    AnchoredPositionMode, AnyElement, BoxShadow, ClickEvent, Context, ElementId, FontWeight,
    InteractiveElement, IntoElement, MouseDownEvent, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, anchored, deferred, div, point, prelude::*, px, rgb, rgba,
    transparent_black,
};

use crate::icon::render_icon;
use crate::motion::fade_in;
use crate::scroll_bar::{BAR_GUTTER, keep_scroll_handle, render_scroll_bar};
use crate::smooth::{SmoothLook, render_smooth_ground};
use crate::theme;

/// The size of the chevron at the button's right.
const CHEVRON_SIZE: f32 = 12.0;
/// The gap between the button and its open list.
const LIST_GAP: f32 = 4.0;
/// The least width of the open list, under a narrow button: room for a
/// model's id.
const LIST_LEAST_WIDTH: f32 = 180.0;
/// The radius of the open list's corners.
const LIST_RADIUS: f32 = 10.0;
/// The room between the open list's border and its rows.
const LIST_PAD: f32 = 5.0;
/// The shadow under the open list: black at a low alpha.
const LIST_SHADOW: u32 = 0x0000002E;
/// How far the open list's shadow blurs: wide and soft.
const LIST_SHADOW_BLUR: f32 = 24.0;
/// How far the open list's shadow drops.
const LIST_SHADOW_DROP: f32 = 8.0;
/// The space between the open list and the window's edges.
const LIST_MARGIN: f32 = 8.0;
/// The most choices that show at once in the open list; more scroll.
const LIST_ROWS: usize = 8;
/// The height of the open list's title, which names what it chooses.
const TITLE_HEIGHT: f32 = 24.0;
/// The height of a choice in the open list.
const CHOICE_HEIGHT: f32 = 26.0;
/// The radius of a choice's corners, under the pointer: the list's, less
/// the room inside it, so that both round about the same centers.
const CHOICE_RADIUS: f32 = LIST_RADIUS - LIST_PAD;
/// The room at a row's ends: before the check mark's room, and after the
/// text. The title keeps the same room, so that it lines up with the marks.
const ROW_PAD: f32 = 9.0;
/// The width of the room of the check mark before each choice.
const CHECK_WIDTH: f32 = 20.0;
/// The mark before the chosen choice.
const CHECK_MARK: &str = "✓";
/// The order in which a dropdown's open list paints: over the views.
const LIST_PRIORITY: usize = 1;

/// An action of a dropdown on the view `V` that holds it.
pub type DropdownAction<V> = Rc<dyn Fn(&mut V, &mut Context<V>)>;
/// The action that takes a choice, by its place in the list, in the view
/// `V` that holds the dropdown.
pub type DropdownPick<V> = Rc<dyn Fn(&mut V, usize, &mut Context<V>)>;

/// What a dropdown does when clicked, in the view `V` that holds it.
pub struct DropdownActions<V> {
    /// Opens the list, at a click on the closed button.
    pub open: DropdownAction<V>,
    /// Closes the list, at a press outside it: on the button too, so that a
    /// click there closes it.
    pub close: DropdownAction<V>,
    /// Takes the choice at its place in the list, and closes the list.
    pub pick: DropdownPick<V>,
}

/// Returns the dropdown named `key`, `width` wide, which shows
/// `choices[chosen]`, and the list of `choices` under it while `open`:
/// under `title`, which names what it chooses, the chosen one checked. The
/// list is at least as wide as the button, so that nothing behind the
/// button shows beside it, and fades in. Its clicks do as `actions` says.
pub fn render_dropdown<V: 'static>(
    (key, title): (&str, &str),
    (choices, chosen): (&[SharedString], usize),
    width: f32,
    open: bool,
    actions: DropdownActions<V>,
    cx: &mut Context<V>,
) -> AnyElement {
    let label = choices.get(chosen).cloned().unwrap_or_default();
    let open_list = actions.open.clone();
    // The button is a well, as a text field is: a light gray ground that
    // darkens under the pointer.
    let button = div()
        .id(ElementId::Name(format!("{key}-button").into()))
        .debug_selector(|| format!("{key}-button"))
        .w_full()
        .h(theme::WELL_HEIGHT)
        .px(theme::WELL_PAD)
        .flex()
        .items_center()
        .justify_between()
        .gap_1()
        .rounded(theme::WELL_RADIUS)
        .bg(rgba(theme::WELL))
        .hover(|button| button.bg(rgba(theme::WELL_HOVER)))
        .text_size(theme::TEXT_SIZE)
        .child(div().min_w_0().truncate().child(label))
        .child(
            div()
                .flex_none()
                .text_color(rgb(theme::INK_SECONDARY))
                .child(render_icon("icons/chevron-down.svg", CHEVRON_SIZE)),
        )
        // While the list is open, the press on the button closes it, as a
        // press outside the list: the click then does nothing.
        .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
            if !open {
                open_list(view, cx);
            }
        }));
    let list = open.then(|| {
        let close = actions.close.clone();
        let rows_key = SharedString::from(format!("{key}-rows"));
        let scroll = keep_scroll_handle(rows_key.clone(), cx);
        let rows = choices.iter().enumerate().map(|(place, choice)| {
            let pick = actions.pick.clone();
            div()
                .id(ElementId::Name(format!("{key}-choice-{place}").into()))
                .flex_none()
                .h(px(CHOICE_HEIGHT))
                .px(px(ROW_PAD))
                .flex()
                .items_center()
                .rounded(px(CHOICE_RADIUS))
                .hover(|row| row.bg(rgba(theme::TRACK)))
                .child(
                    div()
                        .flex_none()
                        .w(px(CHECK_WIDTH))
                        .font_weight(FontWeight::SEMIBOLD)
                        .when(place == chosen, |check| check.child(CHECK_MARK)),
                )
                .child(div().min_w_0().truncate().child(choice.clone()))
                .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| pick(view, place, cx)))
        });
        let title = div()
            .flex_none()
            .h(px(TITLE_HEIGHT))
            .px(px(ROW_PAD))
            .flex()
            .items_center()
            .text_size(theme::SMALL_TEXT_SIZE)
            .text_color(rgb(theme::INK_TERTIARY))
            .child(SharedString::from(title.to_string()));
        // Past LIST_ROWS choices, the rows scroll under the title, with a
        // scroll bar in a gutter that reaches into the list's padding.
        let scrolls = choices.len() > LIST_ROWS;
        let rows = div()
            .id(ElementId::Name(rows_key.clone()))
            .max_h(px(LIST_ROWS as f32 * CHOICE_HEIGHT))
            .overflow_y_scroll()
            .track_scroll(&scroll)
            .when(scrolls, |rows| rows.mr(px(-LIST_PAD)).pr(BAR_GUTTER))
            .flex()
            .flex_col()
            .children(rows)
            .child(render_scroll_bar(rows_key, &scroll, BAR_GUTTER));
        let shadow = BoxShadow {
            color: rgba(LIST_SHADOW).into(),
            offset: point(px(0.0), px(LIST_SHADOW_DROP)),
            blur_radius: px(LIST_SHADOW_BLUR),
            spread_radius: px(0.0),
        };
        let panel = div()
            .id(ElementId::Name(format!("{key}-list").into()))
            .debug_selector(|| format!("{key}-list"))
            .occlude()
            .min_w(px(width.max(LIST_LEAST_WIDTH)))
            .p(px(LIST_PAD))
            .flex()
            .flex_col()
            .rounded(px(LIST_RADIUS))
            .border_1()
            .border_color(transparent_black())
            .shadow(vec![shadow])
            .child(render_smooth_ground(SmoothLook {
                radius: px(LIST_RADIUS),
                fill: Some(rgb(theme::GROUND)),
                border: Some((px(1.0), rgba(theme::HAIRLINE))),
            }))
            .text_size(theme::TEXT_SIZE)
            .font_weight(FontWeight::NORMAL)
            .text_color(rgb(theme::INK))
            .child(title)
            .child(rows)
            .on_mouse_down_out(cx.listener(move |view, _: &MouseDownEvent, _, cx| close(view, cx)));
        let list = deferred(
            anchored()
                .position_mode(AnchoredPositionMode::Local)
                .position(point(px(0.0), theme::WELL_HEIGHT + px(LIST_GAP)))
                .snap_to_window_with_margin(px(LIST_MARGIN))
                .child(fade_in(
                    panel,
                    ElementId::Name(format!("{key}-list-fade").into()),
                )),
        )
        .with_priority(LIST_PRIORITY);
        // The list's place counts from where it is laid out: at the
        // dropdown's top left corner, not under the button.
        div().absolute().top_0().left_0().child(list)
    });
    div()
        .relative()
        .w(px(width))
        .child(button)
        .children(list)
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Modifiers, Render, TestAppContext, Window};

    /// How far the tests' dropdown lies from the window's top and left edges.
    const PLACE: f32 = 40.0;
    /// The width of the tests' dropdown.
    const WIDTH: f32 = 200.0;
    /// How far into a choice, from the list's left edge, a click lands.
    const INTO_CHOICE: f32 = 20.0;

    /// A window with a dropdown of two choices, which keeps the choice that
    /// its list took.
    struct OneDropdown {
        /// Whether the list is open.
        open: bool,
        /// The place of the choice that the list took, once it took one.
        picked: Option<usize>,
    }

    impl Render for OneDropdown {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let choices = [SharedString::from("first"), SharedString::from("second")];
            let actions = DropdownActions {
                open: Rc::new(|view: &mut OneDropdown, cx: &mut Context<OneDropdown>| {
                    view.open = true;
                    cx.notify();
                }),
                close: Rc::new(|view: &mut OneDropdown, cx: &mut Context<OneDropdown>| {
                    view.open = false;
                    cx.notify();
                }),
                pick: Rc::new(
                    |view: &mut OneDropdown, place, cx: &mut Context<OneDropdown>| {
                        view.picked = Some(place);
                        view.open = false;
                        cx.notify();
                    },
                ),
            };
            let named = ("test", "Test");
            let dropdown = render_dropdown(named, (&choices, 1), WIDTH, self.open, actions, cx);
            let placed = div()
                .absolute()
                .top(px(PLACE))
                .left(px(PLACE))
                .w(px(WIDTH))
                .child(dropdown);
            div().size_full().child(placed)
        }
    }

    /// The open list is at least as wide as its button, so that nothing
    /// behind the button shows beside the list.
    #[gpui::test]
    fn the_open_list_is_at_least_as_wide_as_its_button(cx: &mut TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| OneDropdown {
            open: true,
            picked: None,
        });
        let button = cx.debug_bounds("test-button");
        let button = button.expect("the dropdown showed no button");
        let list = cx.debug_bounds("test-list");
        let list = list.expect("the dropdown showed no list");
        assert!(
            list.size.width >= button.size.width,
            "the list is {:?} wide, its button {:?}",
            list.size.width,
            button.size.width
        );
    }

    /// The open list lies right under its button: a click just under the
    /// button, past the gap, the list's room and its title, takes the first
    /// choice.
    #[gpui::test]
    fn the_open_list_lies_right_under_its_button(cx: &mut TestAppContext) {
        let (view, cx) = cx.add_window_view(|_, _| OneDropdown {
            open: true,
            picked: None,
        });
        let first = point(
            px(PLACE + INTO_CHOICE),
            px(PLACE)
                + theme::WELL_HEIGHT
                + px(LIST_GAP + LIST_PAD + TITLE_HEIGHT + CHOICE_HEIGHT / 2.0),
        );
        cx.simulate_click(first, Modifiers::none());
        assert_eq!(view.read_with(cx, |view, _| view.picked), Some(0));
    }
}
