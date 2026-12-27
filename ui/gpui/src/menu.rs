//! A cascading menu with pointer intent and animated row changes.
use crate::metrics;
use crate::{
    Design, Finish, Paint, design::Param::*, motion::Cues, navigation::Branches, place,
    surface::blend, widgets,
};
use gpui::{Context, MouseButton, MouseMoveEvent, div, prelude::*, px, rgb};
use std::time::Instant;
use widgets::{arrow_icon, check_mark, text};
/// Dismiss a transient surface on a press anywhere outside its real hit box.
/// The original event continues to the clicked control.
pub fn dismissible<V: 'static>(
    panel: gpui::Stateful<gpui::Div>,
    open: bool,
    close: impl Fn(&mut V, &mut Context<V>) + 'static,
    cx: &Context<V>,
) -> gpui::Stateful<gpui::Div> {
    panel.when(open, |node| {
        node.occlude()
            .on_mouse_down_out(cx.listener(move |view, _, _, cx| {
                close(view, cx);
                cx.notify();
            }))
    })
}
/// Blend label colors as the selection travels between rows.
fn menu_ink(d: Design, index: usize, row: Option<f32>) -> u32 {
    let covered = row.map_or(0., |v| (1. - (v - index as f32).abs()).clamp(0., 1.));
    blend(d.ink(), d.control_ink(), covered)
}
/// A two-level menu. The data stays with the caller. Positions are local
/// to the parent and the origin maps them into window coordinates.
pub struct CascadingMenu<'a> {
    /// Stable menu identifier.
    pub id: &'static str,
    /// Parent labels in display order.
    pub labels: &'a [String],
    /// Children of each parent, in the same order as the labels.
    pub children: &'a [Vec<String>],
    /// Top left corner of the parent panel.
    pub position: [f32; 2],
    /// Requested panel width in logical points.
    pub width: f32,
    /// Width and height available for the child menu.
    pub viewport: [f32; 2],
    /// Window coordinates of the drawing origin.
    pub origin: [f32; 2],
    /// Menu spacing, motion and palette.
    pub design: Design,
    /// Frame-local surface cache.
    pub paint: &'a Paint,
}
impl CascadingMenu<'_> {
    /// The owner supplies accessors for later events and drives the clock
    /// with Branches::advance and Branches::wake_up.
    pub fn render<V: 'static>(
        &self,
        tree: &mut Branches,
        state: fn(&mut V) -> &mut Branches,
        cues: fn(&mut V) -> &mut Cues,
        cx: &Context<V>,
    ) -> gpui::Stateful<gpui::Div> {
        let d = self.design;
        let w = self.width;
        if self.labels.is_empty()
            || self.labels.len() != self.children.len()
            || !tree.matches(self.children)
        {
            return widgets::group().id(self.id);
        }
        let p = d.inset();
        let row = d.list_row();
        let r = d.list_radius();
        let [left, top] = self.position;
        let shown = tree.fade.value;
        let rows = self.labels.len();
        let height = rows as f32 * row + 2. * p;
        let parent = [left, top - p * (1. - shown), w, height];
        let child_rect = tree.place_child(parent, row, p, self.origin, self.viewport);
        let mut root = widgets::group().id(self.id);
        if tree.open {
            root = root.child(
                widgets::group()
                    .id("branch-outside")
                    .occlude()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |g, _, _, cx| {
                            state(g).close();
                            cx.stop_propagation();
                            cx.notify()
                        }),
                    ),
            )
        }
        let mut parents = self
            .paint
            .layer(parent, r + p, Finish::Popup)
            .id("branches")
            .occlude()
            .opacity(shown)
            .child(self.paint.tinted(
                [
                    p,
                    p + row * tree.slide.value.clamp(0., (rows - 1) as f32),
                    w - 2. * p,
                    row,
                ],
                r,
                Finish::RaisedRow,
                d.ratio(SelectTint),
            ));
        for (i, title) in self.labels.iter().enumerate() {
            let ink = menu_ink(d, i, Some(tree.slide.value.clamp(0., (rows - 1) as f32)));
            let label = place(p, p + row * i as f32, w - 2. * p, row)
                .text_color(rgb(ink))
                .child(text(
                    [d.pad(), 0., w - 2. * p - d[Icon], row],
                    title.clone(),
                ))
                .when(tree.has_children(i), |v| {
                    v.child(arrow_icon(
                        w - 2. * p - d[Icon],
                        row * 0.5,
                        d[Icon],
                        if tree.left { std::f32::consts::PI } else { 0. },
                        ink,
                    ))
                });
            parents = parents.child(
                widgets::action(
                    d,
                    label,
                    ("branch", i),
                    title.clone(),
                    cues,
                    move |v, cx| {
                        let menu = state(v);
                        menu.switch(i);
                        if menu.has_children(i) {
                            menu.child = Some(0)
                        } else {
                            menu.select(0)
                        }
                        cx.notify()
                    },
                    cx,
                )
                .aria_expanded(i == tree.active && tree.has_children(i))
                .on_hover(cx.listener(move |g, on: &bool, win, cx| {
                    if *on {
                        state(g).hover(
                            i,
                            [
                                win.mouse_position().x.as_f32(),
                                win.mouse_position().y.as_f32(),
                            ],
                            Instant::now(),
                            d,
                        )
                    } else {
                        state(g).leave(i)
                    }
                    cx.notify()
                }))
                .on_mouse_move(cx.listener(move |g, e: &MouseMoveEvent, _, cx| {
                    state(g).hover(
                        i,
                        [e.position.x.as_f32(), e.position.y.as_f32()],
                        Instant::now(),
                        d,
                    );
                    cx.notify()
                })),
            )
        }
        let group = tree.visible_group();
        if !tree.has_children(group) || tree.child_opacity() <= 0. {
            return root.child(parents);
        }
        let interactive = tree.open && group == tree.active;
        let names = &self.children[group];
        let row = tree.child_pitch(row);
        let mut child = self
            .paint
            .layer(child_rect, r + p, Finish::Popup)
            .id("leaf-panel")
            .when(tree.open, |panel| panel.occlude())
            .opacity(tree.child_opacity());
        let mut content = place(0., 0., child_rect[2], child_rect[3])
            .overflow_hidden()
            .opacity(tree.label_opacity());
        if interactive && tree.child.is_some() {
            content = content.child(self.paint.tinted(
                [
                    p,
                    p + row * tree.mark.value.clamp(0., (names.len() - 1) as f32),
                    w - 2. * p,
                    row,
                ],
                r,
                Finish::RaisedRow,
                d.ratio(SelectTint),
            ))
        }
        for (i, title) in names.iter().enumerate() {
            let active = tree.selected == Some((group, i));
            let ink = menu_ink(
                d,
                i,
                tree.child
                    .map(|_| tree.mark.value.clamp(0., (names.len() - 1) as f32)),
            );
            let line = place(p, p + row * i as f32, w - 2. * p, row)
                .text_color(rgb(ink))
                .when(active, |v| {
                    v.child(check_mark(
                        d[Icon] * metrics::CHECK_COLUMN / 2.,
                        row / 2.,
                        d[Icon],
                        ink,
                        d,
                    ))
                })
                .child(text(
                    [d[Icon] + p, 0., w - 2. * p - d[Icon], row],
                    title.clone(),
                ));
            if !interactive {
                content = content.child(line);
                continue;
            }
            content = content.child(
                widgets::action(
                    d,
                    line,
                    ("leaf", i),
                    title.clone(),
                    cues,
                    move |v, cx| {
                        state(v).select(i);
                        cx.notify()
                    },
                    cx,
                )
                .aria_selected(active)
                .on_mouse_move(cx.listener(move |g, _, _, cx| {
                    if state(g).child != Some(i) || state(g).keyboard {
                        state(g).enter_child(i);
                        cx.notify()
                    }
                })),
            )
        }
        child = child.child(content);
        root.child(parents).child(child)
    }
}

/// Events from one transient list of choices.
#[derive(Clone, Copy)]
pub enum PickerAction {
    /// The pointer moved onto a row.
    Hover(usize),
    /// The user committed a row.
    Select(usize),
    /// A click outside dismissed the popup.
    Close,
}
/// One selection with optional RGB swatches. The trigger remains visible
/// while the popup is rendered at the top of the owner's stacking order.
pub struct Picker<'a> {
    /// Stable menu identifier.
    pub id: &'static str,
    /// Labels paired with optional RGB swatches.
    pub items: &'a [(String, Option<u32>)],
    /// Space reserved for the closed button.
    pub trigger: crate::Rect,
    /// Requested panel width in logical points.
    pub width: f32,
    /// Index of the checked choice.
    pub selected: usize,
    /// Animated index of the highlighted row.
    pub highlight: f32,
    /// Current progress of the popup transition.
    pub opacity: f32,
    /// Whether choices currently accept input.
    pub open: bool,
    /// Frame-local surface cache.
    pub paint: &'a Paint,
    /// Menu spacing, motion and palette.
    pub design: Design,
}
impl Picker<'_> {
    /// Draw the trigger independently of its hit area.
    pub fn button(
        &self,
        name: impl Into<gpui::SharedString>,
        fx: crate::motion::Feel,
    ) -> gpui::Div {
        let d = self.design;
        let name = name.into();
        let h = self.trigger[3];
        let (title, color) = self.items.get(self.selected).cloned().unwrap_or_default();
        // A standalone selector uses the same face as its neighboring actions.
        // Keep the labeled swatch picker for inspectors with a dedicated label.
        if name.is_empty() && color.is_none() {
            let width = self.trigger[2];
            let pad = d.pad();
            let icon = d[Icon];
            let angle = std::f32::consts::FRAC_PI_2 * (1. + 2. * self.opacity);
            let y = h / 2. + d.press_offset(h, fx.pressure);
            return self
                .paint
                .face(self.trigger, d.button_radius(h), Finish::Action, 1., fx)
                .font_weight(d.weight())
                .text_color(rgb(d.control_ink()))
                .child(
                    place(pad, y - h / 2., (width - 2. * pad - icon).max(0.), h)
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(div().min_w_0().truncate().child(title)),
                )
                .child(arrow_icon(
                    width - pad - icon / 2.,
                    y,
                    icon,
                    angle,
                    d.control_ink(),
                ));
        }
        let icon = d[Icon];
        let side = icon + d.inset();
        let mut btn = self
            .paint
            .surround(self.trigger, side, Finish::Button, 1., fx)
            .text_color(rgb(d.control_ink()))
            .flex()
            .items_center()
            .gap(px(d.pad()))
            .pl(px(d.pad() + d.inset()))
            .pr(px((h - side) / 2.))
            .child(div().flex_1().child(name));
        if let Some(fill) = color {
            btn = btn.child(div().size(px(icon)).relative().child(widgets::chip(
                self.paint,
                [0., 0., icon, icon],
                d,
                fill,
            )))
        }
        let spread = metrics::CHEVRON_SPREAD[0] + metrics::CHEVRON_SPREAD[1] * self.opacity;
        let caret = div()
            .relative()
            .size(px(side))
            .child(self.paint.wash(
                [0., 0., side, side],
                d.radius(side),
                crate::surface::renderer::packed(crate::surface::renderer::theme(d).indicator),
                d.lighting().feedback,
            ))
            .child(arrow_icon(
                side / 2.,
                side * (0.5 - spread),
                side * (0.5 + metrics::CHEVRON_SPREAD[0]),
                -std::f32::consts::FRAC_PI_2,
                d.control_ink(),
            ))
            .child(arrow_icon(
                side / 2.,
                side * (0.5 + spread),
                side * (0.5 + metrics::CHEVRON_SPREAD[0]),
                std::f32::consts::FRAC_PI_2,
                d.control_ink(),
            ));
        btn = btn
            .child(div().font_weight(d.weight()).child(title))
            .child(caret);
        btn
    }
    /// Position the chosen row over the trigger, clamped to the viewport.
    pub fn popup<V: 'static>(
        &self,
        viewport: [f32; 2],
        cues: fn(&mut V) -> &mut Cues,
        dispatch: fn(&mut V, PickerAction, &mut Context<V>),
        cx: &Context<V>,
    ) -> gpui::Div {
        let [view_w, view_h] = viewport;
        let count = self.items.len();
        if count == 0 || (!self.open && self.opacity <= 0.) {
            return widgets::group();
        }
        let d = self.design;
        let idx = self.selected.min(count - 1);
        let color = self.items.iter().any(|(_, color)| color.is_some());
        let gap = d.inset();
        let icon = d[Icon];
        let height = d.list_row();
        let extra = if color { 2. * gap } else { 0. };
        let h = count as f32 * height + extra + 2. * gap;
        let mw = self.width.min(view_w);
        let y = self.trigger[1] + self.trigger[3] / 2.;
        let left = (self.trigger[0] + self.trigger[2] - mw).clamp(0., (view_w - mw).max(0.));
        let offset = |i: usize| gap + height * (i as f32) + if i == 0 { 0. } else { extra };
        let opacity = self.opacity.clamp(0., 1.);
        let anchor = (offset(idx) + height / 2.).min(h);
        let top = (y - anchor).clamp(gap, (view_h - gap - h).max(gap));
        let movement = (1. - opacity) * (y - top - h / 2.) * metrics::MENU_TRAVEL;
        let outer_radius = d.list_radius() + gap;
        let mut menu = self
            .paint
            .layer([left, top + movement, mw, h], outer_radius, Finish::Popup)
            .id("picker-popover")
            .opacity(opacity);
        if color {
            menu = menu.child(
                place(
                    icon + (1. + metrics::GROUP_INSET) * gap,
                    height + 2. * gap,
                    mw - icon - (1. + 2. * metrics::GROUP_INSET) * gap,
                    1.,
                )
                .bg(crate::surface::renderer::theme(d).menu_separator),
            )
        }
        let high = self.highlight.clamp(0., (count - 1) as f32);
        let highlight = gap + height * high + extra * high.min(1.);
        menu = menu.child(self.paint.tinted(
            [gap, highlight, mw - 2. * gap, height],
            d.list_radius(),
            Finish::RaisedRow,
            d.ratio(SelectTint),
        ));
        for i in 0..count {
            let (name, swatch) = &self.items[i];
            let key = (self.id, i);
            let ink = menu_ink(d, i, Some(high));
            let mut row = place(gap, offset(i), mw - 2. * gap, height)
                .text_color(rgb(ink))
                .flex()
                .items_center()
                .gap(px(gap))
                .px(px(gap));
            let tick = div().size(px(icon)).relative().when(i == idx, |v| {
                v.child(check_mark(icon / 2., icon / 2., icon, ink, d))
            });
            row = row.child(tick);
            if let Some(color) = swatch {
                row = row.child(div().size(px(icon)).relative().child(widgets::chip(
                    self.paint,
                    [0., 0., icon, icon],
                    d,
                    *color,
                )))
            }
            // A fading menu is paint only. Never let an invisible row
            // consume a click intended for the next picker.
            if !self.open {
                menu = menu.child(row.child(name.clone()));
                continue;
            }
            menu = menu.child(
                widgets::action(
                    d,
                    row.child(name.clone()),
                    key,
                    name.clone(),
                    cues,
                    move |g, cx| dispatch(g, PickerAction::Select(i), cx),
                    cx,
                )
                .aria_selected(i == idx)
                .on_mouse_move(
                    cx.listener(move |g, _, _, cx| dispatch(g, PickerAction::Hover(i), cx)),
                ),
            )
        }
        let root = place(0., 0., view_w, view_h);
        let menu = dismissible(
            menu,
            self.open,
            move |v, cx| dispatch(v, PickerAction::Close, cx),
            cx,
        );
        root.child(menu)
    }
}
