//! Selectable rows, a scrolling viewport and a draggable navigation rail.
use crate::{
    Design, Finish, Paint, Rect,
    design::Param::*,
    motion::{self, Cues, feedback},
    navigation::Wheel,
    place,
    surface::blend,
    track::Track,
    widgets::{self, Symbol, text},
};
use gpui::{
    Context, FontWeight, KeyDownEvent, MouseButton, MouseDownEvent, Role, ScrollEvent, prelude::*,
    px, rgb,
};

/// Raised selection shared by navigation, pickers and multi-line lists.
pub fn selection(paint: &Paint, d: Design, bounds: Rect) -> gpui::Div {
    paint.tinted(
        bounds,
        d.list_radius().min(bounds[2].min(bounds[3]) / 2.),
        Finish::RaisedRow,
        d.ratio(SelectTint),
    )
}

/// One or two lines of text above a separate, freely moving selection.
pub struct Row<'a> {
    /// Bounds of the complete hit target.
    pub bounds: Rect,
    /// Main label, truncated within the row.
    pub title: &'a str,
    /// Optional context on a second line.
    pub detail: Option<&'a str>,
    /// Optional second value at the trailing edge of the detail line.
    pub trailing: Option<&'a str>,
    /// Horizontal distance from the face to the text.
    pub inset: f32,
    /// Selected rows take their color from the raised surface.
    pub selected: bool,
}
/// A disclosure responds across its whole row, with the same ink as a list hover.
pub fn disclosure_face(paint: &Paint, d: Design, r: Rect, feel: motion::Feel) -> gpui::Div {
    let [x, y, w, h] = r;
    place(x, y, w, h).child(paint.wash(
        [0., 0., w, h],
        d.list_radius(),
        d.ink(),
        feel.pressure.max(feel.hover) * d.ratio(Hover),
    ))
}
impl Row<'_> {
    /// Draw the hover surface and labels. The caller supplies the action and selection track.
    pub fn paint(&self, paint: &Paint, d: Design, feel: motion::Feel) -> gpui::Div {
        self.indented(paint, d, feel, 0.)
    }
    /// Indent a nested row's text while its trailing status and hit area stay aligned with peers.
    pub fn indented(&self, paint: &Paint, d: Design, feel: motion::Feel, indent: f32) -> gpui::Div {
        self.styled(paint, d, feel, indent, std::convert::identity)
    }
    /// Apply the host's type role to secondary text without changing the title or hit box.
    pub fn styled(
        &self,
        paint: &Paint,
        d: Design,
        feel: motion::Feel,
        indent: f32,
        style_detail: impl FnOnce(gpui::Div) -> gpui::Div,
    ) -> gpui::Div {
        let [x, y, w, h] = self.bounds;
        let leading = self.inset + indent.max(0.);
        let width = (w - leading - self.inset).max(0.);
        // Keep the two baselines together, centered vertically in the whole row.
        let pad = if self.detail.is_some() {
            d.pad().min((h / 2. - d.content()).max(0.))
        } else {
            0.
        };
        let pitch = if self.detail.is_some() {
            h / 2. - pad
        } else {
            h
        };
        let ink = if self.selected {
            d.control_ink()
        } else {
            d.ink()
        };
        let label = |top: f32, value: &str, sz: f32, color: u32| {
            place(leading, pad + top, width, pitch)
                .flex()
                .items_center()
                .text_color(rgb(color))
                .line_height(px(pitch))
                .text_size(px(sz))
                .child(gpui::div().min_w_0().truncate().child(value.to_owned()))
        };
        let mut row = disclosure_face(paint, d, [x, y, w, h], feel).child(
            label(0., self.title, d[Font], ink).font_weight(if self.selected {
                FontWeight::SEMIBOLD
            } else {
                d.weight()
            }),
        );
        if let Some(detail) = self.detail {
            let mut line = label(pitch, detail, (d[Font] - 1.).max(1.), d.muted());
            if let Some(extra) = self.trailing {
                line = line
                    .justify_between()
                    .gap(px(d.inset()))
                    .child(gpui::div().flex_shrink_0().child(extra.to_owned()));
            }
            row = row.child(style_detail(line));
        }
        row
    }
}

/// Sidebar rows anchored to a caller-owned vertical selection track.
pub struct Sidebar<'a> {
    /// Stable element ID for this collection.
    pub id: &'static str,
    /// List bounds in parent coordinates.
    pub bounds: Rect,
    /// Rows in display order.
    pub items: &'a [(&'a str, Symbol)],
    /// Selection position and row pitch.
    pub track: &'a Track,
    /// Hover and press state of the host.
    pub cues: &'a Cues,
    /// Frame-local surface cache.
    pub paint: &'a Paint,
}
impl Sidebar<'_> {
    /// The host converts pointer coordinates to its own space in `begin`.
    pub fn render<V: 'static>(
        &self,
        track: fn(&mut V) -> &mut Track,
        cues: fn(&mut V) -> &mut Cues,
        begin: fn(&mut V, f32),
        cx: &Context<V>,
    ) -> gpui::Div {
        let t = self.track;
        let d = t.design;
        let pitch = t.step;
        if self.items.is_empty() {
            return widgets::group();
        }
        let pad = d.pad();
        let clear = d.inset();
        let frame = self.bounds;
        // The first and last rows sit half a row gap inside the padding.
        let gutter = pad + clear;
        let left = frame[0] + gutter;
        let w = frame[2] - 2. * gutter;
        let at = t.center();
        let lift = t.lift.value;
        let height = pitch - 2. * clear;
        let mut group =
            widgets::group().child(self.paint.recess(frame, pitch - 2. * clear, gutter));
        let face = [left, at - height / 2., w, height];
        group = group.child(self.paint.face(
            face,
            d.radius(height),
            Finish::RaisedRow,
            d.ratio(SelectTint),
            motion::Feel {
                pressure: lift,
                hover: 0.,
            },
        ));
        for (i, (name, glyph)) in self.items.iter().copied().enumerate() {
            let center = t.start + i as f32 * pitch;
            let amount = (1. - (center - at).abs() / pitch).clamp(0., 1.);
            let key = (self.id, i);
            let hot = self.cues.values(key).0;
            let tone = blend(d.ink(), d.control_ink(), amount + hot * d.ratio(Hover));
            let icon_size = d[Icon] * (1. + d.ratio(Pulse) * lift * amount);
            let inset = gutter;
            let label = text(
                [
                    inset * 2. + icon_size,
                    0.,
                    w - inset * (crate::metrics::GROUP_INSET + 1.) - icon_size,
                    pitch,
                ],
                name.to_owned(),
            )
            .font_weight(d.selection_weight(amount))
            .text_color(rgb(tone));
            let row = place(left, center - pitch / 2., w, pitch)
                .child(widgets::symbol(
                    glyph,
                    inset + icon_size / 2.,
                    pitch / 2.,
                    icon_size,
                    tone,
                ))
                .child(label)
                .id(key)
                .role(Role::Tab)
                .aria_label(name.to_owned())
                .aria_selected(i == t.selected as usize)
                .cursor_pointer()
                .focusable()
                .tab_stop(true)
                .focus_visible(|s| {
                    s.rounded(px(d.radius(height)))
                        .border_1()
                        .border_color(rgb(d.accent()))
                })
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |g, e: &MouseDownEvent, _, cx| {
                        begin(g, e.position.y.as_f32());
                        cx.notify()
                    }),
                )
                .on_key_down(cx.listener(move |g, e: &KeyDownEvent, _, cx| {
                    let t = track(g);
                    let to = match e.keystroke.key.as_str() {
                        "up" => t.selected - 1.,
                        "down" => t.selected + 1.,
                        "home" => 0.,
                        "end" => t.end,
                        "space" | "enter" => i as f32,
                        _ => return,
                    };
                    t.choose(to);
                    cx.stop_propagation();
                    cx.notify()
                }));
            group = group.child(feedback(row, key, cues, cx));
        }
        group
    }
}
/// Travel and grip height for a viewport in logical points.
pub fn scroll_thumb(height: f32, row: f32, count: usize) -> (f32, f32) {
    if count == 0 || height <= 0. || row <= 0. {
        return (0., height.max(0.));
    }
    let thumb = (height * height / (row * count as f32)).clamp(row.min(height), height);
    (height - thumb, thumb)
}

/// Render a clipped list using the same row pitch for input and painting.
pub struct SelectList<'a> {
    /// Stable element ID for this collection.
    pub id: &'static str,
    /// List bounds in parent coordinates.
    pub bounds: Rect,
    /// Viewport top in window coordinates for thumb dragging.
    pub window_top: f32,
    /// Rows in display order.
    pub items: &'a [String],
    /// Committed row index.
    pub selected: usize,
    /// Animated row index.
    pub position: f32,
    /// Shared row metrics.
    pub design: Design,
    /// Viewport position and scrollbar visibility.
    pub scroll: &'a Wheel,
    /// Frame-local surface cache.
    pub paint: &'a Paint,
    /// Hover and press state of the host.
    pub cues: &'a Cues,
}
impl SelectList<'_> {
    /// Route scroll and selection to the owner of this list.
    pub fn render<V: 'static>(
        &self,
        scroll: fn(&mut V) -> &mut Wheel,
        cues: fn(&mut V) -> &mut Cues,
        select: fn(&mut V, usize, &mut Context<V>),
        cx: &Context<V>,
    ) -> gpui::Stateful<gpui::Div> {
        self.render_with(
            scroll,
            cues,
            select,
            |_, name, row| row.child(name.to_owned()),
            cx,
        )
    }
    /// Customize row content while keeping one selection track, focus behavior and scroll area.
    pub fn render_with<V: 'static>(
        &self,
        scroll: fn(&mut V) -> &mut Wheel,
        cues: fn(&mut V) -> &mut Cues,
        select: fn(&mut V, usize, &mut Context<V>),
        content: impl Fn(usize, &str, gpui::Div) -> gpui::Div,
        cx: &Context<V>,
    ) -> gpui::Stateful<gpui::Div> {
        let d = self.design;
        let row = d.list_row();
        let pad = d.inset();
        let [x, y, rows_w, h] = self.bounds;
        let origin = self.window_top;
        let offset = self.scroll.position();
        let mut list = place(x, y, rows_w, h)
            .id(self.id)
            .overflow_hidden()
            .on_scroll(cx.listener(move |g, e: &ScrollEvent, _, cx| {
                let delta = e.delta.pixel_delta(px(row));
                if delta.y.abs() >= delta.x.abs() {
                    cx.stop_propagation();
                    scroll(g).bump(
                        -delta.y.as_f32(),
                        matches!(e.delta, gpui::ScrollDelta::Pixels(_)),
                        d,
                    );
                    cx.notify()
                }
            }));
        let selection = self.position * row - offset;
        // Keep a stable slot in the display list, even beyond the clip. Translation
        // reuses the same material and leaves every following chart layer intact.
        list = list.child(super::list::selection(
            self.paint,
            d,
            [0., selection, rows_w, row],
        ));
        for (i, name) in self.items.iter().enumerate() {
            let y = i as f32 * row - offset;
            if y + row <= 0. || y >= h {
                continue;
            }
            let key = (self.id, i);
            let chosen = (1. - (self.position - i as f32).abs()).clamp(0., 1.);
            let (hot, push) = self.cues.values(key);
            let tint = blend(
                blend(d.ink(), d.action_ink(), (hot + push) * d.ratio(Hover)),
                d.control_ink(),
                chosen,
            );
            let item = place(0., y, rows_w, row)
                .flex()
                .pl(px(d.pad()))
                .items_center()
                .font_weight(d.weight())
                .text_color(rgb(tint));
            let item = content(i, name, item);
            list = list.child(
                widgets::action(
                    d,
                    item,
                    key,
                    name.clone(),
                    cues,
                    move |g, cx| select(g, i, cx),
                    cx,
                )
                .aria_selected(i == self.selected),
            );
        }
        if self.scroll.max > self.scroll.min {
            list = list.child(crate::viewport::edge(
                [rows_w - pad, 0., pad, h],
                scroll,
                cx,
            ));
        }
        if self.scroll.indicator() == 0. {
            return list;
        }
        let (travel, thumb) = scroll_thumb(h, row, self.items.len());
        let scroll_y = travel * self.scroll.position() / self.scroll.max.max(1.);
        let grip = place((rows_w - pad).max(0.), scroll_y, pad, thumb)
            .id("thumb")
            .cursor_pointer()
            .rounded_full()
            .bg(crate::surface::renderer::theme(d).scroll_thumb)
            .opacity(self.scroll.indicator() * crate::viewport::THUMB_OPACITY)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |g, e: &MouseDownEvent, _, cx| {
                    let y = e.position.y.as_f32() - origin - scroll_y;
                    scroll(g).drag = Some(y);
                    cx.stop_propagation();
                    cx.notify()
                }),
            );
        list.child(grip)
    }
}
