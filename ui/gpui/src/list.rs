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
                    w - inset * 3. - icon_size,
                    pitch,
                ],
                name.to_owned(),
            )
            .font_weight(FontWeight(400. + (d[Weight] - 400.) * amount))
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
        list = list.child(self.paint.tinted(
            [0., selection, rows_w, row],
            d.list_radius(),
            Finish::RaisedRow,
            d.ratio(SelectTint),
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
                .text_color(rgb(tint))
                .child(name.clone());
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
        let (travel, thumb) = scroll_thumb(h, row, self.items.len());
        let scroll_y = travel * self.scroll.position() / self.scroll.max.max(1.);
        let grip = place((rows_w - pad).max(0.), scroll_y, pad, thumb)
            .id("thumb")
            .cursor_pointer()
            .rounded_full()
            .bg(crate::surface::renderer::theme(d).scroll_thumb)
            .opacity(self.scroll.thumb.value.clamp(0., 1.))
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
