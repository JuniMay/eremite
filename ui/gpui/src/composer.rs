//! A text composer and its two anchored menus. Application actions belong to the host.
use crate::metrics;
use crate::{
    Design, Finish, Paint, Rect,
    design::Param::*,
    field::TextField,
    motion::{Cues, Spring, feedback},
    place,
    surface::{self, blend},
    track::{Kind, Track},
    widgets::{self, Symbol, arrow_icon, center, check_mark, mark, text},
};
use gpui::{Context, Entity, FontWeight, MouseButton, SharedString, div, prelude::*, px, rgb};
use std::time::Instant;
/// Local edit or selection requested by a composer.
#[derive(Clone, Copy)]
pub enum Command {
    /// Toggle the context menu when true or the mode menu when false.
    Open(bool),
    /// Select a mode by index.
    Mode(usize),
    /// Invert one inclusion flag.
    Option(usize),
    /// Clear the current context choices.
    Clear,
    /// Dismiss the open menu.
    Close,
}

/// Editor, selection and animation state for a single message bar.
pub struct Composer {
    /// Editable message text.
    pub field: Entity<TextField>,
    /// Whether the attached menu is open.
    pub open: bool,
    /// Which side anchors the open menu.
    context: bool,
    /// Animated menu reveal.
    show: Spring,
    /// Current field focus emphasis.
    focus: Spring,
    /// Selected mode.
    index: usize,
    /// Displayed index during mode changes.
    at: Spring,
    /// Enabled context options in display order.
    included: Vec<bool>,
    /// Animated positions for the option rows.
    switches: Vec<Track>,
    /// Mode labels and their symbols.
    modes: Vec<(String, Symbol)>,
    /// Context labels and their symbols.
    options: Vec<(String, Symbol)>,
}
impl Composer {
    /// Create a composer with at least one mode and caller-defined option states.
    pub fn new<V: 'static>(
        cx: &mut Context<V>,
        placeholder: &str,
        modes: Vec<(String, Symbol)>,
        options: Vec<(String, Symbol, bool)>,
    ) -> Option<Self> {
        if modes.is_empty() {
            return None;
        }
        let field = cx.new(|cx| TextField::new("", placeholder, cx));
        cx.observe(&field, |_, _, cx| cx.notify()).detach();
        let (options, included): (Vec<_>, Vec<_>) = options
            .into_iter()
            .map(|(name, icon, on)| ((name, icon), on))
            .unzip();
        let now = Instant::now();
        let switches = included
            .iter()
            .map(|on| Track::new(Kind::Switch, f32::from(*on), 1., 0., 1., now))
            .collect();
        Some(Self {
            field,
            focus: Spring::default(),
            open: false,
            context: false,
            show: Spring::default(),
            index: 0,
            at: Spring::default(),
            included,
            switches,
            modes,
            options,
        })
    }
    /// Currently highlighted mode.
    pub fn mode(&self) -> usize {
        self.index
    }
    /// Current option values in the supplied order.
    pub fn options(&self) -> &[bool] {
        &self.included
    }
    /// Apply a command, ignoring stale indices.
    pub fn perform(&mut self, c: Command) {
        match c {
            Command::Open(context) => {
                self.open = !self.open || self.context != context;
                self.context = context;
            }
            Command::Mode(i) if i < self.modes.len() => {
                self.index = i;
                self.open = false
            }
            Command::Option(i) if i < self.included.len() => self.included[i] = !self.included[i],
            Command::Option(_) | Command::Mode(_) => {}
            Command::Clear => self.included.fill(false),
            Command::Close => self.close(),
        }
    }
    /// Dismiss the attached panel.
    pub fn close(&mut self) {
        self.open = false;
    }
    /// Whether to paint the menu, including its exit transition.
    pub fn present(&self) -> bool {
        self.open || self.show.value > 0.
    }
    /// Advance focus and menu animations and report whether another frame is needed.
    pub fn advance(&mut self, d: Design, dt: f32, now: Instant, focused: bool) -> bool {
        let mut run = self.focus.follow_menu(f32::from(focused), d, dt)
            | self.show.reveal(self.open, d, dt)
            | self.at.follow_menu(self.index as f32, d, dt);
        let self_scale = d.scaled(self.zoom(d));
        for (i, s) in self.switches.iter_mut().enumerate() {
            let d = self_scale;
            s.design = d;
            let goal = f32::from(self.included[i]);
            if s.selected != goal {
                s.choose(goal)
            }
            s.start = 0.;
            s.step = d.switch_width() - d.switch_thumb() - d.inset();
            s.update(now);
            run |= s.moving();
        }
        run
    }
    /// Begin with the width of the triggering control. One bounded transition
    /// scales the outline, text, icons, toggle tracks and their hit regions.
    pub fn zoom(&self, d: Design) -> f32 {
        let seed = d.outer() / (d.outer() + d.list_row() * self.options.len() as f32);
        seed + (1. - seed) * self.show.value
    }
    /// Compute the popup bounds and horizontal anchor inside the available viewport.
    pub fn pop(&self, l: Layout, d: Design) -> (Rect, f32) {
        let [x, y, _, h] = l.bar;
        let anchor = if self.context {
            x + h / 2.
        } else {
            x + l.bar[2] - h / 2.
        };
        let width = l.panel_width.min(l.viewport[2]).max(0.);
        let left = (anchor - width / 2.).clamp(
            l.viewport[0],
            l.viewport[0] + (l.viewport[2] - width).max(0.),
        );
        let row = d.list_row();
        let gap = d.gap();
        let group = row * self.options.len() as f32 + 2. * d.inset();
        let extra = if self.context { row } else { 2. * d.outer() };
        let height = row + group + extra + gap * 2. + 2. * d.pad() + d.pad();
        let top = y - height - d.inset();
        ([left, top, width, height], anchor - left)
    }
}
/// Position the bar independently from the space available to its popovers.
#[derive(Clone, Copy)]
pub struct Layout {
    /// Message bar rectangle in parent coordinates.
    pub bar: Rect,
    /// Available rectangle for the popover.
    pub viewport: Rect,
    /// Preferred width before fitting to the viewport.
    pub panel_width: f32,
}
/// All input is delivered to the caller through a single command handler.
pub struct View<'a, V> {
    /// State rendered by this view.
    pub composer: &'a Composer,
    /// Surface cache owned by the host.
    pub paint: &'a Paint,
    /// Current pointer and keyboard feedback.
    pub cues: &'a Cues,
    /// Shared dimensions and colors.
    pub design: Design,
    /// Caller-supplied bar and popover bounds.
    pub layout: Layout,
    /// Access the host’s feedback state from an input event.
    pub feedback: fn(&mut V) -> &mut Cues,
    /// Deliver a requested command to the host.
    pub on_action: fn(&mut V, Command, &mut Context<V>),
}
impl<V: 'static> View<'_, V> {
    /// Attach a named command and feedback to an element.
    fn hit(
        &self,
        node: gpui::Div,
        key: impl Into<gpui::ElementId>,
        title: impl Into<SharedString>,
        action: Command,
        cx: &Context<V>,
    ) -> gpui::Stateful<gpui::Div> {
        let dispatch = self.on_action;
        widgets::action(
            self.design,
            node,
            key,
            title,
            self.feedback,
            move |v, cx| dispatch(v, action, cx),
            cx,
        )
    }
    /// Draw the text field and buttons at the supplied location.
    pub fn bar(&self, cx: &mut Context<V>) -> gpui::Div {
        TextField::apply_design(&self.composer.field, self.design, cx);
        let d = self.design;
        let [x, y, w, h] = self.layout.bar;
        let button = d.outer();
        let focus = self.composer.focus.value.clamp(0., 1.);
        let opening = self.composer.show.value.clamp(0., 1.);
        let mut press = self.cues.feel("editing");
        let mut plus_fx = self.cues.feel("add");
        let mut mode_fx = self.cues.feel("modes");
        mode_fx.pressure = mode_fx.pressure.max(self.cues.feel("mode-name").pressure);
        let active = if self.composer.context {
            &mut plus_fx
        } else {
            &mut mode_fx
        };
        active.pressure = active.pressure.max(opening);
        press.pressure = press
            .pressure
            .max(focus)
            .max(plus_fx.pressure)
            .max(mode_fx.pressure);
        let pad = d.pad();
        let icon = d[Icon];
        let center = h / 2.;
        let mode = self.composer.modes[self.composer.index].0.clone();
        let mut sheet = widgets::group();
        let editor = place(h, 0., w - 2. * h - d[Font] * metrics::SEND_EMS, h)
            .id("editing")
            .flex()
            .items_center()
            .text_size(px(d[Font] + 1.))
            .text_color(rgb(d.ink()))
            .child(div().h_full().w_full().child(self.composer.field.clone()));
        let mut bar = self
            .paint
            .surround([x, y, w, h], button, Finish::Composer, focus, press)
            .child(feedback(editor, "editing", self.feedback, cx));
        let plus = place(center - button / 2., center - button / 2., button, button)
            .child(self.paint.face(
                [0., 0., button, button],
                d.radius(button),
                Finish::Button,
                1.,
                plus_fx,
            ))
            .child(mark(
                button / 2.,
                button / 2.,
                icon,
                if self.composer.context {
                    opening * std::f32::consts::FRAC_PI_4
                } else {
                    0.
                },
                d.control_ink(),
                &[[-0.4, 0., 0.4, 0.], [0., -0.4, 0., 0.4]],
            ));
        bar = bar.child(
            self.hit(plus, "add", "Context and tools", Command::Open(true), cx)
                .aria_expanded(self.composer.context && self.composer.open),
        );
        let right = w - center;
        let mut controls = place(right - button / 2., center - button / 2., button, button).child(
            self.paint.face(
                [0., 0., button, button],
                d.radius(button),
                Finish::Button,
                1.,
                mode_fx,
            ),
        );
        for i in 0..2 {
            let pos = button / 2. + (i as f32 - 0.5) * icon * metrics::SLIDER_TRACKS;
            controls = controls
                .child(
                    place(
                        button / 2. - icon / 2.,
                        pos,
                        icon,
                        icon * metrics::MARK_STROKE,
                    )
                    .rounded_full()
                    .bg(rgb(d.control_ink())),
                )
                .child(
                    place(
                        button / 2. + (i as f32 - 0.5) * icon / 2. - icon * metrics::SLIDER_RADIUS,
                        pos - icon / 8.,
                        2. * icon * metrics::SLIDER_RADIUS,
                        2. * icon * metrics::SLIDER_RADIUS,
                    )
                    .rounded_full()
                    .bg(rgb(d.control_ink())),
                )
        }
        let mode_box = place(
            right - button / 2. - d[Font] * metrics::SEND_EMS,
            0.,
            d[Font] * metrics::SEND_EMS - pad,
            h,
        )
        .flex()
        .items_center()
        .justify_end()
        .font_weight(d.weight())
        .child(mode)
        .child(div().relative().size(px(icon)).child(arrow_icon(
            icon / 2.,
            icon / 2.,
            icon,
            -std::f32::consts::FRAC_PI_2,
            d.ink(),
        )));
        bar = bar
            .child(self.hit(
                mode_box,
                "mode-name",
                "Composer mode",
                Command::Open(false),
                cx,
            ))
            .child(
                self.hit(
                    controls,
                    "modes",
                    "Composer preferences",
                    Command::Open(false),
                    cx,
                )
                .aria_expanded(!self.composer.context && self.composer.open),
            );
        sheet = sheet.child(bar);
        sheet
    }

    /// Render the menu above the bar and intercept outside clicks.
    pub fn popover(&self, cx: &Context<V>) -> gpui::Div {
        let d = self.design;
        let c = &self.composer;
        let dispatch = self.on_action;
        let ([left, top, width, height], pivot) = c.pop(self.layout, d);
        let shown = c.show.value.clamp(0., 1.);
        let zoom = c.zoom(d);
        let d = d.scaled(zoom);
        let anchor = pivot * zoom;
        let (w, h) = (width * zoom, height * zoom);
        let rect = [left + pivot - anchor, top + height - h, w, h];
        let pad = d.pad();
        let gap = d.gap();
        let row = d.list_row();
        let radius = (d.list_radius() + pad + d.inset())
            .min(anchor / 2.)
            .min((w - anchor) / 2.);
        let mut root = widgets::group();
        if c.open {
            root = root.child(
                widgets::group()
                    .id("outside-composer")
                    .occlude()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |g, _, _, cx| {
                            dispatch(g, Command::Close, cx);
                            cx.notify();
                            cx.stop_propagation()
                        }),
                    ),
            )
        }
        if shown <= 0. {
            return root;
        }
        let mut pop = self
            .paint
            .layer(rect, radius, Finish::Callout(anchor, d.pad()))
            .id("anchored")
            .occlude()
            .text_size(px(d[Font]))
            .line_height(px(d[Font] * d[Line]))
            .opacity(shown.sqrt());
        let heading = if c.context {
            "Add context"
        } else {
            "Composer mode"
        };
        let button = widgets::close(
            self.paint,
            [w - row - pad, pad, row, row],
            d,
            self.cues.feel("composer-x"),
        );
        pop = pop
            .child(
                text(
                    [
                        pad * 2.,
                        pad,
                        w - row - 2. * metrics::GROUP_INSET * pad,
                        row,
                    ],
                    heading,
                )
                .text_size(px(d[Font] + zoom))
                .font_weight(FontWeight::SEMIBOLD),
            )
            .child(self.hit(button, "composer-x", "Close options", Command::Close, cx));
        let y = pad + row + gap;
        if !c.context {
            let step = (w - 2. * pad + gap) / c.modes.len() as f32;
            let card = step - gap;
            let height = 2. * d.outer();
            for (i, (name, glyph)) in c.modes.iter().enumerate() {
                let icon = *glyph;
                let key = ("composer-mode", i);
                let (hot, down) = self.cues.values(key);
                let selection = (1. - (c.at.value - i as f32).abs()).max(0.);
                let ink = blend(d.control_ink(), d.key_ink(), selection);

                let extent = d[Icon] + d.inset();
                let target = place(pad + step * i as f32, y, card, height)
                    .child(self.paint.face(
                        [0., 0., card, height],
                        d.list_radius() + d.inset(),
                        Finish::Choice,
                        selection,
                        (hot, down),
                    ))
                    .child(widgets::symbol(
                        icon,
                        card / 2.,
                        height / 2. - d.content() / 2.,
                        extent * (1. + d.ratio(Pulse) * down),
                        ink,
                    ))
                    .child(
                        center(
                            card / 2.,
                            height / 2. + extent / 2. + d.inset(),
                            card,
                            row,
                            name.clone(),
                        )
                        .font_weight(d.weight())
                        .text_color(rgb(ink)),
                    );
                pop = pop.child(
                    self.hit(target, key, name.clone(), Command::Mode(i), cx)
                        .aria_selected(i == c.index),
                );
            }
        }
        let start = if c.context {
            y
        } else {
            y + gap + 2. * d.outer()
        };
        let group_h = row * c.options.len() as f32 + 2. * d.inset();
        let mut rows = place(pad, start, w - 2. * pad, group_h);
        if !c.context {
            rows = rows.child(self.paint.row_group([0., 0., w - 2. * pad, group_h], d))
        }
        for (i, (name, symbol)) in c.options.iter().enumerate() {
            let key = ("composer-option", i);
            let (hot, down) = self.cues.values(key);
            let cy = d.inset() + row * (i as f32 + 0.5);
            let gwidth = w - 2. * pad;
            let mut content = place(0., cy - row / 2., gwidth, row).child(self.paint.wash(
                [d.inset(), 0., gwidth - 2. * d.inset(), row],
                d.list_radius(),
                d.accent(),
                (hot + down) * d.ratio(Hover),
            ));
            let ink = d.ink();
            let icon = d[Icon];
            if c.context {
                let glyph = *symbol;
                content = content
                    .child(widgets::symbol(
                        glyph,
                        pad + icon / 2.,
                        row / 2.,
                        icon,
                        d.muted(),
                    ))
                    .child(
                        div()
                            .absolute()
                            .size_full()
                            .opacity(c.switches[i].position.value.clamp(0., 1.))
                            .child(check_mark(
                                gwidth - pad - icon / 2.,
                                row / 2.,
                                icon,
                                d.action_ink(),
                                d,
                            )),
                    );
            } else {
                let t = &c.switches[i];
                let sw = d.switch_width();
                let offset = gwidth - pad - (sw + t.step) / 2.;
                content = content.child(place(offset, 0., sw, row).child(widgets::switch(
                    self.paint,
                    t,
                    row / 2.,
                    hot,
                )));
            }
            let left = if c.context { 2. * pad + d[Icon] } else { pad };
            content = content.child(
                text([left, 0., gwidth - left - pad, row], name.clone()).text_color(rgb(ink)),
            );
            rows = rows.child(
                self.hit(content, key, name.clone(), Command::Option(i), cx)
                    .aria_selected(c.included[i]),
            );
            if i > 0 && !c.context {
                rows = rows.child(
                    place(
                        pad,
                        cy - row / 2.,
                        gwidth - 2. * pad,
                        d[Stroke] / surface::SCALE,
                    )
                    .bg(crate::surface::renderer::theme(d).group_separator),
                )
            }
        }
        pop = pop.child(rows);
        if c.context {
            let divider = h - pad - row - d.pad() - gap / 2.;
            let key = "composer-clear";
            let (hot, down) = self.cues.values(key);
            let clear = place(pad, divider + gap / 2., w - 2. * pad, row)
                .flex()
                .items_center()
                .justify_center()
                .text_color(rgb(blend(
                    d.action_ink(),
                    d.ink(),
                    (hot + down) * d.lighting().feedback,
                )))
                .child("Clear context");
            pop = pop
                .child(
                    place(
                        2. * pad,
                        divider,
                        w - 2. * metrics::GROUP_INSET * pad,
                        d[Stroke] / surface::SCALE,
                    )
                    .bg(crate::surface::renderer::theme(d).group_separator),
                )
                .child(self.hit(clear, key, "Clear context", Command::Clear, cx));
        }
        root.child(pop)
    }
}
