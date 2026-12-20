//! Example labels and placement for the composer.
use super::*;
pub(super) use eremite_gpui::composer::{Command, Composer};
use eremite_gpui::composer::{Layout, View};
use widgets::Symbol;
/// Vertical room for the composer and breathing space.
pub(super) fn extent(d: Design, height: f32) -> f32 {
    d.outer() * height + 4. * d.gap()
}
/// Bottom strip available to the editable message.
pub(super) fn area(l: Plan, d: Design) -> Rect {
    [
        l.a,
        l.height - panel::config().studio.margin_sheet - extent(d, l.composer_height),
        l.c + l.side_width - l.a,
        extent(d, l.composer_height),
    ]
}

/// Fit the message bar and anchored popup within the sample area.
pub(super) fn layout(l: Plan, d: Design) -> Layout {
    let [x, y, w, h] = area(l, d);
    let height = d.outer() * l.composer_height;
    let pad = d.pad() + d.inset();
    let width = w - 2. * pad;
    Layout {
        bar: [x + pad, y + (h - height) / 2., width, height],
        viewport: [x, 0., w, l.height],
        panel_width: (l.col + d.outer())
            .max(d[Font] * 22.)
            .min(width - 2. * d.pad()),
    }
}

/// Build the editor from the example’s mode and option labels.
pub(super) fn make(cx: &mut Context<Gallery>) -> Composer {
    let studio = &panel::config().studio;
    let modes = studio
        .composer_modes
        .iter()
        .cloned()
        .zip([Symbol::Bubble, Symbol::Plan, Symbol::Edit])
        .collect();
    let options = studio
        .composer_actions
        .iter()
        .cloned()
        .zip([
            (Symbol::Pointer, true),
            (Symbol::Page, false),
            (Symbol::Check, true),
        ])
        .map(|(name, (glyph, enabled))| (name, glyph, enabled))
        .collect();
    Composer::new(cx, "Draft a message", modes, options).expect("the example includes modes")
}
impl Gallery {
    /// Bind the composer to the gallery’s own action handler.
    pub(super) fn composer_view(&self, l: Plan) -> View<'_, Self> {
        View {
            design: self.d,
            paint: &self.paint,
            composer: &self.composer,
            cues: &self.cues,
            layout: layout(l, self.d),
            feedback: |g| &mut g.cues,
            on_action: |g, cmd, cx| g.act(Action::Composer(cmd), cx),
        }
    }
}
