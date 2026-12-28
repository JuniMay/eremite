//! Buttons, fields and tabs share their drawing and pointer geometry.
use super::*;
impl Desktop {
    /// Reusable accessible action, including press feedback for the keyboard.
    pub(super) fn hit(
        &self,
        node: Div,
        key: Id,
        label: impl Into<SharedString>,
        run: impl Fn(&mut Self, &mut Context<Self>) + Clone + 'static,
        cx: &Context<Self>,
    ) -> gpui::Stateful<Div> {
        let label = label.into();
        #[cfg(feature = "snapshots")]
        let node = node.children(replay::saved_states::observe(key, label.clone()));
        widgets::action(
            self.d,
            node,
            key,
            label,
            |s| &mut s.cues,
            move |s, cx| {
                s.message = None;
                run(s, cx);
                cx.notify()
            },
            cx,
        )
    }
    /// Keep the regular pointer target around compact header and rail faces.
    pub(super) fn shell_target(&self, [x, y, w, h]: Rect, face: Div) -> Div {
        let extra = ((self.d.outer() - h) / 2.).max(0.);
        if extra == 0. {
            return face;
        }
        place(x - extra, y - extra, w + 2. * extra, h + 2. * extra)
            .child(face.left(px(extra)).top(px(extra)))
    }
    /// Action with a standard raised face.
    pub(super) fn button(
        &self,
        r: Rect,
        id: Id,
        title: &str,
        primary: bool,
        run: impl Fn(&mut Self, &mut Context<Self>) + Clone + 'static,
        cx: &Context<Self>,
    ) -> gpui::Stateful<Div> {
        let node = widgets::button(
            &self.paint,
            self.d,
            r,
            title.to_owned(),
            primary,
            self.cues.feel(id),
        )
        .text_size(px(ui().caption));
        let node = match id {
            ("reset-tag", _) => node.children(replay::watch("reset-tag")),
            ("models-folder", 0) => node.children(replay::watch("add-folder")),
            ("offline", 0) => node.children(replay::watch("startup-action")),
            ("download" | "remove-saved" | "use-gguf", _) => {
                node.children(replay::watch("part-action"))
            }
            _ => node,
        };
        let node = if id.0 == "canvas" {
            node.children(replay::watch("tree-action"))
        } else if matches!(
            id.0,
            "power" | "save" | "defaults" | "restart" | "reset-appearance"
        ) {
            node.children(replay::watch("page-action"))
        } else if matches!(id.0, "copy" | "unload" | "delete") {
            node.children(replay::watch("reader-action"))
        } else if id.0 == "refresh" {
            node.children(replay::watch("header-action"))
        } else {
            node
        };
        self.hit(self.shell_target(r, node), id, title.to_owned(), run, cx)
    }
    /// One trigger for menus whose choices share the window-level list.
    pub(super) fn picker_button(&self, key: Id, trigger: Rect, name: &str, open: bool) -> Div {
        eremite_gpui::menu::Picker {
            id: key.0,
            items: &[(name.to_owned(), None)],
            trigger,
            width: trigger[2],
            selected: 0,
            highlight: 0.,
            opacity: self.motion.disclosure(key, open).fraction,
            open,
            design: self.d,
            paint: &self.paint,
        }
        .button("", self.cues.feel(key))
    }
    /// A short row of mutually exclusive options.
    pub(super) fn options(
        &self,
        [x, y, w, h]: Rect,
        (id, offset): Id,
        names: &[&str],
        active: usize,
        change: fn(&mut Self, usize),
        cx: &Context<Self>,
    ) -> Div {
        let selected = active
            .checked_sub(offset)
            .filter(|&index| index < names.len());
        let labels: Vec<_> = names.iter().map(|s| s.to_string()).collect();
        let (strip, mut node) = self.motion.strip(
            (id, offset),
            &self.paint,
            [x, y, w, h],
            &labels,
            selected,
            |i| self.cues.values((id, offset + i)).0,
        );
        for (i, title) in names.iter().enumerate() {
            let [a, b, c, h] = strip.cell(i);
            node = node.child(
                self.hit(
                    place(a, b - strip.inset, c, h + 2. * strip.inset),
                    (id, offset + i),
                    (*title).to_owned(),
                    move |s, _| change(s, offset + i),
                    cx,
                )
                .aria_selected(selected == Some(i)),
            );
        }
        node
    }
    /// A bounded, editable line for filter and parameter values.
    pub(super) fn input(
        &self,
        r: Rect,
        field: Entity<TextField>,
        valid: bool,
        suffix: Option<gpui::AnyElement>,
        win: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let focus = f32::from(field.read(cx).focus_handle(cx).is_focused(win));
        widgets::Input {
            field,
            valid,
            focus,
            prefix: None,
            suffix,
        }
        .paint(&self.paint, self.d, r, cx)
        .text_color(rgb(self.colors.ink))
    }
    /// Keep resizable panels on the vector path so changes in width or height
    /// never require an image of the entire interior.
    pub(super) fn card(&self, r: Rect) -> Div {
        self.paint
            .card(r, ui().card_corners(self.d), Default::default())
    }
}
