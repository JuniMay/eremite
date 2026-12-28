//! The editor keeps only an intentional override in the pending form.
//! An automatic name follows the selected checkpoint and expert file.
mod catalog;
use super::*;
use catalog::Catalog;
use catalog::Group;
use eremite_core::saved::tag::{self, Variant};

/// Distinguish menu commands from literal tags, including tags named "Automatic".
pub(super) enum TagChoice {
    /// Follow the checkpoint and the active expert file.
    Automatic,
    /// Apply the exact spelling of a configured name.
    Existing(Group),
    /// Use a typed name, or select the editor text to start typing.
    Create(String),
}

impl TagChoice {
    /// Accessible menu labels and plain text fallback.
    pub(super) fn title(&self) -> String {
        match self {
            Self::Automatic => "Automatic".into(),
            Self::Existing(g) => g.name.clone(),
            Self::Create(s) if s.is_empty() => "Create tag…".into(),
            Self::Create(s) => format!("Create “{s}”"),
        }
    }

    /// Only the tag itself is code. Counts and actions use the interface font.
    pub(super) fn row(
        &self,
        node: Div,
        text: &str,
        typography: &Typography,
        current: bool,
        ink: u32,
    ) -> Div {
        let m = ui();
        let mut row = node
            .pr(px(m.margin))
            .gap(px(m.gap))
            .children(replay::watch("tag-option"));
        let label = div().min_w_0().flex_1().truncate().child(text.to_owned());
        row = match self {
            Self::Existing(group) => {
                let count = group.models.len();
                let detail = if count == 1 {
                    typography.technical(caption(group.models[0].checkpoint(), ink))
                } else {
                    caption(format!("{count} models"), ink)
                };
                row.child(typography.technical(label).text_size(px(m.caption)))
                    .child(detail.max_w(px(m.model_label())).text_size(px(m.caption)))
            }
            Self::Create(name) if !name.is_empty() => row.child("Create").child(
                typography.technical(
                    div()
                        .min_w_0()
                        .flex_1()
                        .truncate()
                        .text_size(px(m.caption))
                        .child(name.clone()),
                ),
            ),
            _ => row.child(label),
        };
        if current {
            row = row.child("✓");
        }
        row
    }
}

impl settings::Forms {
    /// The same source description is used for the selected model and its peers.
    fn variant<'a>(&'a self, model: &'a library::Model) -> Variant<'a> {
        let experts = self.get(&format!("models/{}/experts", model.dir), "Checkpoint");
        let routed = model.supports_setting("experts");
        Variant {
            checkpoint: &model.dir,
            native_format: routed.then_some(tag::FLASH_NATIVE),
            experts: (routed && !matches!(experts, "" | "Checkpoint")).then_some(experts),
        }
    }

    /// Empty input or a reset means that no tag will be written to models.json.
    fn tag_override<'a>(&'a self, model: &library::Model) -> Option<&'a str> {
        self.values
            .get(&format!("models/{}/state_tag", model.dir))
            .map(|s| s.trim())
            .filter(|v| !v.is_empty())
    }

    /// Updating an automatic name must not turn it into an explicit setting on focus.
    fn tag_field(
        &mut self,
        key: &str,
        name: &str,
        automatic: &str,
        win: &Window,
        cx: &mut Context<Desktop>,
    ) -> Entity<TextField> {
        if let Some(field) = self.fields.get(key) {
            let current = field.read(cx);
            if current.edit.text.trim() == name
                || (current.edit.text.is_empty() && current.focus_handle(cx).is_focused(win))
            {
                return field.clone();
            }
        }
        let field = cx.new(|cx| TextField::new(name, automatic, cx));
        let mut previous = name.to_owned();
        let path = key.to_owned();
        cx.observe(&field, move |s, field, cx| {
            let value = &field.read(cx).edit.text;
            if previous == *value || s.forms.fields.get(&path) != Some(&field) {
                return;
            }
            previous.clone_from(value);
            s.forms.values.insert(path.clone(), value.trim().to_owned());
            s.forms.removing = false;
            cx.notify();
        })
        .detach();
        self.fields.insert(key.into(), field.clone());
        field
    }
}

/// Status label and measured checkpoint or expert text for each visible line.
type DetailLines = Vec<(&'static str, String)>;

/// Tag information for this render. The same measurements drive the card and its contents.
pub(super) struct Report {
    /// Name resolved from the selected files.
    automatic: String,
    /// Configured and pending assignments for the displayed name.
    group: Group,
    /// Visible height of this frame, shared by layout and the clipped row viewport.
    pub detail_height: f32,
    /// Text retained through a change of tag or line wrapping.
    layers: Vec<(std::rc::Rc<DetailLines>, f32)>,
    /// Shared position of every assignment value.
    indent: f32,
}

impl Report {
    /// Clip the old and new text to the same height that moved the cards below.
    fn paint(&self, host: &Desktop, left: f32, top: f32, full: f32) -> Div {
        let m = ui();
        let mut view = place(left, top, full, self.detail_height)
            .overflow_hidden()
            .children(replay::watch("tag-details"));
        for (rows, alpha) in &self.layers {
            if rows.is_empty() || *alpha == 0. {
                continue;
            }
            let mut layer = place(0., 0., full, rows.len() as f32 * m.line).opacity(*alpha);
            for (row, (label, value)) in rows.iter().enumerate() {
                let y = row as f32 * m.line;
                layer = layer
                    .child(note([0., y, self.indent, m.line], *label, host.colors.sub))
                    .child(
                        host.typography
                            .literal(
                                [self.indent, y, full - self.indent, m.line],
                                value.clone(),
                                host.colors.ink,
                            )
                            .children(replay::watch("tag-owner")),
                    );
            }
            view = view.child(layer);
        }

        view
    }
}

impl Desktop {
    /// Search both tag text and full model identities. An exact match wins over creation.
    pub(super) fn tag_options(&self, query: &str) -> (Vec<TagChoice>, Option<usize>) {
        let Some(index) = self.configured else {
            return (vec![], None);
        };
        let current = self.forms.tag_override(&self.library.entries[index]);
        let query = query.trim();
        let filter = query.to_lowercase();
        let mut choices = Vec::new();
        let mut selected = None;
        if filter.is_empty() {
            if current.is_none() {
                selected = Some(0);
            }
            choices.push(TagChoice::Automatic);
        }
        let mut exact = false;
        for group in self
            .configured_tags()
            .into_iter()
            .filter(|g| g.matches(&filter))
        {
            if query == group.name {
                exact = true;
            }
            if (filter.is_empty() && current == Some(&group.name)) || query == group.name {
                selected = Some(choices.len());
            }
            choices.push(TagChoice::Existing(group));
        }
        if query.is_empty() || (!exact && tag::valid(query)) {
            choices.push(TagChoice::Create(query.to_owned()));
        }
        (choices, selected)
    }

    /// Read the checked item independently of the keyboard highlight.
    pub(super) fn is_current_tag(&self, option: &TagChoice) -> bool {
        let Some(model) = self.configured.and_then(|i| self.library.entries.get(i)) else {
            return false;
        };
        let name = self.forms.tag_override(model);
        match option {
            TagChoice::Automatic => name.is_none(),
            TagChoice::Existing(g) => name == Some(g.name.as_str()),
            TagChoice::Create(_) => false,
        }
    }

    /// Include configured entries even when their folders are outside the current Library.
    fn configured_tags(&self) -> Vec<Group> {
        Catalog::collect(&self.forms, &self.library)
            .groups
            .into_values()
            .collect()
    }

    /// Fetch an assignment group without rescanning the Library for an unrecognized path.
    pub(super) fn tag_group(&self, name: &str) -> Group {
        Catalog::collect(&self.forms, &self.library)
            .groups
            .remove(name)
            .unwrap_or_else(|| Group {
                name: name.to_owned(),
                ..Default::default()
            })
    }

    /// One report supplies both row measurements and labels.
    pub(super) fn tag_report(&self, index: usize, width: f32, win: &Window) -> Report {
        let model = &self.library.entries[index];
        let automatic = self.forms.variant(model).resolve(None);
        let group = self.tag_group(self.forms.tag_override(model).unwrap_or(&automatic));
        let full = width - 2. * ui().margin;
        let indent = ui().short_action().min(full / 2.);
        let mut lines = vec![];
        if !matches!(group.models.as_slice(), [one] if one.path==self.library.root.join(&model.dir))
        {
            let mut append = |label: &'static str, value: &str| {
                for (i, part) in self
                    .typography
                    .literal_lines(win, value, full - indent)
                    .into_iter()
                    .enumerate()
                {
                    lines.push((if i == 0 { label } else { "" }, part));
                }
            };
            for owner in &group.models {
                append(
                    if owner.pending { "Pending" } else { "Saved" },
                    &group.label(owner),
                );
                if let Some(experts) = &owner.experts {
                    append("Experts", experts);
                }
            }
        }
        let detail_height = self.motion.selection(
            SharedString::from(format!("tag-height/{}", model.dir)),
            lines.len() as f32 * ui().line,
        );
        let layers = self.motion.crossfade(
            SharedString::from(format!("tag-details/{}", model.dir)),
            lines,
        );
        Report {
            automatic,
            group,
            detail_height,
            layers,
            indent,
        }
    }

    /// Select an existing name or remove the override without touching the expert selection.
    pub(super) fn set_cache_tag(&mut self, index: usize, value: &str) {
        let path = format!("models/{}/state_tag", self.library.entries[index].dir);
        self.forms.fields.remove(&path);
        self.forms.reset.insert(path.clone());
        self.forms.values.insert(path, value.to_owned());
        self.forms.removing = false;
    }

    /// List matching local variants without promising a tokenizer or storage layout match.
    pub(super) fn tag_peers(&self, index: usize, group: &Group) -> Vec<String> {
        let name = group.name.as_str();
        let model = &self.library.entries[index];
        let mut peers: Vec<_> = self
            .library
            .installed()
            .filter(|(i, m)| {
                *i != index
                    && m.family() == model.family()
                    && m.supports_setting("state_tag")
                    && self.forms.variant(m).resolve(self.forms.tag_override(m)) == name
            })
            .map(|(_, m)| {
                if m.name == model.name {
                    m.dir.clone()
                } else {
                    m.name.clone()
                }
            })
            .collect();
        // Installed alternatives help detect ambiguous automatic names. Also count
        // explicit saved assignments whose owning folder is no longer installed.
        for owner in group.models.iter().filter(|m| !m.installed) {
            peers.push(group.label(owner));
        }
        let current = self.forms.variant(model);
        if current.native_format.is_some() {
            let files = model
                .parts
                .iter()
                .filter_map(|part| part.expert_entry()?.to_str());
            let custom = self.forms.tag_override(model);
            for experts in std::iter::once(None).chain(files.map(Some)) {
                let other = Variant { experts, ..current };
                if experts != current.experts && other.resolve(custom) == name {
                    let label = other.components().1.to_uppercase();
                    if !peers.contains(&label) {
                        peers.push(label);
                    }
                }
            }
        }
        peers
    }

    /// Display the effective tag and put its status and reset action below the input.
    pub(super) fn cache_tag_editor(
        &mut self,
        index: usize,
        report: &Report,
        [x, y, w, h]: Rect,
        win: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let m = ui();
        let model = &self.library.entries[index];
        let path = format!("models/{}/state_tag", model.dir);
        let name = &report.group.name;
        let custom = self.forms.tag_override(model).is_some();
        let old = self.forms.loaded.as_ref().is_some_and(|root| {
            eremite_app::serving::find_entry(root, &self.library.root.join(&model.dir))
                .is_some_and(|i| root["models"][i].get("state_sharing").is_some())
        }) && !self.forms.reset.contains(&path)
            && self.forms.baseline.get(&path) == self.forms.values.get(&path);
        let valid = tag::valid(name);
        let conflict = !custom && !self.tag_peers(index, &report.group).is_empty();
        let action = if custom || old {
            Some("Reset")
        } else if conflict {
            Some("Use tag")
        } else {
            None
        };
        let saved = report.group.models.iter().filter(|m| !m.pending).count();
        let hint = if !valid {
            format!(
                "Use one line and at most {} bytes",
                eremite_core::saved::MAX_TAG
            )
        } else if old {
            "Reset the old setting or enter a new tag".into()
        } else if conflict {
            "Duplicate automatic name".into()
        } else if !custom {
            "Automatic".into()
        } else if saved == 0 && report.group.models.len() > 1 {
            format!("{} pending assignments", report.group.models.len())
        } else if saved == 0 {
            "New tag".into()
        } else if saved == 1 {
            "1 configured model".into()
        } else {
            format!("{saved} configured models")
        };
        let field = self
            .forms
            .tag_field(&path, name, &report.automatic, win, cx);
        let key = ("tag-picker", index);
        let open = self.tabs.open && self.page == MODEL_FORM && self.configured == Some(index);
        let arrow = div()
            .relative()
            .flex_shrink_0()
            .w(px(h))
            .h(px(h))
            .child(widgets::arrow_icon(
                h / 2.,
                h / 2.,
                m.caption,
                std::f32::consts::FRAC_PI_2
                    + std::f32::consts::PI * self.motion.disclosure(key, open).fraction,
                blend(self.colors.sub, self.colors.ink, self.cues.values(key).0),
            ))
            .children(replay::watch("tag-picker"));
        let trigger = self.hit(
            arrow,
            key,
            "Choose cache tag",
            move |s, cx| s.open_tags(index, cx),
            cx,
        );
        let input = self
            .input(
                [0., 0., w, h],
                field,
                valid,
                Some(trigger.into_any_element()),
                win,
                cx,
            )
            .text_size(px(m.caption))
            .line_height(px(self.d.content()))
            .children(replay::watch("cache-tag"))
            .when(
                self.page == MODEL_FORM && self.configured == Some(index),
                |node| node.child(self.tabs.measure_anchor()),
            );
        let top = h + m.small;
        let left = m.margin - x;
        let full = w - left;
        let mut node = place(x, y, w, h).child(self.typography.setting(input, "state_tag", "text"));
        let button = m.short_action().min(full);
        let rect = [w - button, top, button, m.line];
        let mut free = full;
        for (slot, (part, alpha)) in self
            .motion
            .crossfade(SharedString::from(format!("action/{path}")), action)
            .into_iter()
            .enumerate()
        {
            let Some(label) = *part else { continue };
            if alpha == 0. {
                continue;
            }
            free = full - button - m.small;
            if slot == 0 {
                let value = if conflict && !old {
                    name.clone()
                } else {
                    String::new()
                };
                node = node.child(
                    self.button(
                        rect,
                        ("reset-tag", index),
                        label,
                        false,
                        move |s, _| s.set_cache_tag(index, &value),
                        cx,
                    )
                    .opacity(alpha),
                );
            } else {
                // A departing action has no hit target or keyboard focus.
                node = node.child(
                    widgets::button(&self.paint, self.d, rect, label, false, Default::default())
                        .text_size(px(m.caption))
                        .opacity(alpha),
                );
            }
        }
        let tone = if !valid || old {
            self.colors.error
        } else if conflict {
            self.colors.wait
        } else {
            self.colors.sub
        };
        for (text, alpha) in self.motion.crossfade(
            SharedString::from(format!("hint/{path}")),
            SharedString::from(hint),
        ) {
            node = node.child(
                note([left, top, free, m.line], (*text).clone(), tone)
                    .opacity(alpha)
                    .children(replay::watch("tag-hint")),
            );
        }
        node.when(report.detail_height > 0., |node| {
            node.child(report.paint(self, left, top + m.line, full))
        })
    }
}
