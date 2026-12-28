//! The editor keeps only an intentional override in the pending form.
//! An automatic name follows the selected checkpoint and expert file.
use super::*;
use eremite_core::saved::tag::{self, Variant};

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

impl Desktop {
    /// List matching local variants without promising a tokenizer or storage layout match.
    pub(super) fn tag_peers(&self, index: usize, name: &str) -> Vec<String> {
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
        [x, y, w, h]: Rect,
        win: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let m = ui();
        let model = &self.library.entries[index];
        let path = format!("models/{}/state_tag", model.dir);
        let automatic = self.forms.variant(model).resolve(None);
        let custom = self.forms.tag_override(model);
        let name = custom.unwrap_or(&automatic).to_owned();
        let peers = self.tag_peers(index, &name);
        let old = self.forms.loaded.as_ref().is_some_and(|root| {
            eremite_app::serving::find_entry(root, &self.library.root.join(&model.dir))
                .is_some_and(|i| root["models"][i].get("state_sharing").is_some())
        }) && !self.forms.reset.contains(&path)
            && self.forms.baseline.get(&path) == self.forms.values.get(&path);
        let valid = tag::valid(&name);
        let conflict = custom.is_none() && !peers.is_empty();
        let action = if custom.is_some() || old {
            Some("Reset")
        } else if conflict {
            Some("Use tag")
        } else {
            None
        };
        let hint = if !valid {
            format!(
                "Use a single line of at most {} bytes.",
                eremite_core::saved::MAX_TAG
            )
        } else if old {
            "Old cache setting. Reset or enter a new tag before saving.".into()
        } else if conflict {
            format!("Name in use · {}", peers.join(", "))
        } else if !peers.is_empty() {
            format!("Same tag · {}", peers.join(", "))
        } else if custom.is_some() {
            if model.supports_setting("experts") {
                "Custom · Applies to each expert choice".into()
            } else {
                "Custom · No other installed model has this tag".into()
            }
        } else if model.supports_setting("experts") {
            "Automatic · Follows the checkpoint and experts".into()
        } else {
            "Automatic · Follows the checkpoint".into()
        };
        let field = self.forms.tag_field(&path, &name, &automatic, win, cx);
        let input = self
            .input([0., 0., w, h], field, valid, None, win, cx)
            .text_size(px(m.caption))
            .line_height(px(self.d.content()))
            .children(replay::watch("cache-tag"));
        let top = h + m.small;
        let left = m.margin - x;
        let full = w - left;
        let mut node = place(x, y, w, h).child(input);
        let mut free = full;
        if let Some(label) = action {
            let button = m.short_action().min(full);
            free -= button + m.small;
            node = node.child(self.button(
                [w - button, top, button, m.line],
                ("reset-tag", index),
                label,
                false,
                move |s, _| {
                    s.forms.fields.remove(&path);
                    s.forms.reset.insert(path.clone());
                    s.forms.values.insert(
                        path.clone(),
                        if conflict && !old {
                            name.clone()
                        } else {
                            String::new()
                        },
                    );
                    s.forms.removing = false;
                },
                cx,
            ));
        }
        node.child(
            note(
                [left, top, free, m.line],
                hint,
                if !valid || old || conflict {
                    self.colors.error
                } else {
                    self.colors.sub
                },
            )
            .children(replay::watch("tag-hint")),
        )
    }
}
