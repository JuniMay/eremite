//! Full-page settings editor. Persistence and validation live in preferences.
use super::*;
use std::net::Ipv4Addr;

/// Scope, section, label, key, initial value, unit and editor kind.
type Row = [String; 7];
/// Form specifications shared by all selected models.
pub(super) fn rows() -> &'static [Row] {
    /// Embedded control descriptions.
    static FIELDS: OnceLock<Vec<Row>> = OnceLock::new();
    FIELDS.get_or_init(|| {
        serde_json::from_str(include_str!("../assets/fields.json")).expect("setting fields")
    })
}
/// Both sides of an editor reserve the same clearance, even in the last row.
fn row_height(field: &Row) -> f32 {
    let m = ui();
    let content = if field[3] == "draft" {
        2. * m.inset
    } else if matches!(field[6].as_str(), "task" | "ranking") {
        m.control
    } else {
        m.line
    };
    content + 2. * m.small
}
/// Keep numeric controls stable as their values change. Reserve extra columns for
/// a suffix, an IPv4 address, a model identifier or a path, in increasing order.
fn editor_rect(content: f32, top: f32, field: &Row) -> Rect {
    let m = ui();
    // Use the same clearance from the trailing edge as the top and bottom of a row.
    let available = content - 2. * m.small;
    let kind = field[6].as_str();
    let columns = match kind {
        "switch" => 2.,
        "host" => 6.,
        "ranking" => 11.,
        "task" => 8.,
        "file" | "folder" => 10.,
        "text" => match field[3].as_str() {
            "default_size" | "state_tag" => 6.,
            "id" | "model" => 9.,
            _ => 10.,
        },
        _ if field[5] == "tokens" => 5.5,
        _ if !field[5].is_empty() => 4.5,
        _ => 3.5,
    };
    let width = (m.line * columns).min(available / 2.);
    let height = if matches!(kind, "switch" | "ranking" | "task") {
        m.control
    } else {
        m.line
    };
    [
        content - m.small - width,
        top + (row_height(field) - height) / 2.,
        width,
        height,
    ]
}

/// Animated switches and editors retained separately per configuration scope.
#[derive(Default)]
pub struct Forms {
    /// Baseline for conflict detection and sparse saves.
    pub(super) loaded: Option<serde_json::Map<String, serde_json::Value>>,
    /// Fields as loaded, including inherited defaults.
    pub(super) baseline: HashMap<String, String>,
    /// Keys explicitly reset in the editor.
    pub(super) reset: HashSet<String>,
    /// Confirmation for removing configured entries.
    pub(super) removing: bool,
    /// Draft values. Only valid values update the preview.
    pub(super) fields: HashMap<String, Entity<TextField>>,
    /// Last usable values in this window.
    pub(super) values: HashMap<String, String>,
}
impl Forms {
    /// The endpoint as edited, before the next restart.
    pub fn address(&self) -> String {
        format!(
            "{}:{}",
            self.get("server/host", "127.0.0.1"),
            self.get("server/port", "8000")
        )
    }
    /// Resolve an override with a fallback.
    pub(super) fn get<'a>(&'a self, key: &str, fallback: &'a str) -> &'a str {
        self.values.get(key).map_or(fallback, String::as_str)
    }
    /// Pending switches affect the served list at the next start.
    pub(super) fn served(&self, model: &library::Model) -> bool {
        let fallback = if data().models.contains(&model.name) {
            "on"
        } else {
            "off"
        };
        model.ready() && self.get(&format!("models/{}/serve", model.dir), fallback) == "on"
    }
    /// Apply an input check before reflecting the change.
    fn valid(kind: &str, text: &str, max: usize) -> bool {
        match kind {
            "host" => text == "localhost" || text.parse::<Ipv4Addr>().is_ok(),
            "port" => text.parse::<u16>().is_ok_and(|n| n != 0),
            "positive" => text.parse::<u64>().is_ok_and(|n| n > 0),
            "count" => text.parse::<u64>().is_ok(),
            "optional" => text == "off" || text.parse::<u64>().is_ok_and(|n| n > 0),
            "decimal" => text.parse::<f32>().is_ok_and(|v| v.is_finite() && v >= 0.),
            "draft" => text.parse::<usize>().is_ok_and(|n| n <= max),
            _ => true,
        }
    }
}
impl Desktop {
    /// Apply the preview's model list without opening any checkpoint.
    pub fn restart(&mut self, cx: &mut Context<Self>) {
        if self.live.is_some() {
            self.restart_local(cx);
            return;
        }
        for (path, field) in &self.forms.fields {
            if let Some(row) = rows()
                .iter()
                .find(|r| path.ends_with(&format!("/{}", r[3])))
            {
                let cap = self
                    .library
                    .entries
                    .iter()
                    .find(|m| path == &format!("models/{}/draft", m.dir))
                    .map_or(0, |m| m.drafts);
                if !Forms::valid(&row[6], field.read(cx).edit.text.trim(), cap) {
                    self.message = Some(format!("Check {} in Settings before restarting.", row[2]));
                    return;
                }
            }
        }
        let entries = &self.library.entries;
        let mut next = Vec::new();
        for i in self.active.iter().copied().chain(0..entries.len()) {
            let m = &entries[i];
            if self.forms.served(m) && !next.contains(&i) {
                next.push(i);
            }
        }
        self.active = next;
        self.model = 0;
        self.session = 0;
        self.experts = false;
        self.confirm = false;
        self.running = true;
        if self.ranking_selection().is_none() {
            self.rank_with(None)
        }
        self.message = Some(format!(
            "Simulated restart complete · {} models",
            self.active.len()
        ));
    }
    /// Short request name in the simulated runtime.
    pub fn runtime_name(&self, i: usize) -> String {
        let m = &self.library.entries[i];
        if self.live.is_some() {
            return self
                .served(i)
                .map_or_else(|| m.short().into(), |v| v.id.clone());
        }
        let label = match m.name.as_str() {
            "Qwen4-35B-A3B-NVFP4" => "Qwen4-35B-A3B",
            "MiniMax-H3-Image" => "MiniMax-H3",
            _ => m.short(),
        };
        self.forms
            .get(&format!("models/{}/id", m.dir), label)
            .to_owned()
    }
    /// Initial client choice follows the same eligible set as the model editor.
    pub(super) fn client_default(&self) -> String {
        self.active
            .iter()
            .copied()
            .chain(self.library.installed().map(|(i, _)| i))
            .find(|&i| self.library.entries[i].kind == "Chat")
            .map(|i| self.runtime_name(i))
            .unwrap_or_default()
    }
    /// Use a stable path so rescanning or reordering models cannot move settings between them.
    pub(super) fn scope(&self, page: usize) -> String {
        match page {
            SETTINGS => "server/".into(),
            6 => self
                .configured
                .map(|i| format!("models/{}/", self.library.entries[i].dir))
                .unwrap_or_default(),
            7 => "tools/".into(),
            _ => "clients/".into(),
        }
    }
    /// Reset only the selected page or model.
    pub fn reset_settings(&mut self, _cx: &mut Context<Self>) {
        if self.live.is_some() {
            self.reset_page();
            return;
        }
        let prefix = self.scope(self.page);
        if prefix.is_empty() {
            return;
        }
        let reset = |s: &String| {
            !s.starts_with(&prefix)
                || s == "server/port"
                || s == "server/api_key_file"
                || s == &format!("{prefix}serve")
        };
        self.forms.fields.retain(|k, _| reset(k));
        self.forms.values.retain(|k, _| reset(k));
        self.message = Some("Defaults restored in the preview".into());
    }
    /// Use the server's settings list when available and checkpoint metadata otherwise.
    pub(super) fn visible(&self, page: usize, scope: &str, key: &str) -> bool {
        if page != 6 {
            return scope == ["server", "models", "tools", "clients"][page - SETTINGS];
        }
        let Some(i) = self.configured else {
            return false;
        };
        let model = &self.library.entries[i];
        if self.live.is_some()
            && key != "serve"
            && key != "id"
            && let Some(served) = self.served(i)
            && !served.settings.is_empty()
        {
            return served.settings.iter().any(|k| k == key);
        }
        match scope {
            "models" => true,
            "text" => model.kind == "Chat" && model.supports_setting(key),
            "media" => matches!(model.kind.as_str(), "Image" | "Video"),
            "video" => model.kind == "Video",
            _ => false,
        }
    }
    /// A usable decision model must be in the running set and complete on disk.
    pub fn eligible_decision(&self, slot: usize) -> bool {
        self.running
            && self.active.get(slot).is_some_and(|&i| {
                let model = &self.library.entries[i];
                model.ready() && model.kind == "Decision"
            })
    }
    /// Map the configured serving ID back to a row, excluding unavailable models.
    pub fn ranking_selection(&self) -> Option<usize> {
        let id = self.forms.get("tools/search_ranking_model", "");
        self.active
            .iter()
            .enumerate()
            .position(|(slot, &i)| self.eligible_decision(slot) && self.runtime_name(i) == id)
    }
    /// SearXNG is the default. A decision model is committed only after picking a row.
    pub fn rank_with(&mut self, slot: Option<usize>) {
        let key = "tools/search_ranking_model";
        if let Some(i) = slot.filter(|&i| self.eligible_decision(i)) {
            let name = self.runtime_name(self.active[i]);
            self.forms.values.insert(key.into(), name);
        } else {
            self.forms.values.remove(key);
        }
        self.tabs.open = false;
    }
    /// One host field or switch. The same validation runs when typed or refocused.
    fn editor(
        &mut self,
        page: usize,
        row: &'static Row,
        idx: usize,
        r: Rect,
        win: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let [_, _, label, key, default, unit, kind] = row;
        let full = self.scope(page) + key;
        let current = self
            .configured
            .map(|i| &self.library.entries[i])
            .filter(|_| page == 6);
        let maximum = current.map_or(0, |m| m.drafts);
        let client;
        let base = if let Some(model) = current {
            match key.as_str() {
                "id" => &model.name,
                "serve" if data().models.contains(&model.name) => "on",
                _ => model.entry[key].as_str().unwrap_or(default),
            }
        } else if key == "model" && page == 8 {
            client = self.client_default();
            &client
        } else {
            default
        };
        let base = self
            .forms
            .values
            .get(&full)
            .cloned()
            .unwrap_or_else(|| base.to_owned());
        let base = base.as_str();
        let [x, y, w, h] = r;
        let id = ("setting", idx);
        let mut group = place(x, y, w, h);
        if key == "api_key_file" {
            group = group.children(replay::watch("last-setting"));
        }
        if kind == "switch" {
            let on = self.forms.get(&full, base) == "on";
            let width = self.d.switch_width();
            let control = self.motion.switch(
                SharedString::from(full.clone()),
                &self.paint,
                [w - width, 0., width, h],
                on,
                self.cues.values(id).0,
            );
            return group.child(
                self.hit(
                    control,
                    id,
                    label.clone(),
                    move |s, _| {
                        s.forms.removing = false;
                        s.forms
                            .values
                            .insert(full.clone(), if on { "off" } else { "on" }.into());
                    },
                    cx,
                )
                .aria_toggled(if on {
                    gpui::Toggled::True
                } else {
                    gpui::Toggled::False
                }),
            );
        }
        if kind == "ranking" {
            let selected = self.ranking_selection().is_some();
            let open = self.tabs.open && self.page == 7;
            let angle = self.motion.selection("ranking-chevron", f32::from(open));
            let anchor = self.tabs.anchor.clone();
            let enabled = (0..self.active.len()).any(|slot| self.eligible_decision(slot));
            return group
                .child(self.options(
                    [0., 0., w, h],
                    ("ranking", 0),
                    &["SearXNG", "Decision model"],
                    usize::from(selected || (open && enabled)),
                    |s, i| {
                        if i == 0 {
                            s.rank_with(None)
                        } else {
                            s.open_decisions()
                        }
                    },
                    cx,
                ))
                .child(widgets::arrow_icon(
                    w - data().space,
                    h / 2.,
                    ui().caption,
                    std::f32::consts::FRAC_PI_2 + angle * std::f32::consts::PI,
                    if enabled {
                        self.colors.sub
                    } else {
                        self.colors.faint
                    },
                ))
                .child(
                    gpui::canvas(
                        |_, _, _| (),
                        move |b, _, _, _| {
                            anchor.set([
                                b.left().as_f32(),
                                b.top().as_f32(),
                                b.size.width.as_f32(),
                                b.size.height.as_f32(),
                            ])
                        },
                    )
                    .absolute()
                    .inset_0(),
                );
        }
        if kind == "task" {
            let choices = ["fl2va", "ref2va"];
            let current = self.forms.get(&full, base);
            return group.child(self.options(
                [0., 0., w, h],
                ("task", 0),
                &choices,
                usize::from(current == choices[1]),
                |s, i| {
                    let key = s.scope(s.page) + "variant";
                    s.forms.values.insert(key, ["fl2va", "ref2va"][i].into());
                },
                cx,
            ));
        }
        let field = self
            .forms
            .fields
            .entry(full.clone())
            .or_insert_with(|| {
                let f = cx.new(|cx| TextField::number(base, label, cx));
                cx.observe(&f, move |s, f, cx| {
                    let input = f.read(cx).edit.text.trim();
                    s.forms.removing = false;
                    if s.live.is_some() || Forms::valid(kind, input, maximum) {
                        s.forms.values.insert(full.clone(), input.to_owned());
                    }
                    cx.notify()
                })
                .detach();
                f
            })
            .clone();
        let valid = Forms::valid(kind, field.read(cx).edit.text.trim(), maximum);
        let suffix = match kind.as_str() {
            "file" | "folder" => {
                let target = if kind == "file" {
                    paths::Target::File(field.clone())
                } else {
                    paths::Target::Folder(field.clone())
                };
                let key = ("browse", idx);
                let size = ui().symbol;
                let tone = blend(self.colors.sub, self.colors.ink, self.cues.values(key).0);
                let button = div()
                    .relative()
                    .w(px(size))
                    .h(px(h))
                    .children(replay::watch(if kind == "file" {
                        "choose-file"
                    } else {
                        "choose-folder"
                    }))
                    .child(icon("Folder", size / 2., h / 2., size, tone));
                Some(
                    self.hit(
                        button,
                        key,
                        format!("Choose {}", label.to_lowercase()),
                        move |s, cx| s.choose_path(target.clone(), cx),
                        cx,
                    )
                    .into_any_element(),
                )
            }
            _ if !unit.is_empty() => Some(
                div()
                    .text_size(px(ui().caption))
                    .text_color(rgb(self.colors.sub))
                    .child(unit.clone())
                    .into_any_element(),
            ),
            _ => None,
        };
        group = group.child(
            self.input([0., 0., w, h], field, valid, suffix, win, cx)
                .text_size(px(ui().caption))
                .line_height(px(self.d.content())),
        );
        if !valid {
            group = group.child(self.paint.wash(
                [0., 0., w, h],
                self.d.radius(h),
                self.colors.error,
                self.d.ratio(eremite_gpui::Param::Hover),
            ))
        }
        group
    }
    /// Full-size settings destination with page-local and model-local state.
    pub fn settings(
        &mut self,
        page: usize,
        w: f32,
        win: &Window,
        cx: &mut Context<Self>,
    ) -> (Div, f32) {
        let m = ui();
        let edge = m.inset;
        let gap = data().space;
        let models = page == 6;
        let left = if models { (w * 0.3).min(272.) } else { 0. };
        let mut body = widgets::group();
        let mut side_h = 0.;
        let mut y = 0.;
        if models {
            let Some(selected) = self.configured else {
                return (body.child(strong([0.,0.,w,m.row],"No installed models",m.heading,self.colors.ink))
                    .child(text([0.,m.row,w,m.line],"Complete a supported checkpoint in the models folder, then refresh Library.",m.body,self.colors.sub)),m.band*2.);
            };
            let entries: Vec<_> = self.library.installed().collect();
            side_h = entries.len() as f32 * m.inventory_row + m.group_header;
            let mut panel = self.list_card([0., 0., left - gap, side_h]).child(strong(
                [edge, m.small, left - gap - 2. * edge, m.line],
                "Models",
                ui().label,
                self.colors.ink,
            ));
            let index = entries
                .iter()
                .position(|(idx, _)| *idx == selected)
                .unwrap_or(0);
            let focus = self.motion.selection("configured", index as f32);
            let face =
                |index: f32| m.row_face(left - gap, m.group_header + m.inventory_row * index);
            let [_, _, width, slot] = face(0.);
            panel = panel.child(
                self.paint
                    .layer(face(focus), self.d.radius(slot), Finish::Well),
            );
            for (n, (i, model)) in entries.into_iter().enumerate() {
                let rect = face(n as f32);
                let id = ("configure", i);
                let mut entry = place(rect[0], rect[1], rect[2], slot);
                entry = entry.children(replay::watch(if model.ready() {
                    "installed"
                } else {
                    "absent"
                }));
                let status = if self.forms.served(model) {
                    "Serve on restart"
                } else {
                    "Not served"
                };
                let label_width = width - 2. * m.small;
                entry = entry
                    .child(strong(
                        [m.small, 0., label_width, slot / 2.],
                        model.short().to_owned(),
                        m.body,
                        self.colors.ink,
                    ))
                    .child(text(
                        [m.small, slot / 2., label_width, slot / 2.],
                        status,
                        m.caption,
                        self.colors.sub,
                    ));
                panel = panel.child(self.hit(
                    entry,
                    id,
                    model.name.clone(),
                    move |s, _| {
                        s.configured = Some(i);
                        s.scroll = Wheel::default()
                    },
                    cx,
                ))
            }
            body = body.child(panel);
            let model = &self.library.entries[selected];
            body = body
                .child(strong(
                    [left, 0., w - left, m.line],
                    model.name.clone(),
                    ui().title,
                    self.colors.ink,
                ))
                .child(text(
                    [left, m.line, w - left, m.line],
                    model.dir.clone(),
                    ui().caption,
                    self.colors.sub,
                ));
            y = m.inventory_row;
        }
        let content = w - left;
        let visible: Vec<_> = rows()
            .iter()
            .enumerate()
            .filter(|(_, r)| self.visible(page, &r[0], &r[3]))
            .collect();
        for part in visible.chunk_by(|a, b| a.1[1] == b.1[1]) {
            let name = &part[0].1[1];
            let card_h =
                m.group_header + part.iter().map(|(_, field)| row_height(field)).sum::<f32>();
            let mut card = self.list_card([left, y, content, card_h]).child(strong(
                [edge, m.small, content - 2. * edge, m.line],
                name.clone(),
                ui().heading,
                self.colors.ink,
            ));
            if name == "Serving" {
                card = card.children(replay::watch("settings-card"));
            }
            let mut top = m.group_header;
            for (i, &(idx, row)) in part.iter().enumerate() {
                let height = row_height(row);
                let bounds = editor_rect(content, top, row);
                let x = bounds[0];
                if i > 0 {
                    card = card.child(self.colors.rule(edge, top, content - edge - m.small))
                }
                let editor = self.editor(page, row, idx, bounds, win, cx);
                let max = self
                    .configured
                    .map_or(0, |i| self.library.entries[i].drafts);
                let invalid = self
                    .forms
                    .fields
                    .get(&(self.scope(page) + &row[3]))
                    .is_some_and(|f| !Forms::valid(&row[6], &f.read(cx).edit.text, max));
                let hint = if invalid {
                    match row[6].as_str() {
                        "host" => "Enter IPv4 or localhost".into(),
                        "port" => "Enter 1 to 65535".into(),
                        "draft" => format!("Enter 0 to {max}"),
                        _ => "Enter a valid number".into(),
                    }
                } else if row[6] == "ranking" {
                    if let Some(slot) = self.ranking_selection() {
                        self.runtime_name(self.active[slot])
                    } else if (0..self.active.len()).any(|i| self.eligible_decision(i)) {
                        String::new()
                    } else {
                        "No serving decision model".into()
                    }
                } else if row[6] == "draft" {
                    format!("0 to {max} proposals")
                } else {
                    String::new()
                };
                let width = x - edge - m.small;
                let lines = if hint.is_empty() { 1. } else { 2. };
                let pitch = if row[6] == "ranking" {
                    m.control / 2.
                } else {
                    m.inset
                };
                let label_y = top + (height - pitch * lines) / 2.;
                card = card
                    .child(text(
                        [edge, label_y, width, pitch],
                        row[2].clone(),
                        m.label,
                        self.colors.ink,
                    ))
                    .child(editor);
                if !hint.is_empty() {
                    card = card.child(
                        text(
                            [edge, label_y + pitch, width, pitch],
                            hint,
                            m.caption,
                            if invalid {
                                self.colors.error
                            } else {
                                self.colors.sub
                            },
                        )
                        .when(row[6] == "ranking", |n| {
                            n.children(replay::watch("rank-name"))
                        }),
                    );
                }
                top += height;
            }
            body = body.child(card);
            y += card_h + gap;
        }
        if page == 8 && self.live.is_some() {
            let (panel, height) = self.client_actions(y, w, cx);
            body = body.child(panel);
            y += height;
        } else if page == 8 {
            let default = self.client_default();
            let name = self.forms.get("clients/model", &default);
            let home = self.forms.get("clients/home", "~/.codex-eremite");
            let snippet = format!(
                "model = {name:?}     •     http://{}/v1",
                self.forms.address()
            );
            body = body.child(
                self.list_card([0., y, w, 161.])
                    .child(strong(
                        [edge, 12., w - 2. * edge, 29.],
                        "Client setup preview",
                        ui().heading,
                        self.colors.ink,
                    ))
                    .child(text(
                        [edge, 47., w - 2. * edge, 24.],
                        snippet,
                        ui().body,
                        self.colors.sub,
                    ))
                    .child(text(
                        [edge, 72., w - 2. * edge, 23.],
                        format!("CODEX_HOME={home} codex"),
                        ui().body,
                        self.colors.sub,
                    ))
                    .child(self.button(
                        [edge, 161. - edge - m.control, 130., m.control],
                        ("setup", 0),
                        "Preview setup",
                        true,
                        |s, _| s.message = Some("Preview only. No client files changed.".into()),
                        cx,
                    ))
                    .child(self.button(
                        [
                            edge + 130. + m.gap,
                            161. - edge - m.control,
                            153.,
                            m.control,
                        ],
                        ("setup", 1),
                        "Shell profile",
                        false,
                        |s, _| {
                            s.message = Some("Preview only. The shell profile is unchanged.".into())
                        },
                        cx,
                    )),
            );
            y += 180.;
        }
        (body, y.max(side_h) + 12.)
    }
}

/// Invalid form data must not reach simulated restart.
#[cfg(test)]
mod tests {
    use super::*;
    /// Port, host and model-specific draft limits have separate ranges.
    #[test]
    fn form_validation() {
        for (kind, yes, no) in [
            ("port", "8000", "65536"),
            ("host", "localhost", "bad"),
            ("draft", "5", "6"),
            ("positive", "1", "0"),
            ("decimal", "1.5", "NaN"),
            ("optional", "off", "-1"),
        ] {
            assert!(Forms::valid(kind, yes, 5));
            assert!(!Forms::valid(kind, no, 5));
        }
    }

    /// The first and last field share the inset of a list highlight.
    #[test]
    fn settings_row_margins_are_balanced() {
        let m = ui();
        for field in rows() {
            let [_, y, _, h] = editor_rect(600., 0., field);
            let lines = if field[3] == "draft" {
                2. * m.inset
            } else {
                m.line
            };
            let visible = if field[6] == "switch" {
                m.line
            } else {
                h.max(lines)
            };
            let above = y + (h - visible) / 2.;
            assert_eq!(above, m.small, "{} upper inset", field[2]);
            assert_eq!(
                row_height(field) - above - visible,
                m.small,
                "{} lower inset",
                field[2]
            );
        }
    }
    /// Every compact editor ends at the same edge, regardless of unit or field kind.
    #[test]
    fn fields_fit_the_available_column() {
        for content in [400., 600., 800.] {
            for field in rows() {
                let [x, y, w, h] = editor_rect(content, 0., field);
                assert!(w > 0. && x >= content * 0.5);
                assert_eq!(x + w, content - ui().small);
                if !matches!(field[6].as_str(), "switch" | "draft") {
                    assert_eq!(content - x - w, row_height(field) - y - h);
                }
                assert_eq!(2. * y + h, row_height(field));
                if !matches!(field[6].as_str(), "switch" | "task" | "ranking") {
                    assert_eq!(h, ui().line)
                }
            }
        }
    }
}
