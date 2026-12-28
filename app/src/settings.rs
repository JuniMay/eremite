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
/// A textual Off and numeric zero are different wire formats.
fn off_value(row: &Row) -> Option<&'static str> {
    match row[3].as_str() {
        "state_disk" | "idle_unload" | "draft" => Some("0"),
        _ if row[6] == "optional" => Some("off"),
        _ => None,
    }
}
/// JSON can represent the same disabled numeric value as zero or a decimal.
fn is_off(value: &str, off: &str) -> bool {
    if off == "0" {
        value.trim().parse::<f64>() == Ok(0.)
    } else {
        value.trim().eq_ignore_ascii_case(off)
    }
}
/// The field schema supplies both the limits for saving and the display capacity.
fn spec(row: &Row) -> Option<&'static eremite_app::config::SettingSpec> {
    use eremite_app::config::{
        models_page::MODEL_SETTINGS, server_page::SERVER_SETTINGS, tools_page::TOOL_SETTINGS,
    };
    let fields = match row[0].as_str() {
        "server" => SERVER_SETTINGS.as_slice(),
        "tools" => TOOL_SETTINGS.as_slice(),
        "clients" => return None,
        _ => MODEL_SETTINGS.as_slice(),
    };
    fields.iter().find(|s| s.key == row[3])
}
/// Controls use the same lower and upper bounds as the JSON reader.
fn valid_value(row: &Row, value: &str, max: usize) -> bool {
    if off_value(row).is_some() && row[3] != "draft" {
        return spec(row).is_some_and(|s| {
            eremite_app::config::read_setting_text(s.kind, value).is_ok_and(|v| v.is_some())
        });
    }
    Forms::valid(&row[6], value, max)
}
/// Both sides of an editor reserve the same clearance, even in the last row.
fn row_height(field: &Row) -> f32 {
    let m = ui();
    let content = if field[3] == "draft" {
        2. * m.content
    } else if matches!(field[6].as_str(), "task" | "ranking") {
        m.control
    } else {
        m.line
    };
    content + 2. * m.margin
}
/// Measure the value separate from its enable control, using the same font and
/// padding as the painted field. Editing a value never changes its width.
fn editor_rect(content: f32, top: f32, field: &Row, digit: f32, limit: usize) -> Rect {
    let m = ui();
    let d = design();
    let kind = field[6].as_str();
    let available = (content - 2. * m.margin).max(0.);
    let columns = available / 2.;
    let height = if matches!(kind, "switch" | "ranking" | "task") {
        m.control
    } else {
        m.line
    };
    let width = match kind {
        "switch" => d.switch_width(),
        "ranking" | "task" => columns.min(m.option_width()),
        _ => spec(field)
            .and_then(|s| s.kind.number_cells(limit))
            .map_or(columns, |cells| {
                let suffix = field[5].chars().count() as f32 * digit;
                let value = widgets::Input::measured_width(d, height, cells as f32 * digit, suffix)
                    .max(2. * m.line);
                value.min(available)
            }),
    };
    [
        content - m.margin - width,
        top + (row_height(field) - height) / 2.,
        width,
        height,
    ]
}
/// A checkbox precedes the title of an optional setting. The entire label is clickable.
fn label_indent(row: &Row) -> f32 {
    if off_value(row).is_some() {
        ui().line
    } else {
        0.
    }
}
/// One row plan supplies editor and label geometry, the separator and the containing card height.
struct FieldRow {
    /// Leading edge of the separator within the card.
    top: f32,
    /// Space available for the caption and any validation message.
    label: Rect,
    /// Complete editor bounds, including its optional enable control.
    editor: Rect,
    /// Height committed to the card.
    height: f32,
}
impl FieldRow {
    /// Stack a long label above the editor to keep the entire value and unit visible.
    fn new(width: f32, top: f32, row: &Row, digit: f32, limit: usize, label_width: f32) -> Self {
        let m = ui();
        let mut editor = editor_rect(width, top, row, digit, limit);
        let mut height = row_height(row);
        // A cache name can contain the full checkpoint name and its quantization.
        let tag = row[3] == "state_tag";
        if tag {
            let left = label_width.ceil() + 2. * m.margin;
            let available = width - m.margin - left;
            if available >= m.long_action() {
                editor[0] = left;
                editor[2] = available;
            } else {
                editor[0] = m.margin;
                editor[2] = (width - 2. * m.margin).max(0.);
            }
        }
        let space = editor[0] - 2. * m.margin;
        let label = if space >= label_width + label_indent(row) {
            [m.margin, top, space, height]
        } else {
            let label_h = height - 2. * m.margin;
            editor[1] = top + m.margin + label_h + m.small;
            height = 2. * m.margin + label_h + m.small + editor[3];
            [m.margin, top + m.margin, width - 2. * m.margin, label_h]
        };
        if tag {
            height += m.small + m.line;
        }
        Self {
            top,
            label,
            editor,
            height,
        }
    }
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
    /// Last valid enabled value for each independently scoped optional field.
    pub(super) enabled: HashMap<String, String>,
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
    /// Resolve the ID that saving this draft would give to the next server process.
    pub(super) fn model_id(&self, model: &library::Model) -> String {
        self.values
            .get(&format!("models/{}/id", model.dir))
            .map(|v| v.trim())
            .filter(|id| !id.is_empty())
            .map_or_else(|| model.default_id(), str::to_owned)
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
    /// Toggle without persisting the temporary enabled value or retaining a stale editor.
    fn enabled_number(&self, path: &str, row: &Row, limit: usize) -> String {
        let initial = match row[3].as_str() {
            "draft" => "1",
            "ced" => "128",
            _ => row[4].as_str(),
        };
        self.enabled
            .get(path)
            .filter(|v| valid_value(row, v, limit))
            .cloned()
            .unwrap_or_else(|| initial.to_owned())
    }
    /// Keep the last valid value while disabled, using the setting's own serialized off value.
    fn toggle_number(&mut self, path: String, row: &Row, current: &str, limit: usize) {
        let Some(off) = off_value(row) else { return };
        let value = if is_off(current, off) {
            self.enabled_number(&path, row, limit)
        } else {
            if valid_value(row, current, limit) {
                self.enabled.insert(path.clone(), current.to_owned());
            }
            off.into()
        };
        self.removing = false;
        self.fields.remove(&path);
        self.reset.remove(&path);
        self.values.insert(path, value);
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
                if !valid_value(row, field.read(cx).edit.text.trim(), cap) {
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
        self.message = Some(format!("Restarted {} simulated models", self.active.len()));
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
        self.library
            .installed()
            .filter(|(_, m)| m.kind == "Chat" && self.forms.served(m))
            .map(|(i, _)| self.configured_name(i))
            .next()
            .unwrap_or_default()
    }
    /// Use a stable path so rescanning or reordering models cannot move settings between them.
    pub(super) fn scope(&self, page: usize) -> String {
        self.form_scope(page, self.configured)
    }
    /// Rendering two checkpoints during a transition must keep their edits distinct.
    fn form_scope(&self, page: usize, model: Option<usize>) -> String {
        match page {
            SETTINGS => "server/".into(),
            MODEL_FORM => model
                .map(|i| format!("models/{}/", self.library.entries[i].dir))
                .unwrap_or_default(),
            TOOLS => "tools/".into(),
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
        self.forms.enabled.retain(|k, _| reset(k));
        self.forms.fields.retain(|k, _| reset(k));
        self.forms.values.retain(|k, _| reset(k));
        self.message = Some("Defaults restored in the preview".into());
    }
    /// Use the server's settings list when available and checkpoint metadata otherwise.
    pub(super) fn visible(
        &self,
        page: usize,
        index: Option<usize>,
        scope: &str,
        key: &str,
    ) -> bool {
        if page != MODEL_FORM {
            return scope == ["server", "models", "tools", "clients"][page - SETTINGS];
        }
        if !matches!(scope, "models" | "text" | "media" | "video") {
            return false;
        }
        let Some(i) = index else {
            return false;
        };
        let model = &self.library.entries[i];
        if self.running
            && key != "serve"
            && key != "id"
            && let Some(served) = self.served(i)
            && !served.settings.is_empty()
        {
            return served.settings.iter().any(|k| k == key);
        }
        model.supports_setting(key)
    }
    /// Use the draft's request ID for pending choices.
    pub(super) fn configured_name(&self, index: usize) -> String {
        self.forms.model_id(&self.library.entries[index])
    }
    /// The ranker belongs to the next server start, independent of runtime slots.
    pub fn eligible_decision(&self, index: usize) -> bool {
        self.library
            .entries
            .get(index)
            .is_some_and(|m| m.kind == "Decision" && self.forms.served(m))
    }
    /// Preserve an unavailable ID until the user explicitly changes the saved choice.
    pub fn ranking_selection(&self) -> Option<usize> {
        let id = self.forms.get("tools/search_ranking_model", "");
        (0..self.library.entries.len()).find(|&i| {
            self.eligible_decision(i) && self.configured_name(i).eq_ignore_ascii_case(id)
        })
    }
    /// Only an explicit click on SearXNG clears the ranker.
    pub fn rank_with(&mut self, index: Option<usize>) {
        let key = "tools/search_ranking_model";
        match index {
            Some(i) if self.eligible_decision(i) => {
                self.forms
                    .values
                    .insert(key.into(), self.configured_name(i));
            }
            None => {
                self.forms.values.remove(key);
            }
            Some(_) => return,
        }
        self.tabs.open = false;
    }
    /// One host field or switch. The same validation runs when typed or refocused.
    fn editor(
        &mut self,
        (page, index): (usize, Option<usize>),
        row: &'static Row,
        idx: usize,
        layout: &FieldRow,
        win: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let [_, _, label, key, default, unit, kind] = row;
        let full = self.form_scope(page, index) + key;
        let current = index
            .map(|i| &self.library.entries[i])
            .filter(|_| page == MODEL_FORM);
        let maximum = current.map_or(0, |m| m.drafts);
        let client;
        let base = if let Some(model) = current {
            match key.as_str() {
                "id" => &model.name,
                "serve" if data().models.contains(&model.name) => "on",
                _ => model.entry[key].as_str().unwrap_or(default),
            }
        } else if key == "model" && page == CLIENTS {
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
        let [x, y, w, h] = layout.editor;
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
            let selected = !self.forms.get("tools/search_ranking_model", "").is_empty();
            let open = self.tabs.open && self.page == TOOLS;
            let angle = self.motion.selection("ranking-chevron", f32::from(open));
            let enabled = (0..self.library.entries.len()).any(|i| self.eligible_decision(i));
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
                .child(self.tabs.measure_anchor());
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
        let input = [0., 0., w, h];
        if key == "lookup" {
            group = group.children(replay::watch("optional-editor"));
        }
        if let Some(off) = off_value(row) {
            let active = !is_off(base, off);
            let current = base.to_owned();
            let path = full.clone();
            let key = ("enable-value", idx);
            let m = ui();
            let [left, top, width, height] = layout.label;
            let outer = place(left - x, top - y, width, height);
            let check = widgets::checkbox(
                &self.paint,
                self.d,
                [0., (height - m.content) / 2., m.content, m.content],
                self.motion
                    .selection(("optional-check", idx), f32::from(active)),
                self.cues.feel(key),
            );
            let target = outer.child(check).when(row[3] == "lookup", |node| {
                node.children(replay::watch("lookup-check"))
            });
            group = group.child(
                self.hit(
                    target,
                    key,
                    label.clone(),
                    move |s, _| s.forms.toggle_number(path.clone(), row, &current, maximum),
                    cx,
                )
                .role(gpui::Role::CheckBox)
                .aria_toggled(if active {
                    gpui::Toggled::True
                } else {
                    gpui::Toggled::False
                }),
            );
            if !active {
                let value = self.forms.enabled_number(&full, row, maximum);
                return group.child(
                    widgets::Input::surface(&self.paint, self.d, input, 0.)
                        .justify_end()
                        .text_size(px(m.caption))
                        .text_color(rgb(self.colors.sub))
                        .child(value)
                        .when(!unit.is_empty(), |n| n.child(unit.clone())),
                );
            }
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
                    if s.live.is_some() || valid_value(row, input, maximum) {
                        s.forms.values.insert(full.clone(), input.to_owned());
                    }
                    cx.notify()
                })
                .detach();
                f
            })
            .clone();
        let valid = valid_value(row, field.read(cx).edit.text.trim(), maximum);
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
            self.typography
                .setting(self.input(input, field, valid, suffix, win, cx), key, kind)
                .text_size(px(ui().caption))
                .line_height(px(self.d.content()))
                .children(replay::watch(match key.as_str() {
                    "ctx" => "context-input",
                    "lookup" => "lookup-input",
                    "experts" => "path-value",
                    _ => "other-input",
                })),
        );
        if !valid {
            group = group.child(self.paint.wash(
                input,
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
        index: Option<usize>,
        w: f32,
        win: &Window,
        cx: &mut Context<Self>,
    ) -> (Div, f32) {
        let m = ui();
        let edge = m.margin;
        let gap = data().space;
        let mut body = widgets::group();
        let mut y = 0.;
        let content = w;
        let visible: Vec<_> = rows()
            .iter()
            .enumerate()
            .filter(|(_, r)| self.visible(page, index, &r[0], &r[3]))
            .collect();
        let tags = index
            .filter(|_| visible.iter().any(|(_, f)| f[3] == "state_tag"))
            .map(|i| self.tag_report(i, content, win));
        for part in visible.chunk_by(|a, b| a.1[1] == b.1[1]) {
            let name = &part[0].1[1];
            let max = index.map_or(0, |i| self.library.entries[i].drafts);
            let mut card_h = m.group_header;
            let plan = part
                .iter()
                .map(|(_, field)| {
                    let label = self
                        .typography
                        .width(win, &field[2], m.label, FontWeight::NORMAL);
                    let mut row =
                        FieldRow::new(content, card_h, field, self.typography.digit, max, label);
                    if field[3] == "state_tag"
                        && let Some(tags) = &tags
                    {
                        row.height += tags.detail_height;
                    }
                    card_h += row.height;
                    row
                })
                .collect::<Vec<_>>();
            let mut card = self.card([0., y, content, card_h]).child(strong(
                [edge, m.margin, content - 2. * edge, m.line],
                name.clone(),
                ui().heading,
                self.colors.ink,
            ));
            if name == "Serving" {
                card = card.children(replay::watch("settings-card"));
            }
            if page == MODEL_FORM && name == "Memory" {
                card = card.children(replay::watch("after-tag"));
            }
            if page == MODEL_FORM && name == "Model" {
                card = card.children(replay::watch("tag-card"));
            }
            for (&(idx, row), layout) in part.iter().zip(plan) {
                if layout.top > m.group_header {
                    card = card.child(self.colors.rule(edge, layout.top, content - 2. * edge));
                }
                if row[3] == "state_tag"
                    && let (Some(model), Some(report)) = (index, &tags)
                {
                    card = card
                        .child(text(layout.label, row[2].clone(), m.label, self.colors.ink))
                        .child(self.cache_tag_editor(model, report, layout.editor, win, cx));
                    continue;
                }
                let editor = self.editor((page, index), row, idx, &layout, win, cx);
                let invalid = self
                    .forms
                    .fields
                    .get(&(self.form_scope(page, index) + &row[3]))
                    .is_some_and(|f| !valid_value(row, &f.read(cx).edit.text, max));
                let hint = if invalid {
                    match row[6].as_str() {
                        "host" => "Enter IPv4 or localhost".into(),
                        "port" => "Enter 1 to 65535".into(),
                        "draft" => format!("Enter 0 to {max}"),
                        _ => "Enter a valid number".into(),
                    }
                } else if row[6] == "ranking" {
                    let id = self.forms.get("tools/search_ranking_model", "");
                    if self.ranking_selection().is_some() {
                        id.to_owned()
                    } else if !id.is_empty() {
                        format!("{id} unavailable")
                    } else if (0..self.library.entries.len()).any(|i| self.eligible_decision(i)) {
                        String::new()
                    } else {
                        "Enable a decision model in Library".into()
                    }
                } else if row[6] == "draft" {
                    format!("0 to {max} proposals")
                } else {
                    String::new()
                };
                let [_, top, width, height] = layout.label;
                let indent = label_indent(row);
                let width = width - indent;
                let left = edge + indent;
                let lines = if hint.is_empty() { 1. } else { 2. };
                let pitch = if row[6] == "ranking" {
                    m.control / 2.
                } else {
                    m.content
                };
                let label_y = top + (height - pitch * lines) / 2.;
                card = card
                    .child(text(
                        [left, label_y, width, pitch],
                        row[2].clone(),
                        m.label,
                        self.colors.ink,
                    ))
                    .child(editor);
                if !hint.is_empty() {
                    card = card.child(
                        text(
                            [left, label_y + pitch, width, pitch],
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
            }
            body = body.child(card);
            y += card_h + gap;
        }
        if page == CLIENTS && self.live.is_some() {
            let (panel, height) = self.client_actions(y, w, cx);
            body = body.child(panel);
            y += height;
        } else if page == CLIENTS {
            let default = self.client_default();
            let name = self.forms.get("clients/model", &default);
            let home = self.forms.get("clients/home", "~/.codex-eremite");
            let lines = [
                format!("model = {name:?}"),
                format!("http://{}/v1", self.forms.address()),
                format!("CODEX_HOME={home} codex"),
            ];
            let height = m.command_height(lines.len());
            let mut card = self.card([0., y, w, height]).child(strong(
                [edge, edge, w - 2. * edge, m.line],
                "Client setup preview",
                m.heading,
                self.colors.ink,
            ));
            for (i, line) in lines.into_iter().enumerate() {
                card = card.child(self.typography.literal(
                    [
                        edge,
                        edge + m.band + i as f32 * m.line,
                        w - 2. * edge,
                        m.line,
                    ],
                    line,
                    self.colors.sub,
                ));
            }
            for (i, (title, message)) in [
                ("Preview setup", "Preview only. No client files changed."),
                (
                    "Shell profile",
                    "Preview only. The shell profile is unchanged.",
                ),
            ]
            .into_iter()
            .enumerate()
            {
                card = card.child(self.button(
                    m.buttons(w, height - edge - m.control, 2, i),
                    ("setup", i),
                    title,
                    i == 0,
                    move |s, _| s.message = Some(message.into()),
                    cx,
                ));
            }
            body = body.child(card);
            y += height + gap;
        }
        (body, (y - gap).max(0.))
    }
}

/// Invalid form data must not reach simulated restart.
#[cfg(test)]
mod tests {
    use super::*;
    /// Zero in the settings file can be an integer or a decimal.
    #[test]
    fn numeric_zero_is_off_even_when_written_with_a_decimal() {
        let row = rows().iter().find(|r| r[3] == "state_disk").unwrap();
        let mut form = Forms::default();
        form.toggle_number("server/state_disk".into(), row, "0.0", 0);
        assert_eq!(form.get("server/state_disk", ""), row[4]);
    }
    /// Toggle each family with its real serialized Off value and restore the prior number.
    #[test]
    fn optional_numbers_restore_the_last_valid_value() {
        let mut forms = Forms::default();
        for row in rows().iter().filter(|r| off_value(r).is_some()) {
            let path = format!("{}/{}", row[0], row[3]);
            let off = off_value(row).unwrap();
            forms.toggle_number(path.clone(), row, off, 5);
            assert_ne!(forms.get(&path, ""), off);
            assert!(valid_value(row, forms.get(&path, ""), 5));
            let chosen = if row[3] == "ced" { "192" } else { "3" };
            forms.toggle_number(path.clone(), row, chosen, 5);
            assert_eq!(forms.get(&path, ""), off);
            forms.toggle_number(path.clone(), row, off, 5);
            assert_eq!(forms.get(&path, ""), chosen);
            if row[3] == "ced" {
                assert!(!valid_value(row, "127", 5));
            }
            if row[3] == "lookup" {
                assert!(!valid_value(row, "16", 5));
            }
        }
    }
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
            let [_, y, _, h] = editor_rect(600., 0., field, 7.2, 5);
            let lines = if field[3] == "draft" {
                2. * m.content
            } else {
                m.line
            };
            let visible = if field[6] == "switch" {
                m.line
            } else {
                h.max(lines)
            };
            let above = y + (h - visible) / 2.;
            assert_eq!(above, m.margin, "{} upper inset", field[2]);
            assert_eq!(
                row_height(field) - above - visible,
                m.margin,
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
                let [x, y, w, h] = editor_rect(content, 0., field, 7.2, 5);
                assert!(w > 0. && x >= content * 0.5);
                assert_eq!(x + w, content - ui().margin);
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

/// A large token limit must have room for more digits than a small lookup count.
#[test]
fn design_context_reserves_more_space_than_lookup() {
    let width = |name: &str| {
        let field = rows().iter().find(|r| r[3] == name).unwrap();
        editor_rect(600., 0., field, 7.2, 5)[2]
    };
    assert!(
        width("ctx") > width("lookup"),
        "context {} versus lookup {}",
        width("ctx"),
        width("lookup")
    );
}

/// The smallest split must fit all digits and the unit beside a labeled checkbox.
#[test]
fn design_narrow_split_displays_the_full_replay_limit() {
    let f = Frame::sized(
        data().minimum[0],
        data().minimum[1],
        eremite_gpui::Disclosure { fraction: 0. },
        0.,
        Widths::default().rail(data().minimum[0]),
    );
    let m = ui();
    let width = f.w - m.library_width(f.w) - m.margin;
    let field = rows().iter().find(|r| r[3] == "ced").unwrap();
    let digit = 7.25;
    let bounds = editor_rect(width, 0., field, digit, 5);
    let need = widgets::Input::measured_width(
        design(),
        m.line,
        "1048576".len() as f32 * digit,
        field[5].len() as f32 * digit,
    );
    let room = bounds[2];
    assert!(
        room >= need,
        "replay limit needs {need} but only has {room} points"
    );
}
