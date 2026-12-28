//! An independent, virtualized transcript with two views of the same messages.
use super::*;
use eremite_core::view::session::{Message, Part, SessionText};
use eremite_gpui::{list::scroll_thumb, motion::Spring};
use gpui::{MouseButton, MouseDownEvent};
use unicode_segmentation::UnicodeSegmentation;

use std::{cell::RefCell, ops::Range, rc::Rc};

/// Byte range within the unwrapped document and its optional role heading.
type Line = (Range<usize>, bool);
/// Reflow at whole graphemes. A visual wrap never adds a copied newline.
pub(super) fn wrap(
    text: &str,
    width: f32,
    headings: &[usize],
    mut advance: impl FnMut(&str, bool) -> f32,
) -> Vec<Line> {
    let mut rows = Vec::new();
    let mut offset = 0;
    for line in text.split('\n') {
        let header = headings.binary_search(&offset).is_ok();
        let mut begin = 0;
        let mut last_space = None;
        let mut used = 0.;
        for (i, g) in line.grapheme_indices(true) {
            let size = advance(g, header);
            if i > begin && used + size > width {
                let (end, consumed) = last_space.take().unwrap_or((i, used));
                rows.push((offset + begin..offset + end, header));
                begin = end;
                used -= consumed;
                if used + size > width && begin < i {
                    rows.push((offset + begin..offset + i, header));
                    begin = i;
                    used = 0.;
                }
            }
            used += size;
            if g == " " {
                last_space = Some((i + g.len(), used));
            }
        }
        rows.push((offset + begin..offset + line.len(), header));
        offset += line.len() + 1;
    }
    rows
}
/// Match the font and weight used to draw and hit-test each line.
fn text_run(
    win: &Window,
    family: SharedString,
    header: bool,
    len: usize,
    ink: u32,
) -> gpui::TextRun {
    let mut font = win.text_style().font();
    font.family = family;
    font.weight = if header {
        FontWeight::SEMIBOLD
    } else {
        FontWeight::NORMAL
    };
    gpui::TextRun {
        len,
        font,
        color: rgb(ink).into(),
        background_color: None,
        underline: None,
        strikethrough: None,
    }
}
/// Both presentations use the shared desktop session representation.
fn transcript(index: usize) -> SessionText {
    let source = super::states::data();
    let session = &source.sessions[index];
    let mut text = SessionText {
        session: session.number,
        tokens: session.tokens,
        context_length: source.context,
        ..Default::default()
    };
    let end = &source.endings[index];
    for (role, body) in source
        .conversation
        .iter()
        .map(|[role, body]| (role.as_str(), body.as_str()))
        .chain([("user", end[0].as_str()), ("assistant", end[1].as_str())])
    {
        text.messages.push(Message {
            role: role.into(),
            role_token: format!("<|im_start|>{role}\n"),
            parts: vec![Part::Text(body.into()), Part::Tag("<|im_end|>\n".into())],
            ..Default::default()
        });
    }
    text
}
/// Keep the underlying text independent of wrapping and the viewport.
fn source(text: &SessionText, raw: bool) -> (String, Vec<usize>) {
    if raw {
        return (text.write_raw_text(), Vec::new());
    }
    let mut body = String::new();
    let mut headings = Vec::new();
    for message in &text.messages {
        if !body.is_empty() {
            body.push_str("\n\n")
        }
        headings.push(body.len());
        let role = match message.role.as_str() {
            "user" => "You",
            "assistant" => "Assistant",
            "" => "Message",
            role => role,
        };
        body.push_str(role);
        body.push('\n');
        for part in &message.parts {
            if let Part::Text(value) = part {
                body.push_str(value)
            }
        }
    }
    (body, headings)
}

/// A visible line retains its actual positioned glyphs for pointer hit testing.
struct HitLine {
    /// Global row bounds after panel motion and scrolling.
    bounds: Bounds<gpui::Pixels>,
    /// Byte index of the first displayed character.
    start: usize,
    /// The same line that was drawn.
    line: gpui::ShapedLine,
}
/// Current pointer position in window coordinates.
type Pointer = gpui::Point<gpui::Pixels>;
/// Per-format scroll state follows the end until the reader scrolls away.
#[derive(Default)]
struct Document {
    /// Exact copy source including original line breaks.
    source: String,
    /// Original and moving ends of the selection.
    selection: [usize; 2],
    /// Last pointer while a drag is held.
    drag: Option<Pointer>,
    /// Visible line shapes for this presentation.
    hits: Rc<RefCell<Vec<HitLine>>>,
    /// Wrapped text.
    lines: Vec<Line>,
    /// Local wheel and scrollbar position.
    wheel: Wheel,
}
impl Document {
    /// Always present a forward range, including during a reverse drag.
    fn range(&self) -> Range<usize> {
        let [a, b] = self.selection;
        a.min(b)..a.max(b)
    }
    /// Resolve to a UTF-8 grapheme boundary even for combining marks.
    fn index(&self, pos: Pointer) -> usize {
        let hits = self.hits.borrow();
        let Some(row) = hits
            .iter()
            .find(|r| pos.y < r.bounds.bottom())
            .or_else(|| hits.last())
        else {
            return 0;
        };
        let x = pos.x - row.bounds.left();
        let i = row.line.closest_index_for_x(x);
        let at = row.start + i;
        if at >= self.source.len() {
            return self.source.len();
        }
        self.source[row.start..]
            .grapheme_indices(true)
            .find(|(offset, _)| *offset >= i)
            .map_or(self.source.len(), |(offset, _)| row.start + offset)
    }
    /// Extend a selection while scrolling through lines beyond the viewport.
    fn follow(&mut self, dt: f32) -> bool {
        let Some(pos) = self.drag else { return false };
        let index = self.index(pos);
        let changed = index != self.selection[1];
        self.selection[1] = index;
        let hits = self.hits.borrow();
        let (Some(first), Some(last)) = (hits.first(), hits.last()) else {
            return changed;
        };
        let dy = pos.y - pos.y.clamp(first.bounds.top(), last.bounds.bottom());
        let old = self.wheel.position();
        let next = (old + dy.as_f32() * dt * ui().body).clamp(0., self.wheel.max);
        if next != old {
            self.wheel.axis = Spring::at(next);
        }
        changed || next != old
    }
}
/// The two formats keep independent scroll positions.
pub struct Reader {
    /// Fetched only for the selected session of a connected window.
    remote: Option<SessionText>,
    /// Formatted and raw text use their respective families.
    families: [SharedString; 2],
    /// Checkpoint and conversation currently in the reader.
    selected: Option<(usize, u64)>,
    /// Last available width in logical points.
    width: f32,
    /// Scrollable formatted and raw documents.
    documents: [Document; 2],
}
impl Reader {
    /// Reuse the font selected for the window's technical content.
    pub fn new(fonts: &Typography) -> Self {
        Self {
            families: [fonts.interface.clone(), fonts.code.clone()],
            selected: None,
            remote: None,
            width: 0.,
            documents: Default::default(),
        }
    }
    /// Rewrap when the viewport changes. Anchor new sessions at the most recent reply.
    pub fn clear(&mut self) {
        self.selected = None;
        self.documents = Default::default();
        self.remote = None;
    }
    /// Replace the response and rewrap it on the next draw.
    pub fn set_transcript(&mut self, text: SessionText) {
        self.remote = Some(text);
        self.width = 0.;
    }
    /// The fallback font may use wider glyphs even inside a monospaced run.
    /// Measure each distinct grapheme once per flow, without retaining an extra transcript.
    pub fn set_fonts(&mut self, fonts: &Typography) {
        if self.families[0] != fonts.interface || self.families[1] != fonts.code {
            self.families = [fonts.interface.clone(), fonts.code.clone()];
            self.width = 0.;
        }
    }
    /// Wrap both documents with the face that paints each glyph.
    pub fn prepare(&mut self, model: usize, session: usize, rect: Rect, win: &Window) {
        let families = self.families.clone();
        let mut widths = HashMap::new();
        self.reflow(model, session, rect, |g, header, format| {
            let cache = widths
                .entry((format, header))
                .or_insert_with(HashMap::<String, f32>::new);
            if let Some(&n) = cache.get(g) {
                return n;
            }
            let run = text_run(win, families[format].clone(), header, g.len(), 0);
            let width = win
                .text_system()
                .shape_line(g.to_owned().into(), px(ui().caption), &[run], None)
                .width
                .as_f32();
            cache.insert(g.to_owned(), width);
            width
        });
    }
    /// A resize keeps the byte selection and proportional scroll position.
    fn reflow(
        &mut self,
        model: usize,
        session: usize,
        rect: Rect,
        mut advance: impl FnMut(&str, bool, usize) -> f32,
    ) {
        // A feed update can move a session to another row while preserving its number.
        let identity = self.remote.as_ref().map_or(session as u64, |t| t.session);
        let changed = self.selected != Some((model, identity));
        let width = (rect[2] - data().space).max(1.);
        let reflow = (changed || width != self.width).then(|| {
            self.remote.as_ref().map_or_else(
                || std::borrow::Cow::Owned(transcript(session)),
                std::borrow::Cow::Borrowed,
            )
        });
        for (format, doc) in self.documents.iter_mut().enumerate() {
            let position = if changed || doc.wheel.max == 0. {
                1.
            } else {
                doc.wheel.position() / doc.wheel.max
            };
            if let Some(text) = &reflow {
                let (body, headings) = source(text, format == 1);
                doc.lines = wrap(&body, width, &headings, |g, h| advance(g, h, format));
                let replaced = !body.starts_with(&doc.source);
                doc.source = body;
                doc.hits.borrow_mut().clear();
                if changed || replaced {
                    doc.selection = [0; 2];
                    doc.drag = None;
                }
            }
            let max = (doc.lines.len() as f32 * (ui().reader_line()) - rect[3]).max(0.);
            if reflow.is_none() && doc.wheel.max == max {
                continue;
            }
            doc.wheel = Wheel::default();
            doc.wheel.max = max;
            doc.wheel.axis = Spring::at(position * max);
        }
        self.selected = Some((model, identity));
        self.width = width;
    }
    /// Continue scrolling without issuing a page-level scroll.
    pub fn advance(&mut self, now: Instant, dt: f32, d: Design) -> bool {
        let mut active = false;
        for doc in &mut self.documents {
            active |= doc.follow(dt);
            active |= doc.wheel.advance((0., doc.wheel.max), dt, d, now);
        }
        active
    }
    /// Wake up only when a thumb needs to fade.
    pub fn wake(&self) -> Option<Instant> {
        self.documents
            .iter()
            .filter_map(|d| d.wheel.wake_up())
            .min()
    }
    /// Stop a thumb capture on release or window deactivation.
    pub fn release(&mut self) {
        for doc in &mut self.documents {
            doc.wheel.drag = None;
            doc.drag = None;
        }
    }
    /// Select the next match in the unwrapped text and reveal its line.
    fn find(&mut self, raw: bool, needle: &str) -> bool {
        if needle.is_empty() {
            return false;
        }
        let doc = &mut self.documents[usize::from(raw)];
        let at = doc.range().end;
        let Some(start) = doc.source[at..]
            .find(needle)
            .map(|n| n + at)
            .or_else(|| doc.source.find(needle))
        else {
            return false;
        };
        doc.selection = [start, start + needle.len()];
        let row = doc.lines.partition_point(|(r, _)| r.end <= start);
        doc.wheel
            .reveal((row as f32 * ui().reader_line()).min(doc.wheel.max));
        true
    }
    /// Select the current presentation without changing the scroll offset.
    pub fn select_all(&mut self, raw: bool) {
        let doc = &mut self.documents[usize::from(raw)];
        doc.selection = [0, doc.source.len()];
    }
    /// An explicit button can copy the whole document when nothing is selected.
    pub fn copy(&self, raw: bool, whole: bool) -> Option<&str> {
        let doc = &self.documents[usize::from(raw)];
        let range = doc.range();
        let value = if range.is_empty() && whole {
            &doc.source
        } else {
            &doc.source[range]
        };
        (!value.is_empty()).then_some(value)
    }
    /// Update a captured thumb, including while the pointer leaves the text column.
    pub fn drag(&mut self, pos: Pointer, h: f32) -> bool {
        for doc in &mut self.documents {
            if doc.drag.is_some() {
                doc.drag = Some(pos);
                doc.selection[1] = doc.index(pos);
                return true;
            }
            let y = pos.y.as_f32();
            if let Some(delta) = doc.wheel.drag {
                let (travel, _) = scroll_thumb(h, ui().reader_line(), doc.lines.len());
                if travel > 0. {
                    let next = ((y - delta) / travel).clamp(0., 1.) * doc.wheel.max;
                    doc.wheel.axis = Spring::at(next);
                }
                return true;
            }
        }
        false
    }
    /// Draw only visible lines inside the clipped body. The header and actions stay pinned.
    pub fn view(
        &self,
        colors: Colors,
        index: usize,
        width: f32,
        h: f32,
        cx: &Context<Desktop>,
    ) -> Div {
        let m = ui();
        let doc = &self.documents[index];
        let step = m.reader_line();
        let offset = doc.wheel.position();
        let first = (offset / step).floor() as usize;
        let last = ((offset + h) / step).ceil() as usize;
        let mut body = place(0., -offset, width, step * doc.lines.len() as f32)
            .font_family(self.families[index].clone())
            .children(replay::watch("transcript"));
        doc.hits.borrow_mut().clear();
        let selected = doc.range();
        for (j, (range, header)) in doc.lines.iter().enumerate().take(last).skip(first) {
            let value = SharedString::from(doc.source[range.clone()].to_owned());
            let ink = if *header { colors.sub } else { colors.ink };
            let header = *header;
            let family = self.families[index].clone();
            let hits = doc.hits.clone();
            let start = range.start;
            let a = selected.start.clamp(start, range.end) - start;
            let b = selected.end.clamp(start, range.end) - start;
            let row = gpui::canvas(
                |_, _, _| (),
                move |bounds, _, win, cx| {
                    let run = text_run(win, family, header, value.len(), ink);
                    let line = win
                        .text_system()
                        .shape_line(value, px(m.caption), &[run], None);
                    if a < b {
                        let rect = Bounds::from_corners(
                            point(bounds.left() + line.x_for_index(a), bounds.top()),
                            point(bounds.left() + line.x_for_index(b), bounds.bottom()),
                        );
                        win.paint_quad(gpui::fill(
                            rect,
                            rgb(blend(colors.surface, colors.ink, SELECTION_TINT)),
                        ));
                    }
                    let _ = line.paint(
                        bounds.origin,
                        px(step),
                        gpui::TextAlign::Left,
                        None,
                        win,
                        cx,
                    );
                    hits.borrow_mut().push(HitLine {
                        bounds,
                        start,
                        line,
                    });
                },
            )
            .absolute()
            .inset_0();
            body = body.child(place(0., j as f32 * step, width - data().space, step).child(row))
        }
        let mut area = place(0., 0., width, h)
            .id(("scroll-text", index))
            .overflow_hidden()
            .focusable()
            .tab_stop(true)
            .aria_label(if index == 1 {
                "Raw session text"
            } else {
                "Session messages"
            })
            .child(body)
            .cursor(gpui::CursorStyle::IBeam)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |s, e: &MouseDownEvent, _, cx| {
                    let doc = &mut s.reader.documents[index];
                    let at = doc.index(e.position);
                    if !e.modifiers.shift {
                        doc.selection[0] = at
                    }
                    doc.selection[1] = at;
                    doc.drag = Some(e.position);
                    cx.stop_propagation();
                    cx.notify();
                }),
            )
            .on_scroll(cx.listener(move |s, e: &ScrollEvent, _, cx| {
                let amount = e.delta.pixel_delta(px(step)).y.as_f32();
                s.reader.documents[index].wheel.bump(
                    -amount,
                    matches!(e.delta, gpui::ScrollDelta::Pixels(_)),
                    s.d,
                );
                cx.stop_propagation();
                cx.notify();
            }))
            .on_key_down(cx.listener(move |s, e: &KeyDownEvent, _, cx| {
                let wheel = &mut s.reader.documents[index].wheel;
                let amount = match e.keystroke.key.as_str() {
                    "up" => -step,
                    "down" => step,
                    "pageup" => -h,
                    "pagedown" => h,
                    "home" => -wheel.max,
                    "end" => wheel.max,
                    _ => return,
                };
                wheel.bump(amount, false, s.d);
                cx.stop_propagation();
                cx.notify()
            }));
        if doc.wheel.max > 0. {
            area = area.child(eremite_gpui::viewport::edge(
                [width - m.gap, 0., m.gap, h],
                move |s: &mut Desktop| &mut s.reader.documents[index].wheel,
                cx,
            ));
        }
        if doc.wheel.indicator() > 0. {
            let (travel, thumb) = scroll_thumb(h, step, doc.lines.len());
            let y = travel * offset / doc.wheel.max;
            let grip = place(width - m.gap, y, m.gap, thumb)
                .rounded_full()
                .bg(rgb(colors.faint))
                .cursor_pointer()
                .opacity(eremite_gpui::viewport::THUMB_OPACITY * doc.wheel.indicator())
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |s, e: &MouseDownEvent, _, cx| {
                        s.reader.documents[index].wheel.drag = Some(e.position.y.as_f32() - y);
                        cx.stop_propagation();
                        cx.notify()
                    }),
                );
            area = area.child(grip);
        }
        widgets::group().child(area)
    }
}

impl Desktop {
    /// Find in the displayed representation of either local or live text.
    pub(super) fn find_next(&mut self, cx: &mut Context<Self>) {
        let query = &self.find_text.read(cx).edit.text;
        if !query.is_empty() && self.text_ready() {
            self.message = (!self.reader.find(self.raw, query))
                .then(|| "No match in this conversation".to_owned());
        }
    }
}

/// Check transcript presentation and viewport changes without opening a window.
#[cfg(test)]
mod tests {
    use super::*;
    impl Reader {
        /// Simulate a fixed advance without calling a platform text service.
        fn fixed(&mut self, model: usize, session: usize, rect: Rect) {
            self.reflow(model, session, rect, |_, _, _| 7.);
        }
    }
    /// Double-width glyphs must fit the same text box as narrow Latin text.
    #[test]
    fn wide_glyphs_reflow_before_the_right_edge() {
        let text = "示例中文加🙂";
        let lines = wrap(text, 6., &[], |_, _| 2.);
        for (range, _) in &lines {
            let cells = text[range.clone()].chars().count() * 2;
            assert!(cells <= 6, "{range:?} occupies {cells} cells");
        }
        assert_eq!(
            lines
                .iter()
                .map(|(r, _)| &text[r.clone()])
                .collect::<String>(),
            text
        );
    }
    /// A refreshed session may shrink or be replaced while a selection exists.
    #[test]
    fn replacing_a_transcript_discards_stale_selection() {
        let mut reader = Reader {
            families: ["system".into(), "monospace".into()],
            selected: None,
            remote: None,
            width: 0.,
            documents: Default::default(),
        };
        let rect = [0., 0., 330., 200.];
        reader.fixed(0, 0, rect);
        reader.select_all(false);
        reader.set_transcript(SessionText::default());
        reader.fixed(0, 0, rect);
        assert!(reader.documents[0].range().is_empty());
        assert!(reader.copy(false, false).is_none());
    }
    /// A backward selection retains exact newlines when reflowed.
    #[test]
    fn selections_follow_source_bytes() {
        let mut reader = Reader {
            families: ["system".into(), "monospace".into()],
            selected: None,
            remote: None,
            width: 0.,
            documents: Default::default(),
        };
        for raw in [false, true] {
            reader.fixed(0, 0, [0., 0., 310., 190.]);
            let expected = source(&transcript(0), raw).0;
            reader.select_all(raw);
            assert_eq!(reader.copy(raw, false), Some(expected.as_str()));
            let end = expected.char_indices().nth(180).unwrap().0;
            reader.documents[usize::from(raw)].selection = [end, 0];
            reader.fixed(0, 0, [0., 0., 190., 190.]);
            assert_eq!(reader.copy(raw, false), Some(&expected[..end]));
        }
        reader.fixed(0, 1, [0., 0., 310., 190.]);
        assert!(reader.copy(false, false).is_none() && reader.copy(true, false).is_none());
    }
    /// A taller pane should reveal additional messages above the same final line.
    #[test]
    fn height_only_resize_keeps_last_reply_in_view() {
        let mut reader = Reader {
            families: ["system".into(), "monospace".into()],
            selected: None,
            remote: None,
            width: 0.,
            documents: Default::default(),
        };
        reader.fixed(0, 0, [0., 0., 336., 200.]);
        let end = reader.documents[1].wheel.max;
        assert!(end > 116.);
        reader.fixed(0, 0, [0., 0., 336., 316.]);
        assert_eq!(reader.documents[1].wheel.position(), end - 116.);
    }
    /// A line wrap must not lose text or split an extended grapheme.
    #[test]
    fn token_text_remains_intact() {
        let text = transcript(0);
        let raw = text.write_raw_text();
        assert!(raw.contains("<|im_end|>"));
        let wrapped = wrap(&raw, 23., &[], |_, _| 1.);
        assert_eq!(
            wrapped
                .into_iter()
                .map(|(r, _)| &raw[r])
                .collect::<String>(),
            raw.replace('\n', "")
        );
        let word = "e\u{301}x";
        let result = wrap(word, 1., &[], |_, _| 1.);
        assert_eq!(&word[result[0].0.clone()], "e\u{301}");
        assert_ne!(raw, transcript(1).write_raw_text());
    }
}
