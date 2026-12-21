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
fn wrap(text: &str, columns: usize, headings: &[usize]) -> Vec<Line> {
    let mut rows = Vec::new();
    let mut offset = 0;
    for line in text.split('\n') {
        let header = headings.binary_search(&offset).is_ok();
        let mut rest = line;
        while let Some((end, _)) = rest.grapheme_indices(true).nth(columns.max(1)) {
            let at = rest[..end]
                .grapheme_indices(true)
                .rfind(|(_, g)| *g == " ")
                .map_or(end, |(i, _)| i + 1);
            rows.push((offset..offset + at, header));
            offset += at;
            rest = &rest[at..];
        }
        rows.push((offset..offset + rest.len(), header));
        offset += rest.len() + 1;
    }
    rows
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
    /// Measured monospaced font for token content.
    pub(super) family: SharedString,
    /// Advance of one character at the selected size.
    character: f32,
    /// Checkpoint and conversation currently in the reader.
    selected: Option<(usize, usize)>,
    /// Last text width in cells.
    columns: usize,
    /// Scrollable formatted and raw documents.
    documents: [Document; 2],
}
impl Reader {
    /// Match the desktop code face and measure it on the current display.
    pub fn new(w: &Window) -> Self {
        let font_names = w.text_system().all_font_names();
        let mut font = w.text_style().font();
        font.family = data()
            .fonts
            .iter()
            .find(|s| font_names.contains(s))
            .cloned()
            .unwrap_or_else(|| "monospace".into())
            .into();
        let id = w.text_system().resolve_font(&font);
        let character = w
            .text_system()
            .ch_advance(id, px(ui().caption))
            .map_or(ui().caption, |n| n.as_f32());
        Self {
            family: font.family,
            character,
            selected: None,
            remote: None,
            columns: 0,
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
        self.columns = 0;
    }
    /// Reflow the visible text on width changes.
    pub fn prepare(&mut self, model: usize, session: usize, rect: Rect) {
        let changed = self.selected != Some((model, session));
        let columns = ((rect[2] - data().space) / self.character).floor().max(1.) as usize;
        let reflow = (changed || columns != self.columns).then(|| {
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
                doc.lines = wrap(&body, columns, &headings);
                doc.source = body;
                if changed {
                    doc.selection = [0; 2];
                    doc.drag = None;
                }
            }
            let max = (doc.lines.len() as f32 * (ui().caption + ui().gap) - rect[3]).max(0.);
            if reflow.is_none() && doc.wheel.max == max {
                continue;
            }
            doc.wheel = Wheel::default();
            doc.wheel.max = max;
            doc.wheel.axis = Spring::at(position * max);
        }
        self.selected = Some((model, session));
        self.columns = columns;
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
                let (travel, _) = scroll_thumb(h, ui().caption + ui().gap, doc.lines.len());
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
        let step = m.caption + m.gap;
        let offset = doc.wheel.position();
        let first = (offset / step).floor() as usize;
        let last = ((offset + h) / step).ceil() as usize;
        let mut body = place(0., -offset, width, step * doc.lines.len() as f32)
            .font_family(self.family.clone())
            .children(replay::watch("transcript"));
        doc.hits.borrow_mut().clear();
        let selected = doc.range();
        for (j, (range, header)) in doc.lines.iter().enumerate().take(last).skip(first) {
            let value = SharedString::from(doc.source[range.clone()].to_owned());
            let ink = if *header { colors.sub } else { colors.ink };
            let weight = if *header {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::NORMAL
            };
            let hits = doc.hits.clone();
            let start = range.start;
            let a = selected.start.clamp(start, range.end) - start;
            let b = selected.end.clamp(start, range.end) - start;
            let row = gpui::canvas(
                |_, _, _| (),
                move |bounds, _, win, cx| {
                    let mut font = win.text_style().font();
                    font.weight = weight;
                    let run = gpui::TextRun {
                        len: value.len(),
                        font,
                        color: rgb(ink).into(),
                        background_color: None,
                        underline: None,
                        strikethrough: None,
                    };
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
                            rgb(blend(colors.surface, colors.ink, 0.21)),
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
            let (travel, thumb) = scroll_thumb(h, step, doc.lines.len());
            let y = travel * offset / doc.wheel.max;
            let grip = place(width - m.gap, y, m.gap, thumb)
                .rounded_full()
                .bg(rgb(colors.faint))
                .cursor_pointer()
                .opacity(0.45 + 0.45 * doc.wheel.thumb.value.clamp(0., 1.))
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

/// Check transcript presentation and viewport changes without opening a window.
#[cfg(test)]
mod tests {
    use super::*;
    /// A backward selection retains exact newlines when reflowed.
    #[test]
    fn selections_follow_source_bytes() {
        let mut reader = Reader {
            family: "monospace".into(),
            character: 7.,
            selected: None,
            remote: None,
            columns: 0,
            documents: Default::default(),
        };
        for raw in [false, true] {
            reader.prepare(0, 0, [0., 0., 310., 190.]);
            let expected = source(&transcript(0), raw).0;
            reader.select_all(raw);
            assert_eq!(reader.copy(raw, false), Some(expected.as_str()));
            let end = expected.char_indices().nth(180).unwrap().0;
            reader.documents[usize::from(raw)].selection = [end, 0];
            reader.prepare(0, 0, [0., 0., 190., 190.]);
            assert_eq!(reader.copy(raw, false), Some(&expected[..end]));
        }
        reader.prepare(0, 1, [0., 0., 310., 190.]);
        assert!(reader.copy(false, false).is_none() && reader.copy(true, false).is_none());
    }
    /// A taller pane should reveal additional messages above the same final line.
    #[test]
    fn height_only_resize_keeps_last_reply_in_view() {
        let mut reader = Reader {
            family: "monospace".into(),
            character: 7.,
            selected: None,
            remote: None,
            columns: 0,
            documents: Default::default(),
        };
        reader.prepare(0, 0, [0., 0., 336., 200.]);
        let end = reader.documents[1].wheel.max;
        assert!(end > 116.);
        reader.prepare(0, 0, [0., 0., 336., 316.]);
        assert_eq!(reader.documents[1].wheel.position(), end - 116.);
    }
    /// A line wrap must not lose text or split an extended grapheme.
    #[test]
    fn token_text_remains_intact() {
        let text = transcript(0);
        let raw = text.write_raw_text();
        assert!(raw.contains("<|im_end|>"));
        let wrapped = wrap(&raw, 23, &[]);
        assert_eq!(
            wrapped
                .into_iter()
                .map(|(r, _)| &raw[r])
                .collect::<String>(),
            raw.replace('\n', "")
        );
        let word = "e\u{301}x";
        let result = wrap(word, 1, &[]);
        assert_eq!(&word[result[0].0.clone()], "e\u{301}");
        assert_ne!(raw, transcript(1).write_raw_text());
    }
}
