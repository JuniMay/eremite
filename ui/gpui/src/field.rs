//! Single-line GPUI input with grapheme-aware cursor movement and IME composition.
use gpui::*;
use std::ops::Range;
use unicode_segmentation::UnicodeSegmentation;
gpui::actions!(
    field,
    [
        /// Move the selection to the system clipboard.
        Cut,
        /// Copy the selection to the system clipboard.
        Copy,
        /// Insert one line from the system clipboard.
        Paste,
        /// Extend the selection to the entire field.
        SelectAll,
    ]
);

/// Caret stroke in logical points.
pub(crate) const CARET_WIDTH: f32 = 2.;
/// The editing of one line of text: the text, the selection and the text
/// that an input method composes, as byte offsets in the text.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextEdit {
    /// The text.
    pub text: String,
    /// The selection; empty, it is the caret.
    pub selected: Range<usize>,
    /// Whether the caret is at the selection's start rather than its end.
    pub reversed: bool,
    /// The text that an input method composes, if any.
    pub marked: Option<Range<usize>>,
}

impl TextEdit {
    /// Returns an edit of `text`, with the caret at its end.
    pub fn new(text: &str) -> TextEdit {
        TextEdit {
            text: text.to_string(),
            selected: text.len()..text.len(),
            ..TextEdit::default()
        }
    }

    /// Returns the caret: the end of the selection that moves.
    pub fn find_caret(&self) -> usize {
        if self.reversed {
            self.selected.start
        } else {
            self.selected.end
        }
    }

    /// Moves the caret to `offset`, and selects nothing.
    pub fn move_to(&mut self, offset: usize) {
        self.selected = offset..offset;
        self.reversed = false;
    }

    /// Moves the caret to `offset`, and selects from the other end of the
    /// selection to it.
    pub fn select_to(&mut self, offset: usize) {
        if self.reversed {
            self.selected.start = offset;
        } else {
            self.selected.end = offset;
        }
        if self.selected.end < self.selected.start {
            self.reversed = !self.reversed;
            self.selected = self.selected.end..self.selected.start;
        }
    }

    /// Returns the start of the character before `offset`: a whole grapheme.
    pub fn find_previous_boundary(&self, offset: usize) -> usize {
        self.text
            .grapheme_indices(true)
            .rev()
            .find_map(|(index, _)| (index < offset).then_some(index))
            .unwrap_or(0)
    }

    /// Returns the start of the character after the one at `offset`.
    pub fn find_next_boundary(&self, offset: usize) -> usize {
        self.text
            .grapheme_indices(true)
            .find_map(|(index, _)| (index > offset).then_some(index))
            .unwrap_or(self.text.len())
    }

    /// Puts `new` in place of `range`, else of the composed text, else of
    /// the selection, and leaves the caret after it. Nothing is composed
    /// after.
    pub fn replace(&mut self, range: Option<Range<usize>>, new: &str) {
        let range = range
            .or(self.marked.clone())
            .unwrap_or(self.selected.clone());
        self.text.replace_range(range.clone(), new);
        self.move_to(range.start + new.len());
        self.marked = None;
    }

    /// Puts `new` in place of `range`, else of the composed text, else of
    /// the selection, as an input method's composed text. `selected`, within
    /// `new`, is the selection after; without it, the caret is after `new`.
    pub fn replace_and_mark(
        &mut self,
        range: Option<Range<usize>>,
        new: &str,
        selected: Option<Range<usize>>,
    ) {
        let range = range
            .or(self.marked.clone())
            .unwrap_or(self.selected.clone());
        self.text.replace_range(range.clone(), new);
        self.marked = (!new.is_empty()).then(|| range.start..range.start + new.len());
        self.selected = match selected {
            Some(within) => range.start + within.start..range.start + within.end,
            None => range.start + new.len()..range.start + new.len(),
        };
        self.reversed = false;
    }

    /// Returns the byte offset of `utf16`, an offset in UTF-16 units, as the
    /// input methods count.
    pub fn find_byte_offset(&self, utf16: usize) -> usize {
        let mut units = 0;
        for (index, character) in self.text.char_indices() {
            if units >= utf16 {
                return index;
            }
            units += character.len_utf16();
        }
        self.text.len()
    }

    /// Returns the offset in UTF-16 units of `offset`, a byte offset.
    pub fn find_utf16_offset(&self, offset: usize) -> usize {
        self.text[..offset.min(self.text.len())]
            .chars()
            .map(char::len_utf16)
            .sum()
    }

    /// Returns `range`, in UTF-16 units, as byte offsets.
    pub fn find_byte_range(&self, range: &Range<usize>) -> Range<usize> {
        self.find_byte_offset(range.start)..self.find_byte_offset(range.end)
    }

    /// Returns `range`, in byte offsets, in UTF-16 units.
    pub fn find_utf16_range(&self, range: &Range<usize>) -> Range<usize> {
        self.find_utf16_offset(range.start)..self.find_utf16_offset(range.end)
    }
}

/// Editable single-line view with composition, selection and horizontal scrolling.
pub struct TextField {
    /// Current contents and selection.
    pub edit: TextEdit,
    /// Placeholder, caret and selection colors for this field.
    colors: [Rgba; 3],
    /// Owner of keyboard focus.
    focus: FocusHandle,
    /// Hint shown when the field is empty.
    placeholder: SharedString,
    /// Horizontal displacement used to reveal the caret.
    shift: Pixels,
    /// Most recent shaped text for hit testing.
    line: Option<ShapedLine>,
    /// Last painted text region.
    bounds: Option<Bounds<Pixels>>,
    /// Whether a pointer drag is selecting text.
    selecting: bool,
    /// Whether to align short values to the trailing edge.
    right_aligned: bool,
}
impl TextField {
    /// Resolve editor-specific colors. The surrounding text style supplies normal ink.
    fn colors(design: crate::Design) -> [Rgba; 3] {
        let palette = crate::surface::renderer::theme(design);
        [palette.placeholder, palette.caret, palette.selection]
    }
    /// Update the editor on a theme change without disturbing the selection or input method.
    pub fn apply_design(field: &Entity<Self>, design: crate::Design, cx: &mut App) {
        let colors = Self::colors(design);
        if field.read(cx).colors != colors {
            field.update(cx, |editor, _| editor.colors = colors);
        }
    }
    /// Create a text field with initial text and a placeholder.
    pub fn new(value: &str, label: &str, cx: &mut Context<Self>) -> Self {
        Self {
            edit: TextEdit::new(value),
            colors: Self::colors(crate::Design::default()),
            focus: cx.focus_handle(),
            placeholder: label.to_string().into(),
            shift: px(0.),
            line: None,
            bounds: None,
            selecting: false,
            right_aligned: false,
        }
    }
    /// Create a trailing-aligned field for a scalar value.
    pub fn number(value: &str, label: &str, cx: &mut Context<Self>) -> Self {
        let mut f = Self::new(value, label, cx);
        f.right_aligned = true;
        f
    }
    /// Replace the contents and notify the host.
    pub fn set(&mut self, value: &str, cx: &mut Context<Self>) {
        self.edit = TextEdit::new(value);
        self.shift = px(0.);
        self.line = None;
        cx.notify()
    }
    /// Convert a position along the line to a byte offset.
    fn index(&self, x: Pixels) -> usize {
        if self.edit.text.is_empty() {
            return 0;
        }
        if let (Some(bounds), Some(line)) = (self.bounds, &self.line)
            && line.text.as_ref() == self.edit.text.as_str()
        {
            return line.closest_index_for_x(x - bounds.left() - self.shift);
        }
        self.edit.text.len()
    }
    /// Request a redraw after editing.
    fn show_change(&self, cx: &mut Context<Self>) {
        cx.notify()
    }
    /// Copy or remove only the visible selection.
    fn copy_selection(&mut self, cut: bool, win: &mut Window, cx: &mut Context<Self>) {
        if self.edit.selected.is_empty() {
            return;
        }
        cx.write_to_clipboard(ClipboardItem::new_string(
            self.edit.text[self.edit.selected.clone()].to_owned(),
        ));
        if cut {
            self.edit.replace(None, "");
            win.notify_text_input_changed(&self.focus);
            cx.notify()
        }
    }
    /// Handle character movement and editing keys.
    fn keyboard(&mut self, e: &KeyDownEvent, win: &mut Window, cx: &mut Context<Self>) {
        let k = e.keystroke.key.as_str();
        let m = e.keystroke.modifiers;
        let command = m.platform || m.control;
        let cursor = self.edit.find_caret();
        let selection = self.edit.selected.clone();
        match k {
            "a" if command => {
                self.edit.selected = 0..self.edit.text.len();
                self.edit.reversed = false
            }
            "left" | "right" | "home" | "end" => {
                let to = match k {
                    "home" => 0,
                    "end" => self.edit.text.len(),
                    "left" if command => 0,
                    "right" if command => self.edit.text.len(),
                    "left" if !selection.is_empty() && !m.shift => selection.start,
                    "right" if !selection.is_empty() && !m.shift => selection.end,
                    "left" => self.edit.find_previous_boundary(cursor),
                    _ => self.edit.find_next_boundary(cursor),
                };
                if m.shift {
                    self.edit.select_to(to)
                } else {
                    self.edit.move_to(to)
                }
            }
            "backspace" | "delete" => {
                if selection.is_empty() {
                    if k == "backspace" {
                        self.edit.selected.start = self.edit.find_previous_boundary(cursor)
                    } else {
                        self.edit.selected.end = self.edit.find_next_boundary(cursor)
                    }
                }
                self.edit.replace(None, "");
            }
            "enter" | "escape" => win.blur(cx),
            _ => return,
        }
        cx.stop_propagation();
        win.notify_text_input_changed(&self.focus);
        cx.notify()
    }
}
impl Focusable for TextField {
    /// Return the field’s keyboard focus handle.
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}
impl Render for TextField {
    /// Register editing gestures and paint the text.
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("field")
            .track_focus(&self.focus)
            .tab_stop(true)
            .role(Role::TextInput)
            .aria_label(self.placeholder.clone())
            .aria_value(self.edit.text.clone())
            .size_full()
            .flex()
            .items_center()
            .overflow_hidden()
            .cursor(CursorStyle::IBeam)
            .on_action(cx.listener(|s, _: &Cut, w, cx| s.copy_selection(true, w, cx)))
            .on_action(cx.listener(|s, _: &Copy, w, cx| s.copy_selection(false, w, cx)))
            .on_action(cx.listener(|s, _: &SelectAll, w, cx| {
                s.edit.selected = 0..s.edit.text.len();
                s.edit.reversed = false;
                w.notify_text_input_changed(&s.focus);
                cx.notify();
            }))
            .on_action(cx.listener(|s, _: &Paste, w, cx| {
                if let Some(value) = cx.read_from_clipboard().and_then(|i| i.text()) {
                    s.edit.replace(None, &value.replace(['\n', '\r'], " "));
                    w.notify_text_input_changed(&s.focus);
                    cx.notify()
                }
            }))
            .on_key_down(cx.listener(Self::keyboard))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|t, e: &MouseDownEvent, w, cx| {
                    w.focus(&t.focus, cx);
                    let to = t.index(e.position.x);
                    if e.click_count > 1 {
                        t.edit.selected = 0..t.edit.text.len();
                        t.edit.reversed = false
                    } else if e.modifiers.shift {
                        t.edit.select_to(to)
                    } else {
                        t.edit.move_to(to)
                    }
                    t.selecting = true;
                    cx.notify()
                }),
            )
            .on_mouse_move(cx.listener(|t, e: &MouseMoveEvent, _, cx| {
                if t.selecting && e.pressed_button == Some(MouseButton::Left) {
                    t.edit.select_to(t.index(e.position.x));
                    cx.notify()
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|t, _, _, _| t.selecting = false),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|t, _, _, _| t.selecting = false),
            )
            .child(TextLine { field: cx.entity() })
    }
}
impl EntityInputHandler for TextField {
    /// Return the text occupying a UTF-16 range.
    fn text_for_range(
        &mut self,
        range: Range<usize>,
        actual: &mut Option<Range<usize>>,
        _: &mut Window,
        _: &mut Context<TextField>,
    ) -> Option<String> {
        let range = self.edit.find_byte_range(&range);
        actual.replace(self.edit.find_utf16_range(&range));
        Some(self.edit.text[range].to_string())
    }

    /// Report the selection to the input method.
    fn selected_text_range(
        &mut self,
        _: bool,
        _: &mut Window,
        _: &mut Context<TextField>,
    ) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: self.edit.find_utf16_range(&self.edit.selected),
            reversed: self.edit.reversed,
        })
    }

    /// Apply a selection received from the input method.
    fn set_selected_text_range(
        &mut self,
        range: Range<usize>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.edit.selected = self.edit.find_byte_range(&range);
        self.edit.reversed = false;
        window.notify_text_selection_changed(&self.focus);
        cx.notify()
    }
    /// Count code units for the platform editor.
    fn text_length_utf16(
        &mut self,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        Some(self.edit.text.encode_utf16().count())
    }
    /// Return the active composition range.
    fn marked_text_range(
        &self,
        _: &mut Window,
        _: &mut Context<TextField>,
    ) -> Option<Range<usize>> {
        self.edit
            .marked
            .as_ref()
            .map(|range| self.edit.find_utf16_range(range))
    }

    /// Finish an input method composition.
    fn unmark_text(&mut self, _: &mut Window, _: &mut Context<TextField>) {
        self.edit.marked = None;
    }

    /// Commit replacement text.
    fn replace_text_in_range(
        &mut self,
        range: Option<Range<usize>>,
        new: &str,
        _: &mut Window,
        cx: &mut Context<TextField>,
    ) {
        let range = range.map(|range| self.edit.find_byte_range(&range));
        self.edit.replace(range, &new.replace(['\r', '\n'], " "));
        self.show_change(cx);
    }

    /// Update uncommitted text and its selection.
    fn replace_and_mark_text_in_range(
        &mut self,
        range: Option<Range<usize>>,
        new: &str,
        selected: Option<Range<usize>>,
        _: &mut Window,
        cx: &mut Context<TextField>,
    ) {
        let range = range.map(|range| self.edit.find_byte_range(&range));
        // The selection within the new text counts in its own UTF-16 units.
        let within = selected.map(|range| {
            let new_edit = TextEdit::new(new);
            new_edit.find_byte_range(&range)
        });
        self.edit.replace_and_mark(range, new, within);
        self.show_change(cx);
    }

    /// Locate text in window coordinates.
    fn bounds_for_range(
        &mut self,
        range: Range<usize>,
        bounds: Bounds<Pixels>,
        _: &mut Window,
        _: &mut Context<TextField>,
    ) -> Option<Bounds<Pixels>> {
        let line = self.line.as_ref()?;
        let range = self.edit.find_byte_range(&range);
        let left = bounds.left() + self.shift;
        Some(Bounds::from_corners(
            point(left + line.x_for_index(range.start), bounds.top()),
            point(left + line.x_for_index(range.end), bounds.bottom()),
        ))
    }

    /// Find the closest UTF-16 index to a pointer position.
    fn character_index_for_point(
        &mut self,
        position: Point<Pixels>,
        _: &mut Window,
        _: &mut Context<TextField>,
    ) -> Option<usize> {
        if self.edit.text.is_empty() {
            return Some(0);
        }
        let bounds = self.bounds?;
        let line = self.line.as_ref()?;
        let offset = line.index_for_x(position.x - bounds.left() - self.shift)?;
        Some(self.edit.find_utf16_offset(offset))
    }
}

/// Paintable line associated with a field.
struct TextLine {
    /// The field whose line it is.
    field: Entity<TextField>,
}

/// What a text field's line paints, found before painting.
struct LinePaint {
    /// The shaped line.
    line: Option<ShapedLine>,
    /// The caret, while nothing is selected.
    caret: Option<PaintQuad>,
    /// The selection, while something is.
    selection: Option<PaintQuad>,
}

impl Element for TextLine {
    /// Layout state retained for prepaint.
    type RequestLayoutState = ();
    /// Text and selection geometry retained for drawing.
    type PrepaintState = LinePaint;

    /// Element identity within the field.
    fn id(&self) -> Option<ElementId> {
        None
    }

    /// Optional source information for inspection.
    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    /// Reserve room for one line.
    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        // The line takes the room that the field's unit leaves.
        let style = Style {
            flex_grow: 1.0,
            min_size: size(px(0.).into(), Length::Auto),
            size: size(Length::Auto, window.line_height().into()),
            ..Style::default()
        };
        (window.request_layout(style, [], cx), ())
    }

    /// Shape the text and locate the caret.
    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) -> LinePaint {
        let field = self.field.read(cx);
        let edit = field.edit.clone();
        let [hint, cursor, highlight] = field.colors;
        let style = window.text_style();
        let (shown, color) = if edit.text.is_empty() {
            (field.placeholder.clone(), hint.into())
        } else {
            (SharedString::from(edit.text.clone()), style.color)
        };
        let run = TextRun {
            len: shown.len(),
            font: style.font(),
            color,
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        // The composed text of an input method is underlined.
        let runs: Vec<TextRun> = match &edit.marked {
            Some(marked) if !edit.text.is_empty() => [
                TextRun {
                    len: marked.start,
                    ..run.clone()
                },
                TextRun {
                    len: marked.end - marked.start,
                    underline: Some(UnderlineStyle {
                        color: Some(run.color),
                        thickness: px(1.0),
                        wavy: false,
                    }),
                    ..run.clone()
                },
                TextRun {
                    len: shown.len() - marked.end,
                    ..run
                },
            ]
            .into_iter()
            .filter(|run| run.len > 0)
            .collect(),
            _ => vec![run],
        };
        let font_size = style.font_size.to_pixels(window.rem_size());
        let line = window
            .text_system()
            .shape_line(shown, font_size, &runs, None);
        // A short line at the right sits in from the left; a long one scrolls
        // so that the caret shows. Right-aligned fields also align default
        // numeric placeholders at the right so every value lines up cleanly.
        let room = bounds.size.width - px(CARET_WIDTH);
        let caret_x = if edit.text.is_empty() {
            if field.right_aligned && line.width <= room {
                line.width
            } else {
                px(0.0)
            }
        } else {
            line.x_for_index(edit.find_caret())
        };
        let shift = if line.width <= room {
            if field.right_aligned {
                room - line.width
            } else {
                px(0.0)
            }
        } else {
            let scroll = -field.shift;
            let scroll = scroll.min(caret_x).max(caret_x - room);
            -scroll.min(line.width - room).max(px(0.0))
        };
        let left = bounds.left() + shift;
        let (caret, selection) = if edit.selected.is_empty() {
            let caret = fill(
                Bounds::new(
                    point(left + caret_x, bounds.top()),
                    size(px(CARET_WIDTH), bounds.size.height),
                ),
                cursor,
            )
            .corner_radii(px(CARET_WIDTH / 2.0));
            (Some(caret), None)
        } else {
            let selection = fill(
                Bounds::from_corners(
                    point(left + line.x_for_index(edit.selected.start), bounds.top()),
                    point(left + line.x_for_index(edit.selected.end), bounds.bottom()),
                ),
                highlight,
            );
            (None, Some(selection))
        };
        self.field.update(cx, |field, _| field.shift = shift);
        LinePaint {
            line: Some(line),
            caret,
            selection,
        }
    }

    /// Draw text, selection, caret and the active composition.
    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        paint: &mut LinePaint,
        window: &mut Window,
        cx: &mut App,
    ) {
        let focus = self.field.read(cx).focus.clone();
        window.handle_input(
            &focus,
            ElementInputHandler::new(bounds, self.field.clone()),
            cx,
        );
        let shift = self.field.read(cx).shift;
        if focus.is_focused(window)
            && let Some(selection) = paint.selection.take()
        {
            window.paint_quad(selection);
        }
        let Some(line) = paint.line.take() else {
            return;
        };
        let _ = line.paint(
            point(bounds.left() + shift, bounds.top()),
            window.line_height(),
            gpui::TextAlign::Left,
            None,
            window,
            cx,
        );
        if focus.is_focused(window)
            && let Some(caret) = paint.caret.take()
        {
            window.paint_quad(caret);
        }
        self.field.update(cx, |field, _| {
            field.line = Some(line);
            field.bounds = Some(bounds);
        });
    }
}

/// Regression checks.
#[cfg(test)]
mod tests {
    use super::TextEdit;
    /// Emoji and combining marks move as whole graphemes.
    #[test]
    fn emoji_and_combining_marks_move_as_whole_graphemes() {
        let mut t = TextEdit::new("A🎨e\u{301}");
        assert_eq!(t.find_previous_boundary(t.text.len()), 5);
        assert_eq!(t.find_byte_range(&(1..3)), 1..5);
        t.replace(Some(1..5), "画");
        assert_eq!(t.text, "A画e\u{301}");
    }
}
