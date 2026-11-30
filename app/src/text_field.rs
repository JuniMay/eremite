//! A one-line text field: its text, a caret or a selection, the keys that
//! edit it, and the input methods that compose text. The editing lives apart
//! from the window, so that tests can drive it. The field tells its view when
//! its text is done: at Return, or when it loses focus.

use std::ops::Range;

use gpui::{
    App, Bounds, ClickEvent, ClipboardItem, Context, CursorStyle, Element, ElementId,
    ElementInputHandler, Entity, EntityInputHandler, EventEmitter, FocusHandle, Focusable,
    GlobalElementId, InspectorElementId, IntoElement, KeyBinding, LayoutId, Length, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, PaintQuad, ParentElement, PathBuilder,
    PathPromptOptions, Pixels, Point, Render, ShapedLine, SharedString, Style, Styled,
    Subscription, TextRun, UTF16Selection, UnderlineStyle, Window, actions, canvas, div, fill,
    point, prelude::*, px, rgb, rgba, size, transparent_black,
};
use unicode_segmentation::UnicodeSegmentation;

use crate::icon::{ICON_BUTTON_SIZE, render_icon_button};
use crate::theme;
use crate::tooltip::show_on_hover;

actions!(
    text_field,
    [
        /// Deletes the selection, or the character before the caret.
        Backspace,
        /// Deletes the selection, or the character after the caret.
        Delete,
        /// Moves the caret one character left.
        Left,
        /// Moves the caret one character right.
        Right,
        /// Grows the selection one character left.
        SelectLeft,
        /// Grows the selection one character right.
        SelectRight,
        /// Selects all the text.
        SelectAll,
        /// Moves the caret to the start.
        Home,
        /// Moves the caret to the end.
        End,
        /// Puts the clipboard's text in place of the selection.
        Paste,
        /// Puts the selection on the clipboard and deletes it.
        Cut,
        /// Puts the selection on the clipboard.
        Copy,
        /// Ends the editing, as Return does.
        Commit,
        /// Opens the system's palette of characters and emoji.
        ShowCharacterPalette,
    ]
);

/// The key context of a text field, where its keys apply.
const KEY_CONTEXT: &str = "TextField";
/// The height of a search field, which fits a toolbar's row.
const SEARCH_HEIGHT: f32 = 22.0;
/// The width of the ring around a field that edits, or whose text is wrong:
/// a solid line, crisp against the field's white.
const RING_WIDTH: f32 = 2.0;
/// The width of the caret, whose ends are round, as a Mac's insertion point.
const CARET_WIDTH: f32 = 2.0;
/// The room at a search field's left, where its magnifier sits.
const SEARCH_TEXT_LEFT: f32 = 24.0;
/// The radius of the magnifier's ring.
const MAGNIFIER_RADIUS: f32 = 3.5;
/// The width of the magnifier's lines.
const MAGNIFIER_STROKE: f32 = 1.3;
/// The length of the magnifier's handle.
const MAGNIFIER_HANDLE: f32 = 3.5;
/// How far the magnifier's ring sits up and to the left of the middle, so
/// that the ring and its handle together center.
const MAGNIFIER_SHIFT: f32 = 1.0;
/// The width and height of a field's clear button.
const CLEAR_SIZE: f32 = 14.0;
/// The name by which the tests find a field's folder button.
const CHOOSE_SELECTOR: &str = "text-field-choose";
/// The space before a button inside a field: after the text, or after the
/// clear button.
const BUTTON_GAP: f32 = 4.0;
/// How far each arm of the clear button's cross reaches from its middle.
const CLEAR_CROSS_ARM: f32 = 2.75;
/// The width of the cross's lines.
const CLEAR_CROSS_STROKE: f32 = 1.3;

/// Binds the keys of the text fields, in their key context.
pub fn bind_text_field_keys(cx: &mut App) {
    let context = Some(KEY_CONTEXT);
    cx.bind_keys([
        KeyBinding::new("backspace", Backspace, context),
        KeyBinding::new("delete", Delete, context),
        KeyBinding::new("left", Left, context),
        KeyBinding::new("right", Right, context),
        KeyBinding::new("shift-left", SelectLeft, context),
        KeyBinding::new("shift-right", SelectRight, context),
        KeyBinding::new("cmd-a", SelectAll, context),
        KeyBinding::new("home", Home, context),
        KeyBinding::new("cmd-left", Home, context),
        KeyBinding::new("end", End, context),
        KeyBinding::new("cmd-right", End, context),
        KeyBinding::new("cmd-v", Paste, context),
        KeyBinding::new("cmd-x", Cut, context),
        KeyBinding::new("cmd-c", Copy, context),
        KeyBinding::new("enter", Commit, context),
        KeyBinding::new("ctrl-cmd-space", ShowCharacterPalette, context),
    ]);
}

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

/// What the Mac's chooser picks for a path field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathPick {
    /// A file that exists.
    File,
    /// A folder.
    Folder,
    /// Nothing: the path is typed, as of a socket that the server makes.
    Typed,
}

/// What a text field tells its view.
#[derive(Clone, Debug, PartialEq)]
pub enum TextFieldEvent {
    /// The text changed to this text, at a key or an input method.
    Changed(String),
    /// The editing ended, at Return or when the field lost focus, with this
    /// text.
    Committed(String),
}

/// A text field on screen.
pub struct TextField {
    /// The editing of its text.
    edit: TextEdit,
    /// Its focus.
    focus: FocusHandle,
    /// What it shows while it is empty.
    placeholder: SharedString,
    /// Whether its text reads in the monospaced font, as a path does.
    monospaced: bool,
    /// Whether its text sits at its right, as a number does.
    right_aligned: bool,
    /// Whether it searches: round and filled, with a magnifier at its left
    /// and, while it holds text, a button that clears it.
    search: bool,
    /// The unit after its text, in gray, while it holds text.
    unit: Option<SharedString>,
    /// Whether a button inside it clears its text while it holds some; a
    /// field that is not a search field then saves its empty text, as a
    /// setting's reset does.
    clearable: bool,
    /// Optional tooltip shown when hovering the clear button.
    clear_tip: Option<SharedString>,
    /// What the folder button inside its right end picks in the Mac's
    /// chooser: none while its path is typed.
    pick: PathPick,
    /// Whether its text is wrong, which a red ring around it shows.
    wrong: bool,
    /// The layout of its line in the last frame, which places the caret and
    /// finds the character under the pointer.
    line: Option<ShapedLine>,
    /// Where its line lay in the last frame.
    bounds: Option<Bounds<Pixels>>,
    /// How far its line sat from its left edge in the last frame: past the
    /// left for a long line scrolled to the caret, or in from it for a short
    /// line at the right.
    shift: Pixels,
    /// Whether the pointer drags a selection.
    selecting: bool,
    /// The subscription that commits the text when the field loses focus.
    _blur: Option<Subscription>,
}

impl EventEmitter<TextFieldEvent> for TextField {}

impl TextField {
    /// Returns a field of `text`, which shows `placeholder` while it is
    /// empty. It commits its text when it loses focus in `window`.
    pub fn new(
        text: &str,
        placeholder: &str,
        window: &mut Window,
        cx: &mut Context<TextField>,
    ) -> TextField {
        let focus = cx.focus_handle();
        let blur = cx.on_blur(&focus, window, |field, _, cx| field.commit(cx));
        TextField {
            edit: TextEdit::new(text),
            focus,
            placeholder: SharedString::from(placeholder.to_string()),
            monospaced: false,
            right_aligned: false,
            search: false,
            unit: None,
            clearable: false,
            clear_tip: None,
            pick: PathPick::Typed,
            wrong: false,
            line: None,
            bounds: None,
            shift: px(0.0),
            selecting: false,
            _blur: Some(blur),
        }
    }

    /// Returns the field with its text in the monospaced font.
    pub fn monospaced(mut self) -> TextField {
        self.monospaced = true;
        self
    }

    /// Returns the field with its text at its right.
    pub fn right_aligned(mut self) -> TextField {
        self.right_aligned = true;
        self
    }

    /// Returns the field as a search field: round and filled, with a
    /// magnifier at its left and, while it holds text, a button that clears
    /// it.
    pub fn searching(mut self) -> TextField {
        self.search = true;
        self
    }

    /// Returns the field with `unit` after its text, in gray, while it holds
    /// text; none when `unit` is empty.
    pub fn with_unit(mut self, unit: &str) -> TextField {
        self.unit = (!unit.is_empty()).then(|| SharedString::from(unit.to_string()));
        self
    }

    /// Returns the field with a button inside it that clears its text while
    /// it holds some, and then saves the empty text.
    pub fn clearable(mut self) -> TextField {
        self.clearable = true;
        self
    }

    /// Returns the field with a hover tooltip on its clear button.
    pub fn with_clear_tip(mut self, tip: impl Into<SharedString>) -> TextField {
        self.clear_tip = Some(tip.into());
        self
    }

    /// Returns the text shown in the field right now: its own text, or its
    /// placeholder while empty.
    fn displayed_text(&self) -> &str {
        if self.edit.text.is_empty() {
            self.placeholder.as_ref()
        } else {
            &self.edit.text
        }
    }

    /// Returns whether the field's unit should show beside its displayed text.
    /// Non-numeric words such as "off" and "none" omit the unit.
    pub(crate) fn shows_unit(&self) -> bool {
        let Some(_) = &self.unit else {
            return false;
        };
        let shown = self.displayed_text().trim();
        !shown.is_empty()
            && !shown.eq_ignore_ascii_case("off")
            && !shown.eq_ignore_ascii_case("none")
            && !shown.eq_ignore_ascii_case("checkpoint")
    }

    /// Returns whether the field currently holds non-empty user text.
    pub fn holds_text(&self) -> bool {
        !self.edit.text.is_empty()
    }

    /// Returns the placeholder text shown while the field is empty.
    #[cfg(test)]
    pub fn placeholder(&self) -> &str {
        self.placeholder.as_ref()
    }

    /// Returns the field with a folder button inside its right end, which
    /// asks the Mac's own chooser for `pick`; none for a typed path.
    pub fn choosing(mut self, pick: PathPick) -> TextField {
        self.pick = pick;
        self
    }

    /// Clears the text, as the clear button does: a field that is not a
    /// search field saves its empty text at once.
    fn clear(&mut self, _: &ClickEvent, _: &mut Window, cx: &mut Context<TextField>) {
        self.edit = TextEdit::new("");
        self.show_change(cx);
        if !self.search {
            self.commit(cx);
        }
    }

    /// Asks the Mac's own chooser for what the field's path takes, as the
    /// folder button does, and puts the path that it gives in the field,
    /// whose editing then ends.
    fn choose_path(&mut self, _: &ClickEvent, _: &mut Window, cx: &mut Context<TextField>) {
        let options = PathPromptOptions {
            files: self.pick == PathPick::File,
            directories: self.pick == PathPick::Folder,
            multiple: false,
            prompt: Some("Choose".into()),
        };
        let chosen = cx.prompt_for_paths(options);
        cx.spawn(async move |field, cx| {
            let Ok(Ok(Some(paths))) = chosen.await else {
                return;
            };
            let Some(path) = paths.into_iter().next() else {
                return;
            };
            let text = path.display().to_string();
            let _ = field.update(cx, |field, cx| {
                field.set_text(&text, cx);
                field.commit(cx);
            });
        })
        .detach();
    }

    /// Returns where the field's line lay in the last frame, once it showed.
    #[cfg(test)]
    pub fn find_line_bounds(&self) -> Option<Bounds<Pixels>> {
        self.bounds
    }

    /// Puts `text` in the field in place of its text, with the caret at its
    /// end, as a chooser or a reset does.
    pub fn set_text(&mut self, text: &str, cx: &mut Context<TextField>) {
        self.edit = TextEdit::new(text);
        self.show_change(cx);
    }

    /// Marks the field's text as wrong, or right again.
    pub fn mark_wrong(&mut self, wrong: bool, cx: &mut Context<TextField>) {
        if self.wrong != wrong {
            self.wrong = wrong;
            cx.notify();
        }
    }

    /// Tells the view that the editing ended, with the text.
    fn commit(&mut self, cx: &mut Context<TextField>) {
        cx.emit(TextFieldEvent::Committed(self.edit.text.clone()));
    }

    /// Draws the field again after its text changed, and tells the view the
    /// new text.
    fn show_change(&mut self, cx: &mut Context<TextField>) {
        cx.notify();
        cx.emit(TextFieldEvent::Changed(self.edit.text.clone()));
    }

    /// Ends the editing, as Return does.
    fn press_return(&mut self, _: &Commit, _: &mut Window, cx: &mut Context<TextField>) {
        self.commit(cx);
    }

    /// Moves the caret left, or to the selection's start.
    fn press_left(&mut self, _: &Left, _: &mut Window, cx: &mut Context<TextField>) {
        let edit = &mut self.edit;
        let to = if edit.selected.is_empty() {
            edit.find_previous_boundary(edit.find_caret())
        } else {
            edit.selected.start
        };
        edit.move_to(to);
        cx.notify();
    }

    /// Moves the caret right, or to the selection's end.
    fn press_right(&mut self, _: &Right, _: &mut Window, cx: &mut Context<TextField>) {
        let edit = &mut self.edit;
        let to = if edit.selected.is_empty() {
            edit.find_next_boundary(edit.find_caret())
        } else {
            edit.selected.end
        };
        edit.move_to(to);
        cx.notify();
    }

    /// Grows the selection left.
    fn press_select_left(&mut self, _: &SelectLeft, _: &mut Window, cx: &mut Context<TextField>) {
        let to = self.edit.find_previous_boundary(self.edit.find_caret());
        self.edit.select_to(to);
        cx.notify();
    }

    /// Grows the selection right.
    fn press_select_right(&mut self, _: &SelectRight, _: &mut Window, cx: &mut Context<TextField>) {
        let to = self.edit.find_next_boundary(self.edit.find_caret());
        self.edit.select_to(to);
        cx.notify();
    }

    /// Selects all the text.
    fn press_select_all(&mut self, _: &SelectAll, _: &mut Window, cx: &mut Context<TextField>) {
        self.edit.move_to(0);
        self.edit.select_to(self.edit.text.len());
        cx.notify();
    }

    /// Moves the caret to the start.
    fn press_home(&mut self, _: &Home, _: &mut Window, cx: &mut Context<TextField>) {
        self.edit.move_to(0);
        cx.notify();
    }

    /// Moves the caret to the end.
    fn press_end(&mut self, _: &End, _: &mut Window, cx: &mut Context<TextField>) {
        self.edit.move_to(self.edit.text.len());
        cx.notify();
    }

    /// Deletes the selection, or the character before the caret.
    fn press_backspace(&mut self, _: &Backspace, _: &mut Window, cx: &mut Context<TextField>) {
        if self.edit.selected.is_empty() {
            let to = self.edit.find_previous_boundary(self.edit.find_caret());
            self.edit.select_to(to);
        }
        self.edit.replace(None, "");
        self.show_change(cx);
    }

    /// Deletes the selection, or the character after the caret.
    fn press_delete(&mut self, _: &Delete, _: &mut Window, cx: &mut Context<TextField>) {
        if self.edit.selected.is_empty() {
            let to = self.edit.find_next_boundary(self.edit.find_caret());
            self.edit.select_to(to);
        }
        self.edit.replace(None, "");
        self.show_change(cx);
    }

    /// Puts the clipboard's text in place of the selection, on one line.
    fn press_paste(&mut self, _: &Paste, _: &mut Window, cx: &mut Context<TextField>) {
        if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) {
            self.edit.replace(None, &text.replace('\n', " "));
            self.show_change(cx);
        }
    }

    /// Puts the selection on the clipboard.
    fn press_copy(&mut self, _: &Copy, _: &mut Window, cx: &mut Context<TextField>) {
        let selected = &self.edit.text[self.edit.selected.clone()];
        if !selected.is_empty() {
            cx.write_to_clipboard(ClipboardItem::new_string(selected.to_string()));
        }
    }

    /// Puts the selection on the clipboard and deletes it.
    fn press_cut(&mut self, _: &Cut, window: &mut Window, cx: &mut Context<TextField>) {
        self.press_copy(&Copy, window, cx);
        self.edit.replace(None, "");
        self.show_change(cx);
    }

    /// Opens the system's palette of characters and emoji.
    fn press_character_palette(
        &mut self,
        _: &ShowCharacterPalette,
        window: &mut Window,
        _: &mut Context<TextField>,
    ) {
        window.show_character_palette();
    }

    /// Returns the byte offset of the character nearest to `position`.
    fn find_offset_at(&self, position: Point<Pixels>) -> usize {
        if self.edit.text.is_empty() {
            return 0;
        }
        match (&self.bounds, &self.line) {
            (Some(bounds), Some(line)) => line
                .closest_index_for_x(position.x - bounds.left() - self.shift)
                .min(self.edit.text.len()),
            _ => self.edit.text.len(),
        }
    }

    /// Places the caret where the pointer goes down, or grows the selection
    /// to it with Shift; a drag selects.
    fn press_pointer(
        &mut self,
        event: &MouseDownEvent,
        _: &mut Window,
        cx: &mut Context<TextField>,
    ) {
        self.selecting = true;
        let offset = self.find_offset_at(event.position);
        if event.modifiers.shift {
            self.edit.select_to(offset);
        } else {
            self.edit.move_to(offset);
        }
        cx.notify();
    }

    /// Grows the selection to the pointer while it drags.
    fn drag_pointer(
        &mut self,
        event: &MouseMoveEvent,
        _: &mut Window,
        cx: &mut Context<TextField>,
    ) {
        if self.selecting {
            let offset = self.find_offset_at(event.position);
            self.edit.select_to(offset);
            cx.notify();
        }
    }

    /// Ends a drag.
    fn release_pointer(&mut self, _: &MouseUpEvent, _: &mut Window, _: &mut Context<TextField>) {
        self.selecting = false;
    }
}

impl Focusable for TextField {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl EntityInputHandler for TextField {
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

    fn unmark_text(&mut self, _: &mut Window, _: &mut Context<TextField>) {
        self.edit.marked = None;
    }

    fn replace_text_in_range(
        &mut self,
        range: Option<Range<usize>>,
        new: &str,
        _: &mut Window,
        cx: &mut Context<TextField>,
    ) {
        let range = range.map(|range| self.edit.find_byte_range(&range));
        self.edit.replace(range, new);
        self.show_change(cx);
    }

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

/// Paints a magnifier, the mark of a search field, in the middle of `bounds`:
/// a ring with a handle down to the right.
fn paint_magnifier(bounds: Bounds<Pixels>, window: &mut Window) {
    let color = rgb(theme::INK_TERTIARY);
    let radius = px(MAGNIFIER_RADIUS);
    // The ring sits up and to the left, so that ring and handle center.
    let center = bounds.center() - point(px(MAGNIFIER_SHIFT), px(MAGNIFIER_SHIFT));
    let ring = Bounds::new(
        center - point(radius, radius),
        size(radius * 2.0, radius * 2.0),
    );
    window.paint_quad(
        fill(ring, transparent_black())
            .corner_radii(radius)
            .border_widths(px(MAGNIFIER_STROKE))
            .border_color(color),
    );
    let reach = radius * std::f32::consts::FRAC_1_SQRT_2;
    let start = center + point(reach, reach);
    let handle = px(MAGNIFIER_HANDLE) * std::f32::consts::FRAC_1_SQRT_2;
    let mut path = PathBuilder::stroke(px(MAGNIFIER_STROKE));
    path.move_to(start);
    path.line_to(start + point(handle, handle));
    if let Ok(path) = path.build() {
        window.paint_path(path, color);
    }
}

/// Paints the cross of a search field's clear button in the middle of
/// `bounds`, in the window's ground.
fn paint_clear_cross(bounds: Bounds<Pixels>, window: &mut Window) {
    let center = bounds.center();
    let arm = px(CLEAR_CROSS_ARM);
    let mut path = PathBuilder::stroke(px(CLEAR_CROSS_STROKE));
    path.move_to(center - point(arm, arm));
    path.line_to(center + point(arm, arm));
    path.move_to(center + point(arm, -arm));
    path.line_to(center - point(arm, -arm));
    if let Ok(path) = path.build() {
        window.paint_path(path, rgb(theme::GROUND));
    }
}

impl Render for TextField {
    fn render(&mut self, window: &mut Window, cx: &mut Context<TextField>) -> impl IntoElement {
        let focused = self.focus.is_focused(window);
        // A field is a gray well at rest, which darkens under the pointer, and
        // white while it edits; a search field is round. A field that edits,
        // or whose text is wrong, wears a solid ring outside its edge: the
        // accent's, or red. The ring's corners round about the same centers as
        // the field's.
        let (height, radius) = if self.search {
            (px(SEARCH_HEIGHT), px(SEARCH_HEIGHT / 2.0))
        } else {
            (theme::WELL_HEIGHT, theme::WELL_RADIUS)
        };
        let ring = (focused || self.wrong).then(|| {
            let ring = if self.wrong {
                theme::DANGER
            } else {
                theme::ACCENT
            };
            div()
                .absolute()
                .top(px(-RING_WIDTH))
                .left(px(-RING_WIDTH))
                .right(px(-RING_WIDTH))
                .bottom(px(-RING_WIDTH))
                .rounded(radius + px(RING_WIDTH))
                .border(px(RING_WIDTH))
                .border_color(rgb(ring))
        });
        let hovers = !focused && !self.search;
        let ground = if focused {
            rgb(theme::GROUND)
        } else if self.search {
            rgba(theme::TRACK)
        } else {
            rgba(theme::WELL)
        };
        let holds = !self.edit.text.is_empty();
        let clears = (self.search || self.clearable) && holds;
        let chooses = self.pick != PathPick::Typed;
        let unit = self.unit.clone().filter(|_| self.shows_unit()).map(|unit| {
            div()
                .flex_none()
                .pl_1()
                .text_color(rgb(theme::INK_TERTIARY))
                .child(unit)
        });
        // The buttons inside the field's right end: the clear button while
        // the field clears, then the folder button. The last one sits as far
        // in from the right edge as from the top and the bottom.
        let clear = clears.then(|| {
            let tip = self.clear_tip.clone().unwrap_or_else(|| {
                if self.search {
                    SharedString::from("Clear")
                } else {
                    SharedString::from("Reset to default")
                }
            });
            div()
                .id("clear")
                .flex_none()
                .ml(px(BUTTON_GAP))
                .size(px(CLEAR_SIZE))
                .rounded_full()
                .bg(rgb(theme::INK_TERTIARY))
                .cursor(CursorStyle::Arrow)
                .on_hover(show_on_hover(tip))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(
                    canvas(
                        |_, _, _| {},
                        |bounds, _, window, _| paint_clear_cross(bounds, window),
                    )
                    .size_full(),
                )
                .on_click(cx.listener(Self::clear))
        });
        let choose = chooses.then(|| {
            let tip = match self.pick {
                PathPick::Folder => "Choose a folder",
                PathPick::File | PathPick::Typed => "Choose a file",
            };
            render_icon_button("choose", "icons/folder-open.svg")
                .ml(px(BUTTON_GAP))
                .cursor(CursorStyle::Arrow)
                .debug_selector(|| CHOOSE_SELECTOR.into())
                .on_hover(show_on_hover(tip))
                // The press is the button's: it neither focuses the field nor
                // moves its caret.
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(cx.listener(Self::choose_path))
        });
        let right = if chooses {
            (height - px(ICON_BUTTON_SIZE)) / 2.0
        } else if clears {
            (height - px(CLEAR_SIZE)) / 2.0
        } else {
            theme::WELL_PAD
        };
        let left = if self.search {
            px(SEARCH_TEXT_LEFT)
        } else {
            theme::WELL_PAD
        };
        let magnifier = self.search.then(|| {
            canvas(
                |_, _, _| {},
                |bounds, _, window, _| paint_magnifier(bounds, window),
            )
            .absolute()
            .left_0()
            .top_0()
            .bottom_0()
            .w(px(SEARCH_TEXT_LEFT))
        });
        let field = div()
            .key_context(KEY_CONTEXT)
            .track_focus(&self.focus)
            .cursor(CursorStyle::IBeam)
            .on_action(cx.listener(Self::press_backspace))
            .on_action(cx.listener(Self::press_delete))
            .on_action(cx.listener(Self::press_left))
            .on_action(cx.listener(Self::press_right))
            .on_action(cx.listener(Self::press_select_left))
            .on_action(cx.listener(Self::press_select_right))
            .on_action(cx.listener(Self::press_select_all))
            .on_action(cx.listener(Self::press_home))
            .on_action(cx.listener(Self::press_end))
            .on_action(cx.listener(Self::press_paste))
            .on_action(cx.listener(Self::press_cut))
            .on_action(cx.listener(Self::press_copy))
            .on_action(cx.listener(Self::press_return))
            .on_action(cx.listener(Self::press_character_palette))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::press_pointer))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::release_pointer))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::release_pointer))
            .on_mouse_move(cx.listener(Self::drag_pointer))
            .relative()
            .size_full()
            .pl(left)
            .pr(right)
            .flex()
            .items_center()
            .overflow_hidden()
            .rounded(radius)
            .bg(ground)
            .when(hovers, |field| {
                field.hover(|field| field.bg(rgba(theme::WELL_HOVER)))
            })
            .text_size(theme::TEXT_SIZE)
            .when(self.monospaced, |field| {
                field
                    .font_family(theme::CODE_FONT)
                    .text_size(theme::SMALL_TEXT_SIZE)
            })
            .children(magnifier)
            .child(TextLine { field: cx.entity() })
            .children(unit)
            .children(clear)
            .children(choose);
        // The ring lies outside the field, which clips what it holds.
        div()
            .relative()
            .h(height)
            .w_full()
            .child(field)
            .children(ring)
    }
}

/// The line of a text field's text, with its caret or selection, which
/// takes the input methods' text while the field has focus.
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

impl IntoElement for TextLine {
    type Element = TextLine;

    fn into_element(self) -> TextLine {
        self
    }
}

impl Element for TextLine {
    type RequestLayoutState = ();
    type PrepaintState = LinePaint;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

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
        let style = window.text_style();
        let (shown, color) = if edit.text.is_empty() {
            (field.placeholder.clone(), rgb(theme::INK_TERTIARY).into())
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
                rgb(theme::ACCENT),
            )
            .corner_radii(px(CARET_WIDTH / 2.0));
            (Some(caret), None)
        } else {
            let selection = fill(
                Bounds::from_corners(
                    point(left + line.x_for_index(edit.selected.start), bounds.top()),
                    point(left + line.x_for_index(edit.selected.end), bounds.bottom()),
                ),
                rgba(theme::ACCENT_OUTLINE),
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

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Modifiers, TestAppContext, VisualTestContext};

    /// How far the tests' field lies from the window's top and left edges.
    const PLACE: f32 = 40.0;
    /// The width of the tests' field.
    const WIDTH: f32 = 240.0;

    /// A window with one field.
    struct OneField {
        /// The field.
        field: Entity<TextField>,
    }

    impl Render for OneField {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let placed = div()
                .absolute()
                .top(px(PLACE))
                .left(px(PLACE))
                .w(px(WIDTH))
                .child(self.field.clone());
            div().size_full().child(placed)
        }
    }

    /// A press on a path field's folder button is the button's: it does not
    /// start the field's editing, which a press on the text does. The test
    /// lets the button go elsewhere, as no click must open the Mac's chooser,
    /// which the test platform lacks.
    #[gpui::test]
    fn a_press_on_the_folder_button_leaves_the_field_alone(cx: &mut TestAppContext) {
        let (view, cx) = cx.add_window_view(|window, cx| {
            let field =
                cx.new(|cx| TextField::new("/a/b", "", window, cx).choosing(PathPick::File));
            OneField { field }
        });
        view.update(cx, |_, cx| cx.notify());
        let button = cx.debug_bounds(CHOOSE_SELECTOR);
        let button = button.expect("the field showed no folder button");
        let field = view.read_with(cx, |view, _| view.field.clone());
        let line = field.read_with(cx, |field, _| field.find_line_bounds());
        let line = line.expect("the field showed no line");
        let is_editing = |cx: &mut VisualTestContext| {
            cx.update(|window, cx| field.focus_handle(cx).is_focused(window))
        };
        let left = MouseButton::Left;
        cx.simulate_mouse_down(button.center(), left, Modifiers::none());
        assert!(
            !is_editing(cx),
            "a press on the folder button started the editing"
        );
        cx.simulate_mouse_up(line.center(), left, Modifiers::none());
        cx.simulate_mouse_down(line.center(), left, Modifiers::none());
        assert!(
            is_editing(cx),
            "a press on the text did not start the editing"
        );
    }

    /// A path field's folder button lies inside the field's right end, as
    /// far in from the right edge as from the top, and the field's text
    /// ends before it.
    #[gpui::test]
    fn the_folder_button_lies_inside_the_fields_right_end(cx: &mut TestAppContext) {
        let (view, cx) = cx.add_window_view(|window, cx| {
            let field = cx.new(|cx| {
                TextField::new("/a/b", "", window, cx)
                    .monospaced()
                    .clearable()
                    .choosing(PathPick::Folder)
            });
            OneField { field }
        });
        view.update(cx, |_, cx| cx.notify());
        let button = cx.debug_bounds(CHOOSE_SELECTOR);
        let button = button.expect("the field showed no folder button");
        let field = view.read_with(cx, |view, _| view.field.clone());
        let line = field.read_with(cx, |field, _| field.find_line_bounds());
        let line = line.expect("the field showed no line");
        let inset = (theme::WELL_HEIGHT - px(ICON_BUTTON_SIZE)) / 2.0;
        assert_eq!(button.right(), px(PLACE + WIDTH) - inset);
        assert_eq!(button.top(), px(PLACE) + inset);
        assert!(
            line.right() <= button.left(),
            "the text ends at {:?}, past the button's left edge at {:?}",
            line.right(),
            button.left()
        );
    }

    #[test]
    fn typing_replaces_the_selection_and_deleting_takes_whole_characters() {
        let mut edit = TextEdit::new("8010");
        // select "01" and type over it
        edit.move_to(1);
        edit.select_to(3);
        edit.replace(None, "9");
        assert_eq!((edit.text.as_str(), edit.selected.clone()), ("890", 2..2));
        // a thumbs-up with its skin tone is one character of eight bytes
        let mut edit = TextEdit::new("a👍🏽b");
        let after = edit.find_previous_boundary(edit.text.len());
        assert_eq!(after, 9);
        assert_eq!(edit.find_previous_boundary(after), 1);
        edit.move_to(after);
        edit.select_to(edit.find_previous_boundary(after));
        edit.replace(None, "");
        assert_eq!(edit.text, "ab");
    }

    #[test]
    fn a_selection_turns_when_it_grows_past_its_start() {
        let mut edit = TextEdit::new("abcd");
        edit.move_to(2);
        edit.select_to(3);
        assert_eq!((edit.selected.clone(), edit.reversed), (2..3, false));
        edit.select_to(0);
        assert_eq!((edit.selected.clone(), edit.reversed), (0..2, true));
        assert_eq!(edit.find_caret(), 0);
    }

    #[test]
    fn input_methods_count_utf16_and_compose_marked_text() {
        // an emoji is two UTF-16 units and four bytes
        let edit = TextEdit::new("a😀b");
        assert_eq!(edit.find_utf16_offset(5), 3);
        assert_eq!(edit.find_byte_offset(3), 5);
        assert_eq!(edit.find_byte_range(&(1..3)), 1..5);
        // composing a kana, then committing its kanji
        let mut edit = TextEdit::new("x");
        edit.replace_and_mark(None, "か", None);
        assert_eq!(edit.marked, Some(1..4));
        assert_eq!(edit.selected, 4..4);
        edit.replace(None, "火");
        assert_eq!((edit.text.as_str(), edit.marked.clone()), ("x火", None));
    }

    /// Units show beside numeric default placeholders, hide for non-numeric
    /// defaults like "off", and clicking an empty right-aligned field keeps
    /// the caret at offset 0.
    #[gpui::test]
    fn units_follow_default_placeholders_and_empty_clicks_stay_in_bounds(cx: &mut TestAppContext) {
        let (view, cx) = cx.add_window_view(|window, cx| {
            let field = cx.new(|cx| {
                TextField::new("", "1048576", window, cx)
                    .with_unit("tok")
                    .right_aligned()
            });
            OneField { field }
        });
        view.update(cx, |_, cx| cx.notify());
        let field = view.read_with(cx, |view, _| view.field.clone());
        let shows_numeric = field.read_with(cx, |field, _| field.shows_unit());
        assert!(shows_numeric);
        let line = field
            .read_with(cx, |field, _| field.find_line_bounds())
            .expect("the field showed no line");
        cx.simulate_mouse_down(line.center(), MouseButton::Left, Modifiers::none());
        cx.simulate_mouse_up(line.center(), MouseButton::Left, Modifiers::none());
        let selected = field.read_with(cx, |field, _| field.edit.selected.clone());
        assert_eq!(selected, 0..0);
        // Non-numeric placeholder "off" hides the unit until a number is typed.
        let (off_view, cx) = cx.add_window_view(|window, cx| {
            let field = cx.new(|cx| TextField::new("", "off", window, cx).with_unit("tok"));
            OneField { field }
        });
        let off_field = off_view.read_with(cx, |view, _| view.field.clone());
        assert!(!off_field.read_with(cx, |field, _| field.shows_unit()));
        off_field.update(cx, |field, cx| field.set_text("4096", cx));
        assert!(off_field.read_with(cx, |field, _| field.shows_unit()));
    }
}
