//! The text that the views share: a section's label, a view's message, and
//! figures and durations written as the terminal UI writes them.

use std::sync::Arc;

use gpui::{
    AnyElement, FontFeatures, FontWeight, IntoElement, ParentElement, SharedString, Styled, div,
    rgb,
};

use crate::theme;

/// The OpenType feature that gives every figure one width.
const TABULAR_FIGURES: &str = "tnum";
/// The value that turns an OpenType feature on.
const FEATURE_ON: u32 = 1;
/// The bytes of a GiB.
const GIB: f64 = (1u64 << 30) as f64;

/// Returns the font features whose figures are all as wide, so that a
/// number keeps its width as it changes.
pub fn tabular_figures() -> FontFeatures {
    FontFeatures(Arc::new(vec![(TABULAR_FIGURES.to_string(), FEATURE_ON)]))
}

/// Returns a section's label, in small capitals.
pub fn section_label(text: &'static str) -> impl IntoElement {
    div()
        .text_size(theme::LABEL_SIZE)
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(rgb(theme::INK_TERTIARY))
        .child(text.to_uppercase())
}

/// Returns `text` as a view's message, in the middle of the view's room.
pub fn render_message(text: String) -> AnyElement {
    div()
        .flex_1()
        .flex()
        .items_center()
        .justify_center()
        .text_color(rgb(theme::INK_TERTIARY))
        .child(SharedString::from(text))
        .into_any_element()
}

/// Returns `share` as a whole percent.
pub fn format_percent(share: f64) -> String {
    format!("{:.0}%", share * 100.0)
}

/// Returns `bytes` in GiB with one decimal.
pub fn format_gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / GIB)
}

/// Returns `seconds` in words of the largest units: "45 s", "3 min",
/// "1 h 02 min" or "2 d 03 h".
pub fn format_duration(seconds: u64) -> String {
    /// The seconds of a minute.
    const MINUTE: u64 = 60;
    /// The seconds of an hour.
    const HOUR: u64 = 60 * MINUTE;
    /// The seconds of a day.
    const DAY: u64 = 24 * HOUR;
    match seconds {
        s if s < MINUTE => format!("{s} s"),
        s if s < HOUR => format!("{} min", s / MINUTE),
        s if s < DAY => format!("{} h {:02} min", s / HOUR, s % HOUR / MINUTE),
        s => format!("{} d {:02} h", s / DAY, s % DAY / HOUR),
    }
}

/// Returns `count`, rounded, with commas between its thousands.
pub fn format_count(count: f64) -> String {
    /// The digits between two commas: a thousand's.
    const DIGITS_PER_GROUP: usize = 3;
    let digits = (count.round() as u64).to_string();
    let mut grouped = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(DIGITS_PER_GROUP) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counts take commas between their thousands.
    #[test]
    fn counts_take_commas_between_their_thousands() {
        assert_eq!(format_count(12_000.0), "12,000");
        assert_eq!(format_count(1_048_576.0), "1,048,576");
        assert_eq!(format_count(999.4), "999");
    }

    /// Shares read as whole percents; bytes read in GiB.
    #[test]
    fn figures_read_as_the_terminal_ui_writes_them() {
        assert_eq!(format_percent(0.874), "87%");
        assert_eq!(format_gib(3 << 29), "1.5");
    }

    /// A duration reads in its two largest units.
    #[test]
    fn a_duration_reads_in_its_largest_units() {
        assert_eq!(format_duration(45), "45 s");
        assert_eq!(format_duration(3 * 60 + 20), "3 min");
        assert_eq!(format_duration(3600 + 2 * 60), "1 h 02 min");
        assert_eq!(format_duration(2 * 86400 + 3 * 3600), "2 d 03 h");
    }
}
