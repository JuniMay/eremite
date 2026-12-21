//! Shared window, navigation and dashboard geometry.
use super::*;

/// Throughput and memory carry both a graph and a legend.
pub const THROUGHPUT: usize = 0;
/// Memory breakdown.
pub const MEMORY: usize = 1;
/// Utilization samples.
pub const BUSY: usize = 2;
/// Disk samples.
pub const DISK: usize = 3;
/// Draft acceptance samples.
pub const DRAFT: usize = 4;
/// Session cache.
pub const STATES: usize = 5;
/// Recent request queue.
pub const REQUESTS: usize = 6;
/// Recent events.
pub const LOG: usize = 7;

/// Page measurements belong to the server shell. The grid uses thirds of the sample gap.
pub struct Measures {
    /// One outer inset shared by the header, rail, dashboard and page viewport.
    pub margin: f32,
    /// Visible button size in the header and navigation rail.
    pub shell: f32,
    /// Small gap inside titles and buttons.
    pub small: f32,
    /// Padding shared by cards and headers.
    pub inset: f32,
    /// Inner half-gap, shared by neighboring controls.
    pub gap: f32,
    /// Grid unit for dividing a row.
    pub unit: f32,
    /// Text line box.
    pub line: f32,
    /// Single-line control height.
    pub control: f32,
    /// Navigation row pitch.
    pub row: f32,
    /// Upper edge of the first sidebar item.
    pub nav_top: f32,
    /// Vertical spacing between a selector and the next group.
    pub band: f32,
    /// Table header height.
    pub group_header: f32,
    /// Two lines plus padding in the inventory.
    pub inventory_row: f32,
    /// Natural height of a download action and detail line.
    pub part_row: f32,
    /// Chart and metric switcher.
    pub chart_height: f32,
    /// Request summary and six rows.
    pub request_height: f32,
    /// Largest page heading.
    pub page_title: f32,
    /// Primary numeric reading.
    pub number: f32,
    /// Section captions and time labels.
    pub meta: f32,
    /// Secondary text.
    pub caption: f32,
    /// Standard reading size.
    pub body: f32,
    /// Strong action and tile labels.
    pub label: f32,
    /// Section titles.
    pub heading: f32,
    /// Large values.
    pub title: f32,
    /// Sidebar icon box.
    pub symbol: f32,
}
/// Standard control height sets the shared radius independently of header size.
pub fn control_height(d: Design) -> f32 {
    d.row() + data().space / 3.
}
/// Resolve the same native style for type, spacing, controls and pointer bounds.
pub fn ui() -> &'static Measures {
    /// Fixed window preferences loaded at startup.
    static METRICS: OnceLock<Measures> = OnceLock::new();
    METRICS.get_or_init(|| {
        let d = design();
        let space = data().space;
        let unit = space / 3.;
        let body = d[eremite_gpui::Param::Font];
        let line = d.row();
        let control = control_height(d);
        let row = d.outer() + unit;
        let shell = control - unit / 2.;
        let band = control + space;
        let group_header = row + unit;
        let inventory_row = line * 2. + unit * 2.;
        Measures {
            margin: space,
            shell,
            gap: space * 0.5,
            unit,
            page_title: body + unit / 2.,
            number: line,
            meta: body - 2.,
            small: unit * 2.,
            inset: space + unit,
            line,
            control,
            row,
            nav_top: shell + 2. * space,
            band,
            group_header,
            inventory_row,
            part_row: control + 2. * unit * 2.,
            // A chart needs a selector, a value, a plot and the time axis.
            chart_height: 5. * band + line,
            request_height: 2. * group_header + 6. * control,
            caption: body - 1.,
            body,
            label: body,
            heading: body + 2.,
            title: body + 4.,
            symbol: d[eremite_gpui::Param::Icon] - unit / 2.,
        }
    })
}

impl Measures {
    /// Keep model selectors and pane bounds identical for drawing and input.
    pub fn model_room(&self, available: f32) -> f32 {
        (available - self.band).max(self.session_height() + self.band)
    }
    /// Room for the model heading, all visible session rows and a bottom inset.
    pub fn session_height(&self) -> f32 {
        self.band + data().session_rows as f32 * (self.band + self.unit) + self.small
    }
    /// Anchor a corner control at equal distances from the top and trailing edges.
    pub fn corner(&self, width: f32, span: f32) -> Rect {
        [width - self.small - span, self.small, span, self.control]
    }
    /// Keep header action height independent of card controls.
    pub fn header_action(&self, right: f32, width: f32) -> Rect {
        [right - width, self.margin, width, self.shell]
    }
    /// Center an action on its header and measure it from the trailing edge.
    pub fn action(&self, right: f32, height: f32, width: f32) -> Rect {
        [
            right - width,
            (height - self.control) / 2.,
            width,
            self.control,
        ]
    }
    /// Equal clearance around row highlights, including the first and last.
    pub fn row_face(&self, width: f32, top: f32) -> Rect {
        let pad = self.small;
        [
            pad,
            top + pad,
            width - 2. * pad,
            self.inventory_row - 2. * pad,
        ]
    }
    /// The chevron occupies a full icon box inside the same text boundary as actions.
    pub fn disclosure_x(&self, width: f32) -> f32 {
        width - self.inset - self.symbol / 2.
    }
    /// Columns shared by the inventory header and all body rows.
    pub fn columns(&self, width: f32) -> [f32; 4] {
        let usable = width - 2. * self.inset;
        let start = self.inset;
        // Reserve two shares for the longest text and one each for the statuses.
        [
            start,
            start + usable * 0.4,
            start + usable * 0.58,
            start + usable * 0.76,
        ]
    }
}

/// One dashboard section for each pair of cards and one continuous reading strip.
pub struct Dashboard {
    /// Chart, memory and table bounds plus the four metric hit regions.
    pub cells: [Rect; LOG + 1],
    /// Full background shared by the four metrics.
    pub summary: Rect,
    /// Bottom of the last dashboard card.
    pub height: f32,
}
impl Dashboard {
    /// Share vertical space between the plot and the queue and wrap only below their minimum widths.
    pub fn new(width: f32, available: f32) -> Self {
        let m = ui();
        let gap = data().space;
        let mut cells = [[0.; 4]; LOG + 1];
        let paired = width >= 30. * m.inset;
        let columns = if paired { 4 } else { 2 };
        let lines = 4 / columns;
        let summary_h = (m.row + m.line + m.inset) * lines as f32;
        let table_min = m.group_header + 4. * m.control + m.line + m.small;
        let graph_min = 4. * m.control + m.line;
        let room = available - 2. * gap - summary_h;
        // Bound the table's empty space and let its companion graphs grow.
        let table_h = (room - 7. * m.control).clamp(table_min, table_min + m.row);
        let plot_h = (room - table_h).max(graph_min);
        let mut y = 0.;
        // Give the legend enough room for the ring, labels and values.
        let memory_width = ((width - gap) * 0.39).max(13. * m.inset);
        let plot_width = if paired {
            width - memory_width - gap
        } else {
            width
        };
        cells[THROUGHPUT] = [0., y, plot_width, plot_h];
        if !paired {
            y += plot_h + gap;
        }
        cells[MEMORY] = [
            if paired { plot_width + gap } else { 0. },
            y,
            if paired { memory_width } else { width },
            plot_h,
        ];
        y += plot_h + gap;
        let summary = [0., y, width, summary_h];
        let sw = width / columns as f32;
        let sh = summary_h / lines as f32;
        for (i, cell) in cells[BUSY..=STATES].iter_mut().enumerate() {
            *cell = [
                (i % columns) as f32 * sw,
                y + (i / columns) as f32 * sh,
                sw,
                sh,
            ];
        }
        y += summary_h + gap;
        let queue_width = if paired { (width - gap) * 0.56 } else { width };
        cells[REQUESTS] = [0., y, queue_width, table_h];
        if !paired {
            y += table_h + gap;
        }
        let log_x = if paired { queue_width + gap } else { 0. };
        cells[LOG] = [log_x, y, width - log_x, table_h];
        Self {
            cells,
            summary,
            height: y + table_h,
        }
    }
}

/// Geometry of the persistent navigation and active page.
#[derive(Clone, Copy)]
pub struct Frame {
    /// Window width.
    pub width: f32,
    /// Window height.
    pub height: f32,
    /// Continuous travel from a labeled navigation rail to an icon rail.
    pub compact: f32,
    /// Navigation rail width.
    pub side: f32,
    /// Body left edge.
    pub x: f32,
    /// Content top.
    pub y: f32,
    /// Available body width.
    pub w: f32,
    /// Available viewport height.
    pub h: f32,
    /// Drawer bounds follow the same spring as the main column.
    pub drawer: Rect,
    /// Whether the details can sit alongside the content.
    pub split: bool,
}
impl Frame {
    /// The default rail follows the available width until explicitly toggled.
    pub fn narrow(width: f32) -> bool {
        width < data().sidebar + 2. * ui().row + 40. * ui().inset
    }
    /// Anchor the button to the trailing inset of the expanded rail. The compact
    /// header reserves two control widths for the native buttons and their spacing.
    pub fn sidebar_button(self) -> Rect {
        let m = ui();
        let expanded = data().sidebar - m.margin - m.shell;
        let compact = if cfg!(target_os = "macos") {
            2. * (m.margin + m.row - m.unit)
        } else {
            m.margin
        };
        let left = expanded + (compact - expanded) * self.compact;
        [left, m.margin, m.shell, m.shell]
    }
    /// Keep Settings at the lower left. Move the other icons up before the
    /// collapsing sidebar runs out of horizontal space.
    pub fn footer(self) -> [Rect; 3] {
        let m = ui();
        let side = m.control;
        let left = m.margin;
        let right = self.side - left - side;
        let bottom = self.height - m.margin - side;
        let step = (2. * self.compact).min(1.) * m.row;
        [
            [left, bottom, side, side],
            [(left + m.row).min(right), bottom - step, side, side],
            [right, bottom - 2. * step, side, side],
        ]
    }
    /// Resolve the drawer target using this frame's current sidebar width.
    pub fn with_detail(self, detail: bool) -> Self {
        Self::animated(
            self.width,
            self.height,
            eremite_gpui::Disclosure {
                fraction: f32::from(detail),
            },
            self.compact,
        )
    }
    /// Reserve a wide detail panel on desktop, overlay it on narrow windows.
    #[cfg(any(test, feature = "snapshots"))]
    pub fn new(width: f32, height: f32, detail: bool) -> Self {
        Self::animated(
            width,
            height,
            eremite_gpui::Disclosure {
                fraction: f32::from(detail),
            },
            f32::from(Self::narrow(width)),
        )
    }
    /// Follow both edges even while the user reverses a transition.
    pub fn animated(
        width: f32,
        height: f32,
        detail: eremite_gpui::Disclosure,
        compact: f32,
    ) -> Self {
        let g = data().space;
        let m = ui();
        let narrow = Self::narrow(width);
        let side = data().sidebar + (m.control + 2. * m.margin - data().sidebar) * compact;
        let pad = m.margin;
        let x = side + pad;
        let y = m.nav_top;
        let split = !narrow && width - x - pad - data().detail - g >= m.inset * 30.;
        let ([_, _, w, h], drawer) = detail.trailing(
            [x, y, width - x - pad, height - y - pad],
            data().detail,
            g,
            split,
        );
        Self {
            width,
            height,
            compact,
            side,
            x,
            y,
            w,
            h,
            drawer,
            split,
        }
    }
}

/// Tile packing checks at typical and narrow window widths.
#[cfg(test)]
mod tests {
    use super::*;
    /// Window padding is independent of control height and the navigation width.
    #[test]
    fn one_outer_margin_surrounds_the_window_contents() {
        let m = ui();
        let gap = data().space;
        for [w, h] in [data().window, data().compact, data().minimum] {
            for step in 0..=4 {
                let f = Frame::animated(
                    w,
                    h,
                    eremite_gpui::Disclosure { fraction: 0. },
                    step as f32 / 4.,
                );
                let [_, y, _, button] = f.sidebar_button();
                let gaps = [
                    y,
                    f.y - y - button,
                    f.x - f.side,
                    w - f.x - f.w,
                    h - f.y - f.h,
                ];
                assert_eq!(gaps, [gap; 5], "window {w}, sidebar {}", f.side);
                assert_eq!(f.y, 50.);
                assert_eq!(button, 26.);
                assert_eq!(m.page_title, 15.);
                assert_eq!(m.symbol, 14.);
            }
        }
    }
    /// A labeled rail fits all footer controls along its bottom edge.
    #[test]
    fn footer_positions_follow_the_rail_width() {
        let m = ui();
        let [w, h] = data().window;
        for compact in [0., 1.] {
            let f = Frame::animated(w, h, eremite_gpui::Disclosure { fraction: 0. }, compact);
            let [settings, [x, y, width, height], status] = f.footer();
            assert_eq!(settings[0], m.margin);
            assert_eq!(h - settings[1] - settings[3], m.margin);
            assert_eq!(f.side - status[0] - status[2], m.margin);
            assert_eq!(width, height);
            if compact == 0. {
                assert_eq!(y, settings[1]);
                assert_eq!(y, status[1]);
                assert!(x >= m.margin + width && x + width <= f.side - m.margin - width);
            } else {
                assert_eq!(x, m.margin);
                assert!(status[1] + height < y && y + height < settings[1]);
            }
        }
    }
    /// The final tile ends at the same inset as the header action.
    #[test]
    fn dashboard_fills_the_inner_frame() {
        for [width, height] in [data().window, data().compact, [1200., 800.]] {
            let f = Frame::new(width, height, false);
            let grid = Dashboard::new(f.w, f.h);
            assert_eq!(height - f.y - grid.height, data().space);
        }
    }
    /// Tightening the selected face must leave the frame and field heights alone.
    #[test]
    fn preview_strip_has_a_two_point_gap() {
        let d = design();
        let strip = widgets::Strip::new([0., 0., 270., ui().control], d, 3);
        assert_eq!(ui().control, 28.);
        assert_eq!(strip.inset, 2.);
        assert_eq!(d.outer(), 32.);
        assert_eq!(d.row(), 24.);
    }
    /// Buttons, tab faces, ordinary fields and highlights follow one radius.
    #[test]
    fn one_corner_scale_for_every_control() {
        let d = design();
        let expected = ui().control * 0.2;
        for height in [
            ui().line,
            ui().shell,
            ui().control,
            ui().row,
            ui().inventory_row,
        ] {
            for r in [d.button_radius(height), d.radius(height), d.list_radius()] {
                assert!(
                    (r - expected).abs() < 0.001,
                    "{height}-point control has radius {r}, expected {expected}"
                );
            }
        }
    }
    /// The toggle tracks the rail edge and clears the whole native cluster throughout.
    #[test]
    fn toggle_has_a_trailing_anchor_and_room_for_native_spacing() {
        let m = ui();
        let mut last = f32::MAX;
        for i in 0..=10 {
            let [w, h] = data().window;
            let frame = Frame::animated(
                w,
                h,
                eremite_gpui::Disclosure { fraction: 0. },
                i as f32 / 10.,
            );
            let [x, y, button, height] = frame.sidebar_button();
            if i == 0 {
                assert_eq!(frame.side - x - button, m.margin, "trailing gap");
            }
            assert!(
                (x - last).abs() > 0. && x < last,
                "toggle moves with the rail"
            );
            if cfg!(target_os = "macos") {
                assert!(
                    x >= m.inset + 2. * design().outer() + m.small,
                    "clear native buttons including variable padding"
                );
            }
            assert_eq!(y * 2. + height, frame.y);
            last = x;
        }
    }
    /// The same tile order fits narrow windows, wide windows and a docked panel.
    #[test]
    fn fixed_tiles_stay_inside_the_dashboard() {
        for width in [390., 540., 680., 805., 1006., 1470.] {
            let board = Dashboard::new(width, data().window[1]);
            let cells = board.cells;
            assert_eq!(cells.len(), data().tiles.len());
            for (i, [x, y, w, h]) in cells.iter().copied().enumerate() {
                assert!(x >= 0. && y >= 0. && w > 0. && h > 0. && x + w <= width + 0.01);
                for &[a, b, u, v] in &cells[..i] {
                    assert!(a + u <= x || b + v <= y);
                }
            }
        }
    }

    /// A collapsed rail needs a single icon hit target with symmetric gutters.
    #[test]
    fn collapsed_rail_fits_its_controls() {
        let [w, h] = data().compact;
        let f = Frame::new(w, h, false);
        assert_eq!(f.side, ui().control + 2. * ui().margin);
        assert_eq!(f.side, 52.);
    }
    /// The navigation buttons start below the native controls in either rail width.
    #[test]
    fn top_edge_reserves_native_window_controls() {
        let chrome = window_chrome();
        assert!(chrome.appears_transparent);
        let origin = chrome.traffic_light_position.unwrap();
        for [w, h] in [data().window, data().compact, data().minimum] {
            let frame = Frame::new(w, h, false);
            // A standard three-button group occupies roughly 54 points.
            if cfg!(target_os = "macos") {
                assert!(origin.x.as_f32() + 54. <= frame.sidebar_button()[0]);
            }
            assert!(origin.y.as_f32() + 14. < frame.y);
            assert_eq!(frame.y, ui().nav_top);
        }
    }
    /// The normal window fits every tile with and without the detail panel.
    #[test]
    fn compact_summary_is_visible_in_full() {
        for [width, height] in [data().window, data().compact] {
            for detail in [true, false] {
                let f = Frame::new(width, height, detail);
                let board = Dashboard::new(f.w, f.h);
                assert!(board.height <= f.h);
                let mut right = 0.;
                for &[x, y, w, h] in &board.cells[BUSY..=STATES] {
                    assert_eq!(y, board.summary[1]);
                    assert_eq!(h, board.summary[3]);
                    assert_eq!(x, right);
                    right += w;
                }
                assert_eq!(right, f.w);
            }
        }
    }
}
