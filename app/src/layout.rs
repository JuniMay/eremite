//! Shared window, navigation and dashboard geometry.
use super::*;

/// Consistent line spacing for captions and ordinary labels.
pub const LEADING: f32 = 1.35;
/// Fraction of the startup check row assigned to its title.
pub const CHECK_TITLE: f32 = 0.31;
/// A selected dashboard card keeps its outline when the mouse leaves.
pub const SELECTED_EDGE: f32 = 0.7;
/// The hint on an unselected card stays subtle.
pub const HOVER_EDGE: f32 = 0.25;
/// Lower emphasis for an unavailable action or an older expert record.
pub const SECONDARY_ALPHA: f32 = 0.4;
/// Reading selection strength against the page background.
pub const SELECTION_TINT: f32 = 0.21;
/// One keyboard shortcut moves the slider by ten percentage points.
pub const COARSE_PERCENT: f32 = 10.;
/// Repeated menu choices share one bounded viewport.
pub const MAX_VISIBLE_CHOICES: usize = 8;
/// The smallest gap between labeled expert columns.
pub const MIN_EXPERT_STRIDE: usize = 8;
/// Maximum vertical stretch of a cell relative to its width.
pub const CELL_ASPECT: f32 = 1.5;
/// Keep space between neighboring cells within one quarter of their pitch.
pub const CELL_GUTTER: f32 = 0.25;
/// The gap between strokes along a stored branch.
pub const DASH_SPACING: f32 = 1.7;
/// Reserve vertical headroom above the highest graph sample.
pub const CHART_HEADROOM: f32 = 1.1;
/// Strokes in logical points for filled and plain line charts.
pub const PLOT_STROKES: [f32; 2] = [2., 1.5];
/// Fraction of the gauge diameter occupied by the ring.
pub const RING_WEIGHT: f32 = 0.105;
/// Centerline of the gauge stroke, including the outer clearance.
pub const RING_RADIUS: f32 = 0.435;
/// Number of segments around a full gauge.
pub const RING_SEGMENTS: usize = 128;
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

/// Page measurements belong to the server shell. The grid uses thirds of the page inset.
pub struct Measures {
    /// One outer inset shared by the header, rail, dashboard and page viewport.
    pub margin: f32,
    /// Visible button size in the header and navigation rail.
    pub shell: f32,
    /// Small gap inside titles and buttons.
    pub small: f32,
    /// Height of the body font and symbol box, independent of container padding.
    pub content: f32,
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
    /// Bottom of the pinned header, above the page inset.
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
        let title = body + unit / 2.;
        let group_header = row + unit;
        let part_row = control + 2. * space;
        let inventory_row = part_row + 2. * space;
        Measures {
            margin: space,
            shell,
            gap: space * 0.5,
            unit,
            page_title: title,
            number: line,
            meta: body - 2.,
            small: unit * 2.,
            content: d.content(),
            line,
            control,
            row,
            nav_top: shell + 2. * space,
            band,
            group_header,
            inventory_row,
            part_row,
            // A chart needs a selector, a value, a plot and the time axis.
            chart_height: 5. * band + line,
            request_height: 2. * group_header + 6. * row,
            caption: body - 1.,
            body,
            label: body,
            heading: body,
            title,
            symbol: d[eremite_gpui::Param::Icon] - unit / 2.,
        }
    })
}

impl Measures {
    /// All ordinary panels enclose the same continuous control outline. Compute the
    /// parallel curve once from the shared style, independent of page and last row.
    pub fn card_corners(&self, d: Design) -> gpui::Corners<eremite_gpui::surface::Corner> {
        let curve =
            eremite_gpui::surface::Corner::new([self.control; 2], d.radius(self.control), d)
                .outset(self.margin);
        gpui::Corners {
            top_left: curve,
            top_right: curve,
            bottom_left: curve,
            bottom_right: curve,
        }
    }
    /// Width for a reset, refresh or other longer title bar action.
    pub fn wide_action(&self) -> f32 {
        4. * self.control
    }
    /// Reserve a full gutter between the file information and its action.
    pub fn file_gap(&self) -> f32 {
        self.margin + self.gap
    }
    /// Keep the size in a stable column at the right edge of the text.
    pub fn size_column(&self, width: f32) -> f32 {
        (3. * self.line).min(width / 2.)
    }
    /// The prefill stage stacks its label, a small gap and the meter.
    pub fn prefill(&self, x: f32, y: f32, w: f32) -> [Rect; 2] {
        let start = y + (self.row - self.content - self.unit - self.unit) / 2.;
        [
            [x, start, w, self.content],
            [x, start + self.content + self.unit, w, self.unit],
        ]
    }
    /// Equal insets for the family label and the disclosure arrow.
    pub fn family_row(&self, y: f32, width: f32) -> Rect {
        [self.unit, y, width - 2. * self.unit, self.row]
    }
    /// The two labels share the same space, even in a narrow header.
    pub fn library_tabs(&self) -> f32 {
        self.long_action()
    }
    /// Short commands that remain in the title bar.
    pub fn action_width(&self) -> f32 {
        3. * (self.row - self.unit)
    }
    /// Space for a short verb such as Copy.
    pub fn short_action(&self) -> f32 {
        3. * self.control
    }
    /// File transfer buttons include room for a two-word action.
    pub fn file_action(&self) -> f32 {
        3. * self.row
    }
    /// A descriptive action, labeled pair or filter.
    pub fn long_action(&self) -> f32 {
        5. * self.control
    }
    /// The selected model and the tree title need a recognizable name.
    pub fn model_label(&self) -> f32 {
        5. * self.row
    }
    /// Overlay common to fonts, model selection and ranking.
    pub fn popup_width(&self) -> f32 {
        2. * self.model_label()
    }
    /// Keep space for a search field, its framing and the list anchor.
    pub fn visible_choices(&self, h: f32, row: f32) -> usize {
        (((h - 3. * self.band) / row).floor() as usize).clamp(1, MAX_VISIBLE_CHOICES)
    }
    /// A pair of longer settings choices can expand up to this limit.
    pub fn option_width(&self) -> f32 {
        9. * self.control
    }
    /// Wide two-way selectors.
    pub fn section_tabs(&self) -> f32 {
        8. * self.control
    }
    /// Selected file view and the menu used to filter the list.
    pub fn filter_width(&self) -> f32 {
        6. * self.control
    }
    /// Reserve one column for each legend label and its amount.
    pub fn legend_width(&self) -> f32 {
        3.5 * self.row
    }
    /// Keep three timestamp widths free for messages when showing the source.
    pub fn log_source(&self, width: f32, clock: f32) -> f32 {
        if width >= 4. * clock {
            clock + self.margin
        } else {
            0.
        }
    }
    /// Keep room for the expert heading and its information button.
    pub fn expert_title(&self, width: f32) -> f32 {
        self.wide_action().min(width / 2.)
    }
    /// The layer breakdown may occupy at most one fifth of the chart.
    pub fn breakdown_width(&self, width: f32) -> f32 {
        (width / 5.).min(self.long_action())
    }
    /// Keep the explanation narrow enough to stay next to the information button.
    pub fn hint_width(&self, width: f32) -> f32 {
        width.min(2. * self.section_tabs())
    }
    /// Scroll distance that doubles the tree scale.
    pub fn zoom_step(&self) -> f32 {
        4. * self.row
    }
    /// Minimum width for the tree title and the optional zoom readout.
    pub fn tree_labels(&self, width: f32) -> (bool, bool) {
        (width >= 14. * self.row, width >= 9. * self.row)
    }
    /// A scroll edge softens the topmost line without reaching the next one.
    pub fn edge_depth(&self) -> f32 {
        self.content + self.unit
    }
    /// A fixed row of controls with a full vertical inset on each side.
    pub fn action_band(&self) -> f32 {
        self.control + 2. * self.margin
    }
    /// Give the memory map at least the height it had at the minimum window size
    /// before reserving the action row. Shorter windows put readings beside Stop.
    pub fn memory_top(&self, available: f32) -> f32 {
        let minimum_body = data().minimum[1] - self.nav_top - 2. * self.margin;
        if available < minimum_body {
            0.
        } else {
            2. * self.line + self.margin
        }
    }
    /// One pitch for wrapping, hit testing, scroll bounds and visible reader lines.
    pub fn reader_line(&self) -> f32 {
        self.caption + self.gap
    }
    /// Apply the same clearance on all four sides of a content region.
    pub fn inside(&self, [x, y, w, h]: Rect) -> Rect {
        [
            x + self.margin,
            y + self.margin,
            (w - 2. * self.margin).max(0.),
            (h - 2. * self.margin).max(0.),
        ]
    }
    /// Minimum width for a plot and an allocation legend side by side.
    pub fn dashboard_min(&self) -> f32 {
        20. * self.line
    }
    /// Computed display columns for the request table, from one set of value slots.
    pub fn request_columns(&self, w: f32) -> RequestColumns {
        let id = 2. * self.control;
        let progress = 4. * self.control;
        let stage = 4. * self.line;
        let full = w >= id + progress + stage + 4. * self.control;
        let progress = if full { progress } else { 0. };
        let model = if full { id } else { 0. };
        let stage = (w - progress - stage).max(w / 2.);
        RequestColumns {
            model,
            stage,
            progress,
        }
    }
    /// Primary button groups share the available space and both trailing margins.
    pub fn buttons(&self, width: f32, top: f32, count: usize, index: usize) -> Rect {
        let step = (width - 2. * self.margin + self.small) / count.max(1) as f32;
        [
            self.margin + index as f32 * step,
            top,
            step - self.small,
            self.control,
        ]
    }
    /// A card with a title, fixed-height content rows and an action footer.
    pub fn command_height(&self, rows: usize) -> f32 {
        2. * self.margin + self.band + rows as f32 * self.line + self.small + self.control
    }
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
        [width - self.margin - span, self.margin, span, self.control]
    }
    /// Place the next footer control by its right edge.
    pub fn footer_action(&self, right: f32, width: f32) -> Rect {
        [right - width, self.margin, width, self.control]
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
    /// Adjacent labels share a centered two-line block. A progress bar consumes its own baseline.
    pub fn part_lines(&self, width: f32, progress: bool) -> [Rect; 2] {
        let pitch = (self.part_row - 2. * self.small) / 2.;
        // Shift both lines up by half the meter height to keep the block centered.
        let start = self.small - if progress { self.unit / 2. } else { 0. };
        [0., 1.].map(|i| [self.margin, start + i * pitch, width, pitch])
    }
    /// Center a trailing action with a full outer margin on both axes.
    pub fn part_action(&self, width: f32, span: f32) -> Rect {
        self.action(width - self.margin, self.part_row, span)
    }
    /// Two header lines and a row of labeled values, separated by a rule.
    pub fn summary_height(&self) -> f32 {
        2. * (self.margin + 2. * self.line + self.small)
    }
    /// One column for search and its filter. Remaining width belongs to the checkpoint.
    pub fn library_width(&self, w: f32) -> f32 {
        (w * 0.34).clamp(7. * self.control, 11. * self.control)
    }
    /// Keep a compact two-way switch beside the title in the detail toolbar.
    pub fn model_tabs(&self, w: f32) -> Rect {
        let width = (w - self.library_width(w) - self.margin).min(self.filter_width());
        [w - width, 0., width, self.control]
    }
    /// Two readable lines and equal top and bottom padding.
    pub fn choice_height(&self) -> f32 {
        self.part_row
    }
    /// Long single-line fields and tracks stay within a readable reach.
    pub fn editor_max(&self) -> f32 {
        10. * self.control
    }
}

/// The ring stays in card coordinates as the drawer or window moves.
pub(super) struct RingLayout {
    /// Left edge.
    pub x: f32,
    /// Vertical center of both numeric lines.
    pub center: f32,
    /// Diameter including its antialiased boundary.
    pub side: f32,
    /// Legend reflow from a column to a row.
    pub stack: f32,
    /// A shorter card uses a tighter legend baseline.
    pub label_h: f32,
}
/// Reserve four line heights for the circle and a label and value column.
pub(super) fn stacked(width: f32) -> bool {
    let m = ui();
    width < 2. * m.margin + 4. * m.line + m.legend_width()
}
/// Interpolate using shared motion. Width only constrains the available space.
pub(super) fn ring_layout(w: f32, h: f32, travel: f32) -> RingLayout {
    let m = ui();
    let remaining = h - m.group_header - m.small;

    // First make room below. Only then can the ring use the legend column.
    let smooth = |t: f32| {
        let u = t.clamp(0., 1.);
        u * u * (3. - 2. * u)
    };
    let rise = smooth(2. * travel);
    let slide = smooth(2. * travel - 1.);
    let stack = smooth((travel - 0.4) / 0.2);
    let label_h = ((remaining - 3. * m.line - m.gap) / 2.).clamp(m.caption + m.unit, m.line);
    // Fit both endpoints before interpolating the diameter and center.
    let tall = (remaining - 2. * label_h - m.gap)
        .min(w - 2. * m.margin)
        .max(0.);
    let broad = (w - 2. * m.margin - m.legend_width())
        .max(3. * m.line)
        .min(w * 0.44)
        .min(remaining);
    let turn = tall.min(3. * m.control);
    let side = broad + (turn - broad) * rise + (tall - turn) * slide;
    let x = m.margin + ((w - side) / 2. - m.margin) * slide;
    let slack = (remaining - 2. * label_h - m.gap - tall).max(0.);
    let center =
        m.group_header + side / 2. + ((remaining - broad) * (1. - rise) + slack * slide) / 2.;
    RingLayout {
        x,
        center,
        side,
        stack,
        label_h,
    }
}
/// Column boundaries shared by a request table's headings and values.
pub struct RequestColumns {
    /// Start of the model label, with room for an ID on large tables.
    pub model: f32,
    /// Start of the stage and its indicator.
    pub stage: f32,
    /// Width reserved for the progress value.
    pub progress: f32,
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
        let paired = width >= m.dashboard_min();
        let columns = if paired { 4 } else { 2 };
        let lines = 4 / columns;
        let summary_h = (m.row + m.line + m.content) * lines as f32;
        let graph_min = 4. * m.control + m.line;
        let room = available - 2. * gap - summary_h;
        // Keep only complete request rows visible when height is scarce.
        let header = m.group_header + m.line + m.small;
        let rows = ((room - graph_min - header) / m.row).floor().clamp(2., 4.);
        let table_min = header + rows * m.row;
        let table_h = (room - 7. * m.control).clamp(table_min, table_min + m.row);
        let plot_h = (room - table_h).max(graph_min);
        let mut y = 0.;
        // Give the legend enough room for the ring, labels and values.
        let memory_width = ((width - gap) * 0.39).max(13. * m.content);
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

/// A divider retains its initial pointer offset until the button is released.
#[derive(Clone, Copy)]
pub(super) enum Resize {
    /// Physical width of the left navigation strip.
    Sidebar(Divider),
    /// Local plot width of the cache and session split.
    Reader(Divider),
}
/// Divider positions survive page changes and are independent of scroll offsets.
#[derive(Default)]
pub(super) struct Widths {
    /// Latest expanded rail width chosen by the user.
    pub sidebar: Option<f32>,
    /// Fraction of the available split occupied by the cache canvas.
    pub tree: Option<f32>,
    /// The currently captured divider.
    pub dragging: Option<Resize>,
    /// Crossing into a narrow window overrides an earlier manual expansion.
    pub was_narrow: bool,
}
impl Widths {
    /// Keep both toolbars usable while allowing the user to trade tree space for reading width.
    pub(super) fn split(&self, w: f32) -> f32 {
        let m = ui();
        let room = w - m.margin;
        let standard = (w * 0.44).min(m.control * 13.);
        let preferred = self.tree.map_or(standard, |ratio| room * ratio);
        Divider::split(room, preferred, 8. * m.control, 10. * m.control)
    }
}
impl Widths {
    /// Keep native title buttons clear and reserve space for a usable main view.
    pub fn rail(&self, width: f32) -> f32 {
        let m = ui();
        let min = data().sidebar - m.margin;
        let max = (width - 2. * m.margin - 19. * m.control).clamp(min, 2. * data().sidebar);
        self.sidebar.unwrap_or(data().sidebar).clamp(min, max)
    }
    /// Dragging below the midpoint between the two rail sizes folds the rail.
    pub fn resize_rail(&mut self, requested: f32) -> bool {
        let m = ui();
        let fold = (m.control + 2. * m.margin + data().sidebar - m.margin) / 2.;
        if requested < fold {
            return true;
        }
        self.sidebar = Some(requested.clamp(data().sidebar - m.margin, 2. * data().sidebar));
        false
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
    /// Unfolded width, including during a reversal.
    pub expanded: f32,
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
        width < data().sidebar + 2. * ui().row + 40. * ui().content
    }
    /// Anchor the button to the trailing inset of the expanded rail. The compact
    /// header reserves two control widths for the native buttons and their spacing.
    pub fn sidebar_button(self) -> Rect {
        let m = ui();
        let expanded = self.expanded - m.margin - m.shell;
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
        Self::sized(
            self.width,
            self.height,
            eremite_gpui::Disclosure {
                fraction: f32::from(detail),
            },
            self.compact,
            self.expanded,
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
    #[cfg(any(test, feature = "snapshots"))]
    pub fn animated(
        width: f32,
        height: f32,
        detail: eremite_gpui::Disclosure,
        compact: f32,
    ) -> Self {
        Self::sized(width, height, detail, compact, data().sidebar)
    }
    /// Only the Library file list has no lifecycle or settings actions.
    pub fn for_page(mut self, page: usize) -> Self {
        let m = ui();
        let actions = if page == LIBRARY { 0. } else { m.action_band() };
        self.h = self.height - self.y - m.margin - actions;
        self.drawer[3] = self.h;
        self
    }
    /// Lower bound of the scrolling layer, including its trailing inset.
    pub fn content_bottom(self) -> f32 {
        self.y + self.h + ui().margin
    }
    /// A footer is present when the viewport stops above the window edge.
    pub fn has_actions(self) -> bool {
        self.content_bottom() < self.height
    }
    /// Resolve every horizontal measurement from the same rail width.
    pub fn sized(
        width: f32,
        height: f32,
        detail: eremite_gpui::Disclosure,
        compact: f32,
        expanded: f32,
    ) -> Self {
        let g = data().space;
        let m = ui();
        let narrow = Self::narrow(width);
        let side = expanded + (m.control + 2. * m.margin - expanded) * compact;
        let pad = m.margin;
        let x = side + pad;
        let y = m.nav_top + m.margin;
        let split = !narrow && width - x - pad - data().detail - g >= m.dashboard_min();
        let ([_, _, w, h], drawer) = detail.trailing(
            [x, y, width - x - pad, height - y - pad - m.action_band()],
            data().detail,
            g,
            split,
        );
        Self {
            width,
            height,
            compact,
            side,
            expanded,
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
    /// Dragging the rail and toggling a drawer agree on the same body bounds.
    #[test]
    fn rail_drag_clamps_and_folds() {
        let mut widths = Widths::default();
        assert!(!widths.resize_rail(210.));
        assert_eq!(widths.rail(1000.), 210.);
        let f = Frame::sized(
            1000.,
            650.,
            eremite_gpui::Disclosure { fraction: 0. },
            0.,
            widths.rail(1000.),
        );
        assert_eq!(f.sidebar_button()[0] + ui().shell + ui().margin, 210.);
        assert_eq!(f.with_detail(true).side, 210.);
        assert!(widths.resize_rail(60.));
        assert_eq!(widths.rail(1000.), 210.);
        assert!(!widths.resize_rail(500.));
        assert!(widths.rail(720.) <= 720. - 2. * ui().margin - 19. * ui().control);
    }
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
                    m.nav_top - y - button,
                    f.x - f.side,
                    w - f.x - f.w,
                    h - m.action_band() - f.y - f.h,
                ];
                assert_eq!(gaps, [gap; 5], "window {w}, sidebar {}", f.side);
                assert_eq!(m.nav_top, 50.);
                assert_eq!(f.y - m.nav_top, gap);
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
            assert_eq!(
                height - ui().action_band() - f.y - grid.height,
                data().space
            );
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
        let expected = ui().control * 0.28;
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
                    x >= m.content + 2. * design().outer() + m.small,
                    "clear native buttons including variable padding"
                );
            }
            assert_eq!(y * 2. + height, m.nav_top);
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
            assert_eq!(frame.y, ui().nav_top + ui().margin);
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
