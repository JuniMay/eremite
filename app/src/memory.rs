//! The existing desktop allocation model, sized with the shared treemap algorithm.
use super::*;
use eremite_core::view::{
    memory::{MemoryTile, TileKind, format_tile_gib, list_memory_tiles},
    treemap::lay_out_squarified,
};

#[cfg(any(test, feature = "snapshots"))]
use eremite_core::view::status::{ModelMemory, ModelStatus};

/// One binary gibibyte.
pub(super) const GIB: f64 = (1u64 << 30) as f64;
/// Allocation for each example workload in GiB.
#[cfg(any(test, feature = "snapshots"))]
#[derive(Default, Deserialize)]
pub struct Allocation {
    /// Simulated device capacity.
    pub capacity: f64,
    /// Releasable pool and other runtime overhead, outside model allocations.
    server: Server,
    /// Other allocations and counters shown by the system.
    system: System,
    /// Dense weights, experts, workspace and state per model.
    parts: HashMap<String, [f64; 4]>,
}
/// In-memory fixture in GiB. Wired and swap are counters, never extra partitions.
#[cfg(any(test, feature = "snapshots"))]
#[derive(Default, Deserialize)]
struct System {
    /// OS and other applications, including wired pages.
    apps: f64,
    /// All file-backed cache.
    files: f64,
    /// Cache the OS keeps under pressure.
    kept: f64,
    /// Free memory set aside for the OS.
    reserve: f64,
    /// Pinned pages already counted in use.
    wired: f64,
    /// Space on disk.
    swap: f64,
}
/// Server-owned allocations are released when the simulated process stops.
#[cfg(any(test, feature = "snapshots"))]
#[derive(Default, Deserialize)]
struct Server {
    /// Releasable guard pool.
    guard: f64,
    /// Runtime allocations outside models and the guard pool.
    overhead: f64,
}
/// Aggregate the same sampled parts used by the treemap.
#[derive(Default)]
pub struct Usage {
    /// Dense weights, routed experts, work buffers and state, in GiB.
    pub parts: [f64; 4],
    /// Server overhead and releasable guard.
    pub server: f64,
    /// OS, other programs and file cache.
    pub system: f64,
    /// Total device capacity.
    pub capacity: f64,
}
impl Usage {
    /// Convert every group once, keeping the guard outside both free and system memory.
    fn from_groups(groups: &[MemoryTile]) -> Self {
        let mut total = Self::default();
        for group in groups {
            let amount = group.bytes as f64 / GIB;
            total.capacity += amount;
            match group.kind {
                TileKind::Model => {
                    for child in &group.parts {
                        let index = TileKind::PARTS
                            .iter()
                            .position(|&k| k == child.kind)
                            .expect("model part");
                        total.parts[index] += child.bytes as f64 / GIB;
                    }
                }
                TileKind::OtherServer => total.server += amount,
                TileKind::OtherPrograms => total.system += amount,
                TileKind::Free => {}
                _ => unreachable!("only group roots contribute to totals"),
            }
        }
        total
    }
    /// Installed memory outside the free pool.
    pub fn used(&self) -> f64 {
        self.parts.iter().sum::<f64>() + self.server + self.system
    }
    /// Total free pages, including the system reserve.
    pub fn free(&self) -> f64 {
        (self.capacity - self.used()).max(0.)
    }
    /// Match each legend value to one partition of the ring.
    pub fn legend(&self) -> [(&'static str, f64); 4] {
        [
            ("Models", self.parts.iter().sum()),
            ("Server", self.server),
            ("System", self.system),
            ("Free", self.free()),
        ]
    }
    /// Shares used by the ring and the detail view.
    pub fn shares(&self, colors: Colors) -> Vec<(f32, u32)> {
        self.legend()
            .into_iter()
            .zip([
                colors.ink,
                blend(colors.ink, colors.middle, 0.5),
                colors.middle,
                colors.rule_color,
            ])
            .map(|((_, n), color)| ((n / self.capacity.max(f64::EPSILON)) as f32, color))
            .collect()
    }
}
impl Desktop {
    /// Derive model budgets from the selected workloads. Scale only if their sum exceeds capacity.
    #[cfg(any(test, feature = "snapshots"))]
    fn profiles(&self) -> impl Iterator<Item = (usize, [f64; 4])> + '_ {
        let plan = &simulation::samples().allocation;
        let profiles = self
            .active
            .iter()
            .filter(|_| self.running)
            .filter_map(|&i| {
                plan.parts
                    .get(&self.library.entries[i].kind)
                    .map(|p| (i, *p))
            });
        let total: f64 = profiles
            .clone()
            .map(|(_, parts)| parts.iter().sum::<f64>())
            .sum();
        let budget = plan.capacity
            - plan.system.apps
            - plan.system.files
            - plan.system.reserve
            - if self.running {
                plan.server.overhead + plan.server.guard
            } else {
                0.
            };
        let scale = budget / total.max(budget);
        profiles.map(move |(i, parts)| (i, parts.map(|v| v * scale)))
    }
    /// The chart and details use exactly the bytes displayed in the map.
    pub fn usage(&self) -> Usage {
        Usage::from_groups(&self.allocations())
    }
    /// Use only reported memory outside the isolated test harness.
    pub(super) fn allocations(&self) -> Vec<MemoryTile> {
        if let Some(l) = &self.live {
            return l.monitor.status.models.first().map_or_else(Vec::new, |m| {
                group_allocations(list_memory_tiles(&m.status))
            });
        }
        #[cfg(any(test, feature = "snapshots"))]
        return self.sample_allocations();
        #[cfg(not(any(test, feature = "snapshots")))]
        Vec::new()
    }

    /// Produce in-memory sample counters for the same grouping code as a live feed.
    #[cfg(any(test, feature = "snapshots"))]
    fn sample_allocations(&self) -> Vec<MemoryTile> {
        let mut status = ModelStatus::default();
        for (i, profile) in self.profiles() {
            let [weights, experts, workspace, states] = profile.map(|v| (v * GIB).round() as u64);
            status.model_memory.push(ModelMemory {
                model: self.runtime_name(i),
                weights,
                experts,
                workspace,
                states,
            });
        }
        let sys = &simulation::samples().allocation.system;
        status.reserve_gib = sys.reserve;
        let memory = &mut status.engine_counters.memory;
        let bytes = |gib: f64| (gib * GIB).round() as u64;
        memory.file = bytes(sys.files);
        memory.file_kept = bytes(sys.kept);
        let overhead = if self.running {
            let server = &simulation::samples().allocation.server;
            memory.occupied = bytes(server.guard);
            bytes(server.overhead) + memory.occupied
        } else {
            0
        };
        memory.total = (simulation::samples().allocation.capacity * GIB) as u64;
        memory.footprint = status
            .model_memory
            .iter()
            .map(|m| m.weights + m.experts + m.workspace + m.states)
            .sum::<u64>()
            + overhead;
        memory.free = memory
            .total
            .saturating_sub(memory.footprint + memory.file + bytes(sys.apps));
        group_allocations(list_memory_tiles(&status))
    }
}
/// Use the same disjoint totals as the overview. Free pages include the
/// reserved share. Wired pages and swap are counters outside this partition.
fn group_allocations(items: Vec<MemoryTile>) -> Vec<MemoryTile> {
    let (mut models, other): (Vec<_>, Vec<_>) = items
        .into_iter()
        .filter(|t| t.bytes > 0)
        .partition(|t| t.model.is_some());
    let (server, remaining): (Vec<_>, Vec<_>) = other
        .into_iter()
        .partition(|t| matches!(t.kind, TileKind::GuardPool | TileKind::OtherServer));
    let (free, system): (Vec<_>, Vec<_>) = remaining
        .into_iter()
        .partition(|t| matches!(t.kind, TileKind::Free | TileKind::Reserve));
    for (name, kind, mut parts) in [
        ("Server", TileKind::OtherServer, server),
        ("System", TileKind::OtherPrograms, system),
        ("Free", TileKind::Free, free),
    ] {
        if parts.is_empty() {
            continue;
        }
        parts.sort_by_key(|t| std::cmp::Reverse(t.bytes));
        let bytes = parts.iter().map(|p| p.bytes).sum();
        models.push(MemoryTile {
            name: name.into(),
            kind,
            bytes,
            title_bytes: bytes,
            parts,
            model: None,
        });
    }
    models
}
/// Squarify each level in its own content bounds and split each gutter evenly.
fn cells(
    items: &[MemoryTile],
    [x, y, w, h]: Rect,
    gap: f32,
) -> impl Iterator<Item = (&MemoryTile, Rect)> {
    pack_cells(items.iter(), [x, y, w, h], gap)
}
/// Pack an allocation subset without copying headers or their nested allocations.
fn pack_cells<'a>(
    items: impl Iterator<Item = &'a MemoryTile> + Clone,
    [x, y, w, h]: Rect,
    gap: f32,
) -> impl Iterator<Item = (&'a MemoryTile, Rect)> {
    let areas: Vec<_> = items.clone().map(|t| t.bytes).collect();
    let boxes = lay_out_squarified(&areas, (w + gap) as f64, (h + gap) as f64);
    items.zip(boxes).filter_map(move |(item, b)| {
        let (width, height) = (b.width as f32 - gap, b.height as f32 - gap);
        (width > 0. && height > 0.)
            .then_some((item, [x + b.x as f32, y + b.y as f32, width, height]))
    })
}
/// Split the outer map by byte ownership before packing the two groups.
/// A small server allocation can then span the width of the non-model column.
fn map_groups(items: &[MemoryTile], [x, y, w, h]: Rect, gap: f32) -> Vec<(&MemoryTile, Rect)> {
    let split = items.partition_point(|t| t.model.is_some());
    let (models, other) = items.split_at(split);
    let bytes = |rows: &[MemoryTile]| rows.iter().map(|t| t.bytes).sum::<u64>() as f64;
    let model = bytes(models);
    let total = model + bytes(other);
    if model == 0. || model == total {
        return cells(items, [x, y, w, h], gap).collect();
    }
    let divider = (w + gap) * (model / total) as f32;
    cells(models, [x, y, divider - gap, h], gap)
        .chain(cells(other, [x + divider, y, w - divider, h], gap))
        .collect()
}
/// Keep the same byte fractions when a horizontal band gives labels more room.
fn group_cells<'a>(
    typography: &Typography,
    item: &'a MemoryTile,
    inside: Rect,
    gap: f32,
    win: &Window,
) -> Vec<(&'a MemoryTile, Rect)> {
    let [x, y, w, h] = inside;
    let tiles: Vec<_> = cells(&item.parts, inside, gap).collect();
    let m = ui();
    if item.kind == TileKind::Model && item.parts.len() > 1 {
        let main = item
            .parts
            .iter()
            .max_by_key(|p| p.bytes)
            .expect("multiple parts");
        let rest = item.parts.iter().filter(|p| p.kind != main.kind);
        let second = rest
            .clone()
            .max_by_key(|p| p.bytes)
            .expect("distinct parts");
        let split = (h + gap) * main.bytes as f32 / item.bytes as f32;
        let strip = h - split;
        let span = |cells: &[(&MemoryTile, Rect)]| {
            cells
                .iter()
                .find(|(p, _)| p.kind == second.kind)
                .map_or(0., |(_, r)| r[2])
        };
        if split - gap >= m.line && strip >= m.line && span(&tiles) < m.short_action() {
            let mut rows = vec![(main, [x, y, w, split - gap])];
            rows.extend(pack_cells(rest, [x, y + split, w, strip], gap));
            if rows.len() == item.parts.len() && span(&rows) > span(&tiles) {
                return rows;
            }
        }
    }
    if item.kind != TileKind::Free || item.parts.len() != 2 {
        return tiles;
    }
    let shortest = |p: &MemoryTile| {
        if p.kind == TileKind::Reserve {
            "Reserve"
        } else {
            "Unreserved"
        }
    };
    let fits = tiles.iter().all(|(p, r)| {
        r[2] >= typography.width(win, shortest(p), m.meta, FontWeight::NORMAL) + 2. * m.unit
    });
    let split = (h + gap) * item.parts[0].bytes as f32 / item.bytes as f32;
    if fits || split.min(h + gap - split) < m.line + gap {
        return tiles;
    }
    vec![
        (&item.parts[0], [x, y, w, split - gap]),
        (&item.parts[1], [x, y + split, w, h - split]),
    ]
}
/// A child owns a curved corner only where it reaches both edges of the
/// group’s tile area. The treemap converts from double to single precision.
fn exterior([x, y, w, h]: Rect, [left, top, width, height]: Rect) -> gpui::Corners<bool> {
    let tol = width.max(height) * f32::EPSILON * 2.;
    let l = x <= left + tol;
    let t = y <= top + tol;
    let r = x + w >= left + width - tol;
    let b = y + h >= top + height - tol;
    gpui::Corners {
        top_left: t && l,
        top_right: t && r,
        bottom_left: b && l,
        bottom_right: b && r,
    }
}
/// Keep a readable group name. In tight columns omit the repeated GiB suffix first.
fn header_widths(width: f32, label: f32, total: f32, digits: f32) -> [f32; 2] {
    let m = ui();
    let span = (width - 2. * m.margin).max(0.);
    let room = span - label - m.gap;
    if let Some(value) = [total, digits].into_iter().find(|&w| w <= room) {
        [span - value - m.gap, value]
    } else {
        [span, 0.]
    }
}
/// Neutral shades identify the same component across all model groups.
fn colors(kind: TileKind, c: Colors) -> (u32, u32) {
    let tone = |a, b| blend(a, b, c.dark);
    match kind {
        TileKind::Weights => (tone(0x393b3e, 0x474b51), tone(0xffffff, 0xf0f0ef)),
        TileKind::Experts => (tone(0x6c7176, 0x5a6068), tone(0xffffff, 0xf0f0ef)),
        TileKind::States => (tone(0xcdc7bc, 0x544f47), c.ink),
        TileKind::Workspace => (tone(0xdcdfe1, 0x43464a), c.ink),
        TileKind::OtherPrograms => (tone(0xabaeb2, 0x55585e), c.ink),
        TileKind::ReclaimableFileCache | TileKind::FileCache => (tone(0xd6d8d9, 0x393c41), c.ink),
        TileKind::Free => (tone(0xeff0ef, 0x2c2e32), c.ink),
        _ => (c.rule_color, c.ink),
    }
}
impl Desktop {
    /// Keep a full description in the heading even for a tile too small for text.
    fn memory_part(
        &self,
        r: Rect,
        group: Rect,
        part: &MemoryTile,
        key: Id,
        win: &Window,
        cx: &Context<Self>,
    ) -> (Div, Option<String>) {
        let m = ui();
        let [_, _, w, h] = r;
        let (color, ink) = colors(part.kind, self.colors);
        let amount = format_tile_gib(part.bytes);
        let name = if !part.parts.is_empty() {
            part.name.as_str()
        } else {
            match part.kind {
                TileKind::OtherPrograms => "OS & apps",
                TileKind::OtherServer => "Overhead",
                TileKind::ReclaimableFileCache => "Reclaimable",
                TileKind::FileCache => "Kept",
                TileKind::GuardPool => "Guard",
                TileKind::Free => "Unreserved",
                _ => part.kind.name(),
            }
        };
        let mut label = name.to_owned();
        if let Some(first) = label.get_mut(..1) {
            first.make_ascii_uppercase()
        }
        let full_name = label.clone();
        let mut complete = false;
        let hot = self.cues.values(key).0;
        let corners = exterior(r, group);
        let mut tile = self
            .paint
            .wash_corners(
                r,
                self.d.radius(w.min(h)),
                blend(color, ink, hot * self.d.ratio(eremite_gpui::Param::Hover)),
                1.,
                corners,
            )
            .children(
                [
                    corners.top_left,
                    corners.top_right,
                    corners.bottom_left,
                    corners.bottom_right,
                ]
                .into_iter()
                .filter(|&outer| outer)
                .filter_map(|_| replay::watch("tile-round")),
            )
            .children(replay::watch("allocation"));
        // A narrow tile keeps its inset when switching between one and two lines.
        let pad = if w < m.control * 2. { m.unit } else { m.small };
        let width = w - 2. * pad;
        let measure = |s: &str, size: f32, weight| self.typography.width(win, s, size, weight);
        if measure(&label, m.meta, FontWeight::SEMIBOLD) > width && part.parts.is_empty() {
            label = match part.kind {
                TileKind::ReclaimableFileCache => "Cache",
                TileKind::OtherServer => "Other",
                TileKind::States => "KV",
                _ => &label,
            }
            .to_owned();
        }
        let label_size = [m.body, m.caption, m.meta].into_iter().find(|&size| {
            measure(&label, size, FontWeight::SEMIBOLD) <= width && size + m.unit <= h
        });
        let value_size = [m.caption, m.meta].into_iter().find(|&size| {
            measure(&amount, size, FontWeight::NORMAL) <= width && size + m.unit <= h
        });
        if let Some(size) = label_size {
            let stacked = value_size.is_some() && h >= 2. * m.line + pad;
            let mut name_width = width;
            let (y, line) = if stacked { (pad, m.line) } else { (0., h) };
            if let Some(v) = value_size {
                let n = measure(&amount, v, FontWeight::NORMAL);
                if stacked {
                    complete = true;
                    tile = tile.child(text([pad, y + line, width, line], amount.clone(), v, ink));
                } else if measure(&label, size, FontWeight::SEMIBOLD) + m.gap + n <= width {
                    complete = true;
                    name_width -= m.gap + n;
                    tile = tile.child(right([w - pad - n, 0., n, h], amount.clone(), v, ink));
                }
            }
            tile = tile.child(
                strong([pad, y, name_width, line], label, size, ink)
                    .when(part.kind == TileKind::GuardPool, |row| {
                        row.children(replay::watch("guard-label"))
                    })
                    .when(part.kind == TileKind::Reserve, |row| {
                        row.children(replay::watch("reserve-label"))
                    }),
            );
        } else if let Some(v) = value_size {
            tile = tile.child(text([pad, 0., width, h], amount.clone(), v, ink));
        }
        let tile = widgets::group().child(eremite_gpui::motion::feedback(
            tile.id(key).aria_label(format!("{name} {amount}")),
            key,
            |s| &mut s.cues,
            cx,
        ));
        (tile, (!complete).then_some(full_name))
    }
    /// Use the available page height for a single, nested allocation map.
    pub fn memory(&self, w: f32, h: f32, win: &Window, cx: &Context<Self>) -> (Div, Option<Div>) {
        let m = ui();
        let tiles = self.allocations();
        let model_bytes: u64 = tiles
            .iter()
            .filter(|t| t.model.is_some())
            .map(|t| t.bytes)
            .sum();
        let mut caption = None;
        let root = widgets::group().children(replay::watch("memory"));
        let mut index = 0;
        let mut keys: Vec<(String, u32, u64)> = Vec::new();
        let mut part_view = |cell, group, part: &MemoryTile, owner: Option<&str>| {
            let key = ("allocation", index);
            index += 1;
            if self.cues.hot(key) {
                let prefix = owner.map_or_else(String::new, |s| format!("{s}    "));
                caption = Some(format!(
                    "{prefix}{}    {}",
                    part.name,
                    format_tile_gib(part.bytes)
                ));
            }
            let (tile, missing) = self.memory_part(cell, group, part, key, win, cx);
            if let Some(name) = missing {
                if let Some((_, _, bytes)) = keys.iter_mut().find(|(label, _, _)| label == &name) {
                    *bytes += part.bytes;
                } else {
                    keys.push((name, colors(part.kind, self.colors).0, part.bytes));
                }
            }
            tile
        };
        let mut area = widgets::group();
        let top = m.memory_top(h);
        let map = [0., top, w, h - top];
        for (item, rect) in map_groups(&tiles, map, m.gap) {
            let [_, _, width, height] = rect;
            let pad = m.margin;
            // Leave at least one caption line inside the shortest group.
            let header = (height - pad - m.content).min(m.content + 2. * pad);
            let line_top = (header - m.content) / 2.;
            if header < m.meta + m.unit || width < 2. * m.control {
                area = area.child(part_view(rect, rect, item, None));
                continue;
            }
            let mut group = self.card(rect);
            let total = format_tile_gib(item.bytes);
            let digits = total.strip_suffix(" GiB").unwrap_or(&total);
            let name = item.name.split('-').next().unwrap_or(&item.name);
            let full = self
                .typography
                .width(win, &total, m.caption, FontWeight::NORMAL);
            let [name_w, value_w] = header_widths(
                width,
                self.typography
                    .width(win, name, m.caption, FontWeight::SEMIBOLD),
                full,
                self.typography
                    .width(win, digits, m.caption, FontWeight::NORMAL),
            );
            let label_size = if name_w
                >= self
                    .typography
                    .width(win, &item.name, m.body, FontWeight::SEMIBOLD)
            {
                m.body
            } else {
                m.caption
            };
            group = group.child(
                strong(
                    [pad, line_top, name_w, m.content],
                    item.name.clone(),
                    label_size,
                    self.colors.ink,
                )
                .children(replay::watch("memory-label")),
            );
            if value_w > 0. {
                group = group.child(
                    note(
                        [width - value_w - pad, line_top, value_w, m.content],
                        if value_w == full {
                            total.clone()
                        } else {
                            digits.to_owned()
                        },
                        self.colors.sub,
                    )
                    .justify_end(),
                );
            }
            let inside = [pad, header, width - 2. * pad, height - header - pad];
            for (part, cell) in group_cells(&self.typography, item, inside, m.unit, win) {
                group = group.child(part_view(cell, inside, part, Some(&item.name)));
            }
            area = area.child(group);
        }
        let first = self
            .live
            .as_ref()
            .and_then(|l| l.monitor.status.models.first());
        let (reserve, files, wired, swap, capacity) = if let Some(status) = first {
            let m = &status.status.engine_counters.memory;
            (
                status.status.reserve_gib,
                m.file as f64 / GIB,
                m.wired as f64 / GIB,
                m.swap_used as f64 / GIB,
                m.total as f64 / GIB,
            )
        } else {
            #[cfg(any(test, feature = "snapshots"))]
            if self.live.is_none() {
                let plan = &simulation::samples().allocation;
                (
                    plan.system.reserve,
                    plan.system.files,
                    plan.system.wired,
                    plan.system.swap,
                    plan.capacity,
                )
            } else {
                (0., 0., 0., 0., 0.)
            }
            #[cfg(not(any(test, feature = "snapshots")))]
            (0., 0., 0., 0., 0.)
        };
        let free = Usage::from_groups(&tiles).free();
        let compact = top == 0.;
        let (line, space, readings) = if compact {
            (m.content + m.unit, m.gap, w - m.wide_action() - m.margin)
        } else {
            (m.line, m.margin, w)
        };
        let installed = format!("{capacity:.0} GiB installed");
        let mut summary = place(0., line, readings, line)
            .children(replay::watch("memory-readings"))
            .flex()
            .items_center()
            .gap(px(space))
            .text_size(px(m.caption))
            .text_color(rgb(self.colors.sub))
            .overflow_hidden();
        if compact {
            summary = summary.child(visual::caption(
                format!("{capacity:.0} total"),
                self.colors.sub,
            ));
        }
        for (label, amount) in [
            ("Free", free),
            ("incl. reserve", reserve),
            ("File cache", files),
            ("Wired", wired),
            ("Swap", swap),
        ] {
            summary = summary.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(m.unit))
                    .child(label)
                    .child(div().child(format!("{amount:.1}"))),
            );
        }
        let trailing = if compact {
            0.
        } else {
            self.typography
                .width(win, &installed, m.body, FontWeight::NORMAL)
                + m.small
        };
        let heading = [0., 0., (readings - trailing).max(0.), line];
        let header = if !keys.is_empty() && caption.is_none() {
            let mut row = place(0., 0., heading[2], line)
                .flex()
                .items_center()
                .gap(px(space))
                .overflow_hidden()
                .text_size(px(m.caption));
            for (name, color, bytes) in keys {
                row = row.child(
                    div()
                        .flex()
                        .min_w_0()
                        .items_center()
                        .gap(px(m.gap))
                        .children(replay::watch("allocation-key"))
                        .child(
                            div()
                                .flex_none()
                                .size(px(m.small))
                                .rounded_full()
                                .bg(rgb(color)),
                        )
                        .child(visual::caption(name, self.colors.ink))
                        .child(visual::caption(format_tile_gib(bytes), self.colors.sub)),
                );
            }
            row
        } else {
            text(
                heading,
                caption.unwrap_or_else(|| format!("{} in models", format_tile_gib(model_bytes))),
                m.body,
                self.colors.ink,
            )
        };
        let root = root.child(area);
        let report = place(
            if compact { m.margin } else { 0. },
            if compact {
                m.action_band() / 2. - line
            } else {
                0.
            },
            readings,
            2. * line,
        )
        .child(summary.child("GiB"))
        .child(header);
        if compact {
            (root, Some(report))
        } else {
            (
                root.child(report).child(right(
                    [w - trailing, 0., trailing, line],
                    installed,
                    m.body,
                    self.colors.sub,
                )),
                None,
            )
        }
    }
}

/// Geometry checks for the map used by the preview.
#[cfg(test)]
mod tests {
    use super::*;
    /// An expert-heavy model needs room to identify the weights alongside it.
    #[cfg(feature = "snapshots")]
    #[test]
    fn startup_weights_have_a_readable_span() {
        let parts: Vec<_> = TileKind::PARTS
            .into_iter()
            .zip([76, 801, 9, 2])
            .map(|(kind, bytes)| MemoryTile {
                name: kind.name().into(),
                model: Some(0),
                kind,
                bytes,
                title_bytes: bytes,
                parts: vec![],
            })
            .collect();
        let model = MemoryTile {
            name: "deepseek-v4.1-flash".into(),
            kind: TileKind::Model,
            bytes: 888,
            title_bytes: 888,
            parts,
            model: Some(0),
        };
        crate::mock::preview(|view, cx, _| {
            view.update_in(cx, |s, win, _| {
                for area in [[0., 0., 461., 403.], [0., 0., 336., 327.]] {
                    let rects = group_cells(&s.typography, &model, area, ui().unit, win);
                    let (_, r) = rects
                        .iter()
                        .find(|(p, _)| p.kind == TileKind::Weights)
                        .unwrap();
                    assert!(
                        r[2] >= ui().short_action() && r[3] >= ui().line,
                        "weights too narrow {r:?}"
                    );
                }
            })
        })
    }

    /// At the compact window size with labels open, the System header has
    /// 136 points for a 48-point name and a 44-point total.
    #[test]
    fn compact_system_heading_fits_both_values() {
        let [label, value] = header_widths(136., 48., 44., 22.);
        assert!(label >= 48. && value >= 44., "label {label}, value {value}");
        assert!(label + value + 2. * ui().margin + ui().gap <= 136.);
    }
    /// Short group names and their totals fit the narrowest column of the compact fixture.
    #[test]
    fn narrow_groups_keep_legible_headings() {
        let width = 108.;
        for (needed, full, number) in [(44., 51., 22.), (40., 58., 29.)] {
            let [name, value] = header_widths(width, needed, full, number);
            assert!(
                name >= needed && value >= number,
                "name {name}/{needed}, amount {value}/{number}"
            );
            assert!(name + value + 2. * ui().margin + ui().gap <= width);
        }
    }
    /// Only the server can release its guard. System memory must exclude both server categories.
    #[test]
    fn guard_belongs_to_server() {
        let groups = group_allocations(
            [
                TileKind::OtherServer,
                TileKind::GuardPool,
                TileKind::OtherPrograms,
            ]
            .into_iter()
            .map(|kind| MemoryTile {
                kind,
                bytes: 1,
                title_bytes: 1,
                name: kind.name().into(),
                model: None,
                parts: vec![],
            })
            .collect(),
        );
        let owner = groups
            .iter()
            .find(|t| t.parts.iter().any(|p| p.kind == TileKind::GuardPool))
            .unwrap();
        assert_eq!(owner.name, "Server");
        assert_eq!(owner.bytes, 2);
        assert_eq!(groups.iter().find(|g| g.name == "System").unwrap().bytes, 1);
    }
    /// The reserve counts exactly once, and no nested tile changes the byte total.
    #[test]
    fn system_and_free_totals_match_children() {
        let inputs = [
            (TileKind::OtherServer, 1),
            (TileKind::OtherPrograms, 2),
            (TileKind::FileCache, 3),
            (TileKind::GuardPool, 4),
            (TileKind::ReclaimableFileCache, 5),
            (TileKind::Reserve, 6),
            (TileKind::Free, 7),
        ];
        let rows = group_allocations(
            inputs
                .into_iter()
                .map(|(kind, bytes)| MemoryTile {
                    kind,
                    bytes,
                    title_bytes: bytes,
                    name: kind.name().into(),
                    parts: vec![],
                    model: None,
                })
                .collect(),
        );
        assert_eq!(rows.len(), 3);
        let summary = Usage::from_groups(&rows);
        for (g, (name, bytes, count)) in
            rows.iter()
                .zip([("Server", 5, 2), ("System", 10, 3), ("Free", 13, 2)])
        {
            assert_eq!(
                (g.name.as_str(), g.bytes, g.parts.len()),
                (name, bytes, count)
            );
        }
        assert_eq!(summary.capacity * GIB, 28.);
        assert_eq!(summary.used() * GIB, 15.);
        assert_eq!(summary.free() * GIB, 13.);
        assert_eq!(summary.server * GIB, 5.);
        assert_eq!(summary.system * GIB, 10.);
        for row in rows {
            assert_eq!(row.bytes, row.parts.iter().map(|t| t.bytes).sum::<u64>());
        }
    }
    /// Each ownership column keeps its byte share, with no space lost between groups.
    #[test]
    fn columns_conserve_area_and_leave_a_readable_server_row() {
        let mut groups: Vec<_> = [(Some(0), 246), (None, 8), (None, 39), (None, 27)]
            .into_iter()
            .map(|(model, bytes)| MemoryTile {
                kind: TileKind::Model,
                model,
                bytes,
                title_bytes: bytes,
                name: String::new(),
                parts: vec![],
            })
            .collect();
        for [w, h] in [data().window, data().compact, data().minimum] {
            let f = Frame::new(w, h, false);
            let gap = ui().gap;
            let area = [0., 0., f.w, f.h - ui().memory_top(f.h)];
            let rects = map_groups(&groups, area, gap);
            assert_eq!(rects.len(), groups.len());
            for (tile, [_, _, width, height]) in rects {
                let ratio = (width + gap) * (height + gap) / ((area[2] + gap) * (area[3] + gap));
                assert!((ratio - tile.bytes as f32 / 320.).abs() < 1e-5);
                if tile.bytes == 8 {
                    assert!(width >= 3. * ui().row && height >= 2. * (ui().meta + ui().unit) + gap);
                }
            }
        }
        groups.remove(0);
        assert_eq!(map_groups(&groups, [0., 0., 640., 400.], ui().gap).len(), 3);
    }
    /// A group produces multiple rows of proportionally sized cells with an even gutter.
    #[test]
    fn parts_share_the_available_area_without_overlap() {
        let sample: Vec<_> = TileKind::PARTS
            .into_iter()
            .zip([50, 34, 4, 42])
            .map(|(kind, bytes)| MemoryTile {
                kind,
                bytes,
                title_bytes: bytes,
                name: kind.name().into(),
                model: None,
                parts: vec![],
            })
            .collect();
        let gap = 4.;
        let map = [0., 0., 344., 324.];
        let area = (map[2] + gap) * (map[3] + gap);
        let tiles: Vec<_> = cells(&sample, map, gap).collect();
        assert_eq!(tiles.len(), sample.len());
        let mut owners = [0; 4];
        for (_, rect) in &tiles {
            let c = exterior(*rect, map);
            for (n, touch) in
                owners
                    .iter_mut()
                    .zip([c.top_left, c.top_right, c.bottom_left, c.bottom_right])
            {
                *n += usize::from(touch);
            }
        }
        assert_eq!(owners, [1; 4]);
        assert_eq!(
            exterior([10., 10., 20., 20.], map),
            gpui::Corners::default()
        );
        assert!(tiles.iter().any(|(_, r)| r[1] > 0.));
        for (i, (item, [x, y, w, h])) in tiles.iter().copied().enumerate() {
            assert!(((w + gap) * (h + gap) / area - item.bytes as f32 / 130.).abs() < 0.00001);
            assert!(x + w <= map[2] + 0.01 && y + h <= map[3] + 0.01);
            for &(_, [a, b, c, d]) in &tiles[..i] {
                assert!(
                    a + c + gap <= x + 0.01
                        || b + d + gap <= y + 0.01
                        || x + w + gap <= a + 0.01
                        || y + h + gap <= b + 0.01
                );
            }
        }
    }
}

/// The decision workload has no retained state between requests.
#[test]
fn decisions_do_not_own_session_memory() {
    assert_eq!(simulation::samples().allocation.parts["Decision"][3], 0.);
}
