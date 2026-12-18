//! The memory map: the Mac's installed memory as tiles, each as large as its
//! bytes. Each model is a tile with its weights, experts, workspace and states
//! inside it. Beside the models are the server's other memory, the guard pool,
//! other programs, the file cache from before the server started, which it
//! leaves to the system, the reclaimable file cache above it, which counts as
//! available, the reserve and the free memory.

use crate::view::status::ModelStatus;

/// The bytes of one GiB.
const GIB: f64 = (1u64 << 30) as f64;

/// What a tile of the memory map holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileKind {
    /// A model, with its parts inside its tile.
    Model,
    /// A model's dense weights.
    Weights,
    /// A model's expert cache.
    Experts,
    /// A model's working buffers.
    Workspace,
    /// A model's states and their snapshots.
    States,
    /// The server's memory that no model counts.
    OtherServer,
    /// The memory that the platform's releasable guard pool holds.
    GuardPool,
    /// The memory in use by other programs and the system.
    OtherPrograms,
    /// The file cache from before the server started, which the server
    /// leaves to the system: the smallest file cache read since the start.
    FileCache,
    /// The file cache above that, which counts as available.
    ReclaimableFileCache,
    /// The part of the free memory kept for other programs.
    Reserve,
    /// The rest of the free memory.
    Free,
}

impl TileKind {
    /// The kinds of a model's parts, in the order of its tile.
    pub const PARTS: [TileKind; 4] = [
        TileKind::Weights,
        TileKind::Experts,
        TileKind::Workspace,
        TileKind::States,
    ];

    /// Returns the kind's name, as the map's key shows it.
    pub fn name(self) -> &'static str {
        match self {
            TileKind::Model => "model",
            TileKind::Weights => "weights",
            TileKind::Experts => "experts",
            TileKind::Workspace => "workspace",
            TileKind::States => "states",
            TileKind::OtherServer => "other server memory",
            TileKind::GuardPool => "guard pool",
            TileKind::OtherPrograms => "other programs",
            TileKind::FileCache => "file cache",
            TileKind::ReclaimableFileCache => "reclaimable file cache",
            TileKind::Reserve => "reserve",
            TileKind::Free => "free",
        }
    }
}

/// A tile of the memory map. A model's tile holds its parts.
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryTile {
    /// The model's name, or the kind's name for another tile.
    pub name: String,
    /// What the tile holds.
    pub kind: TileKind,
    /// Its bytes.
    pub bytes: u64,
    /// The bytes that a model's title names: its memory without its states.
    pub title_bytes: u64,
    /// The parts of a model's tile, without the empty ones. Empty for another
    /// tile.
    pub parts: Vec<MemoryTile>,
    /// The model's index in the status's model memory, for a model's tile.
    pub model: Option<usize>,
}

impl MemoryTile {
    /// Returns a tile of `kind` without parts.
    fn new_part(kind: TileKind, bytes: u64) -> MemoryTile {
        MemoryTile {
            name: kind.name().into(),
            kind,
            bytes,
            title_bytes: bytes,
            parts: Vec::new(),
            model: None,
        }
    }
}

/// Formats `bytes` in GiB, as a tile's label shows them: with two decimals
/// under 1 GiB, else with one.
pub fn format_tile_gib(bytes: u64) -> String {
    let gib = bytes as f64 / GIB;
    if gib < 1.0 {
        format!("{gib:.2} GiB")
    } else {
        format!("{gib:.1} GiB")
    }
}

/// Lists the tiles of the memory map from a model's status: first each model
/// that holds memory, with its parts, then the rest of the installed memory.
/// The rest has every kind, even an empty one, so that a key can name it. The
/// guard pool is there only while it holds memory.
pub fn list_memory_tiles(status: &ModelStatus) -> Vec<MemoryTile> {
    let memory = &status.engine_counters.memory;
    let mut tiles = Vec::new();
    let mut tracked = 0u64;
    for (index, model) in status.model_memory.iter().enumerate() {
        let bytes = [model.weights, model.experts, model.workspace, model.states];
        let held: u64 = bytes.iter().sum();
        if held == 0 {
            continue;
        }
        tracked += held;
        let parts = TileKind::PARTS
            .into_iter()
            .zip(bytes)
            .filter(|&(_, part_bytes)| part_bytes > 0)
            .map(|(kind, part_bytes)| MemoryTile::new_part(kind, part_bytes))
            .collect();
        tiles.push(MemoryTile {
            name: model.model.clone(),
            kind: TileKind::Model,
            bytes: held,
            title_bytes: held - model.states,
            parts,
            model: Some(index),
        });
    }
    // In use without the file cache: this server, other programs and the
    // system. Of the free memory, the reserve's share shows apart.
    let in_use = memory
        .total
        .saturating_sub(memory.free.saturating_add(memory.file));
    let model_and_guard = tracked.saturating_add(memory.occupied);
    let others = in_use.saturating_sub(memory.footprint.max(model_and_guard));
    let reserve = memory.free.min((status.reserve_gib * GIB) as u64);
    let kept_file_cache = memory.file_kept.min(memory.file);
    let other_server = memory.footprint.saturating_sub(model_and_guard);
    let mut rest = vec![
        (TileKind::OtherServer, other_server),
        (TileKind::OtherPrograms, others),
        (TileKind::FileCache, kept_file_cache),
        (
            TileKind::ReclaimableFileCache,
            memory.file - kept_file_cache,
        ),
        (TileKind::Reserve, reserve),
        (TileKind::Free, memory.free - reserve),
    ];
    if memory.occupied > 0 {
        rest.insert(1, (TileKind::GuardPool, memory.occupied));
    }
    for (kind, bytes) in rest {
        tiles.push(MemoryTile::new_part(kind, bytes));
    }
    tiles
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes of `gib` GiB.
    fn bytes(gib: f64) -> u64 {
        (gib * GIB) as u64
    }

    /// The process footprint may trail the model and guard counters.
    #[test]
    fn metrics_guard_is_not_counted_as_other_programs() {
        let mut status = ModelStatus::default();
        status.model_memory.push(crate::view::status::ModelMemory {
            weights: bytes(40.0),
            ..Default::default()
        });
        let memory = &mut status.engine_counters.memory;
        memory.total = bytes(128.0);
        memory.free = bytes(20.0);
        memory.file = bytes(10.0);
        memory.footprint = bytes(42.0);
        memory.occupied = bytes(4.0);
        let tiles = list_memory_tiles(&status);
        assert_eq!(tiles.iter().map(|t| t.bytes).sum::<u64>(), bytes(128.0));
    }

    #[test]
    fn the_tiles_hold_the_models_and_the_rest() {
        let json = format!(
            r#"{{
            "reserve_gib": 10.0,
            "model_memory": [
                {{"model": "deepseek-v4.1-flash", "weights": {}, "experts": {},
                  "workspace": {}, "states": 0}},
                {{"model": "unloaded", "weights": 0, "experts": 0,
                  "workspace": 0, "states": 0}},
                {{"model": "qwen3.8-27b", "weights": {}, "experts": 0,
                  "workspace": {}, "states": {}}}],
            "engine_counters": {{"memory": {{"total": {}, "free": {}, "file": {},
                "file_kept": {}, "footprint": {}, "occupied": {}}}}}
            }}"#,
            bytes(7.2),
            bytes(44.1),
            bytes(0.06),
            bytes(15.2),
            bytes(0.4),
            bytes(1.4),
            bytes(128.0),
            bytes(11.1),
            bytes(30.0),
            bytes(15.0),
            bytes(69.2),
            bytes(0.5),
        );
        let status: ModelStatus = serde_json::from_str(&json).expect("the worker's form");
        let tiles = list_memory_tiles(&status);
        let names: Vec<&str> = tiles.iter().map(|tile| tile.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "deepseek-v4.1-flash",
                "qwen3.8-27b",
                "other server memory",
                "guard pool",
                "other programs",
                "file cache",
                "reclaimable file cache",
                "reserve",
                "free"
            ]
        );
        // the model without memory is skipped, but the index stays its own
        assert_eq!(tiles[1].model, Some(2));
        let deepseek = &tiles[0];
        let kinds: Vec<TileKind> = deepseek.parts.iter().map(|part| part.kind).collect();
        assert_eq!(
            kinds,
            [TileKind::Weights, TileKind::Experts, TileKind::Workspace]
        );
        let qwen = &tiles[1];
        assert_eq!(qwen.bytes, bytes(15.2) + bytes(0.4) + bytes(1.4));
        assert_eq!(qwen.title_bytes, bytes(15.2) + bytes(0.4));
        let tracked = deepseek.bytes + qwen.bytes;
        let find = |kind: TileKind| {
            tiles
                .iter()
                .find(|tile| tile.kind == kind)
                .map(|tile| tile.bytes)
        };
        let in_use = bytes(128.0) - bytes(11.1) - bytes(30.0);
        assert_eq!(
            find(TileKind::OtherServer),
            Some(bytes(69.2) - tracked - bytes(0.5))
        );
        assert_eq!(find(TileKind::OtherPrograms), Some(in_use - bytes(69.2)));
        assert_eq!(find(TileKind::FileCache), Some(bytes(15.0)));
        assert_eq!(
            find(TileKind::ReclaimableFileCache),
            Some(bytes(30.0) - bytes(15.0))
        );
        assert_eq!(find(TileKind::Reserve), Some(bytes(10.0)));
        assert_eq!(find(TileKind::Free), Some(bytes(11.1) - bytes(10.0)));
    }

    #[test]
    fn a_tiles_size_has_two_decimals_under_one_gib() {
        assert_eq!(format_tile_gib(bytes(0.33)), "0.33 GiB");
        assert_eq!(format_tile_gib(bytes(15.2)), "15.2 GiB");
    }
}
