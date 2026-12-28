//! Offline inventory, deletion and common States reader tests.
use super::*;
use eremite_core::view::status::{Place, SnapshotKind};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::os::unix::fs::{DirBuilderExt, symlink};
/// One independent folder per test, never a real state directory.
struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
impl Fixture {
    /// Create only a fresh private folder and a server-style lock.
    fn new(case: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("eremite-offline-{case}-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
        let dir = Self(path);
        File::create(dir.0.join("lock")).unwrap();
        fs::write(dir.0.join("1-0.rows"), [1, 2, 3]).unwrap();
        dir.index(1);
        dir
    }
    /// A one-position state, a shared row reference, and a private snapshot.
    fn index(&self, id: u64) {
        let mut bytes = vec![0u8; 180];
        bytes[..8].copy_from_slice(b"EREMITEI");
        bytes[8] = 2;
        bytes[48] = id as u8;
        bytes[80] = 1;
        bytes[96] = 1;
        bytes[104] = 1;
        bytes[108] = 1;
        bytes[116] = 1;
        bytes[120] = 3;
        bytes[128] = 1;
        bytes[144] = 1;
        bytes[160] = 2;
        bytes[168] = 1;
        bytes[176] = 32;
        let hash = Sha256::digest(&bytes[48..]);
        bytes[16..48].copy_from_slice(&hash);
        fs::write(self.0.join(format!("{id}-1-1.snap")), [0, 1]).unwrap();
        fs::write(self.0.join(format!("{id}.state")), bytes).unwrap();
    }
}

/// The same nonblocking flock is required for reading and for a subsequent deletion.
/// Token boundaries survive matches in the low bytes of different IDs.
#[test]
fn startup_prefix_tree_uses_complete_token_ids() {
    let dir = Fixture::new("tokens");
    for (id, tokens, kind) in [
        (1u64, [1i32, 2, 4], 1),
        (2, [1, 2, 260], 2),
        (3, [1, 3, 7], 0),
    ] {
        dir.index(id);
        let path = dir.0.join(format!("{id}.state"));
        let mut bytes = fs::read(&path).unwrap();
        bytes[48] = 1;
        bytes[96] = 3;
        bytes[116] = 3;
        bytes[148] = kind;
        bytes.truncate(176);
        bytes.extend(tokens.into_iter().flat_map(i32::to_le_bytes));
        let checksum = Sha256::digest(&bytes[48..]);
        bytes[16..48].copy_from_slice(&checksum);
        fs::write(path, bytes).unwrap();
    }
    let saved = Saved {
        entries: Locked::acquire(&dir.0).unwrap().inventory().unwrap(),
        ..Default::default()
    };
    let sessions = saved.sessions(0);
    assert_eq!(
        sessions
            .iter()
            .map(|s| s.shared_with_next)
            .collect::<Vec<_>>(),
        [2, 1, 0]
    );
    assert_eq!(sessions[0].snapshots[0].kind, SnapshotKind::GenerationEnd);
    assert_eq!(sessions[1].snapshots[0].kind, SnapshotKind::Branch);
    assert_eq!(sessions[2].snapshots[0].kind, SnapshotKind::PromptEnd);
    assert!(
        sessions
            .iter()
            .all(|s| s.place == Place::Ssd && s.snapshots[0].position == 1)
    );
    let (tree, _) = eremite_core::view::tree::build_session_tree(&sessions);
    assert_eq!(tree[0].end, 1);
    assert_eq!(tree[tree[0].children[0]].end, 2);
}

/// A short display fingerprint cannot identify a checkpoint.
#[test]
fn startup_separates_equal_short_fingerprints() {
    let dir = Fixture::new("fingerprint");
    dir.index(2);
    let path = dir.0.join("2.state");
    let mut bytes = fs::read(&path).unwrap();
    bytes[48] = 1;
    bytes[79] = 2;
    let hash = Sha256::digest(&bytes[48..]);
    bytes[16..48].copy_from_slice(&hash);
    fs::write(path, bytes).unwrap();
    let entries = Locked::acquire(&dir.0).unwrap().inventory().unwrap();
    assert_ne!(entries[0].identity, entries[1].identity);
}

/// Disk-only checkpoints must remain selectable without any active server models.
#[cfg(feature = "snapshots")]
#[test]
fn shared_states_cold_launch_uses_model_switcher() {
    let dir = Fixture::new("model-tabs");
    dir.index(2);
    let entries = Locked::acquire(&dir.0).unwrap().inventory().unwrap();
    crate::mock::preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.running = false;
            s.active.clear();
            s.saved.entries = entries;
            s.go(crate::SAVED);
            cx.notify()
        });
        crate::replay::mock_positions(cx);
        assert_eq!(view.read_with(cx, |s, _| s.tab_count()), 2);
        view.update(cx, |s, _| s.show_model(1));
        assert_eq!(
            view.read_with(cx, |s, _| (s.page, s.model)),
            (crate::SAVED, 1)
        );
    })
}

/// The same selected session must open the common transcript panel in both modes.
#[cfg(feature = "snapshots")]
#[test]
fn shared_states_reader_before_and_after_connection() {
    let dir = Fixture::new("reading");
    let entries = Locked::acquire(&dir.0).unwrap().inventory().unwrap();
    crate::mock::preview(|view, cx, _| {
        view.update(cx, |s, _| s.saved.entries = entries);
        for online in [true, false, true] {
            view.update(cx, |s, cx| {
                s.running = online;
                s.go(if online { crate::MODELS } else { crate::SAVED });
                s.session = 0;
                s.canvas.reader_open = true;
                cx.notify();
            });
            let marks = crate::replay::mock_positions(cx);
            assert!(
                marks.iter().any(|p| p.0 == "reader-divider"),
                "reader missing when online={online}"
            );
        }
    })
}

/// A fresh process can decode a legacy state using an explicit installed tokenizer.
#[cfg(feature = "snapshots")]
#[test]
fn shared_states_cold_reader_matches_live_text() {
    let dir = Fixture::new("offline-text");
    let model = dir.0.join("checkpoint");
    fs::create_dir(&model).unwrap();
    fs::write(
        model.join("tokenizer.json"),
        serde_json::json!({
            "model":{"vocab":{"Read":32,"Ġit":33}},
            "added_tokens":[{"id":34,"content":"<｜User｜>"}]
        })
        .to_string(),
    )
    .unwrap();
    let path = dir.0.join("1.state");
    let mut index = fs::read(&path).unwrap();
    index[96] = 3;
    index[116] = 3;
    index.truncate(176);
    index.extend([34i32, 32, 33].into_iter().flat_map(i32::to_le_bytes));
    let checksum = Sha256::digest(&index[48..]);
    index[16..48].copy_from_slice(&checksum);
    fs::write(&path, &index).unwrap();
    let entries = Locked::acquire(&dir.0).unwrap().inventory().unwrap();
    crate::mock::preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.saved.folder = Some(dir.0.clone());
            s.saved.entries = entries;
            s.library.entries[1].dir = model.to_string_lossy().into_owned();
            s.running = false;
            s.active.clear();
            s.go(crate::SAVED);
            s.canvas.reader_open = true;
            s.load_saved_text(cx);
            assert!(!s.session_data.ready);
            s.choose_tokenizer(1, cx);
        });
        cx.run_until_parked();
        crate::replay::mock_positions(cx);
        view.update(cx, |s, cx| {
            assert!(s.session_data.ready);
            let live = eremite_core::decoding::transcript(
                1,
                0,
                &[34, 32, 33],
                |id| match id {
                    34 => ("<｜User｜>".as_bytes(), true),
                    32 => (b"Read", false),
                    _ => (b" it", false),
                },
                eremite_core::decoding::deepseek_role,
            );
            assert_eq!(
                s.reader.copy(true, true),
                Some(live.write_raw_text().as_str())
            );
            assert!(s.reader.copy(false, true).unwrap().contains("Read it"));
            s.find_text.update(cx, |q, cx| q.set("it", cx));
            s.find_next(cx);
            s.copy_session(false, cx);
            assert_eq!(s.replay_copy.as_deref(), Some("it"));
        });
    });
    assert_eq!(fs::read(path).unwrap(), index);
}

/// A named index finds its decoder from the installed inventory on a cold start.
#[cfg(feature = "snapshots")]
#[test]
fn shared_states_verified_tokenizer_is_required() {
    use eremite_core::saved as index;
    let dir = Fixture::new("named");
    let model = dir.0.join("model");
    fs::create_dir(&model).unwrap();
    let json = model.join("tokenizer.json");
    fs::write(&json, r#"{"model":{"vocab":{"original":32}}}"#).unwrap();
    let path = dir.0.join("1.state");
    let (_, state) = index::decode_index(&fs::read(&path).unwrap()).unwrap();
    let profile = index::Profile {
        model: "Test chat".into(),
        tag: "work".into(),
        checkpoint: model.display().to_string(),
        token_map: Vocabulary::open(&model).unwrap().mapping(),
        ..Default::default()
    };
    fs::write(&path, index::encode_index(&profile, &state)).unwrap();
    let entries = Locked::acquire(&dir.0).unwrap().inventory().unwrap();
    crate::mock::preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.saved.folder = Some(dir.0.clone());
            s.saved.entries = entries;
            s.library.entries[1].dir = model.display().to_string();
            s.running = false;
            s.go(crate::SAVED);
            s.canvas.reader_open = true;
            assert_eq!(s.saved.label(0), "Test chat (work)");
            s.load_saved_text(cx);
        });
        cx.run_until_parked();
        crate::replay::mock_positions(cx);
        assert!(view.read_with(cx, |s, _| s.reader.copy(true, true) == Some("original")));
        fs::write(&json, r#"{"model":{"vocab":{"other":32}}}"#).unwrap();
        view.update(cx, |s, cx| {
            s.invalidate_session();
            s.load_saved_text(cx);
        });
        cx.run_until_parked();
        crate::replay::mock_positions(cx);
        assert!(view.read_with(cx, |s, _| !s.session_data.ready
            && s.reader.copy(true, true).is_none()));
    });
}
/// An old index with no context limit must never report a full cache.
#[cfg(feature = "snapshots")]
#[test]
fn shared_states_legacy_has_no_invented_progress() {
    let dir = Fixture::new("capacity");
    let entries = Locked::acquire(&dir.0).unwrap().inventory().unwrap();
    crate::mock::preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.saved.entries = entries;
            s.running = false;
            s.go(crate::SAVED);
            s.canvas.reader_open = true;
            cx.notify()
        });
        assert!(
            !crate::replay::mock_positions(cx)
                .iter()
                .any(|v| v.0 == "context-meter")
        );
    });
}

/// Stable disk IDs match the same leaf despite a new runtime session number.
#[cfg(feature = "snapshots")]
#[test]
fn shared_states_survive_reconnection() {
    use eremite_app::feed::{Failure, Reading};
    let dir = Fixture::new("reconnect");
    let entries = Locked::acquire(&dir.0).unwrap().inventory().unwrap();
    crate::mock::preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.running = false;
            s.live = Some(crate::live::Live::unconnected(
                Default::default(),
                Default::default(),
            ));
            s.live.as_mut().unwrap().run = eremite_app::server_run::ServerRun::Stopped;
            s.active.clear();
            s.forms.loaded = Some(serde_json::Map::from_iter([("state_dir".into(), serde_json::json!(dir.0))]));
            s.saved.folder = Some(dir.0.clone());
            s.saved.entries = entries;
            s.go(crate::SAVED);
            s.canvas.reader_open = true;
            let status = serde_json::from_value(serde_json::json!({
                "models":[{"id":"mock-model","kind":"chat","folder":"example/model-0",
                "status":{"state_disk":{"dir":dir.0},"sessions":[{"session":42,"saved_id":1,"place":"ssd","tokens":1}]}}]
            }))
            .unwrap();
            s.receive(Reading::Status { at: 1., status }, cx);
            assert_eq!(
                (s.page, s.session, s.canvas.reader_open),
                (crate::MODELS, 0, true)
            );
            s.receive(
                Reading::Unreachable(Failure {
                    reason: "disconnected".into(),
                    refused: true,
                }),
                cx,
            );
            assert!(s.saved.busy);
        });
        cx.run_until_parked();
        view.read_with(cx, |s, _| {
            assert_eq!(
                (s.page, s.session, s.canvas.reader_open),
                (crate::SAVED, 0, true)
            );
            assert_eq!(s.selected_disk(), Some(1));
        })
    })
}

/// Even without a connection the state viewer uses the zoomable plot.
#[cfg(feature = "snapshots")]
#[test]
fn startup_uses_the_same_state_canvas() {
    let dir = Fixture::new("canvas");
    dir.index(2);
    let entries = Locked::acquire(&dir.0).unwrap().inventory().unwrap();
    crate::mock::preview(|view, cx, f| {
        let f = f.for_page(crate::SAVED);
        view.update(cx, |s, cx| {
            s.running = false;
            s.active.clear();
            s.saved.entries = entries;
            s.go(crate::SAVED);
            cx.notify();
        });
        let marks = crate::replay::mock_positions(cx);
        assert!(
            marks.iter().any(|m| m.0 == "tree-origin"),
            "offline page has no canvas"
        );
        use gpui::{MouseButton, point, px};
        let m = ui();
        let refresh = |cx: &mut gpui::VisualTestContext| crate::replay::mock_positions(cx);
        let (_, [x, y]) = marks
            .iter()
            .find(|v| v.0 == "tree-origin")
            .copied()
            .unwrap();
        let pt = |a, b| point(px(a), px(b));
        let center = (f.y + f.h + y) / 2.;
        cx.simulate_click(pt(x + m.margin + m.gap, center), Default::default());
        let marks = refresh(cx);
        assert!(view.read_with(cx, |s, _| s.canvas.reader_open));
        let footer = marks.iter().find(|v| v.0 == "reader-divider").unwrap().1[1];
        let bottom = f.y + f.h - m.margin - m.control;
        assert!(
            (bottom - footer - m.margin).abs() < 0.01,
            "gap above action is {}",
            bottom - footer
        );
        let split = view.read_with(cx, |s, _| s.widths.split(f.w));
        let from = pt(f.x + split + m.margin / 2., center);
        let to = pt(f.x + split + m.margin * 2., center);
        cx.simulate_mouse_down(from, MouseButton::Left, Default::default());
        cx.simulate_mouse_move(to, MouseButton::Left, Default::default());
        cx.simulate_mouse_up(to, MouseButton::Left, Default::default());
        refresh(cx);
        assert!(view.read_with(cx, |s, _| s.widths.split(f.w) > split));
        cx.simulate_keystrokes("=");
        refresh(cx);
        assert!(view.read_with(cx, |s, _| s.canvas.camera.zoom > 1.));
        cx.simulate_click(
            pt(
                f.x + f.w - m.margin - m.wide_action() / 2.,
                bottom + m.control / 2.,
            ),
            Default::default(),
        );
        refresh(cx);
        assert!(view.read_with(cx, |s, _| s.saved.armed.is_some()));
        cx.simulate_keystrokes("escape");
        refresh(cx);
        assert!(view.read_with(cx, |s, _| s.saved.armed.is_none() && s.canvas.reader_open));
        cx.simulate_click(
            pt(f.x + m.model_label() + m.control / 2., f.y + m.control / 2.),
            Default::default(),
        );
        refresh(cx);
        view.read_with(cx, |s, _| {
            assert_eq!(s.model, 1);
            assert!(!s.canvas.reader_open && !s.experts);
            assert_eq!(s.canvas.camera.zoom, 1.);
            assert!(s.replay_copy.as_ref().unwrap().is_empty());
        });
    })
}

#[test]
fn a_held_lock_or_missing_lock_blocks_access() {
    let dir = Fixture::new("lock");
    let lock = File::open(dir.0.join("lock")).unwrap();
    lock.try_lock().unwrap();
    assert!(Locked::acquire(&dir.0).is_err());
    drop(lock);
    assert_eq!(
        Locked::acquire(&dir.0).unwrap().inventory().unwrap().len(),
        1
    );
    fs::remove_file(dir.0.join("lock")).unwrap();
    assert!(Locked::acquire(&dir.0).is_err());
    assert!(!dir.0.join("lock").exists());
}
/// A changed selection, Escape or pending operation requires another confirmation.
#[test]
fn removal_requires_two_clicks_on_the_same_current_item() {
    let dir = Fixture::new("confirm");
    dir.index(2);
    let entries = Locked::acquire(&dir.0).unwrap().inventory().unwrap();
    let mut page = Saved {
        entries,
        ..Default::default()
    };
    assert!(page.confirm(1).is_none());
    assert!(page.confirm(2).is_none());
    assert!(page.cancel_armed());
    assert!(page.confirm(2).is_none());
    assert_eq!(page.confirm(2).unwrap().id, 2);
    page.busy = true;
    assert!(page.confirm(1).is_none() && page.confirm(1).is_none());
}
/// Only the last reference can reclaim the prefix.
#[test]
fn shared_data_outlives_its_original_index() {
    let dir = Fixture::new("branch");
    dir.index(2);
    let locked = Locked::acquire(&dir.0).unwrap();
    let entries = locked.inventory().unwrap();
    let original = &entries[1];
    assert_eq!(original.shared.len(), 1);
    assert_eq!(original.exclusive(), 182);
    locked.remove(original).unwrap();
    assert!(!dir.0.join("1.state").exists());
    assert!(!dir.0.join("1-1-1.snap").exists());
    assert!(dir.0.join("1-0.rows").exists());
    let rest = locked.inventory().unwrap();
    assert_eq!(rest[0].exclusive(), 185);
    locked.remove(&rest[0]).unwrap();
    assert!(!dir.0.join("1-0.rows").exists());
    assert!(dir.0.join("lock").exists());
}
/// A new dependent, unknown index or truncated file invalidates a confirmation.
#[test]
fn rescan_is_mandatory_before_any_removal() {
    let dir = Fixture::new("invalid");
    let stale = Locked::acquire(&dir.0)
        .unwrap()
        .inventory()
        .unwrap()
        .pop()
        .unwrap();
    dir.index(2);
    let locked = Locked::acquire(&dir.0).unwrap();
    assert!(locked.remove(&stale).is_err());
    let current = locked.inventory().unwrap().pop().unwrap();
    let path = dir.0.join("2.state");
    let original = fs::read(&path).unwrap();
    for offset in [0, 8, 16, 96, 112, 176] {
        let mut data = original.clone();
        data[offset] ^= 1;
        fs::write(&path, &data).unwrap();
        assert!(locked.remove(&current).is_err());
        assert_eq!(fs::read(&path).unwrap(), data);
        assert!(dir.0.join("1.state").exists());
    }
    fs::write(&path, original).unwrap();
    fs::write(dir.0.join("1-0.rows"), [1]).unwrap();
    assert!(locked.remove(&current).is_err());
    assert!(dir.0.join("1.state").exists());
}
/// A symlink must not redirect the planner or cause an outside file to be removed.
#[test]
fn links_and_file_replacements_require_a_new_inventory() {
    let dir = Fixture::new("links");
    let lock = Locked::acquire(&dir.0).unwrap();
    let old = lock.inventory().unwrap().pop().unwrap();
    let part = dir.0.join("1-0.rows");
    let kept = dir.0.join("protected");
    fs::rename(&part, &kept).unwrap();
    symlink(&kept, &part).unwrap();
    assert!(lock.remove(&old).is_err());
    fs::remove_file(&part).unwrap();
    fs::copy(&kept, &part).unwrap();
    assert!(lock.remove(&old).is_err());
    assert_eq!(fs::read(kept).unwrap(), [1, 2, 3]);
    assert!(dir.0.join("1.state").exists());
}

#[cfg(feature = "snapshots")]
mod disk;
