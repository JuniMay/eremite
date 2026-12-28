//! Window-state regressions with a fake platform, fake transport and in-memory inventory.
use super::*;

const DECISION: &str = "vendor/decision";

/// A configured but currently stopped decision model.
fn library() -> Library {
    Library {
        index: Default::default(),
        folders: vec![PathBuf::from("synthetic")],
        root: PathBuf::from("synthetic"),
        entries: vec![library::Model {
            name: "Decision".into(),
            dir: DECISION.into(),
            kind: "Decision".into(),
            model_type: Some("lfm3_vl".into()),
            supported: true,
            drafts: 0,
            state: Presence::Present,
            parts: Vec::new(),
            bytes: 0,
            entry: serde_json::json!({}),
        }],
        error: None,
    }
}

/// Run a change in GPUI's test window without a native application or a feed.
fn offline(run: impl FnOnce(&mut Desktop, &mut Window, &mut Context<Desktop>)) {
    let mut cx = gpui::TestAppContext::single();
    cx.skip_drawing();
    let window = cx.add_window(|w, cx| Desktop::new(library(), true, w, cx));
    window
        .update(&mut cx, |s, w, cx| {
            s.running = false;
            s.active.clear();
            s.forms
                .values
                .insert(format!("models/{DECISION}/serve"), "on".into());
            s.forms
                .values
                .insert(format!("models/{DECISION}/id"), "local-rank".into());
            run(s, w, cx)
        })
        .unwrap();
}

/// Sidebar and keyboard commands use the same destination check.
#[test]
fn stopped_navigation_rejects_activity_pages() {
    offline(|s, _, _| {
        for from in [0, 4, SETTINGS] {
            s.go(from);
            for live in 1..=3 {
                s.go(live);
                assert_eq!(s.page, from);
            }
        }
    })
}

/// The decision picker follows next-launch settings, including a changed ID.
#[test]
fn stopped_ranker_can_choose_configured_model() {
    offline(|s, _, _| {
        s.rank_with(Some(0));
        assert_eq!(s.forms.get("tools/search_ranking_model", ""), "local-rank");
        assert_eq!(s.ranking_selection(), Some(0));
        s.forms
            .values
            .insert(format!("models/{DECISION}/serve"), "off".into());
        assert_eq!(s.ranking_selection(), None);
    })
}

/// A long form and a long model list each own their scrolling region.
#[test]
fn model_columns_fit_the_page_and_scroll_locally() {
    offline(|s, w, cx| {
        for i in 1..22 {
            let mut entry = s.library.entries[0].clone();
            entry.dir = format!("vendor/decision-{i}");
            s.library.entries.push(entry);
        }
        s.go(6);
        s.paint.begin(s.d);
        s.motion.begin(s.d, Instant::now());
        let available = w.viewport_size().height.as_f32() - ui().nav_top - ui().margin;
        let (_, height) = s.catalog(680., available, w, cx);
        assert!(s.inventory.scroll.max > 0.);
        assert!(
            height <= w.viewport_size().height.as_f32() - ui().nav_top - ui().margin,
            "page-wide content height {height}"
        );
    });
}

/// Stopping on a live page cannot leave stale detail controls active.
#[test]
fn stop_goes_back_to_startup() {
    offline(|s, _, cx| {
        s.running = true;
        s.go(3);
        s.canvas.reader_open = true;
        s.power(cx);
        s.power(cx);
        assert!(!s.running);
        assert_eq!(s.page, 0);
        assert!(!s.canvas.reader_open);
    })
}

/// Local settings must agree with the server's family-level key lists before first launch.
#[test]
fn offline_settings_match_supported_model_families() {
    offline(|s, _, _| {
        for (family, kind, expected) in [
            ("lfm3_vl", "Decision", vec![]),
            (
                "nemo_speechlm",
                "Audio",
                vec![
                    "snapshot_interval",
                    "max_cached_states",
                    "lookup",
                    "state_tag",
                ],
            ),
            (
                "qwen4_moe",
                "Chat",
                vec![
                    "snapshot_interval",
                    "max_cached_states",
                    "lookup",
                    "state_tag",
                    "fp8_kv",
                ],
            ),
            (
                "deepseek_v41",
                "Chat",
                vec![
                    "snapshot_interval",
                    "max_cached_states",
                    "lookup",
                    "state_tag",
                    "experts",
                    "ced",
                ],
            ),
            ("minimax_h3_image", "Image", vec!["default_size", "dit"]),
            (
                "minimax_h3_video",
                "Video",
                vec!["dit", "steps", "lora", "shift_video"],
            ),
        ] {
            let m = &mut s.library.entries[0];
            m.kind = kind.into();
            m.model_type = Some(family.into());
            for row in settings::rows().iter().filter(|r| {
                matches!(
                    r[3].as_str(),
                    "snapshot_interval"
                        | "max_cached_states"
                        | "lookup"
                        | "state_tag"
                        | "fp8_kv"
                        | "experts"
                        | "ced"
                        | "default_size"
                        | "dit"
                        | "steps"
                        | "lora"
                        | "shift_video"
                ) && r[0] != "server"
            }) {
                assert_eq!(
                    s.visible(MODEL_FORM, s.configured, &row[0], &row[3]),
                    expected.contains(&row[3].as_str()),
                    "{kind} {}",
                    row[3]
                );
            }
        }
    });
}
/// A newly selected source extends the inventory without redirecting downloads.
#[test]
fn folder_selection_does_not_replace_the_destination() {
    offline(|s, _, cx| {
        let original = s.library.root.clone();
        s.chooser.answer = Some(Ok(Some("extras".into())));
        s.choose_path(paths::Target::Library, cx);
        assert_eq!(s.library.root, original);
    });
}

/// Force an in-memory frame with no native window or server.
fn frame(cx: &mut gpui::VisualTestContext) {
    cx.update(|win, cx| {
        win.refresh();
        win.draw(cx).clear(cx);
    });
}
/// Exercise the actual event targets, including wheel propagation and keyboard shortcuts.
#[test]
fn mock_window_routes_pointer_and_keyboard_events() {
    let mut platform = gpui::TestAppContext::single();
    let (view, cx) = platform.add_window_view(|win, cx| {
        let mut lib = library();
        let mut model = lib.entries[0].clone();
        model.kind = "Chat".into();
        model.drafts = 5;
        model.model_type = Some("deepseek_v41".into());
        for i in 0..25 {
            let name = format!("Flash-{i}");
            model.name = name.clone();
            model.dir = name;
            lib.entries.push(model.clone());
        }
        let mut s = Desktop::new(lib, true, win, cx);
        s.d.reduced = true;
        s.running = false;
        s
    });
    let [w, h] = data().window;
    let f = Frame::new(w, h, false);
    cx.simulate_resize(size(px(w), px(h)));
    frame(cx);
    cx.simulate_keystrokes("cmd-3");
    assert_eq!(view.read_with(cx, |s, _| s.page), 0);
    let [x, y, side, _] = f.footer()[0];
    cx.simulate_click(
        point(px(x + side / 2.), px(y + side / 2.)),
        Default::default(),
    );
    frame(cx);
    assert!(view.read_with(cx, |s, _| s.settings_open && s.page == 0));
    cx.simulate_keystrokes("cmd-5");
    frame(cx);
    assert_eq!(view.read_with(cx, |s, _| s.page), 4);
    view.update(cx, |s, cx| {
        s.choose_entry(1);
        s.go(6);
        cx.notify()
    });
    frame(cx);
    let wheel = |x: f32| ScrollEvent {
        position: point(px(f.x + x), px(f.y + f.h / 2.)),
        delta: gpui::ScrollDelta::Pixels(point(px(0.), px(-90.))),
        ..Default::default()
    };
    cx.simulate_event(wheel(f.w * 0.75));
    frame(cx);
    view.read_with(cx, |s, _| {
        assert_eq!(s.scroll.position(), 0.);
        assert_eq!(s.inventory.scroll.position(), 0.);
        assert!(s.model_form.scroll.position() > 0.);
    });
    let prior = view.read_with(cx, |s, _| s.model_form.scroll.position());
    cx.simulate_event(wheel(f.w * 0.1));
    frame(cx);
    view.read_with(cx, |s, _| {
        assert_eq!(s.model_form.scroll.position(), prior);
        assert!(s.inventory.scroll.position() > 0.);
    });
    let from = point(px(f.side), px(h / 2.));
    let to = point(px(ui().control), from.y);
    cx.simulate_mouse_down(from, MouseButton::Left, Default::default());
    cx.simulate_mouse_move(to, MouseButton::Left, Default::default());
    cx.simulate_mouse_up(to, MouseButton::Left, Default::default());
    frame(cx);
    assert!(view.read_with(cx, |s, _| s.collapsed == Some(true)
        && s.widths.dragging.is_none()));
}

/// Run each main view with an in-memory window, real paint callbacks and a fake clipboard.
#[test]
fn mock_reader_drag_copy_and_geometry_across_sizes() {
    for [w, h] in [data().window, data().compact, data().minimum] {
        let mut platform = gpui::TestAppContext::single();
        let (view, cx) = platform.add_window_view(|win, cx| {
            let mut lib = library();
            let chat = &mut lib.entries[0];
            chat.kind = "Chat".into();
            chat.model_type = Some("deepseek_v41".into());
            chat.drafts = 5;
            let mut s = Desktop::new(lib, true, win, cx);
            s.active = vec![0];
            s.d.reduced = true;
            s
        });
        cx.simulate_resize(size(px(w), px(h)));
        let f = Frame::new(w, h, false);
        for dark in [false, true] {
            view.update(cx, |s, cx| {
                s.d.backdrop = usize::from(dark);
                cx.notify()
            });
            for page in [0, 1, 2, 4, SETTINGS, 6, 7, 8, 3] {
                view.update(cx, |s, cx| {
                    s.go(page);
                    cx.notify()
                });
                let marks = replay::mock_positions(cx);
                if page == SETTINGS {
                    let at = |name| marks.iter().find(|p| p.0 == name).unwrap().1;
                    let [right, bottom] = at("card-end");
                    let [x, y] = at("editor-end");
                    assert_eq!([right - x, bottom - y], [ui().margin; 2]);
                }
            }
            view.update(cx, |s, cx| {
                s.canvas.reader_open = true;
                s.session = 0;
                cx.notify()
            });
            frame(cx);
            let split = view.read_with(cx, |s, _| s.widths.split(f.w));
            let from = point(px(f.x + split + ui().margin / 2.), px(f.y + f.h * 0.5));
            let to = point(from.x + px(24.), from.y);
            cx.simulate_mouse_down(from, MouseButton::Left, Default::default());
            cx.simulate_mouse_move(to, MouseButton::Left, Default::default());
            cx.simulate_mouse_up(to, MouseButton::Left, Default::default());
            frame(cx);
            view.read_with(cx, |s, _| {
                assert!(s.widths.tree.is_some());
                assert!(s.widths.split(f.w) > split);
                assert!(s.widths.dragging.is_none());
            });
            for raw in [false, true] {
                view.update(cx, |s, cx| {
                    s.raw = raw;
                    cx.notify()
                });
                frame(cx);
                cx.simulate_keystrokes("cmd-a cmd-c");
                view.read_with(cx, |s, _| {
                    let copy = s.replay_copy.as_deref().unwrap();
                    assert!(copy.len() > 100);
                    assert_eq!(copy.contains("<|im_end|>"), raw);
                    assert_eq!(s.reader.copy(raw, true), Some(copy));
                });
            }
            cx.simulate_keystrokes("escape");
            frame(cx);
            assert!(!view.read_with(cx, |s, _| s.canvas.reader_open));
            view.update(cx, |s, cx| {
                s.experts = true;
                cx.notify()
            });
            frame(cx);
            view.update(cx, |s, cx| {
                s.experts = false;
                s.widths.tree = None;
                cx.notify()
            });
        }
    }
}

/// Compare the visible control contours, excluding the larger pointer hit targets.
#[test]
fn painted_action_insets_and_terminal_row_match() {
    let mut platform = gpui::TestAppContext::single();
    let (view, cx) = platform.add_window_view(|w, cx| {
        let mut lib = library();
        let mut model = lib.entries[0].clone();
        model.state = Presence::Partial;
        model.parts = vec![library::Bundle {
            experts: None,
            download: Some(("Test".into(), "test".into())),
            name: "Checkpoint".into(),
            state: Presence::Partial,
            bytes: 1,
            missing: vec!["missing".into()],
            sources: vec!["Test/Example".into()],
        }];
        lib.entries.clear();
        for i in 0..32 {
            model.dir = format!("scratch/{i}");
            lib.entries.push(model.clone());
        }
        let mut s = Desktop::new(lib, true, w, cx);
        s.running = false;
        s.d.reduced = true;
        s
    });
    for [w, h] in [data().compact, data().window] {
        cx.simulate_resize(size(px(w), px(h)));
        view.update(cx, |s, cx| {
            s.go(0);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let at = |name| marks.iter().find(|p| p.0 == name).unwrap().1;
        assert_eq!(
            at("startup-action")[0] - at("startup-card")[0],
            at("startup-end")[1] - at("startup-action-end")[1]
        );
        view.update(cx, |s, cx| {
            s.go(4);
            cx.notify()
        });
        frame(cx);
        view.update(cx, |s, cx| {
            s.inventory.scroll.bump(1e5, true, s.d);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let last = |name| marks.iter().rev().find(|p| p.0 == name).unwrap().1;
        let trailing = |outer, inner| {
            [
                last(outer)[0] - last(inner)[0],
                last(outer)[1] - last(inner)[1],
            ]
        };
        let clearances = [
            trailing("library-end", "hover-end"),
            trailing("part-end", "part-action-end"),
        ];
        assert_eq!(clearances, [[ui().margin; 2]; 2]);
    }
}

/// A model key with the same name as a server key must only create one editor.
#[test]
fn status_keys_do_not_duplicate_server_rows() {
    offline(|s, _, _| {
        let mut feed = live::Live::unconnected("fixture".into(), "unused".into());
        feed.monitor
            .status
            .models
            .push(eremite_app::feed::ServedModel {
                id: "fixed".into(),
                settings: vec![
                    "memory".into(),
                    "id".into(),
                    "ctx".into(),
                    "idle_unload".into(),
                ],
                ..Default::default()
            });
        s.live = Some(feed);
        s.running = true;
        s.active = vec![0];
        let visible = settings::rows()
            .iter()
            .filter(|row| s.visible(MODEL_FORM, s.configured, &row[0], &row[3]))
            .collect::<Vec<_>>();
        assert_eq!(visible.iter().filter(|row| row[3] == "memory").count(), 1);
        assert!(!visible.iter().any(|row| row[0] == "server"));
        s.disconnected();
        assert!(s.served(0).is_none());
        assert!(s.eligible_decision(0));
    })
}

/// Exercise the entire 30-step smoke sequence on a mock platform with synthetic recipes.
#[test]
fn desktop_smoke_uses_no_native_resources() {
    for [width, height] in [data().window, data().compact] {
        let mut platform = gpui::TestAppContext::single();
        let (view, cx) = platform.add_window_view(|w, cx| {
            let mut lib = library();
            let mut item = lib.entries[0].clone();
            lib.entries.clear();
            for (i, kind) in ["Chat", "Image", "Decision"].into_iter().enumerate() {
                item.name = simulation::samples().models[i].clone();
                item.kind = kind.into();
                item.dir = item.name.clone();
                item.model_type = Some(["qwen4_moe", "minimax_h3_image", "lfm3_vl"][i].into());
                item.drafts = if i == 0 { 8 } else { 0 };
                lib.entries.push(item.clone());
            }
            item.dir = "other/checkpoint".into();
            item.name = "Extra".into();
            item.state = Presence::Absent;
            item.parts.push(library::Bundle {
                experts: None,
                download: Some(("Mock".into(), "test".into())),
                name: "Checkpoint".into(),
                state: Presence::Absent,
                bytes: 10,
                missing: vec!["index".into()],
                sources: vec!["mock/repository".into()],
            });
            lib.entries.push(item);
            let mut s = Desktop::new(lib, true, w, cx);
            s.d.reduced = true;
            s
        });
        cx.simulate_resize(size(px(width), px(height)));
        for step in 0..=29 {
            frame(cx);
            cx.update(|w, app| {
                replay::smoke_step(&view, step, Frame::narrow(width), w, app, |_, _| {})
            });
            cx.run_until_parked();
        }
        assert!(view.read_with(cx, |s, _| s.live.is_none()
            && s.replay_copy.is_some()
            && s.downloads.is_empty()));
    }
}

/// Adding sources and refreshing an inventory must preserve draft values and selection by path.
#[test]
fn refresh_preserves_the_editor_and_active_session() {
    offline(|s, _, cx| {
        let mut l = library();
        let mut chat = l.entries[0].clone();
        chat.name = "Chat".into();
        chat.dir = "vendor/chat".into();
        chat.kind = "Chat".into();
        chat.model_type = Some("deepseek_v41".into());
        l.entries.push(chat.clone());
        s.library = l;
        s.forms.loaded = serde_json::json!({"models":[]}).as_object().cloned();
        s.extend_forms();
        let key = "models/vendor/chat/lookup";
        s.forms.values.insert(key.into(), "7".into());
        s.forms.fields.insert(
            key.into(),
            cx.new(|cx| TextField::number("7", "Lookup", cx)),
        );
        s.choose_entry(1);
        s.active = vec![0, 1];
        s.running = true;
        s.go(3);
        s.model = 1;
        s.canvas.reader_open = true;
        s.session = 4;
        let mut reordered = library();
        reordered.entries.insert(0, chat);
        s.use_library(reordered);
        assert_eq!(s.configured, Some(0));
        assert_eq!(s.selected, Some(0));
        assert_eq!(s.forms.get(key, ""), "7");
        assert_eq!(s.forms.fields[key].read(cx).edit.text, "7");
        assert_eq!(s.active, [1, 0]);
        assert_eq!((s.model, s.session, s.canvas.reader_open), (1, 4, true));
    });
}

/// File selection, editor switching and restoration of native experts stay inside the form.
#[test]
fn mock_gguf_path_and_folder_choices() {
    let mut platform = gpui::TestAppContext::single();
    let (view, cx) = platform.add_window_view(|w, cx| {
        let mut lib = library();
        let chat = &mut lib.entries[0];
        chat.name = "Flash-1214".into();
        chat.dir = "flash".into();
        chat.kind = "Chat".into();
        chat.model_type = Some("deepseek_v41".into());
        chat.drafts = 5;
        chat.parts.push(library::Bundle {
            experts: Some(library::ExpertFiles {
                first: Some("extras/IQ1_M-00001-of-00002.gguf".into()),
                found: 2,
                total: 2,
            }),
            download: None,
            name: "Flash-1214-UD-IQ1_M".into(),
            state: Presence::Unverified,
            bytes: 2,
            missing: vec![],
            sources: vec![],
        });
        let mut s = Desktop::new(lib, true, w, cx);
        s.running = false;
        s.d.reduced = true;
        s.go(4);
        s
    });
    let [width, height] = data().compact;
    let f = Frame::new(width, height, false);
    cx.simulate_resize(size(px(width), px(height)));
    let marks = replay::mock_positions(cx);
    let pos = |name| marks.iter().find(|(tag, _)| *tag == name).unwrap().1;
    let center = |i| px((pos("part-action")[i] + pos("part-action-end")[i]) * 0.5);
    cx.simulate_click(point(center(0usize), center(1usize)), Default::default());
    frame(cx);
    let key = "models/flash/experts";
    view.read_with(cx, |s, _| {
        assert_eq!(s.page, 6);
        assert_eq!(s.forms.get(key, ""), "extras/IQ1_M-00001-of-00002.gguf");
        assert!(s.tag_peers(0, &s.tag_group("flash-iq1_m")).is_empty());
    });
    let m = ui();
    cx.simulate_click(
        point(
            px(f.x + m.model_tabs(f.w)[0] + m.row),
            px(f.y + m.control / 2.),
        ),
        Default::default(),
    );
    frame(cx);
    let y = f.y + m.band + m.summary_height() + m.margin + m.part_row / 2.;
    cx.simulate_click(
        point(px(f.x + f.w - m.margin - 2. * m.control), px(y)),
        Default::default(),
    );
    frame(cx);
    view.read_with(cx, |s, _| {
        assert_eq!(s.page, 6);
        assert_eq!(s.forms.get(key, ""), "Checkpoint");
    });
    view.update(cx, |s, cx| {
        for answer in [Ok(None), Err(()), Ok(Some(PathBuf::from("extras")))] {
            s.chooser.answer = Some(answer);
            s.choose_path(paths::Target::Library, cx);
            assert_eq!(s.library.root, PathBuf::from("synthetic"));
        }
        assert_eq!(s.library.folders.len(), 2);
        s.select_destination(PathBuf::from("extras"), cx);
        assert_eq!(s.library.root, PathBuf::from("extras"));
        assert_eq!(s.library.folders.len(), 2);
        assert!(s.live.is_none() && s.downloads.is_empty());
    });
}

/// Run an isolated, repeatable layout frame with an overflowing model tree.
pub(super) fn preview(run: impl FnOnce(Entity<Desktop>, &mut gpui::VisualTestContext, Frame)) {
    let mut platform = gpui::TestAppContext::single();
    let (view, cx) = platform.add_window_view(|w, cx| {
        let mut lib = library();
        for i in 0..18 {
            let mut model = lib.entries[0].clone();
            model.dir = format!("example/model-{i}");
            model.name = format!("Sample {i}");
            model.kind = "Chat".into();
            model.model_type = Some(if i == 0 { "deepseek_v41" } else { "qwen4_moe" }.into());
            model.drafts = 5;
            lib.entries.push(model);
        }
        let mut s = Desktop::new(lib, true, w, cx);
        s.d.reduced = true;
        s.active = vec![1, 0, 2];
        s.choose_entry(1);
        s.settings_open = true;
        s
    });
    let [w, h] = data().window;
    cx.simulate_resize(size(px(w), px(h)));
    frame(cx);
    run(view, cx, Frame::new(w, h, false));
}
/// Take the first painted position of a named element in the mock frame.
fn first(marks: &[(&str, [f32; 2])], key: &str) -> [f32; 2] {
    marks
        .iter()
        .find(|v| v.0 == key)
        .unwrap_or_else(|| panic!("{key} did not paint"))
        .1
}

/// A single action stays parked at the bottom margin throughout the slide.
#[test]
fn geometry_power_stays_in_the_footer() {
    preview(|view, cx, f| {
        let resting = first(&replay::mock_positions(cx), "page-action");
        assert_eq!(f.height - resting[1] - ui().control, ui().margin);
        view.update(cx, |s, cx| {
            s.d.reduced = false;
            s.go(1);
            cx.notify()
        });
        for _ in 0..12 {
            let marks = replay::mock_positions(cx);
            let all = marks
                .iter()
                .filter(|m| m.0 == "page-action")
                .map(|m| m.1)
                .collect::<Vec<_>>();
            assert_eq!(
                all,
                [resting],
                "footer moved in the {} point window",
                f.width
            );
        }
    })
}
/// A selection must move through the shared coordinate space in either list.
fn assert_travel(view: &Entity<Desktop>, cx: &mut gpui::VisualTestContext, sidebar: bool) {
    let key = if sidebar {
        "nav-highlight"
    } else {
        "model-highlight"
    };
    let start = first(&replay::mock_positions(cx), key)[1];
    view.update(cx, |s, cx| {
        s.d.reduced = false;
        if sidebar {
            s.go(7)
        } else {
            s.choose_entry(0)
        };
        cx.notify()
    });
    let positions = (0..26)
        .map(|_| first(&replay::mock_positions(cx), key)[1])
        .collect::<Vec<_>>();
    let end = *positions.last().unwrap();
    assert!(end > start + ui().row);
    assert!(
        positions.iter().any(|&p| p > start + 1. && p < end - 1.),
        "{key} jumped from {start} to {end}"
    );
    assert!(positions.windows(2).all(|p| p[0] <= p[1] + 0.01));
    view.update(cx, |s, cx| {
        s.d.reduced = true;
        if sidebar {
            s.go(0)
        } else {
            s.choose_entry(1)
        };
        cx.notify()
    });
    assert_eq!(first(&replay::mock_positions(cx), key)[1], start);
}
/// Changing navigation groups preserves the existing moving highlight.
#[test]
fn refinement_rail_moves_across_groups() {
    preview(|view, cx, _| assert_travel(&view, cx, true));
}
/// Family boundaries must not restart selection motion.
#[test]
fn refinement_list_moves_across_families() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(4);
            cx.notify()
        });
        frame(cx);
        assert_travel(&view, cx, false);
    });
}
/// Search, filtering and the model's nested label belong to the left column.
#[test]
fn refinement_filter_and_indent_belong_to_inventory() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(4);
            cx.notify()
        });
        for [w, h] in [data().window, data().compact, data().minimum] {
            cx.simulate_resize(size(px(w), px(h)));
            let marks = replay::mock_positions(cx);
            let at = |key| first(&marks, key);
            let item = at("model-label")[0];
            let family = at("family-label")[0];
            assert!(
                item >= family + ui().small,
                "model x={item}, family x={family}"
            );
            assert!(at("filter-button")[0] < at("library-end")[0]);
            assert_eq!(at("filter-button")[1], at("library-mode")[1]);
        }
    });
}
/// Pointer proximity alone reveals one scrollbar and leaves both columns still.
#[test]
fn refinement_hover_reveals_only_the_nearby_thumb() {
    preview(|view, cx, f| {
        view.update(cx, |s, cx| {
            s.go(6);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let end = first(&marks, "library-end")[0];
        let check = |cx: &mut gpui::VisualTestContext, x: f32, expected: [bool; 2]| {
            cx.simulate_mouse_move(point(px(x), px(f.y + f.h / 2.)), None, Default::default());
            frame(cx);
            view.read_with(cx, |s, _| {
                let wheels = [&s.inventory.scroll, &s.model_form.scroll];
                assert!(wheels.iter().all(|w| w.position() == 0. && w.max > 0.));
                assert_eq!(wheels.map(|w| w.indicator() > 0.), expected);
            })
        };
        check(cx, end - ui().small, [true, false]);
        check(cx, f.x + f.w - ui().small, [false, true]);
        check(cx, f.x + f.w / 2., [false, false]);
    })
}
/// Summary bars have the same exterior rounding on all painted layers.
#[test]
fn refinement_rounds_the_layer_summary() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(3);
            s.experts = true;
            cx.notify()
        });
        frame(cx);
        let (scale, quads) = cx.update(|win, _| (win.scale_factor(), win.painted_quads()));
        // GPUI splits a rounded quad into square interior masks and four corner strips.
        // Test the masks that reach the four actual outer corners on each layer.
        let mut ends = std::collections::BTreeMap::<i32, [bool; 4]>::new();
        for q in quads {
            let b = q.bounds;
            let height = b.size.height.as_f32() / scale;
            if (b.size.width.as_f32() / scale - 5. * ui().control).abs() > 0.5
                || !(3.0..=22.0).contains(&height)
            {
                continue;
            }
            let clip = q.content_mask.bounds;
            let left = clip.left() <= b.left();
            let right = clip.right() >= b.right();
            let top = clip.top() <= b.top();
            let bottom = clip.bottom() >= b.bottom();
            let radii = q.corner_radii;
            let mask = ends.entry(b.top().as_f32() as i32).or_default();
            for (j, (touches, radius)) in [
                (top && left, radii.top_left),
                (top && right, radii.top_right),
                (bottom && left, radii.bottom_left),
                (bottom && right, radii.bottom_right),
            ]
            .into_iter()
            .enumerate()
            {
                if touches {
                    assert!(
                        (radius.as_f32() / scale - height / 2.).abs() < 0.51,
                        "expected a rounded end at {b:?}"
                    );
                    mask[j] = true;
                }
            }
        }
        assert_eq!(ends.len(), 16);
        assert!(ends.values().all(|ends| ends.iter().all(|end| *end)));
    });
}

/// The native shell requests the blur implementation supported by this desktop.
#[test]
#[cfg(target_os = "macos")]
fn refinement_requests_native_blur() {
    assert_eq!(
        window_background(),
        gpui::WindowBackgroundAppearance::Blurred
    );
}
/// The filter acts on the collection, never on a selected checkpoint's settings.
#[test]
fn refinement_filter_is_on_the_left() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(4);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        assert!(first(&marks, "filter-button")[0] < first(&marks, "library-end")[0]);
    })
}
/// A missing catalog variant belongs under the same heading as one installed locally.
#[test]
fn refinement_catalog_families_are_stable() {
    let mut known = library().entries.remove(0);
    known.model_type = Some("qwen4_moe".into());
    let mut catalog = known.clone();
    catalog.model_type = None;
    catalog.parts = vec![library::Bundle {
        experts: None,
        download: Some(("Qwen4-35B-A3B".into(), "weights".into())),
        name: "Checkpoint".into(),
        state: Presence::Absent,
        bytes: 10,
        missing: vec![],
        sources: vec![],
    }];
    assert_eq!(known.family(), catalog.family());
}

/// Card titles and sublabels need breathing room on both sides of the two-line block.
#[test]
fn refinement_text_and_card_padding_share_a_grid() {
    let m = ui();
    let [first, second] = m.part_lines(260., false);
    let bottom = m.part_row - second[1] - second[3];
    assert_eq!(bottom, first[1]);
    assert!(
        bottom >= m.small,
        "row clearance is {bottom}, minimum {}",
        m.small
    );
}

/// The filter supports cancellation, pointer choice and keyboard commit without moving the inspector.
#[test]
fn refinement_filter_picker_stays_local() {
    preview(|view, cx, f| {
        view.update(cx, |s, cx| {
            s.go(6);
            cx.notify()
        });
        let m = ui();
        let trigger = point(
            px(f.x + m.library_width(f.w) - m.line),
            px(f.y + m.control / 2.),
        );
        frame(cx);
        cx.simulate_click(trigger, Default::default());
        frame(cx);
        assert_eq!(view.read_with(cx, |s, _| s.filter_cursor), Some(0));
        cx.simulate_keystrokes("down escape");
        assert_eq!(
            view.read_with(cx, |s, _| (s.filter, s.filter_cursor, s.page)),
            (0, None, 6)
        );
        frame(cx);
        cx.simulate_click(trigger, Default::default());
        cx.simulate_keystrokes("down enter");
        frame(cx);
        assert_eq!(
            view.read_with(cx, |s, _| (s.filter, s.filter_cursor, s.page)),
            (1, None, 6)
        );
        cx.simulate_click(trigger, Default::default());
        frame(cx);
        let d = design().scaled(m.control / design().outer());
        let first_row = f.y + 2. * d.inset() + d.list_row() / 2.;
        cx.simulate_click(point(trigger.x, px(first_row)), Default::default());
        frame(cx);
        assert_eq!(
            view.read_with(cx, |s, _| (s.filter, s.filter_cursor, s.page)),
            (0, None, 6)
        );
    })
}

/// The fixed title bar draws one boundary that also spans the sidebar.
#[test]
fn design_chrome_rule_spans_the_window_before_and_after_scrolling() {
    preview(|view, cx, f| {
        view.update(cx, |s, cx| {
            s.go(SETTINGS);
            cx.notify()
        });
        view.update(cx, |s, cx| {
            s.appearance.edge = ScrollEdge::Line;
            cx.notify()
        });
        for distance in [0., 120.] {
            frame(cx);
            view.update(cx, |s, cx| {
                s.scroll.bump(distance, true, s.d);
                cx.notify()
            });
            frame(cx);
            let count = cx.update(|w, _| {
                let scale = w.scale_factor();
                w.painted_quads()
                    .iter()
                    .filter(|q| {
                        let b = q.bounds;
                        b.left().as_f32() == 0.
                            && b.size.width.as_f32() == f.width * scale
                            && b.size.height.as_f32() <= scale
                            && b.bottom().as_f32() == ui().nav_top * scale
                    })
                    .count()
            });
            assert_eq!(
                count, 1,
                "header boundaries after {distance} points of movement"
            );
        }
    })
}
/// Scrolling must never paint through the first visible label.
#[test]
fn design_list_never_draws_a_line_over_the_content() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(4);
            cx.notify()
        });
        frame(cx);
        view.update(cx, |s, cx| {
            s.inventory.scroll.bump(107., true, s.d);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let [left, top] = first(&marks, "library-edge");
        let right = first(&marks, "library-end")[0];
        let overlaid = cx.update(|win, _| {
            let scale = win.scale_factor();
            win.painted_quads().iter().any(|q| {
                let b = q.bounds;
                let dy = b.top().as_f32() / scale - top;
                (b.left().as_f32() / scale - left).abs() < 1.
                    && (b.right().as_f32() / scale - right).abs() < 1.
                    && dy > 1.
                    && dy < ui().row
                    && b.size.height.as_f32() <= scale
            })
        });
        assert!(!overlaid, "line over a partially scrolled row");
    })
}
/// The same margins surround a selected label and a value within a card.
#[test]
fn design_row_insets_are_symmetric() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(4);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let label = first(&marks, "model-label")[0];
        let face = first(&marks, "entry-hover")[0];
        assert_eq!(
            label - face,
            ui().margin,
            "extra left indentation on selection"
        );
        assert_eq!(face - first(&marks, "library-edge")[0], ui().margin);
    });
}
/// Check the real text style inherited inside the Library's location label.
#[test]
fn design_paths_use_the_code_font() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(4);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        assert!(marks.iter().any(|m| m.0 == "path-value"));
        assert!(
            marks.iter().any(|m| m.0 == "monospaced"),
            "checkpoint path uses the UI font"
        );
    });
}
/// A card, a layer of tiles and a stack of form controls share one outside profile.
#[test]
fn design_all_cards_use_the_same_outline() {
    offline(|s, _, _| {
        let m = ui();
        let reference = m.card_corners(s.d);
        for child in [
            [m.control, m.control],
            [m.line * 4., m.line],
            [m.line * 7., m.choice_height()],
        ] {
            let curve = eremite_gpui::surface::Corner::new(child, s.d.radius(child[1]), s.d)
                .outset(m.margin);
            for actual in [
                reference.top_left,
                reference.top_right,
                reference.bottom_left,
                reference.bottom_right,
            ] {
                assert_eq!(actual, curve)
            }
        }
        assert!(s.d.radius(ui().control) > 7.);
    });
}

/// The transparency track is usable with a mouse and the keyboard, including cancellation.
#[test]
fn design_appearance_is_local_and_keyboard_accessible() {
    preview(|view, cx, f| {
        let m = ui();
        let end = f.footer()[2][1] - m.small;
        cx.simulate_click(point(px(m.line), px(end - m.row / 2.)), Default::default());
        let marks = replay::mock_positions(cx);
        assert_eq!(view.read_with(cx, |s, _| s.page), APPEARANCE);
        let [x, y] = first(&marks, "transparency");
        let [right, bottom] = first(&marks, "transparency-end");
        let at = |n: f32| point(px(x + n * (right - x)), px((y + bottom) / 2.));
        cx.simulate_click(at(0.5), Default::default());
        frame(cx);
        let percent = |cx: &mut gpui::VisualTestContext| {
            view.read_with(cx, |s, _| s.appearance.transparency())
        };
        assert!((percent(cx) - 0.5).abs() <= 0.01);
        cx.simulate_keystrokes("right");
        frame(cx);
        assert!((percent(cx) - 0.51).abs() <= 0.01);
        cx.simulate_mouse_down(at(0.5), MouseButton::Left, Default::default());
        cx.simulate_mouse_move(at(0.96), MouseButton::Left, Default::default());
        frame(cx);
        assert!(percent(cx) > 0.9);
        cx.simulate_keystrokes("escape");
        frame(cx);
        assert!((percent(cx) - 0.51).abs() <= 0.01);
        cx.simulate_mouse_up(at(0.96), MouseButton::Left, Default::default());
        cx.simulate_keystrokes("home");
        frame(cx);
        assert_eq!(percent(cx), 0.);
        cx.simulate_keystrokes("end");
        frame(cx);
        assert_eq!(percent(cx), 1.);
        cx.simulate_click(
            point(px(f.x + f.w - m.row), px(f.height - m.action_band() / 2.)),
            Default::default(),
        );
        frame(cx);
        assert_eq!(percent(cx), data().sidebar_transparency);
        view.read_with(cx, |s, _| {
            assert!(s.forms.values.is_empty() && s.forms.loaded.is_none());
            assert!(s.live.is_none());
        })
    });
}
/// Column sizing, type and control hit boxes must agree with the painted fields.
#[test]
fn design_optional_number_modes_keep_columns_and_values() {
    preview(|view, cx, f| {
        let m = ui();
        for click_label in [true, false] {
            for [w, h] in [[f.width, f.height], data().compact, data().minimum] {
                cx.simulate_resize(size(px(w), px(h)));
                view.update(cx, |s, cx| {
                    s.go(6);
                    cx.notify()
                });
                frame(cx);
                view.update(cx, |s, cx| {
                    s.model_form.scroll.bump(1e5, true, s.d);
                    cx.notify()
                });
                let marks = replay::mock_positions(cx);
                let at = |name| first(&marks, name);
                let lookup = at("lookup-end")[0] - at("lookup-input")[0];
                let context = at("context-end")[0] - at("context-input")[0];
                assert!(
                    context > lookup + 2. * m.margin,
                    "width {w}, context {context}, lookup {lookup}"
                );
                for key in ["lookup-input", "context-input"] {
                    assert!(
                        !marks
                            .iter()
                            .any(|(n, pos)| *n == "monospaced" && *pos == at(key))
                    );
                }
                let [x, y] = at("lookup-check");
                let toggle = point(
                    px(x + if click_label { m.row } else { m.small }),
                    px(y + m.line),
                );
                let key = "models/example/model-0/lookup";
                cx.simulate_click(toggle, Default::default());
                frame(cx);
                assert_eq!(
                    view.read_with(cx, |s, _| s.forms.get(key, "").to_owned()),
                    "off"
                );
                let disabled = replay::mock_positions(cx);
                assert_eq!(first(&disabled, "optional-end"), at("optional-end"));
                cx.simulate_click(toggle, Default::default());
                frame(cx);
                assert_eq!(
                    view.read_with(cx, |s, _| s.forms.get(key, "").to_owned()),
                    "15"
                );
            }
        }
    })
}

/// Source paths in the folder picker use the same face as the selected checkpoint.
#[test]
fn design_source_path_inherits_the_code_style() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(4);
            s.folders_open = true;
            s.selected = Some(1);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        assert!(marks.iter().any(|x| x.0 == "model-folder-path"));
        assert!(marks.iter().any(|x| x.0 == "monospaced"));
    })
}

/// Scroll a form. Only the fixed header can obscure the first visible row.
#[test]
fn consistency_page_clips_at_header() {
    preview(|view, cx, f| {
        view.update(cx, |s, cx| {
            s.go(SETTINGS);
            cx.notify()
        });
        frame(cx);
        view.update(cx, |s, cx| {
            s.scroll.bump(ui().line, true, s.d);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let clip = first(&marks, "visible-clip");
        assert_eq!(
            clip,
            [ui().nav_top, f.height - ui().action_band()],
            "scroll mask"
        );
    });
}
/// Give every open picker the full window's outside-click behavior.
#[test]
fn consistency_filter_closes_over_details() {
    preview(|view, cx, f| {
        view.update(cx, |s, cx| {
            s.go(4);
            cx.notify()
        });
        let at = first(&replay::mock_positions(cx), "filter-button");
        cx.simulate_click(
            point(px(at[0] + ui().margin), px(at[1] + ui().margin)),
            Default::default(),
        );
        frame(cx);
        assert!(view.read_with(cx, |s, _| s.filter_cursor.is_some()));
        cx.simulate_click(
            point(px(f.x + f.w - ui().row), px(f.y + f.h / 2.)),
            Default::default(),
        );
        frame(cx);
        assert!(
            view.read_with(cx, |s, _| s.filter_cursor.is_none()),
            "click over inspector did not dismiss filter"
        );
    })
}
/// On the dashboard ordinary readings inherit the same family as the rest of the interface.
#[test]
fn consistency_regular_overview_type() {
    preview(|_, cx, _| {
        let marks = replay::mock_positions(cx);
        assert!(marks.iter().any(|m| m.0 == "dashboard-number"));
        assert!(
            !marks.iter().any(|m| m.0 == "monospaced"),
            "dashboard numbers use code type"
        );
    })
}
/// Memory group titles have space above and below their line box.
#[test]
fn consistency_memory_title_has_insets() {
    preview(|view, cx, f| {
        view.update(cx, |s, cx| {
            s.go(1);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let top = first(&marks, "memory-label")[1];
        let heading = first(&marks, "memory-bottom")[1] - top;
        assert!(
            top >= f.y + 2. * ui().line + ui().margin + ui().small,
            "title y={top}"
        );
        assert_eq!(heading, ui().content);
    })
}
/// Library and its checkpoint form share a single entry in the Settings group.
#[test]
fn consistency_library_in_settings() {
    offline(|s, _, _| {
        s.go(4);
        assert!(s.settings_open && SETTINGS_PAGES.contains(&4));
        s.settings_open = false;
        s.go(6);
        assert!(s.settings_open);
    });
}
/// The checkbox precedes the setting label. Clicking the label toggles the value.
#[test]
fn consistency_optional_clickable_label() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(6);
            cx.notify()
        });
        frame(cx);
        view.update(cx, |s, cx| {
            s.model_form.scroll.bump(1e5, true, s.d);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let [left, top] = first(&marks, "lookup-input");
        let card = first(&marks, "library-end")[0] + ui().margin;
        let key = "models/example/model-0/lookup";
        assert!(view.read_with(cx, |s, _| s.forms.get(key, "15") == "15"));
        let label = point(px(card + ui().row + ui().margin), px(top + ui().line / 2.));
        assert!(label.x.as_f32() < left);
        cx.simulate_click(label, Default::default());
        frame(cx);
        assert_eq!(
            view.read_with(cx, |s, _| s.forms.get(key, "15").to_owned()),
            "off"
        );
    })
}
/// Every expanded group gets visible feedback before activation.
#[test]
fn consistency_family_hover() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(4);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let [x, y] = first(&marks, "family-label");
        cx.simulate_mouse_move(
            point(px(x + ui().margin), px(y + ui().row / 2.)),
            None,
            Default::default(),
        );
        let marks = replay::mock_positions(cx);
        assert!(view.read_with(cx, |s, _| s.cues.hot(("family", 0usize))));
        assert!(
            marks.iter().any(|v| v.0 == "family-hover"),
            "family has no feedback"
        );
    })
}

/// A native window must not override any of the four curves around a card's controls.
#[test]
fn geometry_card_corners_do_not_depend_on_window_position() {
    let host = include_str!("main.rs");
    let profile = include_str!("../assets/layout.json");
    assert!(
        !host.contains("align_cards(") && !profile.contains("window_inset_corner"),
        "the host still changes card shapes near the window edges"
    );
    let m = ui();
    let d = design();
    let curve = eremite_gpui::surface::Corner::new([m.control; 2], d.button_radius(m.control), d);
    let card = m.card_corners(d);
    for corner in [
        card.top_left,
        card.top_right,
        card.bottom_left,
        card.bottom_right,
    ] {
        for angle in 0..=90 {
            let (ny, nx) = (angle as f32).to_radians().sin_cos();
            let support = |shape: eremite_gpui::surface::Corner| {
                (0..=512)
                    .map(|i| {
                        let [x, y] = shape.boundary(i as f32 / 512.);
                        x * nx + y * ny
                    })
                    .fold(f32::INFINITY, f32::min)
            };
            let gap = m.margin * (nx + ny) + support(curve) - support(corner);
            assert!(
                (gap - m.margin).abs() < 0.01,
                "clearance at {angle} degrees: {gap}"
            );
        }
    }
}

/// Model directories have their own tab. Choosing the download destination does not start a job.
#[test]
fn consistency_folders_are_explicit() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(LIBRARY);
            s.chooser.answer = Some(Ok(Some("extra".into())));
            s.choose_path(paths::Target::Library, cx);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let end = first(&marks, "library-tabs-end");
        cx.simulate_click(
            point(px(end[0] - ui().line), px(end[1] - ui().margin)),
            Default::default(),
        );
        let marks = replay::mock_positions(cx);
        assert!(view.read_with(cx, |s, _| s.folders_open));
        assert_eq!(
            marks.iter().filter(|m| m.0 == "model-folder-path").count(),
            2
        );
        assert!(!marks.iter().any(|m| m.0 == "filter-button"));
        let picker = first(&marks, "destination-picker");
        cx.simulate_click(
            point(px(picker[0] + ui().row), px(picker[1] + ui().margin)),
            Default::default(),
        );
        frame(cx);
        cx.simulate_keystrokes("down enter");
        frame(cx);
        view.read_with(cx, |s, _| {
            assert_eq!(s.library.root, std::path::Path::new("extra"));
            assert!(s.transfers.is_empty() && s.downloads.is_empty() && s.message.is_none());
        });
    })
}

/// Layout bounds alone cannot show whether an idle row accidentally inherits a transparent hover.
#[test]
fn consistency_folder_path_paints_at_rest() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(LIBRARY);
            s.library_tab(1);
            cx.notify()
        });
        let [x, y] = first(&replay::mock_positions(cx), "model-folder-path");
        let visible = cx.update(|w, _| {
            let scale = w.scale_factor();
            w.painted_quads().iter().any(|q| {
                let b = q.bounds;
                (b.left().as_f32() / scale - x).abs() < 1.
                    && (b.top().as_f32() / scale - y).abs() < 1.
                    && b.size.width.as_f32() <= scale
            })
        });
        assert!(
            visible,
            "row is laid out but its entire subtree has zero opacity"
        );
    });
}
/// The current window owns the font choices. Escape leaves the selection untouched.
#[test]
fn consistency_font_picker_keyboard_and_reset() {
    preview(|view, cx, f| {
        view.update(cx, |s, cx| {
            s.go(APPEARANCE);
            s.typography.mock_fonts();
            cx.notify()
        });
        let initial = view.read_with(cx, |s, _| s.typography.interface.clone());
        for label in ["interface-font", "code-font"] {
            let at = first(&replay::mock_positions(cx), label);
            cx.simulate_click(
                point(px(at[0] + ui().line), px(at[1] + ui().margin)),
                Default::default(),
            );
            frame(cx);
            assert!(view.read_with(cx, |s, _| s.tabs.open && s.result_count() > 0));
            if label == "interface-font" {
                cx.simulate_keystrokes("down enter");
                frame(cx);
                assert_ne!(
                    view.read_with(cx, |s, _| s.typography.interface.clone()),
                    initial
                );
            } else {
                let code = view.read_with(cx, |s, _| s.typography.code.clone());
                cx.simulate_keystrokes("down escape");
                assert_eq!(view.read_with(cx, |s, _| s.typography.code.clone()), code);
            }
            frame(cx);
            assert!(!view.read_with(cx, |s, _| s.tabs.open));
        }
        cx.simulate_click(
            point(
                px(f.width - ui().row),
                px(f.height - ui().action_band() / 2.),
            ),
            Default::default(),
        );
        frame(cx);
        assert_eq!(
            view.read_with(cx, |s, _| s.typography.interface.clone()),
            initial
        );
    })
}

/// Component calls must use named desktop measures. Ignore test dimensions and simple centering.
#[test]
fn consistency_views_use_shared_style_measures() {
    let mut failures = Vec::new();
    macro_rules! views {
        ($($file:literal),+ $(,)?)=>{[$(($file, include_str!(concat!($file,".rs")))),+]};
    }
    for (file, code) in views!(
        "appearance",
        "cache_tag",
        "chrome",
        "controls",
        "dashboard",
        "experts",
        "live",
        "main",
        "memory",
        "model_tabs",
        "pages",
        "preferences",
        "reader",
        "saved",
        "settings",
        "states",
        "visual"
    ) {
        let mut testing = false;
        for (index, line) in code.lines().enumerate() {
            let s = line.trim();
            if matches!(s, "#[test]" | "#[cfg(test)]") {
                testing = true;
                continue;
            }
            if testing {
                if line == "}" {
                    testing = false;
                }
                continue;
            }
            if s.starts_with("//") {
                continue;
            }
            let tight = s.replace("as f32", "").replace(' ', "");
            let manual = ["m.", "u.", "ui()."].iter().any(|name| {
                ["control", "line", "row", "band", "margin", "small"]
                    .iter()
                    .any(|token| {
                        let unit = format!("{name}{token}");
                        let scaled = |v: &str| v.parse::<f32>().is_ok_and(|n| n > 2.);
                        let delimiter = |c: char| !c.is_ascii_digit() && c != '.';
                        tight
                            .split_once(&format!("*{unit}"))
                            .is_some_and(|(before, _)| {
                                scaled(before.rsplit(delimiter).next().unwrap_or(""))
                            })
                            || tight
                                .split_once(&format!("{unit}*"))
                                .is_some_and(|(_, after)| {
                                    scaled(after.split(delimiter).next().unwrap_or(""))
                                })
                    })
            });
            let pixels = tight.match_indices("px(").any(|(pos, _)| {
                let v = &tight[pos + 3..];
                v.chars().next().is_some_and(|c| c.is_ascii_digit()) && !v.starts_with("0.)")
            });
            if manual || tight.contains(".opacity(0.") || pixels || tight.contains(".rounded(px(") {
                failures.push(format!("{}:{} {s}", file, index + 1));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "route presentation parameters through layout or the component library\n{}",
        failures.join("\n")
    );
}

/// Restore a single typeface without losing the window tint or any selected bytes.
#[test]
fn consistency_font_reset_is_local() {
    offline(|s, win, cx| {
        s.typography.mock_fonts();
        let original = s.typography.interface.clone();
        let rect = [0., 0., 340., 240.];
        s.reader.set_transcript(simulation::transcript(0));
        s.reader.prepare(0, rect, win);
        s.reader.select_all(false);
        let copied = s.reader.copy(false, false).unwrap().to_owned();
        s.typography.select(1);
        s.reader.set_fonts(&s.typography);
        s.reader.prepare(0, rect, win);
        assert_eq!(s.reader.copy(false, false).unwrap(), copied);
        s.go(APPEARANCE);
        s.open_fonts(FontRole::Interface, cx);
        let default = s
            .typography
            .names()
            .iter()
            .position(|name| name == "System default")
            .expect("system default missing from picker");
        s.typography.select(default);
        assert_eq!(s.typography.interface, original);
    })
}

/// Exercise the same hit targets as the native chooser with in-memory responses.
#[test]
fn consistency_picker_buttons_use_their_bound_paths() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(SETTINGS);
            cx.notify()
        });
        let mut press = |marker, reply| {
            let [x, y] = first(&replay::mock_positions(cx), marker);
            view.update(cx, |s, _| s.chooser.answer = Some(reply));
            cx.simulate_click(
                point(px(x + ui().symbol / 2.), px(y + ui().line / 2.)),
                Default::default(),
            );
            frame(cx);
            view.read_with(cx, |s, _| {
                assert!(s.chooser.answer.is_none(), "unhandled {marker}")
            });
        };
        press("choose-file", Ok(Some("mock/server.key".into())));
        press("choose-file", Ok(None));
        press("choose-folder", Ok(Some("mock/state".into())));
        view.read_with(cx, |s, _| {
            assert_eq!(s.forms.get("server/api_key_file", ""), "mock/server.key");
            assert_eq!(s.forms.get("server/state_dir", ""), "mock/state");
            assert_eq!(s.library.folders.len(), 1);
            assert_eq!(s.chooser.asked_for_file, Some(false));
        });
        view.update(cx, |s, cx| {
            s.go(LIBRARY);
            cx.notify()
        });
        let [x, y] = first(&replay::mock_positions(cx), "add-folder");
        for reply in [Ok(None), Err(()), Ok(Some("mock/models".into()))] {
            view.update(cx, |s, _| s.chooser.answer = Some(reply.clone()));
            cx.simulate_click(
                point(px(x + ui().row), px(y + ui().margin)),
                Default::default(),
            );
            frame(cx);
            view.read_with(cx, |s, _| {
                assert!(s.chooser.answer.is_none());
                assert_eq!(
                    s.library.folders.len(),
                    if matches!(reply, Ok(Some(_))) { 2 } else { 1 }
                );
                assert_eq!(s.library.root, std::path::Path::new("synthetic"));
                assert_eq!(s.message.is_some(), reply.is_err());
            });
        }
    })
}

/// Disclosure text must have the same clearance from its own hover as the adjacent rows.
#[test]
fn polish_family_face_inset() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(LIBRARY);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let gap = first(&marks, "family-label")[0] - first(&marks, "family-background")[0];
        assert_eq!(gap, ui().margin);
    })
}
/// Anchor the end of the size column independently of the Download button.
#[test]
fn polish_transfer_action_gap() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            let m = &mut s.library.entries[1];
            m.parts = vec![library::Bundle {
                experts: None,
                download: None,
                name: "Checkpoint".into(),
                state: Presence::Absent,
                bytes: 123,
                missing: vec!["config.json".into()],
                sources: vec!["Sample".into()],
            }];
            s.go(LIBRARY);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let gap = first(&marks, "part-action")[0] - first(&marks, "part-limit")[0];
        assert!(gap >= ui().margin, "transfer action gap {gap}");
    })
}
/// The progress bar needs room above the next request.
#[test]
fn polish_request_pitch() {
    preview(|_, cx, _| {
        let marks = replay::mock_positions(cx);
        let positions: Vec<_> = marks
            .iter()
            .filter(|(k, _)| *k == "request-line")
            .map(|v| v.1[1])
            .collect();
        assert!(positions.len() >= 2);
        assert!(
            positions[1] - positions[0] >= ui().row,
            "request tops {positions:?}"
        );
    })
}
/// Switching checkpoint within Files must animate the details and preserve their final position.
#[test]
fn polish_checkpoint_motion() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(LIBRARY);
            cx.notify()
        });
        let origin = first(&replay::mock_positions(cx), "path-value");
        view.update(cx, |s, cx| {
            s.d.reduced = false;
            s.choose_entry(2);
            cx.notify()
        });
        let mut moved = false;
        let mut last = origin;
        for _ in 0..64 {
            let marks = replay::mock_positions(cx);
            let at = first(&marks, "path-value");
            moved |= (at[1] - origin[1]).abs() > 1.;
            last = at;
        }
        assert!(moved, "details never moved");
        assert_eq!(last, origin);
    })
}
/// First run appearance has a quiet translucent rail.
#[test]
fn polish_default_transparency() {
    offline(|s, _, _| assert_eq!(s.appearance.transparency(), 0.16));
}

/// Each group has its own inset body with four rounded outer tile corners.
#[test]
fn grouped_memory_cards_keep_their_insets() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(1);
            cx.notify()
        });
        for [w, h] in [data().window, data().compact] {
            cx.simulate_resize(size(px(w), px(h)));
            let at = replay::mock_positions(cx);
            assert!(at.iter().filter(|v| v.0 == "allocation").count() > 4);
            let groups = view.read_with(cx, |s, _| s.allocations().len());
            assert!(groups > 1);
            assert_eq!(
                at.iter().filter(|v| v.0 == "tile-round").count(),
                4 * groups
            );
            let label = first(&at, "memory-label");
            let tile = first(&at, "allocation");
            let f = Frame::new(w, h, false);
            assert_eq!(tile[0], label[0]);
            assert_eq!(tile[0] - f.x, ui().margin);
        }
    })
}
/// A scrolled inner settings pane has a visible leading boundary even when the page stands still.
#[test]
fn polish_inner_edge_follows_the_form() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(MODEL_FORM);
            cx.notify()
        });
        frame(cx);
        view.update(cx, |s, cx| {
            s.model_form.scroll.bump(100., true, s.d);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        assert!(
            view.read_with(cx, |s, _| s.model_form.scroll.position() > 0.
                && s.scroll.position() == 0.)
        );
        assert!(marks.iter().any(|v| v.0 == "form-edge"));
        view.update(cx, |s, cx| {
            s.model_form.scroll.bump(-100., true, s.d);
            cx.notify()
        });
        assert!(
            !replay::mock_positions(cx)
                .iter()
                .any(|v| v.0 == "form-edge")
        );
    })
}
/// Choosing a destination is separate from removing a directory.
#[test]
fn polish_destination_is_a_picker() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(LIBRARY);
            s.library_tab(1);
            s.library.folders.push("new".into());
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        assert!(marks.iter().any(|v| v.0 == "destination-picker"));
        assert!(marks.iter().any(|v| v.0 == "remove-folder"));
    })
}

/// The old form must leave from its current scroll position, including when reversing.
#[test]
fn polish_scrolled_checkpoint_exit() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(MODEL_FORM);
            cx.notify()
        });
        frame(cx);
        view.update(cx, |s, cx| {
            s.model_form.scroll.bump(10000., true, s.d);
            cx.notify()
        });
        let before = replay::mock_positions(cx);
        let origin = first(&before, "lookup-input");
        let relative = origin[1] - first(&before, "checkpoint-heading")[1];
        view.update(cx, |s, cx| {
            s.d.reduced = false;
            s.choose_entry(2);
            cx.notify()
        });
        let marks = replay::mock_positions(cx);
        let ys = |key: &str| {
            marks
                .iter()
                .filter(|(k, _)| *k == key)
                .map(|(_, p)| p[1])
                .collect::<Vec<_>>()
        };
        let labels = ys("checkpoint-heading");
        let fields = ys("lookup-input");
        let offset = fields
            .iter()
            .flat_map(|field| labels.iter().map(move |heading| field - heading))
            .map(|dy| (dy - relative).abs())
            .fold(f32::INFINITY, f32::min);
        assert!(
            offset <= 1.,
            "{origin:?}, {relative} relative to heading. Fields {fields:?} headings {labels:?}"
        );
        view.update(cx, |s, cx| {
            s.choose_entry(1);
            cx.notify()
        });
        for _ in 0..64 {
            frame(cx)
        }
        let returned = first(&replay::mock_positions(cx), "lookup-input");
        assert_eq!(returned, origin);
        view.update(cx, |s, cx| {
            s.d.reduced = true;
            s.choose_entry(2);
            cx.notify()
        });
        let next = replay::mock_positions(cx);
        assert_eq!(next.iter().filter(|m| m.0 == "lookup-input").count(), 1);
    })
}

/// A narrow allocation still has a readable key, even when the map is crowded.
#[test]
fn startup_compact_allocations_have_a_key() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.active = (1..s.library.entries.len()).collect();
            s.go(1);
            cx.notify();
        });
        let [w, h] = data().compact;
        cx.simulate_resize(size(px(w), px(h)));
        let marks = replay::mock_positions(cx);
        assert!(
            marks.iter().any(|m| m.0 == "allocation-key"),
            "no secondary key for small tiles"
        );
    })
}

/// The divider, action faces and lower card edge must have equal clearance.
#[test]
fn geometry_reader_actions_fit_the_footer() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(MODELS);
            s.session = 1;
            s.canvas.reader_open = true;
            cx.notify()
        });
        for [w, h] in [data().window, data().compact] {
            cx.simulate_resize(size(px(w), px(h)));
            let marks = replay::mock_positions(cx);
            let top = first(&marks, "reader-divider")[1];
            let bottom = first(&marks, "page-end")[1];
            let buttons = marks
                .iter()
                .filter(|m| m.0 == "reader-action")
                .collect::<Vec<_>>();
            assert!(buttons.len() >= 2);
            for (_, p) in buttons {
                assert_eq!([p[1] - top, bottom - p[1] - ui().control], [ui().margin; 2]);
            }
        }
    });
}
/// The visible end of a partly filled bar is rounded at its actual value.
#[test]
fn geometry_expert_segments_have_rounded_internal_tails() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(MODELS);
            s.experts = true;
            cx.notify()
        });
        frame(cx);
        let (scale, quads) = cx.update(|w, _| (w.scale_factor(), w.painted_quads()));
        let full = 5. * ui().control;
        let starts = quads
            .iter()
            .filter(|q| {
                (q.bounds.size.width.as_f32() / scale - full).abs() < 0.5
                    && q.bounds.size.height.as_f32() / scale < ui().control
            })
            .collect::<Vec<_>>();
        assert!(!starts.is_empty());
        let partial = quads.iter().any(|q| {
            let b = q.bounds;
            b.size.width.as_f32() / scale < full - 1.
                && b.size.width > b.size.height
                && starts
                    .iter()
                    .any(|s| s.bounds.origin == b.origin && s.bounds.size.height == b.size.height)
                && q.content_mask.bounds.right() >= b.right()
                && q.corner_radii.top_right.as_f32() >= b.size.height.as_f32() / 2. - 0.51
        });
        assert!(
            partial,
            "expert layers still end at straight clip boundaries"
        );
    });
}
/// Settings and lifecycle actions remain visible independently of the scroll offset.
#[test]
fn geometry_settings_and_server_actions_stay_above_the_bottom_inset() {
    preview(|view, cx, f| {
        for page in [
            0, 1, 2, MODELS, SETTINGS, MODEL_FORM, TOOLS, CLIENTS, APPEARANCE,
        ] {
            view.update(cx, |s, cx| {
                s.go(page);
                cx.notify()
            });
            frame(cx);
            view.update(cx, |s, cx| {
                s.scroll.bump(800., true, s.d);
                cx.notify()
            });
            let marks = replay::mock_positions(cx);
            let ends = marks
                .iter()
                .filter(|m| m.0 == "action-end")
                .collect::<Vec<_>>();
            assert!(!ends.is_empty(), "page {page}");
            for (_, p) in ends {
                assert_eq!(f.height - p[1], ui().margin, "page {page}");
            }
        }
    })
}

/// The map must keep labeled allocations legible when the fixed command row is visible.
#[test]
fn geometry_compact_memory_uses_the_area_next_to_stop() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.go(1);
            cx.notify();
        });
        for [w, h] in [data().minimum, data().compact] {
            cx.simulate_resize(size(px(w), px(h)));
            let marks = replay::mock_positions(cx);
            let f = Frame::new(w, h, false);
            let [x, y] = first(&marks, "memory-readings");
            let [right, bottom] = first(&marks, "memory-readings-end");
            assert_eq!(x, f.x);
            assert!(y >= f.content_bottom() && bottom <= f.height);
            assert!(right + ui().margin <= first(&marks, "page-action")[0]);
            assert_eq!(first(&marks, "memory-label")[1], f.y + ui().margin);
        }
    });
}

/// Retain active click targets through confirmation, Escape and a stopped startup page.
#[test]
fn geometry_footer_clicks_do_not_navigate_or_scroll() {
    preview(|view, cx, _| {
        let m = ui();
        for [w, h] in [data().compact, data().window] {
            cx.simulate_resize(size(px(w), px(h)));
            view.update(cx, |s, cx| {
                s.go(2);
                cx.notify()
            });
            frame(cx);
            let power = point(
                px(w - m.margin - m.wide_action() / 2.),
                px(h - m.action_band() / 2.),
            );
            let press = |cx: &mut gpui::VisualTestContext| {
                cx.simulate_click(power, Default::default());
                frame(cx);
            };
            press(cx);
            view.read_with(cx, |s, _| assert!(s.running && s.stop_armed && s.page == 2));
            cx.simulate_keystrokes("escape");
            frame(cx);
            view.read_with(cx, |s, _| {
                assert!(s.running && !s.stop_armed && s.page == 2)
            });
            press(cx);
            press(cx);
            view.read_with(cx, |s, _| assert!(!s.running && s.page == 0));
            press(cx);
            view.read_with(cx, |s, _| {
                assert!(s.running && s.page == 0 && s.live.is_none())
            });
        }
    })
}

/// With no loaded configuration, Save and Restart both stop at validation before any I/O.
#[test]
fn geometry_settings_footer_keeps_save_reset_and_restart_separate() {
    preview(|view, cx, f| {
        view.update(cx, |s, cx| {
            s.live = Some(live::Live::unconnected(
                Default::default(),
                Default::default(),
            ));
            s.go(SETTINGS);
            cx.notify();
        });
        frame(cx);
        let marks = replay::mock_positions(cx);
        let mut faces: Vec<_> = marks
            .iter()
            .filter(|m| m.0 == "page-action")
            .map(|m| m.1)
            .collect();
        faces.sort_by(|a, b| a[0].total_cmp(&b[0]));
        assert_eq!(faces.len(), 3);
        for (i, [x, y]) in faces.into_iter().enumerate() {
            assert_eq!(y, f.height - ui().margin - ui().control);
            cx.simulate_click(
                point(px(x + ui().control), px(y + ui().control / 2.)),
                Default::default(),
            );
            frame(cx);
            view.read_with(cx, |s, _| {
                let msg = s.message.as_deref().expect("button response");
                assert!(
                    msg.starts_with(if i == 1 {
                        "Defaults selected"
                    } else {
                        "Settings could not be read"
                    }),
                    "{i} {msg}"
                );
                assert!(s.forms.loaded.is_none() && s.page == SETTINGS);
            });
        }
    });
}

/// Changing quantization always leaves a visible inline reuse control.
mod cache_tag;

#[test]
fn shared_states_use_identical_frame_before_start() {
    let [w, h] = data().window;
    let f = Frame::new(w, h, false);
    assert_eq!(f.for_page(SAVED).h, f.for_page(MODELS).h);
}
