//! Desktop interaction tests for automatic and explicit cache tags.
use super::*;

/// Automatic naming follows the selected experts even while the editor stays open.
#[test]
fn single_tag_shows_the_effective_variant() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.configured = Some(1);
            s.library.entries[1].dir = "model/DeepSeek-V4.1-Flash-1214".into();
            s.library.entries[1].model_type = Some("deepseek_v41".into());
            s.go(MODEL_FORM);
            cx.notify();
        });
        for (source, suffix) in [
            ("Checkpoint", "mxfp4"),
            (
                "a/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf",
                "iq1_m",
            ),
            ("b/Q2_K_XL.gguf", "q2_k_xl"),
        ] {
            view.update(cx, |s, cx| {
                let prefix = s.scope(MODEL_FORM);
                s.forms
                    .values
                    .insert(format!("{prefix}experts"), source.into());
                cx.notify();
            });
            let marks = replay::mock_positions(cx);
            view.read_with(cx, |s, cx| {
                let path = s.scope(MODEL_FORM) + "state_tag";
                assert_eq!(
                    s.forms.fields[&path].read(cx).edit.text,
                    format!("deepseek-v4.1-flash-1214-{suffix}")
                );
            });
            assert!(marks.iter().any(|m| m.0 == "cache-tag"));
            assert!(marks.iter().all(|m| m.0 != "cache-sharing"));
        }
    });
}

/// Build the same first-shard metadata the Files tab uses for selection.
fn experts(name: &str, count: usize, found: usize, first: bool) -> library::Bundle {
    library::Bundle {
        name: name.into(),
        experts: Some(library::ExpertFiles {
            first: first.then(|| format!("{name}-00001-of-{count:05}.gguf").into()),
            found,
            total: count,
        }),
        bytes: found as u64,
        download: None,
        missing: Vec::new(),
        sources: Vec::new(),
        state: if found == count {
            Presence::Unverified
        } else {
            Presence::Partial
        },
    }
}

/// List complete sets, omitting the active variant and sets without a first file.
#[test]
fn single_tag_lists_matching_experts() {
    preview(|view, cx, _| {
        view.update(cx, |s, _| {
            let model = &mut s.library.entries[1];
            let path = format!("models/{}/", model.dir);
            model.parts = vec![
                experts("IQ1_M", 2, 2, true),
                experts("Q2_K_XL", 2, 2, true),
                experts("other", 2, 1, false),
            ];
            s.forms
                .values
                .insert(format!("{path}state_tag"), "session".into());
            assert_eq!(
                s.tag_peers(1, &s.tag_group("session")),
                ["IQ1_M", "Q2_K_XL"]
            );
            s.forms
                .values
                .insert(format!("{path}experts"), "IQ1_M-00001-of-00002.gguf".into());
            assert_eq!(
                s.tag_peers(1, &s.tag_group("session")),
                ["MXFP4", "Q2_K_XL"]
            );
        });
    });
}

/// A missing final shard need not contain any of the expert tensors the server uses.
#[test]
fn single_tag_reports_selectable_split_experts() {
    preview(|view, cx, _| {
        view.update(cx, |s, _| {
            let model = &mut s.library.entries[1];
            let key = format!("models/{}/state_tag", model.dir);
            model.parts = vec![
                experts("IQ1_M", 5, 4, true),
                experts("Q2_K_XL", 7, 6, true),
                experts("NoFirst", 5, 4, false),
            ];
            s.forms.values.insert(key, "group".into());
            assert_eq!(s.tag_peers(1, &s.tag_group("group")), ["IQ1_M", "Q2_K_XL"]);
        });
    });
}

/// The user can deliberately accept a duplicate tag or return to automatic naming.
#[test]
fn single_tag_collisions_require_a_choice() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.library.entries[2].dir = "vendor/Qwen4-FP8".into();
            s.library.entries[3].dir = "other/Qwen4-FP8".into();
            s.choose_entry(2);
            s.go(MODEL_FORM);
            cx.notify();
        });
        let key = "models/vendor/Qwen4-FP8/state_tag";
        for expected in ["qwen4-fp8", ""] {
            let marks = replay::mock_positions(cx);
            assert!(marks.iter().any(|m| m.0 == "tag-hint"));
            let [x, y] = first(&marks, "reset-tag");
            let [r, b] = first(&marks, "reset-tag-end");
            view.read_with(cx, |s, cx| {
                assert_eq!(
                    s.tag_peers(2, &s.tag_group("qwen4-fp8")),
                    vec![s.library.entries[3].name.clone()]
                );
                assert_eq!(s.forms.fields[key].read(cx).edit.text, "qwen4-fp8");
            });
            cx.simulate_click(
                point(px((x + r) / 2.), px((y + b) / 2.)),
                Default::default(),
            );
            frame(cx);
            view.read_with(cx, |s, _| assert_eq!(s.forms.get(key, ""), expected));
        }
    });
}

/// Editing a tag opts into a named group. Reset restores automatic naming on the selected row.
#[test]
fn single_tag_edit_switch_experts_and_reset() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.configured = Some(1);
            s.go(MODEL_FORM);
            cx.notify();
        });
        frame(cx);
        let path = view.read_with(cx, |s, _| s.scope(MODEL_FORM) + "state_tag");
        view.update(cx, |s, cx| {
            assert_eq!(s.forms.get(&path, ""), "");
            s.forms.fields[&path].update(cx, |v, cx| v.set("project", cx));
        });
        frame(cx);
        view.update(cx, |s, cx| {
            assert_eq!(s.forms.get(&path, ""), "project");
            let other = &s.library.entries[2];
            s.forms
                .values
                .insert(format!("models/{}/state_tag", other.dir), "project".into());
            assert!(
                s.tag_peers(1, &s.tag_group("project")).is_empty(),
                "different architectures cannot share"
            );
            s.library.entries[2].model_type = Some("deepseek_v41".into());
            let key = s.scope(MODEL_FORM) + "experts";
            s.forms.values.insert(key, "weights/Q2_K_XL.gguf".into());
            cx.notify();
        });
        let marks = replay::mock_positions(cx);
        view.read_with(cx, |s, cx| {
            assert_eq!(s.forms.fields[&path].read(cx).edit.text, "project");
            assert!(
                s.tag_peers(1, &s.tag_group("project"))
                    .contains(&s.library.entries[2].name)
            );
        });
        let [x, y] = first(&marks, "reset-tag");
        let [r, b] = first(&marks, "reset-tag-end");
        cx.simulate_click(
            point(px((x + r) / 2.), px((y + b) / 2.)),
            Default::default(),
        );
        frame(cx);
        view.read_with(cx, |s, cx| {
            assert_eq!(s.forms.get(&path, ""), "");
            assert!(
                s.forms.fields[&path]
                    .read(cx)
                    .edit
                    .text
                    .ends_with("-q2_k_xl")
            );
            assert_eq!(
                s.forms.get(
                    &format!("models/{}/state_tag", s.library.entries[2].dir),
                    ""
                ),
                "project"
            );
        });
    });
}

/// A checkout outside the Library can still own a configured tag.
#[test]
fn tag_menu_includes_unlisted_configured_checkpoints() {
    preview(|view, cx, _| {
        view.update(cx,|s,_|{
            s.forms.loaded=serde_json::json!({"models":[{"id":"alias","model":"external/Qwen4-35B-A3B-FP8","state_tag":"work"}]}).as_object().cloned();
            assert!(s.tag_peers(2, &s.tag_group("work")).iter().any(|m|m.contains("Qwen4-35B-A3B-FP8")));
        });
    });
}

/// Every editable cache tag has an accessible trigger for the shared picker.
#[test]
fn tag_menu_opens_from_model_settings() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.choose_entry(2);
            s.go(MODEL_FORM);
            cx.notify();
        });
        let marks = replay::mock_positions(cx);
        let [x, y] = first(&marks, "tag-picker");
        cx.simulate_click(
            point(px(x + ui().unit), px(y + ui().unit)),
            Default::default(),
        );
        frame(cx);
        view.read_with(cx, |s, _| assert!(s.tabs.open));
    });
}

/// Exercise selection, filtering, creating and reverting without a server or real files.
#[test]
fn tag_menu_uses_all_models_and_edits_only_the_open_checkpoint() {
    preview(|view, cx, _| {
        let models = serde_json::json!({"models":[
            {"model":"outside/Qwen4-35B-A3B-FP8","id":"writer","state_tag":"Project A"},
            {"model":"elsewhere/Qwen4-35B-A3B-NVFP4","id":"assistant","state_tag":"Project A"},
            {"model":"vendor/DeepSeek-V4.1-Flash-1214","experts":"store/Flash-UD-IQ1_M-00001-of-00005.gguf","state_tag":"Tests"},
            {"model":"archive/other","state_tag":"project a"}
        ]});
        view.update(cx, |s, cx| {
            s.forms.loaded = models.as_object().cloned();
            s.choose_entry(2);
            s.go(MODEL_FORM);
            let other = &s.library.entries[3];
            s.forms
                .values
                .insert(format!("models/{}/state_tag", other.dir), "Pending".into());
            cx.notify()
        });
        let key = view.read_with(cx, |s, _| s.scope(MODEL_FORM) + "state_tag");
        let marks = replay::mock_positions(cx);
        let editor = first(&marks, "cache-tag");
        assert!(
            marks
                .iter()
                .any(|(n, p)| *n == "monospaced" && *p == editor),
            "tag needs the code font"
        );
        assert!(
            !marks
                .iter()
                .any(|(n, p)| *n == "monospaced" && *p == first(&marks, "tag-hint"))
        );
        let open = |cx: &mut gpui::VisualTestContext| {
            let marks = replay::mock_positions(cx);
            let [x, y] = first(&marks, "tag-picker");
            let [r, b] = first(&marks, "tag-picker-end");
            cx.simulate_click(
                point(px((x + r) / 2.), px((y + b) / 2.)),
                Default::default(),
            );
            frame(cx);
            assert!(view.read_with(cx, |s, _| s.tabs.open));
        };
        let filter = |cx: &mut gpui::VisualTestContext, query: &str| {
            view.update(cx, |s, cx| {
                s.tabs.query.update(cx, |q, cx| q.set(query, cx))
            });
            frame(cx);
        };
        open(cx);
        view.read_with(cx, |s, _| {
            let titles = s
                .tag_options("")
                .0
                .iter()
                .map(|t| t.title())
                .collect::<Vec<_>>();
            assert_eq!(
                titles,
                [
                    "Automatic",
                    "Pending",
                    "Project A",
                    "Tests",
                    "project a",
                    "Create tag…"
                ]
            );
            for (query, tag) in [
                ("writer", "Project A"),
                ("NVFP4", "Project A"),
                ("IQ1_M", "Tests"),
            ] {
                assert_eq!(s.tag_options(query).0[0].title(), tag);
            }
        });
        filter(cx, "writer");
        cx.simulate_keystrokes("enter");
        frame(cx);
        view.read_with(cx, |s, _| {
            assert_eq!(s.forms.get(&key, ""), "Project A");
            assert!(!s.tabs.open);
            assert_eq!(s.forms.loaded.as_ref(), models.as_object());
            assert_eq!(
                s.forms.get(
                    &format!("models/{}/state_tag", s.library.entries[3].dir),
                    ""
                ),
                "Pending"
            );
        });
        let marks = replay::mock_positions(cx);
        assert!(marks.iter().filter(|(n, _)| *n == "tag-owner").count() >= 2);
        open(cx);
        filter(cx, "CaseSensitive-New");
        cx.simulate_keystrokes("enter");
        frame(cx);
        assert_eq!(
            view.read_with(cx, |s, _| s.forms.get(&key, "").to_owned()),
            "CaseSensitive-New"
        );
        open(cx);
        filter(cx, "writer");
        cx.simulate_keystrokes("escape");
        frame(cx);
        assert_eq!(
            view.read_with(cx, |s, _| s.forms.get(&key, "").to_owned()),
            "CaseSensitive-New"
        );
        open(cx);
        let [x, y] = first(&replay::mock_positions(cx), "tag-option");
        cx.simulate_click(
            point(px(x + ui().margin), px(y + ui().margin)),
            Default::default(),
        );
        frame(cx);
        view.read_with(cx, |s, _| assert_eq!(s.forms.get(&key, ""), ""));
    })
}

/// The menu remains inside the content area with overflow, and an outside click cancels.
#[test]
fn tag_menu_handles_large_configurations() {
    preview(|view, cx, _| {
        for [width, height] in [data().window, data().compact, data().minimum] {
            cx.simulate_resize(size(px(width), px(height)));
            view.update(cx,|s,cx|{
                s.forms.loaded=serde_json::json!({"models":(0..80).map(|i|
                    serde_json::json!({"model":format!("outside/model-{i}"),"state_tag":format!("tag-{i:02}")})).collect::<Vec<_>>()}).as_object().cloned();
                s.choose_entry(2);
                s.go(MODEL_FORM);
                cx.notify()
            });
            frame(cx);
            view.update(cx, |s, cx| {
                s.open_tags(2, cx);
                cx.notify()
            });
            let marks = replay::mock_positions(cx);
            let [x, y] = first(&marks, "tag-menu");
            let [right, bottom] = first(&marks, "tag-menu-end");
            assert!(
                x >= 0. && y >= 0. && right <= width + 0.5 && bottom <= height + 0.5,
                "{width} {height} => {x} {y} {right} {bottom}"
            );
            view.read_with(cx, |s, _| assert!(s.tabs.results.max > 0.));
            cx.simulate_keystrokes("down down down down down down down down down down");
            frame(cx);
            view.read_with(cx, |s, _| assert!(s.tabs.results.position() > 0.));
            cx.simulate_click(point(px(ui().margin), px(height / 2.)), Default::default());
            frame(cx);
            view.read_with(cx, |s, _| assert!(!s.tabs.open));
        }
    })
}

/// Re-selecting a saved name without a serving alias keeps it in the saved count.
#[test]
fn tag_menu_reselect_preserves_the_saved_assignment() {
    preview(|view, cx, _| {
        view.update(cx, |s, _| {
            let model = &s.library.entries[2];
            let path = s.library.root.join(&model.dir);
            let prefix = format!("models/{}/", model.dir);
            s.forms.loaded = serde_json::json!({"models":[{"model":path,"state_tag":"Saved"}]})
                .as_object()
                .cloned();
            s.forms.values.insert(format!("{prefix}serve"), "on".into());
            s.forms
                .values
                .insert(format!("{prefix}state_tag"), "Saved".into());
            s.forms.baseline = s.forms.values.clone();
            s.set_cache_tag(2, "Saved");
            let group = s.tag_group("Saved");
            assert_eq!(group.models.len(), 1);
            assert!(!group.models[0].pending);
        });
    });
}
/// A draft can be entered while the checkpoint is still disabled.
#[test]
fn tag_menu_lists_pending_edit_before_enabling() {
    preview(|view, cx, _| {
        view.update(cx, |s, _| {
            let model = &s.library.entries[2];
            let key = format!("models/{}/serve", model.dir);
            s.forms.values.insert(key, "off".into());
            s.forms.baseline = s.forms.values.clone();
            s.set_cache_tag(2, "New project");
            let group = s.tag_group("New project");
            assert_eq!(group.models.len(), 1);
            assert!(group.models[0].pending);
        });
    });
}

/// Starting a fresh tag selects the field but does not write an override until typing.
#[test]
fn tag_menu_create_focuses_the_editable_name() {
    preview(|view, cx, _| {
        view.update(cx, |s, cx| {
            s.choose_entry(2);
            s.go(MODEL_FORM);
            cx.notify()
        });
        frame(cx);
        view.update(cx, |s, cx| {
            s.open_tags(2, cx);
            cx.notify()
        });
        frame(cx);
        cx.simulate_keystrokes("down enter");
        frame(cx);
        view.read_with(cx, |s, cx| {
            assert!(!s.tabs.open);
            let path = s.scope(MODEL_FORM) + "state_tag";
            assert_eq!(s.forms.get(&path, ""), "");
            let value = &s.forms.fields[&path].read(cx).edit;
            assert_eq!(value.selected, 0..value.text.len());
        });
    })
}

/// A long model name or expert filename stays intact in the narrow settings column.
#[test]
fn tag_menu_wraps_identifiers_without_changing_them() {
    offline(|s, win, _| {
        let width = ui().model_label();
        for value in [
            "Company/checkpoints/Qwen4-35B-A3B-NVFP4",
            "DeepSeek-V4.1-Flash-1214-UD-IQ1_M",
            "Checkpoint/例子/長いパス/model-tag-2026-12-10",
        ] {
            let lines = s.typography.literal_lines(win, value, width);
            assert_eq!(lines.concat(), value);
            for text in &lines {
                assert!(s.typography.literal_width(win, text) <= width, "{text}");
            }
        }
    });
}

/// Two saved assignments of different lengths drive the actual settings row.
fn tag_motion_fixture(view: &Entity<Desktop>, cx: &mut gpui::VisualTestContext) {
    view.update(cx, |s, cx| {
        s.forms.loaded = serde_json::json!({"models":[
            {"model":"other/Qwen4-Alternate","state_tag":"alternate"},
            {"model":"other/Qwen4-FP8","state_tag":"pair"},
            {"model":"other/Flash","state_tag":"many","experts":"IQ1_M.gguf"},
            {"model":"other/Qwen4-NVFP4","state_tag":"many"}
        ]})
        .as_object()
        .cloned();
        s.choose_entry(2);
        s.go(MODEL_FORM);
        cx.notify();
    });
    frame(cx);
}

/// The settings card, its clip and the following card must keep the same insets.
fn tag_frame(cx: &mut gpui::VisualTestContext) -> (f32, usize) {
    let marks = replay::mock_positions(cx);
    let y = first(&marks, "after-tag")[1];
    let bottom = first(&marks, "tag-card-end")[1];
    if let Some((_, end)) = marks.iter().find(|m| m.0 == "tag-details-end") {
        assert!(
            (bottom - end[1] - ui().margin).abs() <= 1.,
            "clip lost its bottom inset"
        );
    }
    assert!(
        (y - bottom - data().space).abs() <= 1.,
        "gap {}",
        y - bottom
    );
    (y, marks.iter().filter(|m| m.0 == "tag-owner").count())
}

/// Use the same update as the picker and reset action.
fn choose_tag(view: &Entity<Desktop>, cx: &mut gpui::VisualTestContext, name: &str, reduced: bool) {
    view.update(cx, |s, cx| {
        s.d.reduced = reduced;
        s.set_cache_tag(2, name);
        cx.notify();
    });
}

/// Reveal and collapse must pass through intermediate heights and keep the departing text.
#[test]
fn tag_motion_keeps_rows_visible_until_collapse_finishes() {
    preview(|view, cx, _| {
        tag_motion_fixture(&view, cx);
        let (closed, owners) = tag_frame(cx);
        assert_eq!(owners, 0);
        choose_tag(&view, cx, "pair", false);
        let opening = (0..60).map(|_| tag_frame(cx)).collect::<Vec<_>>();
        let (open, owners) = *opening.last().unwrap();
        assert!(open > closed && owners >= 2);
        assert!(
            opening.iter().any(|(y, _)| *y > closed && *y < open),
            "tag details jumped from {closed} to {open}"
        );
        assert!(opening.windows(2).all(|p| p[0].0 <= p[1].0));
        choose_tag(&view, cx, "", false);
        let closing = (0..60).map(|_| tag_frame(cx)).collect::<Vec<_>>();
        assert!(
            closing
                .iter()
                .any(|(y, n)| *y < open && *y > closed && *n > 0),
            "collapse removed text early"
        );
        assert!(closing.windows(2).all(|p| p[0].0 >= p[1].0));
        assert_eq!(closing.last(), Some(&(closed, 0)));
        assert!(!view.read_with(cx, |s, _| s.motion.moving()));
    })
}

/// Retarget an existing disclosure without snapping or overshooting either endpoint.
#[test]
fn tag_motion_reverses_changes_height_and_respects_reduced_motion() {
    preview(|view, cx, _| {
        tag_motion_fixture(&view, cx);
        let closed = tag_frame(cx).0;
        choose_tag(&view, cx, "many", true);
        let tall = tag_frame(cx).0;
        choose_tag(&view, cx, "pair", true);
        let short = tag_frame(cx).0;
        assert!(closed < short && short < tall);
        choose_tag(&view, cx, "many", false);
        let mut y = short;
        for _ in 0..4 {
            y = tag_frame(cx).0;
        }
        assert!(
            short < y && y < tall,
            "height changed instantly from {short} to {y}"
        );
        choose_tag(&view, cx, "", false);
        let (shrinking, count) = tag_frame(cx);
        assert!(shrinking > closed && shrinking <= y && count > 0);
        choose_tag(&view, cx, "many", false);
        let growing = tag_frame(cx).0;
        assert!(growing >= shrinking && growing < tall);
        choose_tag(&view, cx, "", true);
        assert_eq!(tag_frame(cx), (closed, 0));
        assert!(!view.read_with(cx, |s, _| s.motion.moving()));
    })
}

/// Editing the text directly can replace the names without changing the card's height.
#[test]
fn tag_motion_replaces_equal_height_content_and_retires_the_old_action() {
    preview(|view, cx, _| {
        tag_motion_fixture(&view, cx);
        choose_tag(&view, cx, "pair", true);
        let (height, count) = tag_frame(cx);
        view.update(cx, |s, cx| {
            s.d.reduced = false;
            let path = s.scope(MODEL_FORM) + "state_tag";
            s.forms.fields[&path].update(cx, |field, cx| field.set("alternate", cx));
        });
        let mut blended = false;
        for _ in 0..60 {
            let (y, n) = tag_frame(cx);
            assert_eq!(y, height);
            blended |= n > count;
        }
        assert!(blended, "equal-height content switched abruptly");
        assert_eq!(tag_frame(cx), (height, count));
        let at = first(&replay::mock_positions(cx), "reset-tag");
        choose_tag(&view, cx, "", false);
        let marks = replay::mock_positions(cx);
        assert!(marks.iter().any(|m| m.0 == "tag-owner"));
        assert!(!marks.iter().any(|m| m.0 == "reset-tag"));
        view.update(cx, |s, _| s.forms.reset.clear());
        cx.simulate_click(
            point(px(at[0] + ui().margin), px(at[1] + ui().margin)),
            Default::default(),
        );
        frame(cx);
        assert!(view.read_with(cx, |s, _| s.forms.reset.is_empty()));
    });
}
