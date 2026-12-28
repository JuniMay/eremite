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
            assert_eq!(s.tag_peers(1, "session"), ["IQ1_M", "Q2_K_XL"]);
            s.forms
                .values
                .insert(format!("{path}experts"), "IQ1_M-00001-of-00002.gguf".into());
            assert_eq!(s.tag_peers(1, "session"), ["MXFP4", "Q2_K_XL"]);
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
            assert_eq!(s.tag_peers(1, "group"), ["IQ1_M", "Q2_K_XL"]);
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
                    s.tag_peers(2, "qwen4-fp8"),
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
                s.tag_peers(1, "project").is_empty(),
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
                s.tag_peers(1, "project")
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
