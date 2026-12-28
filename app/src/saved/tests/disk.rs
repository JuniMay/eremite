//! Run the shared window against real settings, inventories and tokenizer files.
use super::Fixture;
use crate::{
    Desktop, Library, data,
    live::Live,
    replay::{
        self,
        saved_states::{self, STEPS, Step},
    },
};
use gpui::{TestAppContext, VisualTestContext, px, size};
use serde_json::Value;
use std::{path::Path, process::Command};

/// Generate the same inputs the native check uses, with no dependence on HOME.
fn generate(folder: &Path) {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/saved-states-fixture.py");
    let mut cmd =
        Command::new(std::env::var_os("EREMITE_TEST_PYTHON").unwrap_or_else(|| "python3".into()));
    cmd.args(["-I", "-B"])
        .arg(script)
        .arg("--write")
        .arg(folder);
    assert!(cmd.status().expect("fixture generator").success());
}

/// Wait for the real background reader and collect GPUI's last rendered accessibility tree.
fn screen(cx: &mut VisualTestContext) -> Vec<Value> {
    cx.run_until_parked();
    replay::mock_positions(cx);
    let json = cx.update(|w, _| w.debug_a11y_tree_json().expect("no rendered frame"));
    let tree: Value = serde_json::from_str(&json).unwrap();
    tree["nodes"]
        .as_object()
        .unwrap()
        .values()
        .map(|n| n["aria"].clone())
        .collect()
}

/// Drive the same button the native replay sees at the center of the painted label.
fn click(cx: &mut VisualTestContext, key: crate::Id, label: &str) {
    cx.run_until_parked();
    let center = saved_states::center(cx, key, label);
    cx.simulate_click(center, Default::default());
    cx.run_until_parked();
}

/// Inspect GPUI's internal control semantics without connecting to the OS.
fn clickable(node: &Value, role: &str, label: &str) -> bool {
    node["role"] == role
        && node["label"] == label
        && node["on_action"]
            .as_array()
            .is_some_and(|actions| actions.iter().any(|action| action == "Click"))
}

/// Check the selected model independently from the control that changes the decoder.
fn expect(cx: &mut VisualTestContext, tab: &str, button: Option<&str>, text: &str) {
    let nodes = screen(cx);
    let labels: Vec<_> = nodes.iter().filter_map(|n| n["label"].as_str()).collect();
    assert!(
        nodes
            .iter()
            .any(|node| clickable(node, "Tab", tab) && node["selected"] == true),
        "missing selected tab {tab}: {labels:?}"
    );
    if let Some(label) = button {
        assert!(
            nodes.iter().any(|node| clickable(node, "Button", label)),
            "missing button {label}: {labels:?}"
        );
    } else {
        assert!(!labels.contains(&"Choose tokenizer…"));
    }
    assert!(
        nodes
            .iter()
            .any(|n| n["role"] == "Label" && n["label"].as_str().is_some_and(|s| s.contains(text))),
        "missing {text}: {labels:?}"
    );
}

/// Cold launch the ordinary window without starting an HTTP subscription or a menu.
#[test]
fn saved_states_from_disk() {
    let temp = Fixture::new("disk-ui");
    let home = temp.0.join("cold start");
    generate(&home);
    let mut platform = TestAppContext::single();
    let (_view, cx) = platform.add_window_view(|w, cx| {
        let live = Live::unconnected(home.join("server.json"), home.join("server.log"));
        // Guard against opening a network subscription if the fixture changes.
        assert!(eremite_app::connection::read_server_settings(&live.path).is_err());
        let mut desktop = Desktop::new(Library::open(home.join("models")), false, w, cx);
        desktop.d.reduced = true;
        desktop.connect(live, w, cx, true);
        desktop
    });
    cx.simulate_accessibility_activation();
    let [w, h] = data().window;
    cx.simulate_resize(size(px(w), px(h)));
    for &step in STEPS {
        match step {
            Step::Click(id, label) => {
                if id == ("raw", 1) {
                    let controls = screen(cx);
                    for name in ["Formatted", "Raw", "Refresh", "Saved state 2"] {
                        assert!(
                            controls.iter().any(|n| clickable(n, "Button", name)),
                            "{name} is not actionable"
                        );
                    }
                }
                click(cx, id, label);
            }
            Step::Dismiss(name) => {
                assert!(
                    screen(cx)
                        .iter()
                        .any(|n| clickable(n, "Button", name) && n["selected"] == true)
                );
                cx.simulate_keystrokes("escape");
            }
            Step::Pick(name, direction) => {
                assert!(
                    screen(cx).iter().any(|n| clickable(n, "Button", name)),
                    "missing {name}"
                );
                cx.simulate_keystrokes(&format!("{direction} enter"));
            }
            Step::Read(tab, button, Ok(text) | Err(text)) => expect(cx, tab, button, text),
            Step::Refresh => {
                saved_states::replace_index(&home).unwrap();
                click(cx, ("saved-refresh", 0), "Refresh");
            }
        }
    }
}
