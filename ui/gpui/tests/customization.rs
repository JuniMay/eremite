//! Public design customization works without creating a window.
use eremite_gpui::{
    Button, ButtonVariant, Design, Paint, Param, Shape, Style, Theme, palette::Palette,
};

/// Embedded defaults and a complete override use the same parser.
#[test]
fn embedded_documents_are_complete_and_reusable() {
    let style = Style::default();
    let theme = Theme::default();
    assert_eq!(
        Style::from_json(include_str!("../assets/style.json")).unwrap(),
        style
    );
    assert_eq!(
        Theme::from_json(include_str!("../assets/theme.json")).unwrap(),
        theme
    );
    assert_eq!(style.overlay("{}").unwrap(), style);
    assert_eq!(theme.overlay("{}").unwrap(), theme);
    assert_eq!(style.get(Param::SelectTint), 0.);
    assert_eq!(Design::default().paper(), 0xffffff);
}

/// The same visual inputs from Rust and JSON resolve to identical controls.
#[test]
fn typed_and_json_styles_share_one_design() {
    let input = r#"{
        "typography":{"size":15,"weight":550,"line_height":1.3},
        "geometry":{"shape":"rounded","clearance":0.18},
        "motion":{"settling_ms":220,"overshoot":0.04},
        "lighting":{"shadow":0.75,"bevel":0.5,"selected_tint":0.2}
    }"#;
    let mut rust = Style::default()
        .with_shape(Shape::Rounded)
        .with_clearance(0.18)
        .unwrap();
    for (k, v) in [
        (Param::Font, 15.),
        (Param::Weight, 550.),
        (Param::Line, 1.3),
        (Param::Settle, 220.),
        (Param::Overshoot, 4.),
        (Param::Shadow, 75.),
        (Param::Bevel, 50.),
        (Param::SelectTint, 20.),
    ] {
        rust = rust.with(k, v).unwrap();
    }
    let from_file = Style::from_json(input).unwrap();
    assert_eq!(rust, from_file);
    let original = Design::default();
    let changed = original.with_style(from_file);
    assert_eq!(changed.shape_mix, 1.);
    assert!(changed.rounded);
    assert_ne!(changed.outer(), original.outer());
    assert_eq!(changed.ink(), original.ink());
    assert_eq!(changed.inset(), changed.content() * 0.18);
    assert_eq!(original.style(), Style::default());
    let local = changed
        .style()
        .overlay(r#"{"typography":{"weight":600}}"#)
        .unwrap();
    assert_eq!(local.get(Param::Weight), 600.);
    assert_eq!(local.get(Param::Font), 15.);
    assert_eq!(changed[Param::Weight], 550.);
}

/// Interleaved light and dark views cannot reuse another view's cached palette.
#[test]
fn colors_are_scoped_and_shapes_are_independent() {
    let original = Design::default();
    let first=Theme::from_json(r##"{"light":{"background":"#FFFDF8","text":"#281A02","accent":"#662200"},"dark":{"accent":"#FAFACD"}}"##).unwrap();
    let second=first.overlay(r##"{"light":{"text":"#123456","raised_surface":["#FEDCBA","#FFEEDD","#778899","#111111"]}}"##).unwrap();
    let a = original.with_theme(first);
    let mut b = original.with_theme(second);
    for _ in 0..3 {
        assert_eq!(a.ink(), 0x281a02);
        assert_eq!(b.ink(), 0x123456);
        assert_eq!(original.ink(), 0x18191d);
        assert_eq!(b.accent(), 0x662200);
        assert_eq!(b.paper(), 0xfffdf8);
        assert_eq!(a.outer(), b.outer());
    }
    assert_eq!(Palette::new(b).raised_surface.top, gpui::rgb(0xfedcba));
    b.dark_mix = 1.;
    assert_eq!(b.accent(), 0xfafacd);
    assert_eq!(b.ink(), original.theme.dark.text);
    assert_eq!(b.paper(), original.theme.dark.background);
    b.dark_mix = 0.5;
    let middle = Palette::new(b).accent;
    assert_eq!(
        middle,
        eremite_gpui::palette::lerp_rgba(gpui::rgb(0x662200), gpui::rgb(0xfafacd), 0.5)
    );
}

/// A local button height is independent of the enclosing style and hit rectangle origin.
#[test]
fn button_and_group_overrides_use_the_same_paint_pass() {
    let page = Design::default();
    let group = page
        .with_shape(Shape::Rounded)
        .with_clearance(0.18)
        .unwrap();
    let paint = Paint::default();
    paint.begin(page);
    let confirm = Button::new("Confirm")
        .variant(ButtonVariant::Primary)
        .height(32.);
    paint.with_design(group, |p, d| {
        assert_eq!(confirm.bounds(d, [4., 5.], 95.), [4., 5., 95., 32.]);
        let _node = confirm.paint(p, d, [4., 5.], 95., (0., 0.).into());
    });
    assert_eq!(
        Button::new("Cancel").bounds(page, [1., 2.], 72.)[3],
        page.outer()
    );
    assert_ne!(page.outer(), group.outer());
}

/// Configuration mistakes name the rejected property and leave the caller untouched.
#[test]
fn invalid_input_is_atomic_and_reports_paths() {
    let style = Style::default();
    for (bad, path) in [
        (
            r#"{"typography":{"size":14,"typo":true}}"#,
            "typography.typo",
        ),
        (r#"{"geometry":{"shape":"square"}}"#, "geometry.shape"),
        (r#"{"geometry":{"clearance":null}}"#, "geometry.clearance"),
        (
            r#"{"geometry":{"check_path":[[0,0,0,0],[1,0,0,1]]}}"#,
            "geometry.check_path",
        ),
        (r#"{"motion":{"settling_ms":0}}"#, "motion.settling_ms"),
        (r#"{"interaction":{"grace_ms":0}}"#, "interaction.grace_ms"),
        (r#"{"geometry":{"clearance":25}}"#, "geometry.clearance"),
        (r#"{"lighting":{"shadows":[[0,0,1]]}}"#, "lighting.shadows"),
        (r#"{"lighting":{"glint":1e100}}"#, "lighting.glint"),
        (r#"{"dial":{"sweep":0}}"#, "dial.sweep"),
        (r#"{"meter":{"columns":0}}"#, "meter.columns"),
        (r#"{"tabs":{}}"#, "tabs"),
        (r#"{"geometry":false}"#, "geometry"),
        ("{", "$"),
    ] {
        assert_eq!(style.overlay(bad).unwrap_err().path, path);
    }
    assert!(style.with(Param::Font, f32::NAN).is_err());
    assert!(style.with_clearance(f32::INFINITY).is_err());
    for (bad, path) in [
        (r##"{"light":{"text":"#fff"}}"##, "light.text"),
        (
            r##"{"dark":{"shadow_contact":"#123456"}}"##,
            "dark.shadow_contact",
        ),
        (r#"{"dark":{"accent":0}}"#, "dark.accent"),
        (r#"{"light":{"accent_mix":[0,1,2,3]}}"#, "light.accent_mix"),
        (r#"{"light":{"border":null}}"#, "light.border"),
        (r#"{"light":{"unknown":1}}"#, "light.unknown"),
        (r#"{"dark":{"raised_surface":[]}}"#, "dark.raised_surface"),
        (
            r#"{"switch":{"knob_shadow_threshold":-1}}"#,
            "switch.knob_shadow_threshold",
        ),
    ] {
        assert_eq!(Theme::from_json(bad).unwrap_err().path, path);
    }
    assert_eq!(style, Style::default());
}

/// Animation settings do not replace host navigation decisions or accessibility preferences.
#[test]
fn host_input_preferences_survive_a_visual_change() {
    let mut view = Design::default();
    view[Param::Branch] = 90.;
    view[Param::Travel] = 3.;
    view.reduced = true;
    view.bounce = false;
    let style = Style::from_json(r#"{"motion":{"settling_ms":200},"dial":{"sweep":180}}"#).unwrap();
    let updated = view.with_style(style);
    assert_eq!(updated[Param::Branch], 90.);
    assert_eq!(updated[Param::Travel], 3.);
    assert!(updated.reduced && !updated.bounce);
    assert_eq!(updated.instruments().dial.sweep, 180.);
    assert_eq!(updated[Param::Settle], 200.);
}
