//! Exercise the public surface from a consumer with no gallery or window state.
use eremite_gpui::{
    Design, Param,
    list::scroll_thumb,
    navigation::Branches,
    track::{Kind, Track},
    widgets::Strip,
};
use std::time::Instant;

/// A caller's labels and child counts determine where keyboard selection can go.
#[test]
fn menus_follow_the_callers_data() {
    let mut menu = Branches::new([0, 2, 1]);
    menu.show();
    menu.key("down");
    menu.key("right");
    menu.key("down");
    menu.key("enter");
    assert_eq!(menu.selected, Some((1, 1)));
    menu.show();
    menu.key("up");
    menu.key("enter");
    assert_eq!(menu.selected, Some((0, 0)));
    assert!(!menu.open);
    let mut empty = Branches::new([]);
    empty.show();
    empty.key("down");
    assert!(!empty.open && empty.selected.is_none());
}

/// A narrow host can temporarily leave the track with no usable length.
#[test]
fn collapsed_track_keeps_its_selection() {
    let now = Instant::now();
    let mut track = Track::new(Kind::Tab, 1., 2., 0., 1., now);
    let d = Design::default();
    let strip = Strip::new([12., 7., 0., d.outer()], d, 3);
    strip.attach(&mut track, d);
    track.begin(strip.start, now);
    track.end(strip.start, now);
    assert_eq!(track.selected, 1.);
    assert!(track.center().is_finite());
}

/// Sizes, offsets and thumb bounds follow host geometry.
#[test]
fn custom_bounds_are_independent_of_gallery_dimensions() {
    let mut d = Design::default();
    d[Param::Icon] = 22.;
    d[Param::Clearance] = 18.;
    let row = Strip::new([25., 12., 261., d.outer()], d, 5);
    let last = row.cell(4);
    assert!((last[0] + last[2] + d.inset() - 286.).abs() < 0.001);
    assert_eq!(scroll_thumb(10., d.list_row(), 5), (0., 10.));
    assert_eq!(scroll_thumb(48., d.list_row(), 0), (0., 48.));
}

/// Independent tab insets change painted and interactive bounds together.
#[test]
fn tab_insets_preserve_inputs_across_scales() {
    let original = Design::default();
    for fraction in [None, Some(0.), Some(1. / 16.), Some(0.15)] {
        let style = original.style().with_tab_inset(fraction).unwrap();
        for factor in [0.75, 1., 2.] {
            let d = original.with_style(style).scaled(factor);
            let h = d.outer();
            let gap = fraction.map_or(d.inset(), |p| p * h);
            let width = h * 8.;
            let strip = Strip::new([0., 0., width, h], d, 4);
            for n in 0..4 {
                let mut t = Track::new(Kind::Tab, n as f32, 3., 0., 0., Instant::now());
                strip.attach(&mut t, d);
                let [x, y, w, face] = strip.cell(n);
                assert_eq!(t.size(), (w, face));
                assert_eq!(face, h - 2. * gap);
                assert_eq!(y, gap);
                assert!((x + w / 2. - t.center()).abs() < 0.001);
                if n == 0 {
                    assert!((x - gap).abs() < 0.001)
                }
                if n == 3 {
                    assert!((width - x - w - gap).abs() < 0.001)
                }
            }
            assert_eq!(d.row(), original.scaled(factor).row());
            assert_eq!(d.outer(), original.scaled(factor).outer());
        }
    }
}
