//! Scripted events stay within the test window. Save frames only in snapshot builds.
use super::*;
/// Start the next scripted step on a fresh frame after dispatching input.
fn next(view: Entity<Gallery>, step: usize, w: &mut Window) {
    w.on_next_frame(move |w, cx| exercise(view, step, Instant::now(), w, cx));
}
/// Step through the selected in-process interaction checks.
pub(super) fn exercise(
    view: Entity<Gallery>,
    step: usize,
    since: Instant,
    w: &mut Window,
    cx: &mut App,
) {
    use gpui::{EntityInputHandler, PlatformInput};
    let flags = &view.read(cx).flags;
    let pickers = flags.contains("--picker-check");
    let compare = flags.contains("--theme-check");
    let wait = if compare {
        380
    } else {
        match step {
            0 | 1 | 6 | 7 | 9 | 11 | 16 | 18 | 25 | 27 | 32 | 35 | 43 | 48 | 50 | 53 | 55 | 59
            | 60 => 480,
            15 | 19 | 21 | 24 | 45 | 69 => 95,
            64 | 65 | 71 | 72 | 76 | 78 | 79 | 81 | 82 | 83 | 86 => 460,
            67 => 130,
            _ => 240,
        }
    };
    if since.elapsed() < std::time::Duration::from_millis(wait) {
        w.on_next_frame(move |w, cx| exercise(view, step, since, w, cx));
        return;
    }

    let fail = |why: &str| {
        eprintln!("Component step {step} failed: {why}");
        std::process::exit(1)
    };
    let mouse = |phase, x, y, w: &mut Window, cx: &mut App| {
        let position = point(px(x), px(y));
        let button = MouseButton::Left;
        w.dispatch_event(
            match phase {
                0 => PlatformInput::MouseDown(MouseDownEvent {
                    button,
                    position,
                    modifiers: Default::default(),
                    click_count: 1,
                    first_mouse: false,
                }),
                1 => PlatformInput::MouseMove(MouseMoveEvent {
                    pressed_button: Some(button),
                    position,
                    modifiers: Default::default(),
                }),
                _ => PlatformInput::MouseUp(MouseUpEvent {
                    button,
                    position,
                    modifiers: Default::default(),
                    click_count: 1,
                }),
            },
            cx,
        );
    };
    let key = |name: &str, w: &mut Window, cx: &mut App| {
        w.dispatch_event(
            PlatformInput::KeyDown(KeyDownEvent {
                keystroke: gpui::Keystroke {
                    key: name.to_string(),
                    key_char: None,
                    modifiers: Default::default(),
                },
                is_held: false,
                prefer_character_input: false,
            }),
            cx,
        );
    };
    let click = |x, y, w: &mut Window, cx: &mut App| {
        mouse(0, x, y, w, cx);
        mouse(2, x, y, w, cx);
    };
    let frame = |_name: &str, _w: &Window| {
        #[cfg(feature = "snapshots")]
        _w.render_to_image()
            .expect("sheet render")
            .save(format!("build/gpui-{_name}.png"))
            .expect("sheet preview");
    };
    let hover = |x, y, w: &mut Window, cx: &mut App| {
        w.dispatch_event(
            PlatformInput::MouseMove(MouseMoveEvent {
                pressed_button: None,
                position: point(px(x), px(y)),
                modifiers: Default::default(),
            }),
            cx,
        );
    };
    let g = view.read(cx);
    let d = g.d;
    let initial = g.panel.read(cx).initial;
    let l = Plan::new(d, g.layout);
    let [x, y, width, h] = l.nav;
    let tab = |i: f32| x + d.inset() + (width - 2. * d.inset()) * (i + 0.5) / 8.;
    let ty = y + h / 2.;
    let seg = l.controls + h / 2.;
    let sw = seg + 2. * l.step;
    let sx = g.tracks[SW].center();
    let ly = seg + l.step;
    let thumb = |v: f32| g.tracks[SL].start + v * g.tracks[SL].step;
    let ax = l.a + l.col / 2.;
    let bx = l.b + l.col / 2.;
    let [cx0, cy0, cw, ch] = composer::layout(l, d).bar;
    let mid_y = cy0 + ch / 2.;
    let ([px0, py0, pw, _], _) = g.composer.pop(composer::layout(l, d), d);
    let fy = l.buttons + h / 2.;
    let accent_x = l.a + l.col / 6.;
    let u = &g.defs.studio;
    let panel = u.preview;
    let reduce_x = panel + u.width - u.margin_sheet;
    let panel_y = panel::row_top(2) + u.row - u.gap * 2.;
    let panel_click = |n: usize, w: &mut Window, cx: &mut App| {
        let width = (u.width - u.margin * 2.) / 6.;
        click(
            panel + u.margin + width * (n as f32 + 0.5),
            panel::strip_top(0) + u.nav / 2.,
            w,
            cx,
        )
    };
    let switch_y = u.height - u.margin - u.nav / 2.;
    let tune =
        |w: &mut Window, cx: &mut App| click(panel + u.margin + u.nav, panel::tune_y(), w, cx);
    let branch_x = l.b + l.col * 0.68;
    let branch_y = l.details + d.inset() + 1.5 * d.list_row();
    let wheel = |delta, w: &mut Window, cx: &mut App| {
        w.dispatch_event(
            PlatformInput::Scroll(ScrollEvent {
                position: point(px(l.b + 20.), px(l.details + 55.)),
                delta,
                ..Default::default()
            }),
            cx,
        );
    };
    if flags.contains("--pin-check") {
        #[cfg(feature = "snapshots")]
        {
            let im = w.render_to_image().expect("Pin preview");
            let pin_w = (d[Font] * 5. + d.pad()).min(l.col * 0.32);
            let left = l.a + l.col - pin_w;
            let mid = left + pin_w / 2.;
            let sample = |x: f32, y: f32| {
                im.get_pixel((x * w.scale_factor()) as u32, (y * w.scale_factor()) as u32)[1]
            };
            let top = sample(mid, sw - h / 2. + d.inset() / 2.);
            let bottom = sample(mid, sw + h / 2. - d.inset() / 2.);
            let on = step != 1 && step != 4;
            println!(
                "Pin step {step}, latched {}, upper {top}, lower {bottom}",
                g.pinned
            );
            if g.pinned != on || g.cues.values("pinned").1 > 0.001 {
                fail("Pin did not settle after release")
            }
            if on && top >= bottom {
                fail("latched Pin is still lit from above")
            }
            if !on && top <= bottom {
                fail("released Pin stayed recessed")
            }
            if matches!(step, 2 | 5) {
                im.save(if step == 2 {
                    "build/gpui-pinned.png"
                } else {
                    "build/gpui-pinned-dark.png"
                })
                .expect("save Pin preview");
            }
            match step {
                0 | 1 | 3 | 4 => {
                    click(mid, sw, w, cx);
                    hover(l.a, l.first, w, cx);
                }
                2 => click(
                    panel + u.width - u.margin - u.nav,
                    panel::strip_top(1) + u.nav / 2.,
                    w,
                    cx,
                ),
                5 => {
                    w.remove_window();
                    return;
                }
                _ => unreachable!(),
            }
            return next(view, step + 1, w);
        }
    }
    let stop = flags.contains("--stop-check");
    if stop || flags.contains("--aim-check") {
        if step == 0 {
            click(l.b + l.col - 24., l.third + d.row() / 2., w, cx);
            return next(view, 1, w);
        }
        if !g.tree.open || g.tree.left {
            fail("expected a right-opening menu at the starting size");
        }
        let boundary = g.offset + l.details + d.inset() + d.list_row();
        let right = g.left + l.b + l.col;
        let edge = g.tree.edge[0];
        let run = d.inset();
        // The path crosses a parent row at 3:1 and reaches the lower child rows.
        hover(right - 3. * run, boundary - run, w, cx);
        hover(right - 2. * run, boundary + 2. * run, w, cx);
        let deadline = view
            .read(cx)
            .tree
            .wake_up()
            .expect("diagonal must arm the branch delay");
        if stop {
            w.on_next_frame(move |w, cx| observe_stop(view, deadline, Vec::new(), w, cx));
            return;
        }
        if view.read(cx).tree.active != 0 {
            fail("a steep path into the open submenu switched parents")
        }
        #[cfg(feature = "snapshots")]
        w.render_to_image()
            .expect("open submenu")
            .save("build/gpui-submenu.png")
            .expect("save submenu");
        hover(edge + 2. * run, boundary + 17. * run, w, cx);
        if view.read(cx).tree.child.is_none() || view.read(cx).tree.active != 0 {
            fail("the cursor did not enter the intended child")
        }
        hover(right - 3. * run, boundary - run, w, cx);
        hover(right - 3. * run, boundary + run, w, cx);
        if view.read(cx).tree.active != 1 {
            fail("vertical navigation was delayed")
        }
        println!("Steep diagonal to child and immediate vertical traversal passed");
        w.remove_window();
        return;
    }
    if flags.contains("--popover-check") {
        let before = g.composer.zoom(d);
        let opening = step == 0;
        if opening {
            click(cx0 + ch / 2., mid_y, w, cx);
        } else {
            key("escape", w, cx);
        }
        let origin = Instant::now();
        w.on_next_frame(move |w, cx| check_popover(view, opening, before, origin, 1, w, cx));
        return;
    }
    if pickers && step == 0 {
        click(bx, fy, w, cx);
        return next(view, 18, w);
    }
    if flags.contains("--dial-check") {
        let [dx, dy] = panel::dial_center();
        let center = panel + dx;
        let radius = (u.width - 2. * u.margin) / 3.;
        let move_at = |phase: usize, angle: f32, r: f32, w: &mut Window, cx: &mut App| {
            let (sin, cos) = angle.to_radians().sin_cos();
            mouse(
                phase,
                center + sin * r * radius,
                dy - cos * r * radius,
                w,
                cx,
            )
        };
        let start = initial.design[Bevel];
        // At full strength turn counterclockwise first to leave room for reversal.
        let direction = if start + 20. > g.defs.knob(Bevel).max {
            -1.
        } else {
            1.
        };
        let span = d.instruments().dial.sweep;
        let a = 90. - direction * span / 20.;
        let b = 90. + direction * span / 20.;
        let verify = |expected: f32| {
            println!("Step {step}, expected {expected:.0}, got {:.0}", d[Bevel]);
            if (d[Bevel] - expected).abs() > 0.51 {
                fail("rotary motion")
            }
        };
        match step {
            0 => {
                move_at(0, a, 0.65, w, cx);
                move_at(1, b, 0.65, w, cx)
            }
            1 => {
                verify(start + direction * 10.);
                frame("dial-clockwise", w);
                move_at(2, b, 0.65, w, cx)
            }
            2 => {
                verify(start + direction * 10.);
                move_at(0, b, 0.9, w, cx);
                move_at(1, a, 0.9, w, cx)
            }
            3 => {
                verify(start);
                move_at(1, a, 0.4, w, cx)
            }
            4 => {
                verify(start);
                move_at(1, b + direction * span / 10., 0.4, w, cx)
            }
            5 => {
                verify(start + direction * 20.);
                key("escape", w, cx);
                move_at(2, b + direction * span / 10., 0.4, w, cx)
            }
            6 => {
                // Escape restores the value committed at the end of the first turn.
                verify(start + direction * 10.);
                move_at(0, 0., 0.7, w, cx);
                move_at(1, 120., 0.7, w, cx)
            }
            7 => {
                verify(100.);
                move_at(1, 160., 0.7, w, cx);
                move_at(1, -170., 0.7, w, cx)
            }
            8 => {
                verify(100.);
                move_at(1, -170. - span / 10., 0.7, w, cx)
            }
            9 => {
                verify(90.);
                move_at(2, -170. - span / 10., 0.7, w, cx);
                key("home", w, cx)
            }
            10 => {
                verify(0.);
                key("right", w, cx)
            }
            11 => {
                verify(1.);
                key("end", w, cx)
            }
            12 => {
                verify(100.);
                move_at(0, 0., 0.7, w, cx);
                move_at(1, -span / 10., 0.7, w, cx);
                move_at(2, -span / 10., 0.7, w, cx)
            }
            13 => {
                verify(90.);
                println!("Rotary motion, cancellation and limits passed");
                w.remove_window();
                return;
            }
            _ => unreachable!(),
        }
        return next(view, step + 1, w);
    }
    if compare {
        let [dx, dy] = panel::dial_center();
        let knob = panel + dx;
        match step {
            0 => {
                frame("light", w);
                #[cfg(feature = "snapshots")]
                {
                    // Sample the empty left shoulder of both buttons, clear of text and bevel.
                    let image = w.render_to_image().expect("capture button surfaces");
                    let expected = eremite_gpui::palette::Palette::new(initial.design);
                    let stride = (l.col + d.gap()) / 3.;
                    let scale = w.scale_factor();
                    for (index, face) in [expected.solid_surface, expected.raised_surface]
                        .into_iter()
                        .enumerate()
                    {
                        let x =
                            ((l.a + stride * index as f32 + d.outer() / 2.) * scale).round() as u32;
                        for fraction in [0.25, 0.75] {
                            let y = ((l.buttons + fraction * d.outer()) * scale).round() as u32;
                            let want =
                                eremite_gpui::palette::lerp_rgba(face.top, face.bottom, fraction);
                            let got = image.get_pixel(x, y);
                            for (channel, value) in [want.r, want.g, want.b].into_iter().enumerate()
                            {
                                if (value * 255. - got[channel] as f32).abs() > 3. {
                                    eprintln!(
                                        "Button {index} at {fraction}, expected {want:?}, got {got:?}"
                                    );
                                    fail("button gradient")
                                }
                            }
                        }
                    }
                }
                let r = u.width / 6.;
                mouse(0, knob + r, dy, w, cx);
                mouse(1, knob, dy - r, w, cx);
            }
            1 => {
                let spec = g.defs.knob(Bevel);
                let expected = spec.range().quantize(
                    initial.design[Bevel]
                        - 90. / d.instruments().dial.sweep * (spec.max - spec.min),
                );
                if d[Bevel] != expected {
                    fail("quarter-turn on the rim light dial")
                }
                mouse(2, knob, dy - u.width / 6., w, cx);
                tune(w, cx);
            }
            2 => {
                if !g.panel.read(cx).tuning {
                    fail("tuning controls")
                };
                frame("theme-adjust", w);
                click(
                    panel + u.width - u.margin - u.nav,
                    panel::strip_top(2) + u.nav / 2.,
                    w,
                    cx,
                )
            }
            3 => {
                if !d.rounded {
                    fail("corner style")
                };
                frame("theme-rounded", w);
                click(
                    panel + u.width - u.margin - u.nav,
                    panel::strip_top(1) + u.nav / 2.,
                    w,
                    cx,
                )
            }
            4 => {
                if !d.dark() {
                    fail("theme")
                };
                frame("dark", w);
                #[cfg(feature = "snapshots")]
                {
                    // Reset is a text-only control on the dark sheet.
                    let im = w.render_to_image().expect("capture dark theme text");
                    let px = |v: f32| (w.scale_factor() * v).round() as u32;
                    let right = panel + u.width - u.margin - u.nav;
                    let mut brightest = 0;
                    for x in px(right - 2. * u.nav)..px(right) {
                        for y in px(u.line)..px(u.line + u.nav) {
                            brightest = brightest.max(im.get_pixel(x, y)[1]);
                        }
                    }
                    let target = rgb(initial.design.theme.dark.muted).g * 255.;
                    if (brightest as f32) < target - 3. {
                        eprintln!("Dark Reset peaked at {brightest}, expected {target:.0}");
                        fail("text action contrast");
                    }
                }
                click(
                    panel + u.width - u.margin - u.nav * 2.,
                    u.line + u.nav / 2.,
                    w,
                    cx,
                )
            }
            5 => {
                if g.panel.read(cx).current != initial
                    || d.dark()
                    || d.rounded != initial.design.rounded
                    || d[Bevel] != initial.design[Bevel]
                {
                    fail("reset")
                }
                #[cfg(feature = "snapshots")]
                {
                    // Sample solid stroke cores and the face immediately around the label.
                    let mut errors = 0;
                    for theme in ["light", "dark"] {
                        {
                            let im = image::open(format!("build/gpui-{theme}.png"))
                                .unwrap()
                                .to_rgb8();
                            let px = |n: f32| (n * w.scale_factor()).round() as u32;
                            for (role, x, y) in [
                                ("inactive tab", tab(1.), ty),
                                ("selection", tab(0.), ty),
                                ("primary", accent_x, fy),
                                ("secondary", ax, fy),
                                (
                                    "selected list row",
                                    l.b + d.inset() + d.pad() + d[Font] * 1.4,
                                    l.details + d.inset() + d.list_row() * 2.5,
                                ),
                                (
                                    "sidebar",
                                    l.c + d.pad() * 4. + d[Icon] * 2.,
                                    l.side_center(0),
                                ),
                            ] {
                                let (mut lo, mut hi) = (255u8, 0u8);
                                for yp in px(y - d[Font] * 0.52)..px(y + d[Font] * 0.52) {
                                    for xp in px(x - d[Font] * 1.4)..px(x + d[Font] * 1.4) {
                                        let lum = im.get_pixel(xp, yp)[1];
                                        lo = lo.min(lum);
                                        hi = hi.max(lum);
                                    }
                                }
                                if hi - lo < 95 {
                                    errors += 1;
                                    println!("Low label separation {theme} {role} {lo}..{hi}")
                                }
                            }
                        }
                    }
                    if errors > 0 {
                        fail("label readability")
                    }
                }
                println!("Colors, dial, corners, both themes and reset passed");
                w.remove_window();
                return;
            }
            _ => unreachable!(),
        }
        return next(view, step + 1, w);
    }
    match step {
        0 => {
            frame("sheet", w);
            hover(ax, ly, w, cx);
            return next(view, 61, w);
        }
        61 => {
            frame("slider-hover", w);
            #[cfg(feature = "snapshots")]
            {
                let a = image::open("build/gpui-sheet.png").unwrap().into_rgb8();
                let b = image::open("build/gpui-slider-hover.png")
                    .unwrap()
                    .into_rgb8();
                let scale = a.width() as f32 / w.viewport_size().width.as_f32();
                let pt = |q: f32| (q * scale).round() as u32;
                let x = pt(ax - l.col / 4.);
                let y = pt(ly - h * 0.32);
                if a.get_pixel(x, y) != b.get_pixel(x, y) {
                    fail("hover painted the slider hit area")
                }
            }
            mouse(0, sx, sw, w, cx);
            if !view.read(cx).tracks[SW].down() {
                fail("switch must start on press")
            }
        }
        1 => {
            if g.tracks[SW].lift.value < 0.90 {
                fail("switch lift")
            };
            frame("switch-held", w);
            mouse(1, l.a + d.content() * d[Toggle] / 2. - 1., sw, w, cx)
        }
        2 => {
            if !(0.1..0.8).contains(&g.tracks[SW].position.value) {
                fail("switch following")
            };
            hover(sx, sw, w, cx);
            if !view.read(cx).tracks[SW].down() {
                fail("hover cancelled switch")
            };
            mouse(2, l.a + 8., sw, w, cx)
        }
        3 => {
            if g.tracks[SW].selected != 0. {
                fail("switch release")
            };
            click(sx, sw, w, cx)
        }
        4 => {
            if g.tracks[SW].selected != 1. {
                fail("switch toggle")
            };
            let end = thumb(30.);
            mouse(0, ax, ly, w, cx);
            mouse(1, end, ly, w, cx)
        }
        5 => {
            if g.tracks[SL].position.value != 30. {
                fail("slider")
            };
            frame("slider-held", w);
            key("escape", w, cx);
            mouse(2, ax, ly, w, cx)
        }
        6 => {
            if g.tracks[SL].selected != 20. {
                fail("slider rollback")
            };
            click(thumb(30.), ly, w, cx)
        }
        7 => {
            if g.tracks[SL].selected != 30. {
                fail("slider commit")
            };
            key("right", w, cx)
        }
        8 => {
            if g.tracks[SL].selected != 31. {
                fail("slider key")
            };
            mouse(0, ax, seg, w, cx)
        }
        9 => {
            if g.tracks[SEG].lift.value < 0.9 {
                fail("segmented lift")
            };
            frame("day-held", w);
            mouse(1, ax + l.col / 3., seg, w, cx)
        }
        10 => {
            if g.tracks[SEG].selected != 1. || g.tracks[SEG].position.value < 1.9 {
                fail("segmented scrub")
            };
            mouse(2, ax + l.col / 3., seg, w, cx);
            mouse(0, tab(0.), ty, w, cx)
        }
        11 => {
            if g.tracks[SEG].selected != 2. || g.tracks[NAV].lift.value < 0.9 {
                fail("held tab")
            };
            mouse(1, tab(2.45), ty, w, cx)
        }
        12 => {
            if !(2.3..2.6).contains(&g.tracks[NAV].position.value) || g.tracks[NAV].selected != 0. {
                fail("tab motion")
            };
            frame("tab-scrub", w);
            mouse(2, tab(1.), ty, w, cx)
        }
        13 => {
            if g.tracks[NAV].selected != 1. {
                fail("tab release")
            };
            hover(accent_x, fy, w, cx)
        }
        14 => {
            frame("button-hover", w);
            mouse(0, accent_x, fy, w, cx)
        }
        15 => {
            frame("button-press", w);
            mouse(2, accent_x, fy, w, cx)
        }
        16 => {
            if !g.check {
                fail("confirm")
            };
            click(l.a + l.col - 25., sw, w, cx)
        }
        17 => {
            if g.pinned {
                fail("pin")
            };
            click(bx, fy, w, cx)
        }
        18 => {
            if !g.open || g.fade.value < 0.95 {
                fail("color menu opening")
            };
            frame("color-menu", w);
            click(l.b + l.col - 70., fy + 2. * d.inset() + d.list_row(), w, cx)
        }
        19 => {
            if g.panel.read(cx).current.color != 1 || g.open {
                fail("color selection")
            };
            let opacity = g.fade.value;
            click(bx, fy + l.step, w, cx);
            let now = view.read(cx);
            if !now.open || now.color_menu {
                eprintln!(
                    "Closing menu opacity {opacity:.3}, selected tone {}, open {}",
                    now.panel.read(cx).current.color,
                    now.open
                );
                fail("closing tone picker blocked the size picker")
            }
        }
        20 => {
            if !g.open || g.color_menu {
                fail("size menu")
            };
            frame("size-menu", w);
            click(l.b + l.col - 70., fy + l.step - d.list_row(), w, cx)
        }
        21 => {
            if g.choice != 0 || g.open {
                fail("size selection")
            };
            frame("menu-exit", w);
            if pickers {
                println!("Rapid picker changes passed");
                w.remove_window();
                return;
            }
        }
        22 => click(bx, ly, w, cx),
        23 => {
            let f = g.inputs[1].clone();
            if !f.read(cx).focus_handle(cx).is_focused(w) {
                fail("field focus")
            }
            f.update(cx, |f, cx| f.replace_text_in_range(None, "Birch", w, cx));
            click(l.b + 32., l.details + d.inset() + 4.5 * d.list_row(), w, cx)
        }
        24 => {
            if g.inputs[1].read(cx).edit.text != "Birch" || g.row != 4 {
                fail("text/list")
            };
            frame("list-glide", w)
        }
        25 => click(
            bx + d.pad() + 16.,
            l.details + d.inset() + d.list_row() / 2.,
            w,
            cx,
        ),
        26 => {
            if g.expanded {
                fail("disclosure")
            };
            frame("folded", w);
            click(l.a + 30., l.meters + h / 2. + l.step, w, cx)
        }
        27 => {
            if !g.running || g.progress <= 0.42 {
                fail("continuous progress")
            };
            frame("progress", w);
            click(l.a + 30., l.meters + h / 2. + l.step, w, cx)
        }
        28 => {
            if g.running {
                fail("pause")
            };
            click(l.a + l.col - 35., l.meters + h / 2. + l.step, w, cx)
        }
        29 => {
            if g.progress != 1. {
                fail("finish")
            };
            click(panel + 265., 32., w, cx)
        }
        30 => tune(w, cx),
        31 => {
            mouse(0, panel + 230., panel_y, w, cx);
            mouse(1, panel + 110., panel_y, w, cx)
        }
        32 => {
            if g.panel.read(cx).dragging.is_none() || d[Depth] == initial.design[Depth] {
                fail("inspector drag")
            };
            frame("inspector-drag", w);
            key("escape", w, cx);
            mouse(2, panel + 110., panel_y, w, cx)
        }
        33 => {
            if g.panel.read(cx).dragging.is_some() || d[Depth] != initial.design[Depth] {
                fail("inspector cancel")
            };
            panel_click(1, w, cx)
        }
        34 => click(
            panel + 226.,
            panel::row_top(g.defs.index(Icon) - g.defs.pages[1].start) + u.row - 2. * u.gap,
            w,
            cx,
        ),
        35 => {
            if d[Icon] < 20. {
                fail("larger symbols")
            };
            frame("scale", w);
            click(panel + 246., panel::strip_top(2) + u.nav / 2., w, cx)
        }
        36 => {
            if !d.rounded {
                fail("shape")
            };
            click(panel + 245., panel::strip_top(1) + u.nav / 2., w, cx)
        }
        37 => {
            if !d.dark() {
                fail("dark")
            };
            frame("dark", w);
            click(panel + 263., 32., w, cx)
        }
        38 => {
            if d[Icon] != initial.design[Icon] || d.rounded || d.backdrop != 0 {
                fail("reset")
            };
            click(panel + 272., panel::row_top(0) + 9., w, cx)
        }
        39 => {
            let f = g.panel.read(cx).fields[g.defs.index(Font)].clone();
            if !f.read(cx).focus_handle(cx).is_focused(w) {
                fail("number focus")
            }
            f.update(cx, |a, cx| a.replace_text_in_range(Some(0..2), "15", w, cx))
        }
        40 => {
            if d[Font] != 15. {
                fail("typed value")
            };
            let f = g.panel.read(cx).fields[g.defs.index(Font)].clone();
            f.update(cx, |a, cx| a.replace_text_in_range(Some(0..2), "0", w, cx))
        }
        41 => {
            if d[Font] != 15. {
                fail("invalid value")
            };
            click(panel + 263., 32., w, cx);
        }
        42 => {
            if d.dark() || d.rounded {
                fail("defaults")
            };
            panel_click(3, w, cx)
        }
        43 => {
            if g.panel.read(cx).page != 3 {
                fail("motion page")
            }
        }
        44 => panel_click(5, w, cx),
        45 => frame("page-motion", w),
        46 => {
            if g.panel.read(cx).page != 5 {
                fail("menu page")
            }
            frame("fine-tune", w);
            click(reduce_x, switch_y, w, cx)
        }
        47 => {
            if !d.reduced {
                fail("reduce motion")
            };
            click(ax - l.col / 3., seg, w, cx)
        }
        48 => {
            if g.tracks[SEG].selected != 0. || g.tracks[SEG].moving() {
                fail("immediate segment")
            };
            frame("reduced", w);
            click(l.a + 30., l.meters + h / 2. + l.step, w, cx);
            click(l.c + l.side_width / 2., l.side_center(3), w, cx);
            click(panel + 310., 32., w, cx)
        }
        49 => {
            if g.running || g.sidebar.moving() {
                fail("playback started with reduced motion")
            }
            if g.progress <= 0. || g.progress >= 1. || g.sidebar.selected != 3. {
                fail("static advance")
            }
            if g.panel.read(cx).shown {
                fail("close inspector")
            };
            click(w.viewport_size().width.as_f32() - 76., 38., w, cx)
        }
        50 => {
            if !g.panel.read(cx).shown {
                fail("reopen")
            };
            click(reduce_x, switch_y, w, cx)
        }
        51..=57 => {
            if d.reduced {
                fail("motion restored")
            };
            panel_click((step - 51) % 6, w, cx)
        }
        58 => {
            let side_x = l.c + l.side_width / 2.;
            mouse(0, side_x, l.side_center(3), w, cx);
            mouse(1, side_x, l.side_center(5), w, cx)
        }
        59 => {
            if g.sidebar.lift.value < 0.8 || (g.sidebar.position.value - 5.).abs() > 0.1 {
                fail("sidebar drift")
            }
            frame("sidebar-hold", w);
            mouse(2, l.c + l.side_width / 2., l.side_center(5), w, cx);
        }
        60 => {
            if g.sidebar.moving() || g.sidebar.selected != 5. || g.tracks.iter().any(Track::moving)
            {
                fail("sidebar release and idle")
            }
            frame("sidebar-selected", w);
            click(ax, l.details + h / 2., w, cx)
        }
        62 => {
            if g.cards[0] || g.folds[0].fraction > 0.1 {
                fail("card collapse")
            }
            click(ax, l.details + h * 1.5 + 2. * d.inset(), w, cx)
        }
        63 => {
            if !g.cards[1] || g.folds[1].fraction < 0.9 {
                fail("card opening")
            }
            frame("cards", w);
            wheel(gpui::ScrollDelta::Lines(point(0., -3.)), w, cx)
        }
        64 => {
            let y = g.list.position();
            if (y - 3. * d.list_row()).abs() > 1. || g.pan[1].position() != 0. {
                eprintln!("list offset {}", y);
                fail("wheel")
            };
            frame("scrolled", w);
            wheel(gpui::ScrollDelta::Pixels(point(px(0.), px(-17.5))), w, cx)
        }
        65 => {
            if (g.list.position() - 3. * d.list_row() - 17.5).abs() > 1. {
                fail("precise scroll")
            }
            click(l.b + l.col - 24., l.third + d.row() / 2., w, cx)
        }
        66 => {
            if !g.tree.open {
                fail("browse open")
            }
            frame("branches", w);
            hover(
                l.b + l.col * 0.47,
                l.details + d.inset() + d.list_row() * 0.78,
                w,
                cx,
            );
            hover(branch_x, branch_y, w, cx);
            hover(branch_x + 24., branch_y, w, cx)
        }
        67 => {
            if g.tree.active != 0 {
                fail("branch grace")
            }
        }
        68 => {
            if g.tree.active != 1 {
                fail("delayed switching")
            }
            frame("orchard", w);
            key("right", w, cx);
            key("down", w, cx);
            key("enter", w, cx)
        }
        69 => {
            if g.tree.selected != Some((1, 1)) || g.tree.open {
                fail("child selection")
            }
            panel_click(5, w, cx)
        }
        70 => {
            if g.panel.read(cx).page != 5 {
                fail("timing page")
            };
            click(panel + u.margin + u.nav, switch_y, w, cx)
        }
        75 => {
            if d.bounce {
                fail("independent tab bounce")
            };
            mouse(0, ax, fy, w, cx)
        }
        76 => {
            if g.cues.values(("action", 1usize)).1 < 0.9 {
                fail("held cancel")
            };
            mouse(2, ax, fy, w, cx)
        }
        77 => {
            if g.cues.values(("action", 1usize)).1 > 0.001 {
                fail("stuck cancel")
            };
            click(ax, fy, w, cx)
        }
        78 => {
            if g.cues.values(("action", 1usize)).1 > 0.001 {
                fail("short tap")
            };
        }
        79 => click(cx0 + cw / 2., mid_y, w, cx),
        80 => {
            let field = g.composer.field.clone();
            if !field.read(cx).focus_handle(cx).is_focused(w) {
                fail("composer focus")
            }
            field.update(cx, |a, cx| {
                a.replace_text_in_range(None, "Compare the two drafts", w, cx)
            });
            click(cx0 + ch / 2., mid_y, w, cx)
        }
        81 => {
            if !g.composer.present()
                || g.composer.field.read(cx).edit.text != "Compare the two drafts"
            {
                fail("local context menu")
            }
            frame("context-popover", w);
            let x = px0 + pw / 2.;
            let y = py0 + d.pad() + d.gap() + d.inset() + d.list_row() * 2.5;
            hover(x, y, w, cx);
            mouse(0, x, y, w, cx);
            if !view.read(cx).composer.open {
                fail("context press dismissed the list")
            }
            mouse(2, x, y, w, cx);
            if !view.read(cx).composer.open {
                fail("context release dismissed the list")
            }
        }
        82 => {
            if !g.composer.present() {
                fail("context option closed the list")
            }
            if !g.composer.options()[1] {
                fail("option did not change")
            }
            frame("grouped-choices", w);
            key("escape", w, cx)
        }
        83 => {
            if g.composer.present() {
                fail("close popover")
            }
            click(cx0 + cw - ch / 2., mid_y, w, cx)
        }
        84 => {
            if !g.composer.present() {
                fail("mode popover")
            }
            frame("mode-popover", w);
            click(
                px0 + pw / 2.,
                py0 + d.pad() + d.gap() + d.list_row() + d.outer(),
                w,
                cx,
            )
        }
        85 => {
            if g.composer.mode() != 1 || g.composer.open {
                fail("mode choice")
            }
            click(l.b + l.col - 24., l.third + d.row() / 2., w, cx)
        }
        86 => {
            if !g.tree.open {
                fail("reopen Browse")
            }
            hover(branch_x, branch_y + 2. * d.list_row(), w, cx)
        }
        87 => {
            if g.tree.active != 3 || g.tree.has_children(3) {
                fail("direct traversal to a leaf")
            }
            frame("no-category", w);
            hover(branch_x + d.pad(), branch_y + d.list_row(), w, cx)
        }
        88 => {
            if g.tree.active != 2 {
                fail("leave leaf immediately")
            }
            println!(
                "Passed composer entry, context choices, mode popover and direct menu traversal"
            );
            println!(
                "Controls, disclosure, wheel and pixel scrolling, submenu delay, keyboard, pressure, scale, motion and idle checks passed"
            );
            w.remove_window();
            return;
        }
        _ => unreachable!(),
    }
    // Keep the inserted hover and menu checks in their original interaction order.
    let following = match step {
        61 => 1,
        70 => 75,
        60 => 62,
        _ => step + 1,
    };
    next(view, following, w);
}

/// Counts and timing samples for the wheel replay.
#[derive(Default)]
pub(super) struct Timing {
    /// Start of the measurement interval.
    start: Option<Instant>,
    /// Previous frame callback.
    last: Option<Instant>,
    /// Most recent view redraw.
    draw: Option<Instant>,
    /// Wheel events dispatched so far.
    events: usize,
    /// Time of the first scroll step.
    first_input: Option<Instant>,
    /// Time from first input to first redraw.
    first_response: Option<f64>,
    /// Frame callback intervals in milliseconds.
    frames: Vec<f64>,
    /// Intervals between actual redraws.
    draws: Vec<f64>,
    /// View construction times in microseconds.
    cpu: Vec<f64>,
    /// Callbacks received while focused.
    active: usize,
    /// Initial surface raster count.
    first: u64,
    /// Furthest scroll offset reached.
    furthest: f32,
}
/// Simulate the same alternating bursts without capturing pixels during measurement.
pub(super) fn wheel_test(view: Entity<Gallery>, mut m: Timing, w: &mut Window, cx: &mut App) {
    let now = Instant::now();
    let start = *m.start.get_or_insert(now);
    let elapsed = now.duration_since(start).as_secs_f64();
    let g = view.read(cx);
    let l = Plan::new(g.d, g.layout);
    let draw = g.last;
    let count = surface::raster_count();
    if elapsed < 0.5 {
        m.first = count
    } else if elapsed < 5.62 {
        if let Some(last) = m.last.replace(now) {
            m.frames
                .push(now.duration_since(last).as_secs_f64() * 1000.)
        }
        if m.draw != Some(draw)
            && let Some(last) = m.draw.replace(draw)
        {
            if let Some(t) = m.first_input
                && draw >= t
            {
                m.first_response
                    .get_or_insert(draw.duration_since(t).as_secs_f64() * 1000.);
            }
            m.active += usize::from(w.is_window_active());
            m.cpu.push(g.draw_us);
            m.draws
                .push(draw.duration_since(last).as_secs_f64() * 1000.)
        }
        m.furthest = m.furthest.max(g.list.position());
        while m.events < 64 && elapsed >= 0.5 + m.events as f64 * 0.080 {
            let sign = if (m.events / 8).is_multiple_of(2) {
                -1.
            } else {
                1.
            };
            w.dispatch_event(
                gpui::PlatformInput::Scroll(ScrollEvent {
                    position: point(px(l.b + 20.), px(l.details + 40.)),
                    delta: gpui::ScrollDelta::Lines(point(0., sign * 1.5)),
                    ..Default::default()
                }),
                cx,
            );
            m.first_input.get_or_insert(now);
            m.events += 1
        }
    } else {
        assert!(
            m.events == 64 && m.furthest > 100.,
            "wheel missed the target"
        );
        // The first interval begins at a stale, pre-input frame. Keep the
        // original series for comparisons and report that interval separately.
        println!(
            "First input to build {:.2} ms. Initial interval including idle {:.2} ms. Worst subsequent redraw {:.2} ms",
            m.first_response.expect("first redraw"),
            m.draws[0],
            m.draws[1..].iter().copied().fold(0., f64::max)
        );
        m.cpu.sort_by(f64::total_cmp);
        let n = m.cpu.len();
        println!(
            "{} of {} in focus; sheet build median {:.0} p95 {:.0} us",
            m.active,
            n,
            m.cpu[n / 2],
            m.cpu[n * 95 / 100]
        );
        for (name, a) in [("callback", &mut m.frames), ("redraw", &mut m.draws)] {
            let rate = 1000. * a.len() as f64 / a.iter().sum::<f64>();
            a.sort_by(f64::total_cmp);
            println!(
                "{name} rate={rate:.2} Hz median={:.2} p95={:.2} worst={:.2} ms",
                a[a.len() / 2],
                a[a.len() * 95 / 100],
                a.last().unwrap()
            );
        }
        println!(
            "{} events / {} surface rasters / {:.2} pt traveled from top",
            m.events,
            count - m.first,
            m.furthest
        );
        w.remove_window();
        return;
    }
    w.on_next_frame(move |w, cx| wheel_test(view, m, w, cx))
}

/// Sample every presented step of an actual click, including the settling tail.
fn check_popover(
    view: gpui::Entity<Gallery>,
    opening: bool,
    last: f32,
    started: Instant,
    frames: usize,
    w: &mut Window,
    cx: &mut App,
) {
    let g = view.read(cx);
    let zoom = g.composer.zoom(g.d);
    if zoom > 1. || (opening && zoom < last) || (!opening && zoom > last) {
        eprintln!(
            "Popover reversed or overshot on frame {frames}, opening {opening}, scale {last:.5} to {zoom:.5}"
        );
        std::process::exit(1);
    }
    if started.elapsed().as_secs_f32() >= g.d[Settle] * 2. / 1000. {
        println!("Opening {opening}, {frames} frames, final scale {zoom:.6}");
        if opening {
            assert_eq!(zoom, 1.);
            #[cfg(feature = "snapshots")]
            w.render_to_image()
                .expect("popup preview")
                .save("build/gpui-popover.png")
                .expect("save popup");
            w.on_next_frame(move |w, cx| exercise(view, 1, started, w, cx));
        } else {
            assert!(!g.composer.present());
            w.remove_window();
        }
        return;
    }
    w.on_next_frame(move |w, cx| check_popover(view, opening, zoom, started, frames + 1, w, cx));
}

/// Observe a stationary pointer after crossing onto the next parent row.
fn observe_stop(
    view: Entity<Gallery>,
    deadline: Instant,
    mut samples: Vec<[f32; 2]>,
    w: &mut Window,
    cx: &mut App,
) {
    let state = view.read(cx);
    let tree = &state.tree;
    if tree.active == 1 {
        let values = [tree.slide.value, tree.reveal.value];
        if samples.last() != Some(&values) {
            #[cfg(feature = "snapshots")]
            if values[0] > 0.
                && values[0] < 1.
                && samples.iter().all(|v| v[0] == 0.)
                && state.flags.contains("--stop-preview")
            {
                w.render_to_image()
                    .expect("moving menu")
                    .save("build/gpui-diagonal-stop.png")
                    .expect("save transition preview");
            }
            samples.push(values);
        }
    }
    if Instant::now()
        .saturating_duration_since(deadline)
        .as_secs_f32()
        >= state.d[Settle] * 3. / 1000.
    {
        println!("Parent position and child reveal after the delay: {samples:?}");
        assert_eq!(tree.active, 1);
        if !samples
            .iter()
            .any(|[row, child]| *row > 0. && *row < 0.8 && *child > 0. && *child < 0.8)
        {
            eprintln!("No early transition frames after the diagonal stop");
            std::process::exit(1);
        }
        assert_eq!(samples.first(), Some(&[0., 0.]));
        assert!(samples.iter().all(|p| (p[0] - p[1]).abs() < 0.001));
        assert!(
            samples
                .windows(2)
                .all(|frames| frames[1][0] >= frames[0][0])
        );
        assert_eq!(samples.last(), Some(&[1., 1.]));
        assert!(tree.wake_up().is_none() && !tree.slide.moving() && !tree.reveal.moving());
        w.remove_window();
        return;
    }
    w.on_next_frame(move |w, cx| observe_stop(view, deadline, samples, w, cx));
}
