//! Native menus and window lifetime. Hiding the window keeps the feed active.
use super::*;
use eremite_app::menu_bar::{MenuBarItem, MenuCommand, MenuState};
use eremite_gpui::field;
use futures::StreamExt;
use gpui::{Menu, MenuItem, OsAction, SystemMenuType};
/// Restore the existing desktop when activated from the Dock.
pub(super) fn reopen(cx: &mut App) {
    for handle in cx.windows() {
        if let Some(view) = handle.downcast::<Desktop>() {
            let _ = view.update(cx, |_, window, _| window.activate_window());
        }
    }
    cx.activate(true)
}
/// Bind platform commands to the shared editor actions.
pub(super) fn configure(_view: &Entity<Desktop>, w: &mut Window, cx: &mut App) {
    w.on_window_should_close(cx, |w, cx| {
        eremite_app::appkit::hide_window(w, cx);
        false
    });
    if let Some(marker) = objc2::MainThreadMarker::new() {
        eremite_app::appkit::show_app_icon(marker);
    }
    cx.bind_keys([
        KeyBinding::new("cmd-x", field::Cut, None),
        KeyBinding::new("cmd-c", field::Copy, None),
        KeyBinding::new("cmd-v", field::Paste, None),
        KeyBinding::new("cmd-a", field::SelectAll, None),
    ]);
    cx.set_menus(vec![
        Menu {
            name: "Eremite".into(),
            items: vec![
                MenuItem::action("Settings…", OpenSettings),
                MenuItem::separator(),
                MenuItem::os_submenu("Services", SystemMenuType::Services),
                MenuItem::separator(),
                MenuItem::action("Quit Eremite", Exit),
            ],
            disabled: false,
        },
        Menu {
            name: "Edit".into(),
            items: vec![
                MenuItem::os_action("Cut", field::Cut, OsAction::Cut),
                MenuItem::os_action("Copy", field::Copy, OsAction::Copy),
                MenuItem::os_action("Paste", field::Paste, OsAction::Paste),
                MenuItem::separator(),
                MenuItem::os_action("Select All", field::SelectAll, OsAction::SelectAll),
            ],
            disabled: false,
        },
        Menu {
            name: "Window".into(),
            items: vec![MenuItem::action("Close", Hide)],
            disabled: false,
        },
    ]);
}
impl Desktop {
    /// Keep menu bar commands on the main thread even while hidden.
    pub(super) fn install_menu(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        let Some(marker) = objc2::MainThreadMarker::new() else {
            return;
        };
        let (sender, mut commands) = futures::channel::mpsc::unbounded();
        let live = self.live.as_mut().unwrap();
        live.menu = Some(MenuBarItem::create(sender, marker));
        live.hooks.push(cx.observe_self(|s, _| s.refresh_menu()));
        self.refresh_menu();
        cx.spawn_in(w, async move |view, cx| {
            while let Some(cmd) = commands.next().await {
                if view
                    .update_in(cx, |s, w, cx| {
                        match cmd {
                            MenuCommand::OpenWindow => {}
                            MenuCommand::OpenMemory => s.go(1),
                            MenuCommand::ActOnRun => s.power(cx),
                            MenuCommand::OpenSettings => s.go(SETTINGS),
                            MenuCommand::Quit => {
                                cx.quit();
                                return;
                            }
                        }
                        w.activate_window();
                        cx.activate(true);
                        cx.notify();
                    })
                    .is_err()
                {
                    break;
                }
            }
        })
        .detach()
    }
    /// Reuse the dashboard's status and totals for the system item.
    fn refresh_menu(&mut self) {
        let memory = self.running.then(|| {
            let u = self.usage();
            format!("{:.1} of {:.1} GiB", u.used(), u.capacity)
        });
        if let Some(l) = &mut self.live {
            let state = MenuState {
                state: l.label().into(),
                detail: l.problem.clone().unwrap_or_else(|| l.address().into()),
                memory,
                run_title: if self.stop_armed {
                    "Confirm stop"
                } else {
                    l.action()
                },
                run_acts: !matches!(l.action(), "Connecting…" | "Stopping…"),
            };
            if let Some(menu) = &mut l.menu {
                menu.show_state(&state)
            }
        }
    }
}
