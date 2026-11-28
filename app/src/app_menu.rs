//! The app's menu in the menu bar: its own menu, with Settings and Quit, and
//! an Edit menu for the text fields, with their keys.

use gpui::{App, KeyBinding, Menu, MenuItem, OsAction, SystemMenuType, WeakEntity, actions};

use crate::text_field;
use crate::window::MainWindow;

actions!(
    eremite,
    [
        /// Opens the Settings window, or brings it forward.
        OpenSettings,
        /// Quits the app. A server that it started goes on.
        Quit,
    ]
);

/// Sets the app's menus and their keys: Settings (⌘,) and Quit (⌘Q) in the
/// app's own menu, and Cut, Copy, Paste and Select All in Edit. Settings
/// opens the Settings window of `main`, the app's main window.
pub fn set_app_menus(main: WeakEntity<MainWindow>, cx: &mut App) {
    cx.on_action(move |_: &OpenSettings, cx: &mut App| {
        let _ = main.update(cx, |main, cx| main.open_settings(cx));
    });
    cx.on_action(|_: &Quit, cx: &mut App| cx.quit());
    cx.bind_keys([
        KeyBinding::new("cmd-,", OpenSettings, None),
        KeyBinding::new("cmd-q", Quit, None),
    ]);
    cx.set_menus(vec![
        Menu {
            name: "eremite".into(),
            items: vec![
                MenuItem::action("Settings", OpenSettings),
                MenuItem::separator(),
                MenuItem::os_submenu("Services", SystemMenuType::Services),
                MenuItem::separator(),
                MenuItem::action("Quit eremite", Quit),
            ],
        },
        Menu {
            name: "Edit".into(),
            items: vec![
                MenuItem::os_action("Cut", text_field::Cut, OsAction::Cut),
                MenuItem::os_action("Copy", text_field::Copy, OsAction::Copy),
                MenuItem::os_action("Paste", text_field::Paste, OsAction::Paste),
                MenuItem::separator(),
                MenuItem::os_action("Select All", text_field::SelectAll, OsAction::SelectAll),
            ],
        },
    ]);
}
