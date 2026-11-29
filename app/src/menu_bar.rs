//! The app's item in the menu bar: the arch's glyph, and a menu that says
//! what the server does and how much GPU memory is in use, and that opens the
//! window or its Memory tab, starts or stops the server, opens the Settings
//! window and quits the app. The item stays while the window is hidden, so
//! that the app runs on without its window.

use futures::channel::mpsc::UnboundedSender;
use objc2::rc::Retained;
use objc2::runtime::{NSObject, NSObjectProtocol, Sel};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{NSMenu, NSMenuItem, NSSquareStatusItemLength, NSStatusBar, NSStatusItem};
use objc2_foundation::NSString;

use crate::appkit::read_svg_image;

/// The item's glyph: the arch and the flame of the app's icon, a template that
/// macOS draws in the menu bar's color.
const GLYPH: &[u8] = include_bytes!("../icon/menu-bar.svg");
/// The title of the memory's row: the title of Overview's tile of the same
/// figure.
const MEMORY_TITLE: &str = "GPU memory";

/// What the menu says of the server.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MenuState {
    /// The server's state, in the words of the window's header.
    pub state: String,
    /// What the header adds to the state, or nothing.
    pub detail: String,
    /// The GPU memory in use, as Overview's GPU memory tile gives it, while
    /// the server gives it.
    pub memory: Option<String>,
    /// The title of the row that starts or stops the server.
    pub run_title: &'static str,
    /// Whether that row acts now.
    pub run_acts: bool,
}

/// What a click on a row of the menu asks the app to do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MenuCommand {
    /// Show the window.
    OpenWindow,
    /// Show the window's Memory tab.
    OpenMemory,
    /// Start the server, or stop it, as the row says.
    ActOnRun,
    /// Open the Settings window, or bring it forward.
    OpenSettings,
    /// Quit the app.
    Quit,
}

/// What the menu's target holds.
struct TargetIvars {
    /// The channel that carries each click's command to the window.
    commands: UnboundedSender<MenuCommand>,
}

define_class!(
    // SAFETY: NSObject has no rules for its subclasses, and MenuTarget does
    // not implement Drop.
    #[unsafe(super = NSObject)]
    #[thread_kind = MainThreadOnly]
    #[name = "EremiteMenuTarget"]
    #[ivars = TargetIvars]
    /// The target of the menu's rows: each row's action sends its command.
    struct MenuTarget;

    // SAFETY: NSObjectProtocol has no rules.
    unsafe impl NSObjectProtocol for MenuTarget {}

    impl MenuTarget {
        /// Sends OpenWindow.
        // SAFETY: AppKit calls an action with its row, an NSMenuItem.
        #[unsafe(method(openWindow:))]
        fn open_window(&self, _row: &NSMenuItem) {
            self.send_command(MenuCommand::OpenWindow);
        }

        /// Sends OpenMemory.
        // SAFETY: as open_window.
        #[unsafe(method(openMemory:))]
        fn open_memory(&self, _row: &NSMenuItem) {
            self.send_command(MenuCommand::OpenMemory);
        }

        /// Sends ActOnRun.
        // SAFETY: as open_window.
        #[unsafe(method(actOnRun:))]
        fn act_on_run(&self, _row: &NSMenuItem) {
            self.send_command(MenuCommand::ActOnRun);
        }

        /// Sends OpenSettings.
        // SAFETY: as open_window.
        #[unsafe(method(openSettings:))]
        fn open_settings(&self, _row: &NSMenuItem) {
            self.send_command(MenuCommand::OpenSettings);
        }

        /// Sends Quit.
        // SAFETY: as open_window.
        #[unsafe(method(quit:))]
        fn quit(&self, _row: &NSMenuItem) {
            self.send_command(MenuCommand::Quit);
        }
    }
);

impl MenuTarget {
    /// Returns a target that sends each command to `commands`.
    fn new(commands: UnboundedSender<MenuCommand>, marker: MainThreadMarker) -> Retained<Self> {
        let target = Self::alloc(marker).set_ivars(TargetIvars { commands });
        // SAFETY: NSObject's init takes no arguments.
        unsafe { msg_send![super(target), init] }
    }

    /// Sends `command` to the window. A window that has gone takes nothing.
    fn send_command(&self, command: MenuCommand) {
        let _ = self.ivars().commands.unbounded_send(command);
    }
}

/// The menu bar item, the rows of its menu that change, and what they show.
pub struct MenuBarItem {
    /// The item, which stays in the menu bar while it is held. It holds its
    /// menu.
    _item: Retained<NSStatusItem>,
    /// The target of the menu's rows, held here, since a row does not hold
    /// its target.
    _target: Retained<MenuTarget>,
    /// The first row: the server's state, with what the header adds under
    /// it.
    state_row: Retained<NSMenuItem>,
    /// The row of the GPU memory in use, hidden while the server does not
    /// give it.
    memory_row: Retained<NSMenuItem>,
    /// The row that starts or stops the server.
    run_row: Retained<NSMenuItem>,
    /// What the menu shows.
    shown: MenuState,
}

impl MenuBarItem {
    /// Puts the item in the menu bar, on the main thread that `marker` stands
    /// for, with its menu: the server's state, the GPU memory, a line, Open
    /// eremite (⌘O), the server's run, Settings (⌘,), a line, and Quit
    /// eremite (⌘Q). Each click's command goes to `commands`.
    pub fn create(commands: UnboundedSender<MenuCommand>, marker: MainThreadMarker) -> Self {
        let target = MenuTarget::new(commands, marker);
        let menu = NSMenu::new(marker);
        // Each row's own flag tells whether it acts.
        menu.setAutoenablesItems(false);
        let row = |title, action, key| create_row(&target, title, (action, key), marker);
        let state_row = row("", sel!(openWindow:), "");
        let memory_row = row(MEMORY_TITLE, sel!(openMemory:), "");
        let run_row = row("", sel!(actOnRun:), "");
        menu.addItem(&state_row);
        menu.addItem(&memory_row);
        menu.addItem(&NSMenuItem::separatorItem(marker));
        menu.addItem(&row("Open eremite", sel!(openWindow:), "o"));
        menu.addItem(&run_row);
        menu.addItem(&row("Settings", sel!(openSettings:), ","));
        menu.addItem(&NSMenuItem::separatorItem(marker));
        menu.addItem(&row("Quit eremite", sel!(quit:), "q"));
        let item = NSStatusBar::systemStatusBar().statusItemWithLength(NSSquareStatusItemLength);
        if let (Some(button), Some(glyph)) = (item.button(marker), read_svg_image(GLYPH)) {
            glyph.setTemplate(true);
            glyph.setAccessibilityDescription(Some(&NSString::from_str("eremite")));
            button.setImage(Some(&glyph));
        }
        item.setMenu(Some(&menu));
        let mut item = MenuBarItem {
            _item: item,
            _target: target,
            state_row,
            memory_row,
            run_row,
            shown: MenuState::default(),
        };
        item.fill_rows(&MenuState::default());
        item
    }

    /// Shows `state` in the menu, unless the menu shows it already.
    pub fn show_state(&mut self, state: &MenuState) {
        if *state != self.shown {
            self.fill_rows(state);
        }
    }

    /// Fills the menu's rows with `state`: the state's row, the memory's
    /// row, and the run's row.
    fn fill_rows(&mut self, state: &MenuState) {
        self.state_row.setTitle(&NSString::from_str(&state.state));
        let detail = (!state.detail.is_empty()).then(|| NSString::from_str(&state.detail));
        self.state_row.setSubtitle(detail.as_deref());
        let memory = state.memory.as_deref().map(NSString::from_str);
        self.memory_row.setSubtitle(memory.as_deref());
        self.memory_row.setHidden(memory.is_none());
        self.run_row.setTitle(&NSString::from_str(state.run_title));
        self.run_row.setEnabled(state.run_acts);
        self.shown = state.clone();
    }
}

/// Returns a row titled `title` whose action, the selector of `action`,
/// goes to `target`, with the key that `action` gives, with Command, or no
/// key for an empty one.
fn create_row(
    target: &MenuTarget,
    title: &str,
    (selector, key): (Sel, &str),
    marker: MainThreadMarker,
) -> Retained<NSMenuItem> {
    // SAFETY: each selector names a method of MenuTarget, the row's target.
    let row = unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(marker),
            &NSString::from_str(title),
            Some(selector),
            &NSString::from_str(key),
        )
    };
    // SAFETY: the target lives as long as the menu, in its MenuBarItem.
    unsafe { row.setTarget(Some(target)) };
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    /// macOS reads the item's glyph from its SVG, at a menu bar glyph's size.
    #[test]
    fn macos_reads_the_glyph() {
        let glyph = read_svg_image(GLYPH).expect("macOS reads the glyph");
        let size = glyph.size();
        assert_eq!((size.width, size.height), (18.0, 18.0));
    }
}
