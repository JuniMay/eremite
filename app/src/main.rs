//! eremite's desktop app: a window that shows what the server does, with the
//! same views as the server's terminal UI, and an item in the menu bar. The
//! app runs on while its window is closed.

mod app_menu;
#[cfg(target_os = "macos")]
mod appkit;
mod assets;
mod bar;
mod chart;
mod chip_row;
mod download;
mod dropdown;
mod experts;
mod feed;
mod history;
mod icon;
mod jobs;
mod library;
mod log_view;
mod memory;
#[cfg(target_os = "macos")]
mod menu_bar;
mod models;
mod motion;
mod overview;
mod scroll_bar;
mod segmented;
mod server_card;
mod server_run;
mod serving;
mod session_panel;
mod settings;
mod settings_window;
mod smooth;
mod switch;
mod text;
mod text_field;
mod theme;
mod tooltip;
mod window;

use std::process::ExitCode;

use gpui::{
    App, AppContext, Application, Bounds, TitlebarOptions, WindowBounds, WindowOptions, point, px,
    size,
};

use window::MainWindow;

/// The window's first size: room for the memory map and the history charts.
const WINDOW_WIDTH: f32 = 1040.0;
/// The window's first height.
const WINDOW_HEIGHT: f32 = 700.0;
/// The smallest width at which the tab row and the footer still fit.
const WINDOW_MIN_WIDTH: f32 = 860.0;
/// The smallest height at which the views still show their charts.
const WINDOW_MIN_HEIGHT: f32 = 560.0;

/// Opens the app's window, centered on the main screen. The window reads the
/// server of the settings file that the command line names after --config,
/// else the server's default settings file. Its close button hides it, and
/// the Dock shows the app's icon.
fn open_main_window(cx: &mut App) {
    text_field::bind_text_field_keys(cx);
    let arguments: Vec<String> = std::env::args().collect();
    let path = settings::find_settings_path(&arguments);
    let log_path = server_run::find_log_path(&arguments);
    let models_folder = library::find_models_argument(&arguments);
    // The app's own settings file, without --config, gets what a first start
    // needs.
    let own_settings = !settings::names_settings_file(&arguments);
    let settings = path
        .as_deref()
        .ok_or_else(|| "no settings file: HOME is not set".to_string())
        .and_then(|path| {
            if own_settings {
                settings::make_first_settings(path)?;
            }
            settings::read_server_settings(path)
        });
    let bounds = Bounds::centered(None, size(px(WINDOW_WIDTH), px(WINDOW_HEIGHT)), cx);
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        window_min_size: Some(size(px(WINDOW_MIN_WIDTH), px(WINDOW_MIN_HEIGHT))),
        titlebar: Some(TitlebarOptions {
            title: Some("eremite".into()),
            appears_transparent: true,
            traffic_light_position: Some(point(
                theme::TRAFFIC_LIGHT_LEFT,
                theme::TRAFFIC_LIGHT_TOP,
            )),
        }),
        ..Default::default()
    };
    let handle = cx
        .open_window(options, |window, cx| {
            cx.new(|cx| MainWindow::new(settings, (path, log_path, models_folder), window, cx))
        })
        .expect("the window opens");
    let main = handle.update(cx, |_, window, cx| {
        // The close button hides the window, so that the app runs on.
        #[cfg(target_os = "macos")]
        window.on_window_should_close(cx, |window, cx| {
            appkit::hide_window(window, cx);
            false
        });
        cx.entity().downgrade()
    });
    if let Ok(main) = main {
        app_menu::set_app_menus(main, cx);
    }
    #[cfg(target_os = "macos")]
    if let Some(marker) = objc2::MainThreadMarker::new() {
        appkit::show_app_icon(marker);
    }
    cx.activate(true);
}

/// Shows the main window in front, which its close button may have hidden:
/// a click on the Dock's icon while no window shows asks for it.
fn show_main_window(cx: &mut App) {
    for handle in cx.windows() {
        if let Some(main) = handle.downcast::<MainWindow>() {
            let _ = main.update(cx, |_, window, _| window.activate_window());
        }
    }
    cx.activate(true);
}

/// Starts the app and opens its window; the app runs until it quits. With
/// --download, the program instead downloads a part of the catalog, as the
/// Library starts it to, and opens no window.
fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().collect();
    if download::find_download_argument(&arguments).is_some() {
        return download::run_download(&arguments);
    }
    let app = Application::new().with_assets(assets::Assets);
    app.on_reopen(show_main_window);
    app.run(open_main_window);
    ExitCode::SUCCESS
}
