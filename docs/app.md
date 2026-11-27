# The desktop app

`make app` builds `build/eremite-app`, eremite's desktop app for macOS. It is
written in Rust with GPUI, the UI framework of the Zed editor. It shows what
the server does, with the same views as the server's terminal UI.

GPUI compiles its Metal shaders when the app starts (its `runtime_shaders`
feature), as the engine compiles its kernels, so a build needs no Metal
toolchain. The app links no engine code: it reads the server over HTTP.

## The window

The window's header holds the app's name and a row of five tabs: Overview,
Memory, History, Models and Library. Its footer holds Settings… and Stop
server. The accent, for the chosen tab and for what is on, is a deep blue.

The tabs' views and the footer's buttons are not built yet: each view says
that it waits for the server.
