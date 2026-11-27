//! What the server's terminal UI and the desktop app read of a model's
//! status (status), the samples of the history window that their figures and
//! charts show (samples), and their memory maps: the tiles (memory) and their
//! squarified layout (treemap). Both views read the same JSON, so they show
//! the same figures.

pub mod memory;
pub mod samples;
pub mod status;
pub mod treemap;
