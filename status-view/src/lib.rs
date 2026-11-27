//! What the server's terminal UI and the desktop app read of a model's
//! status (status), the samples of the history window that their figures and
//! charts show (samples), their memory maps: the tiles (memory) and their
//! squarified layout (treemap), the tree of a model's sessions (tree), and a
//! session's text by its messages (session). Both views read the same JSON,
//! so they show the same figures.

pub mod memory;
pub mod samples;
pub mod session;
pub mod status;
pub mod tree;
pub mod treemap;
