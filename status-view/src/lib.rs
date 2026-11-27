//! What the server's terminal UI and the desktop app read of a model's
//! status (status), the samples of the history window that their figures and
//! charts show (samples), and the squarified layout of their memory maps
//! (treemap). Both views read the same JSON, so they show the same figures.

pub mod samples;
pub mod status;
pub mod treemap;
