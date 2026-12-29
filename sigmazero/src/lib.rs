pub mod game;
pub mod policy;
pub mod mcts;

// Everything for training needs libtorch. Without it, what's left can play games, and
// compiles to WebAssembly.
#[cfg(feature = "torch")]
pub mod data;
#[cfg(feature = "torch")]
pub mod evaluate;
#[cfg(feature = "torch")]
pub mod learning;
#[cfg(feature = "torch")]
pub mod self_play;
