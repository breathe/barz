//! Core logic for the Mac front-camera DINOv3 visual mirror (`apps/mirror/core`).
//!
//! Model, colour basis, temporal EMA, click-to-highlight similarity, and display-coordinate
//! math live here in Rust behind `include/barz_mirror.h`; the macOS Swift/Metal shell only
//! captures camera frames, owns the 1-slot latest-frame mailbox, and draws.

pub mod chat;
pub mod describe;
pub mod detail;
#[cfg(target_os = "macos")]
pub mod engine;
pub mod ffi;
pub mod memory;
pub mod motion;
pub mod program;
pub mod state;
