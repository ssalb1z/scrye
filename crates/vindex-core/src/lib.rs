//! Core library for the video indexer: shared types, the index format,
//! the inference-service client, and the fusion/search math.
//!
//! This crate is deliberately free of CLI/web concerns so it can back both
//! `vindex-cli` and a future `vindex-web` (axum) binary.

pub mod build;
pub mod chunk;
pub mod eval;
pub mod fusion;
pub mod index;
pub mod infer;
pub mod search;
pub mod types;
