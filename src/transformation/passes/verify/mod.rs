// SPDX-License-Identifier: AGPL-3.0-only
//! Read-only verification passes. Schedule them once their inputs are available.
mod arena;
mod command_bindings;
mod engine;
mod graph;
mod tasks;
#[cfg(test)]
mod tests;
mod weights;

pub use arena::{VerifyArenaPass, VerifyCommandLayoutPass};
pub use engine::VerifyEnginePass;
pub use graph::{VerifyGraphInputsPass, VerifyLowerableGraphPass};
pub use tasks::VerifyTasksPass;
pub use weights::VerifyWeightsPass;

pub(crate) use command_bindings::VerifyCommandBindingsPass;
