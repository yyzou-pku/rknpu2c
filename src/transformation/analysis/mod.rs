// SPDX-License-Identifier: AGPL-3.0-only
//! Read-only IR analyses. Recompute queries after changes to the schedule or placement.

pub(crate) mod access;
pub(crate) mod cbuf;
pub(crate) mod cna;
pub(crate) mod dependency;
pub(crate) mod dpu;
pub(crate) mod layout;
pub mod schedule;
pub(crate) mod wrb;
