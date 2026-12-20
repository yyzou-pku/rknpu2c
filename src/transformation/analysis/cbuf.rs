// SPDX-License-Identifier: AGPL-3.0-only
//! CBUF row footprints, bank requirements and weight ring capacity.

use super::cna::fetch_bytes;
use crate::ir::graph::DType;
use crate::ir::schedule::{ConvDesc, ScheduledOp, TensorIoMeta};
use anyhow::{ensure, Result};

pub const FEATURE_ATOMIC_SIZE: u32 = 16;
pub const CBUF_ENTRY_SIZE: u32 = 128;
pub(crate) const TOTAL_NBUF_BANKS: u32 = 8;
const ENTRIES_PER_BANK_64B: u32 = 1024; // 64 KiB / 64 B
const BYTES_PER_BANK: u32 = 64 * 1024;
const MIN_WT_BANKS: u32 = 2;

/// Row size in 128-byte entries used by the task splitter.
pub fn entries_per_slice(in_w: u32, in_c: u32) -> u32 {
    let atomics_per_entry = CBUF_ENTRY_SIZE / FEATURE_ATOMIC_SIZE;
    let total_c_atomics = in_c.div_ceil(FEATURE_ATOMIC_SIZE);
    let last_c_atomics = total_c_atomics % atomics_per_entry;
    let int_c_entries = (total_c_atomics / atomics_per_entry) * in_w;
    let frac_c_entries = if last_c_atomics == 3 {
        in_w
    } else {
        (last_c_atomics * in_w).div_ceil(atomics_per_entry)
    };
    int_c_entries + frac_c_entries
}

/// Row size in 64-byte units used by CNA and NBUF writeback.
#[inline]
pub(crate) fn cna_entries_per_slice(in_w: u32, in_c: u32) -> u32 {
    const ATOMICS_PER_UNIT: u32 = 4;
    let total = in_c.div_ceil(FEATURE_ATOMIC_SIZE);
    let last = total % ATOMICS_PER_UNIT;
    (total / ATOMICS_PER_UNIT) * in_w
        + if last == 3 {
            in_w
        } else {
            (last * in_w).div_ceil(ATOMICS_PER_UNIT)
        }
}

pub(crate) fn resident_capacity(banks: u32) -> u64 {
    u64::from(banks.saturating_sub(1)) * u64::from(BYTES_PER_BANK)
}

pub(crate) fn ring_fits(group: u64, depthwise: bool, banks: u32) -> bool {
    let copies = if !depthwise && banks == MIN_WT_BANKS {
        2
    } else {
        1
    };
    (MIN_WT_BANKS..=TOTAL_NBUF_BANKS).contains(&banks)
        && group > 0
        && group <= resident_capacity(banks) / copies
}

/// With two weight banks only one bank is available after wrap headroom.
/// A native FP16 convolution timed out while streaming through this partition
/// even though a single double-buffered group fit. Require resident weights
/// in this mode until streaming through the minimum ring is validated.
pub(crate) fn weight_residency_ok(io: &TensorIoMeta, c: &ConvDesc, banks: u32) -> bool {
    banks != MIN_WT_BANKS
        || io.input_dtype != DType::Fp16
        || c.depthwise
        || fetch_bytes(io, c) <= resident_capacity(banks)
}

pub(crate) fn verify_weight_ring(io: &TensorIoMeta, c: &ConvDesc, banks: u32) -> Result<()> {
    ensure!(
        weight_residency_ok(io, c, banks),
        "FP16 weight streaming unsafe in {banks}-bank ring: {} bytes fetched, {} bytes usable",
        fetch_bytes(io, c),
        resident_capacity(banks)
    );
    let group = weight_group_bytes(io, c);
    ensure!(
        ring_fits(group, c.depthwise, banks),
        "CNA weight group {group} bytes exceeds {banks}-bank ring"
    );
    Ok(())
}

/// Both the entire receptive window and the active weight group must fit
/// in the same partition of the eight banks.
pub(crate) fn partition_fits(
    entries: u32,
    rows: u32,
    group_bytes: u64,
    depthwise: bool,
    data: u32,
    weights: u32,
) -> bool {
    u64::from(entries) * u64::from(rows) <= u64::from(data) * u64::from(ENTRIES_PER_BANK_64B)
        && ring_fits(group_bytes, depthwise, weights)
}

pub(crate) fn has_partition(entries: u32, rows: u32, group_bytes: u64, depthwise: bool) -> bool {
    (4..=TOTAL_NBUF_BANKS - MIN_WT_BANKS).any(|data| {
        partition_fits(
            entries,
            rows,
            group_bytes,
            depthwise,
            data,
            TOTAL_NBUF_BANKS - data,
        )
    })
}

/// Depthwise kernels can be evaluated on independent 16-channel groups.
/// Feature entries count bytes, while packed weights use two bytes per tap
/// for both INT8 and FP16. Balance the groups across the fewest branches.
pub(crate) fn depthwise_chunk(
    width: u32,
    height: u32,
    channels: u32,
    element_bytes: u32,
    kh: u32,
    kw: u32,
) -> Option<u32> {
    if [width, height, channels, element_bytes, kh, kw].contains(&0) {
        return None;
    }
    let rows = kh.min(height);
    let groups = channels.div_ceil(16);
    let fits = |count: u32| {
        let c = count * 16;
        let entries = cna_entries_per_slice(width, c * element_bytes);
        let bytes = (u64::from(c) * 2 * u64::from(kh)).saturating_mul(u64::from(kw));
        has_partition(entries, rows, bytes, true)
    };
    let limit = (1..=groups.min(8192 / 16)).rev().find(|&n| fits(n))?;
    let branches = groups.div_ceil(limit);
    Some(groups.div_ceil(branches) * 16)
}

/// A regular weight group holds up to 32 INT8 or 16 FP16 kernels.
/// A short final group only transfers the kernels in the packed payload.
pub(crate) fn weight_group_bytes(io: &TensorIoMeta, c: &ConvDesc) -> u64 {
    let payload = fetch_bytes(io, c);
    if c.depthwise {
        return payload;
    }
    let kernel = u64::from(io.input_channels).next_multiple_of(16)
        * u64::from(c.weights_height)
        * u64::from(c.weights_width);
    payload.min(kernel * 32)
}

pub(crate) fn conv_wt_banks(op: &ScheduledOp, c: &ConvDesc) -> Option<u32> {
    let wt_bytes = fetch_bytes(&op.io, c);
    let group = weight_group_bytes(&op.io, c);
    (MIN_WT_BANKS..=TOTAL_NBUF_BANKS - 2)
        .find(|&banks| wt_bytes <= resident_capacity(banks) && ring_fits(group, c.depthwise, banks))
}

pub(crate) fn feature_banks_64b(w: u32, h: u32, c: u32) -> u32 {
    let eps = cna_entries_per_slice(w, c);
    (h * eps).div_ceil(ENTRIES_PER_BANK_64B).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depthwise_partition_accounts_for_precision_and_window_height() {
        assert_eq!(depthwise_chunk(170, 3, 384, 2, 3, 3), Some(384));
        assert_eq!(depthwise_chunk(171, 3, 384, 2, 3, 3), Some(192));
        assert_eq!(depthwise_chunk(240, 3, 384, 2, 3, 3), Some(192));
        assert_eq!(depthwise_chunk(240, 3, 384, 1, 3, 3), Some(384));
        assert_eq!(depthwise_chunk(240, 2, 384, 2, 3, 3), Some(384));
        assert_eq!(depthwise_chunk(4097, 3, 16, 2, 3, 3), None);
    }

    #[test]
    fn depthwise_weights_and_rows_must_fit_the_same_bank_partition() {
        // Four data banks cannot hold the window, five leave only 128 KiB for weights.
        assert!(!has_partition(1500, 3, 140 * 1024, true));
        assert!(has_partition(1500, 3, 128 * 1024, true));
    }

    #[test]
    fn weight_ring_capacity() {
        for (banks, dw, limit) in [
            (2, false, 32768),
            (2, true, 65536),
            (4, false, 196608),
            (4, true, 196608),
        ] {
            assert!(ring_fits(limit, dw, banks));
            assert!(!ring_fits(limit + 1, dw, banks));
        }
        assert!(!ring_fits(1, false, 1));
    }

    #[test]
    fn row_units_account_for_the_three_atom_tail() {
        assert_eq!(cna_entries_per_slice(8, 48), 8);
        assert_eq!(entries_per_slice(8, 48), 8);
        assert_eq!(cna_entries_per_slice(8, 128), 16);
        assert_eq!(entries_per_slice(8, 128), 8);
    }
}
