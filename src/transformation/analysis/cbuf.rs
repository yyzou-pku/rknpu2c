// SPDX-License-Identifier: AGPL-3.0-only
//! CBUF row footprints, bank requirements and weight ring capacity.

use crate::ir::schedule::{ConvDesc, ScheduledOp};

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

pub(crate) fn ring_fits(group: u64, depthwise: bool, banks: u32) -> bool {
    let copies = if !depthwise && banks == 2 { 2 } else { 1 };
    banks >= 2 && group > 0 && group <= u64::from(banks - 1) * u64::from(BYTES_PER_BANK) / copies
}

pub(crate) fn conv_wt_banks(op: &ScheduledOp, c: &ConvDesc) -> Option<u32> {
    let ic = op.io.input_channels.checked_next_multiple_of(16)?;
    let oc = op.io.output_channels.checked_next_multiple_of(2)?;
    let wt_bytes = if c.depthwise {
        ic.checked_mul(c.weights_height)?
            .checked_mul(c.weights_width)?
            .checked_mul(2)?
    } else {
        ic.checked_mul(oc)?
            .checked_mul(c.weights_height)?
            .checked_mul(c.weights_width)?
    };
    // RV1126B CNA weight ring buffer requires 1 extra wrap-around headroom bank
    // (wt_bytes <= (wt_banks - 1) * 64 KiB) and at least MIN_WT_BANKS (2).
    let group = if c.depthwise {
        u64::from(wt_bytes)
    } else {
        u64::from(ic) * u64::from(c.weights_height) * u64::from(c.weights_width) * 32
    };
    (MIN_WT_BANKS..=TOTAL_NBUF_BANKS - 2).find(|&banks| {
        wt_bytes <= (banks - 1) * BYTES_PER_BANK && ring_fits(group, c.depthwise, banks)
    })
}

pub(crate) fn feature_banks_64b(w: u32, h: u32, c: u32) -> u32 {
    let eps = cna_entries_per_slice(w, c);
    (h * eps).div_ceil(ENTRIES_PER_BANK_64B).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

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
