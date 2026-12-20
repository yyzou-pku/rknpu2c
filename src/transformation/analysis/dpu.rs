// SPDX-License-Identifier: AGPL-3.0-only
//! DPU broadcast inference and paired ERDMA access requirements.

use crate::ir::engine::EwBroadcast;
use crate::ir::graph::DType;
use anyhow::{ensure, Result};

// Fused ERDMA reads complete pairs of 16-byte surfaces. Padding the last
// surface does not supply the missing logical channels (T04, T20).
pub(crate) fn paired_read(channels: u32, dtype: DType) -> bool {
    channels > 0 && channels % (if dtype == DType::Fp16 { 16 } else { 32 }) == 0
}

pub(crate) fn infer_broadcast(
    a: [u32; 4],
    b: [u32; 4],
    y: [u32; 4],
    offsets: [u32; 2],
) -> Result<EwBroadcast> {
    let pixels = |d: [u32; 4]| u64::from(d[1]) * u64::from(d[2]);
    let full = |d: [u32; 4], off: u32| {
        pixels(d) == pixels(y) && d[3].checked_sub(off).is_some_and(|c| c >= y[3])
    };
    ensure!(
        !y.contains(&0) && a[0] == y[0] && b[0] == y[0],
        "invalid DPU batch or output extent"
    );
    let [oa, ob] = offsets;
    if full(a, oa) && full(b, ob) {
        return Ok(EwBroadcast::PerPixel);
    }
    for (x, z, ox, oz) in [(a, b, oa, ob), (b, a, ob, oa)] {
        if !full(x, ox) || oz != 0 {
            continue;
        }
        if pixels(z) == 1 && z[3] == y[3] {
            return Ok(EwBroadcast::PerChannel);
        }
        if pixels(z) == pixels(y) && z[3] == 1 && y[3] > 1 {
            return Ok(EwBroadcast::PerChannelByPixel);
        }
    }
    anyhow::bail!(
        "unsupported DPU reads {a:?}, {b:?} at channel offsets {offsets:?} for output {y:?}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn output_drives_dpu_read_mode() {
        let a = [1, 6, 5, 2];
        let b = [1, 6, 5, 1];
        assert_eq!(
            infer_broadcast(a, b, b, [0, 0]).unwrap(),
            EwBroadcast::PerPixel
        );
        assert_eq!(
            infer_broadcast(a, b, a, [0, 0]).unwrap(),
            EwBroadcast::PerChannelByPixel
        );
        assert!(infer_broadcast(a, b, [1, 6, 5, 3], [0, 0]).is_err());
        assert!(infer_broadcast(a, b, b, [2, 0]).is_err());
        for c in [31, 33, 48, 51, 63] {
            assert!(!paired_read(c, DType::Int8));
        }
        for c in [32, 64, 96] {
            assert!(paired_read(c, DType::Int8));
        }
        assert!(!paired_read(24, DType::Fp16));
    }
}
