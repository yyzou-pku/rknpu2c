// SPDX-License-Identifier: AGPL-3.0-only
//! RV1126B driver 0.9.8 ACTION counters. No device-wide clear is needed.
use anyhow::{ensure, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Traffic {
    pub write: u32,
    pub read: u32,
    pub weights: u32,
}

impl Traffic {
    pub fn snapshot(mut query: impl FnMut(u32) -> std::io::Result<u32>) -> Result<Self> {
        let write = query(14)?;
        let read = query(15)?;
        let weights = query(16)?;
        let total = query(17)?;
        ensure!(
            write.wrapping_add(read).wrapping_add(weights) == total,
            "inconsistent RKNPU traffic counters, check driver support and exclusive access"
        );
        Ok(Self {
            write,
            read,
            weights,
        })
    }

    fn delta(self, start: Self) -> Self {
        Self {
            write: self.write.wrapping_sub(start.write),
            read: self.read.wrapping_sub(start.read),
            weights: self.weights.wrapping_sub(start.weights),
        }
    }

    pub fn is_zero(self) -> bool {
        self.read == 0 && self.write == 0 && self.weights == 0
    }
}

#[derive(Clone, Default)]
pub struct Samples {
    first: Option<Traffic>,
    changed: bool,
}

impl Samples {
    pub fn record(&mut self, start: Traffic, end: Traffic) {
        let delta = end.delta(start);
        self.changed |= *self.first.get_or_insert(delta) != delta;
    }

    pub fn check_graph(&self) -> Result<()> {
        ensure!(
            self.first.is_some_and(|v| !v.is_zero()),
            "no RKNPU traffic detected for the graph, check counter support"
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub fn report(&self, kind: &str, index: usize) {
        if let Some(t) = self.first {
            // One returned unit corresponds to 8 bytes on the calibrated RV1126B.
            let (r, w, wt) = (
                u64::from(t.read) * 8,
                u64::from(t.write) * 8,
                u64::from(t.weights) * 8,
            );
            println!(
                "  TRAFFIC {kind}[{index}] read_B={r} write_B={w} weight_B={wt} total_B={} raw={},{},{}{}",
                r + w + wt, t.read, t.write, t.weights,
                if self.changed { " VARIABLE (first sample shown)" } else { "" }
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_order_and_wrap() {
        let a = Traffic::snapshot(|id| Ok([u32::MAX - 1, 4, 6, 8][(id - 14) as usize])).unwrap();
        let b = Traffic::snapshot(|id| Ok([2, 10, 14, 26][(id - 14) as usize])).unwrap();
        assert_eq!(
            b.delta(a),
            Traffic {
                write: 4,
                read: 6,
                weights: 8
            }
        );
        let mut samples = Samples::default();
        samples.record(a, b);
        samples.record(a, b);
        assert!(!samples.changed);
        samples.record(b, b);
        assert!(samples.changed);
    }

    #[test]
    fn reject_incoherent_or_inactive_counters() {
        assert!(Traffic::snapshot(|_| Ok(0xa5a5a5a5)).is_err());
        let a = Traffic::snapshot(|_| Ok(0)).unwrap();
        let mut samples = Samples::default();
        samples.record(a, a);
        assert!(samples.check_graph().is_err());
    }
}
