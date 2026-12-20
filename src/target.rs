// SPDX-License-Identifier: AGPL-3.0-only
//! Target hardware specifications for supported Rockchip NPU SoCs.

use anyhow::{bail, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocKind {
    Rv1126b,
}

#[derive(Debug, Clone)]
pub struct TargetSpec {
    pub soc: SocKind,
    pub name: &'static str,
    /// Clock used for performance estimates only. Does not program devfreq.
    pub npu_mhz: std::num::NonZeroU16,
    pub core_count: u8,
    pub cbuf_banks: u8,
    pub cbuf_bank_bytes: u32,
    pub cbuf_max_data_banks: u8,
    pub onchip_sram_bytes: u32,
    pub atomic_bytes: u32,
    pub has_ext_lut: bool,
    pub has_hw_clip: bool,
    pub has_ppu_ext: bool,
}

impl TargetSpec {
    pub fn from_name(name: &str) -> Result<Self> {
        let lower = name.to_ascii_lowercase();
        if lower.contains("1126b") {
            Ok(Self::rv1126b())
        } else {
            bail!("Unsupported target SoC: {name} (currently supported: rv1126b)")
        }
    }

    pub const fn rv1126b() -> Self {
        Self {
            soc: SocKind::Rv1126b,
            name: "rv1126b",
            npu_mhz: std::num::NonZeroU16::new(800).unwrap(),
            core_count: 1,
            cbuf_banks: 8,
            cbuf_bank_bytes: 65536,
            cbuf_max_data_banks: 6,
            // RV1126B has no dedicated external NPU SRAM (confirmed via /proc/device-tree/npu@22000000);
            // its only 512 KB on-chip memory is the 8x64 KB CBUF above.
            onchip_sram_bytes: 0,
            atomic_bytes: 16,
            has_ext_lut: true,
            has_hw_clip: true,
            has_ppu_ext: true,
        }
    }
}
