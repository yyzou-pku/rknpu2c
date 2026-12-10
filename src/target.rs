#![allow(dead_code)]
//! Hardware specifications for supported Rockchip RKNPU targets.

use anyhow::{bail, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocKind {
    Rv1126b,
    Rk3576,
    Rk3588,
}

#[derive(Debug, Clone)]
pub struct TargetSpec {
    pub soc: SocKind,
    pub name: &'static str,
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
        } else if lower.contains("3576") {
            Ok(Self::rk3576())
        } else if lower.contains("3588") {
            Ok(Self::rk3588())
        } else {
            bail!("Unsupported target SoC: {name} (expected rv1126b, rk3576, or rk3588)")
        }
    }

    pub fn rv1126b() -> Self {
        Self {
            soc: SocKind::Rv1126b,
            name: "rv1126b",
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

    pub fn rk3576() -> Self {
        Self {
            soc: SocKind::Rk3576,
            name: "rk3576",
            core_count: 2,
            cbuf_banks: 16,
            cbuf_bank_bytes: 65536,
            cbuf_max_data_banks: 12,
            onchip_sram_bytes: 524288,
            atomic_bytes: 16,
            has_ext_lut: true,
            has_hw_clip: true,
            has_ppu_ext: true,
        }
    }

    pub fn rk3588() -> Self {
        Self {
            soc: SocKind::Rk3588,
            name: "rk3588",
            core_count: 3,
            cbuf_banks: 12,
            cbuf_bank_bytes: 32768,
            cbuf_max_data_banks: 10,
            onchip_sram_bytes: 978944,
            atomic_bytes: 16,
            has_ext_lut: false,
            has_hw_clip: false,
            has_ppu_ext: false,
        }
    }
}
