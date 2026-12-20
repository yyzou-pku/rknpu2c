// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
//! Peripheral Access Crate (PAC) for Rockchip NPU register definitions.
//!
//! Each supported NPU generation is generated from its CMSIS-SVD description under `specs/`
//! into an independent module so one compiler binary can target multiple NPU generations.

/// The original field operand and the constraint violated before packing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldError {
    pub field: &'static str,
    pub value: u32,
    pub expected: &'static str,
}

impl std::fmt::Display for FieldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} = {}, expected {}",
            self.field, self.value, self.expected
        )
    }
}

impl std::error::Error for FieldError {}

// Generated setters call this before shifting. Keep the first failure even if
// the closure writes the same field again or replaces the register contents.
macro_rules! check_field {
    ($writer:expr, $field:literal, $value:expr, $valid:expr, $expected:literal) => {
        if !$valid {
            $writer.error.get_or_insert($crate::FieldError {
                field: $field,
                value: $value,
                expected: $expected,
            });
            return $writer;
        }
    };
}

/// Rockchip RV1126B (`RKNPU F3`) register definitions generated from `specs/rv1126b_npu.svd`.
#[allow(dead_code, clippy::all)]
pub mod f3 {
    include!(concat!(env!("OUT_DIR"), "/f3.rs"));
}

#[cfg(test)]
mod tests {
    use super::f3::{self, cna::conv_con1, RegCmdBuf};

    #[test]
    fn f3_conv_con1_roundtrip_and_disasm() {
        let mut words = Vec::new();
        {
            let mut cmd = RegCmdBuf::new(&mut words);
            cmd.cna().conv_con1(|w| {
                w.conv_mode(conv_con1::ConvMode::DepthwiseF3)
                    .in_precision(conv_con1::Precision::Int8)
                    .proc_precision(conv_con1::Precision::Int8)
            });
            cmd.finish().unwrap();
        }
        assert_eq!(words.len(), 1);
        assert_eq!(words[0], f3::pack_word(f3::TARGET_CNA, 0x100c, 0x0000_0001));
        let (tgt, addr, val) = f3::unpack_word(words[0]);
        assert_eq!((tgt, addr, val), (0x0201, 0x100c, 1));
        let r = conv_con1::R::new(val);
        assert_eq!(r.conv_mode(), 1);
        assert_eq!(r.in_precision(), 0);
        let txt = f3::disasm_word(words[0]);
        assert!(txt.contains("CNA.CONV_CON1"), "got: {txt}");
        assert!(txt.contains("conv_mode=0x1"), "got: {txt}");
    }

    #[test]
    fn f3_global_uses_offset_only_and_ppu_bounds() {
        let mut words = Vec::new();
        {
            let mut cmd = RegCmdBuf::new(&mut words);
            cmd.global()
                .operation_enable(|w| w.cna_en(true).core_en(true).dpu_en(true).dpu_rdma_en(true));
            cmd.ppu()
                .pooling_kernel_cfg(|w| w.kw_m1(2).kh_m1(2).stride_x_m1(1).stride_y_m1(1));
            cmd.finish().unwrap();
        }
        // GLOBAL_OP_EN = 0x1d (CNA|CORE|DPU|DPU_RDMA) at reg 0x0008, target 0x0081
        assert_eq!(words[0], f3::pack_word(0x0081, 0x0008, 0x0000_001d));
        // PPU 0x6034: ((2-1)<<20)|((2-1)<<16)|((3-1)<<8)|(3-1) = 0x0011_0202
        assert_eq!(words[1], f3::pack_word(0x4001, 0x6034, 0x0011_0202));
    }

    #[test]
    fn field_errors_abort_the_stream_before_packing() {
        let mut words = vec![42];
        let mut cmd = RegCmdBuf::new(&mut words);
        cmd.pc_sync();
        cmd.ppu().pooling_kernel_cfg(|w| w.kh_m1(8).kh_m1(0));
        let err = cmd.finish().unwrap_err();
        assert_eq!(err.value, 8);
        assert!(err.expected.contains("3-bit"));
        assert_eq!(words, [42]);
    }

    #[test]
    fn reserved_codes_are_not_width_errors() {
        for value in 0..=16 {
            let mut w = conv_con1::W::reset();
            let result = w.conv_mode_bits(value).raw();
            match value {
                0..=3 | 6 => assert_eq!(result.unwrap(), value),
                16 => assert!(result.unwrap_err().expected.contains("4-bit")),
                _ => assert!(result.unwrap_err().expected.contains("one of")),
            }
        }
        let mut words = vec![];
        let mut cmd = RegCmdBuf::new(&mut words);
        cmd.cna().conv_con1_raw(4);
        assert_eq!(cmd.finish().unwrap_err().value, 4);
        assert!(words.is_empty());
    }

    #[test]
    fn zero_stride_fits_three_bits_but_violates_write_range() {
        use super::f3::cna::conv_con3::W;
        let err = W::reset().bits2_0(0).bits5_3(1).raw().unwrap_err();
        assert_eq!(err.expected, "range 1..=7");
        assert!(W::reset().bits2_0(1).raw().is_err());
        assert_eq!(W::reset().bits2_0(7).bits5_3(1).raw().unwrap(), 15);
        let mut words = vec![];
        let mut cmd = RegCmdBuf::new(&mut words);
        cmd.push_raw(f3::TARGET_CNA, conv_con1::ADDR, 4);
        assert_eq!(cmd.finish().unwrap_err().field, "CNA.CONV_CON1.conv_mode");
        assert!(words.is_empty());
    }
}
