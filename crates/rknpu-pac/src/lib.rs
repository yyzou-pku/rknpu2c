#![forbid(unsafe_code)]
//! Pure-Safe Rust Peripheral Access Crate (PAC) for Rockchip RKNPU architectures.
//!
//! Each supported NPU generation is generated from its own pure CMSIS-SVD file under `specs/`
//! into an independent module (`f3`, future `f4`/`v2`) so one compiler binary can target
//! multiple NPU generations without `#[cfg]` entanglement.

/// Rockchip RV1126B / RK3576 (RKNPU F2/F3, `FIRH`) generated from `specs/rv1126b_npu.svd`.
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
            cmd.global().operation_enable(|w| {
                w.cna_en(true)
                    .core_en(true)
                    .dpu_en(true)
                    .dpu_rdma_en(true)
            });
            cmd.ppu().pooling_kernel_cfg(|w| {
                w.kw_m1(2).kh_m1(2).stride_x_m1(1).stride_y_m1(1)
            });
        }
        // GLOBAL_OP_EN = 0x1d (CNA|CORE|DPU|DPU_RDMA) at reg 0x0008, target 0x0081
        assert_eq!(words[0], f3::pack_word(0x0081, 0x0008, 0x0000_001d));
        // PPU 0x6034: ((2-1)<<20)|((2-1)<<16)|((3-1)<<8)|(3-1) = 0x0011_0202
        assert_eq!(words[1], f3::pack_word(0x4001, 0x6034, 0x0011_0202));
    }

    #[test]
    #[should_panic(expected = "exceeds 3-bit max")]
    fn f3_ppu_kernel_overflow_is_caught() {
        let mut words = Vec::new();
        let mut cmd = RegCmdBuf::new(&mut words);
        // 9x9 MaxPool (kh_m1 = 8) exceeds 3-bit PPU kernel field and must panic in debug builds!
        cmd.ppu().pooling_kernel_cfg(|w| w.kh_m1(8));
    }
}
