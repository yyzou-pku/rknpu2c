// SPDX-License-Identifier: AGPL-3.0-only
//! Modular Graph IR canonicalization passes built on [`PatternRewritePass`].
//!
//! Replaces the legacy monolithic `CanonicalizePass` with focused, scope-declared rewrite passes:
//! 1. `LowerMacroOps` (`L2Norm`, `ChannelSubsample`, `MaxSigmoidAttn`, `DflHead`)
//! 2. `LowerLayerNorm` (`LayerNorm`)
//! 3. `LowerSoftmax` (`BatchContiguousSoftmaxHeads` + `LowerSoftmax`)
//! 4. `LowerMatMulAndTranspose` (`LowerMatMul` + `LowerTranspose`)
//! 5. `LowerPoolAndResize` (`FactorStridedAvgPool`, `FactorLargePoolPyramid`, `LowerGemmAndPoolToConv`, `ExpandResizeNearest`)
//! 6. `LowerConcatAndSplit` (`LowerConcat`, `LowerSplit`)
//! 7. `LowerReduceAndElemwise` (`LowerReduceSumMean`, `LowerReduceMax`, `LowerDiv`, `ExpandChannelBroadcast`)
//! 8. Post-fusion: `StandaloneAct` + `ConvOcSplit`
//! 9. After precision selection: `SplitDepthwise`

pub mod lower_concat_split;
pub mod lower_layernorm;
pub mod lower_macro_ops;
pub mod lower_matmul_transpose;
pub mod lower_pool_resize;
pub mod lower_post_fusion;
pub mod lower_reduce_elemwise;
pub mod lower_softmax;

use crate::transformation::passes::pattern::PatternRewritePass;
use crate::transformation::passes::GraphPassManager;

use lower_concat_split::{AbsorbConcatScalePattern, LowerConcatPattern, LowerSplitPattern};
use lower_layernorm::LowerLayerNormPattern;
use lower_macro_ops::LowerMacroOpsPattern;
use lower_matmul_transpose::{LowerMatMulPattern, LowerTransposePattern};
use lower_pool_resize::{
    CanonicalizeDegenerateMaxPoolPattern, DecomposeLargeMaxPoolPattern,
    ExpandResizeNearestPattern, FactorLargePoolPyramidPattern, FactorStridedAvgPoolPattern,
    LowerGemmAndPoolToConvPattern, LowerResizeBilinearPattern,
};
use lower_post_fusion::{LowerStandaloneActPattern, SplitDepthwisePattern, SplitOversizedConvOcPattern};
use lower_reduce_elemwise::{
    ExpandChannelBroadcastPattern, LowerDivPattern, LowerReduceMaxPattern,
    LowerReduceSumMeanPattern,
};
use lower_softmax::{BatchContiguousSoftmaxHeadsPattern, LowerSoftmaxPattern};

/// Factor a spatial dimension `n` into exact divisors `<= 7` for CNA pooling pyramids.
pub(super) fn factor_dim(mut n: usize) -> Vec<usize> {
    let mut out = Vec::new();
    while n > 7 {
        let mut found = None;
        for d in (2..=7).rev() {
            if n % d == 0 {
                found = Some(d);
                break;
            }
        }
        match found {
            Some(d) => {
                out.push(d);
                n /= d;
            }
            None => break,
        }
    }
    if n > 1 || out.is_empty() {
        out.push(n);
    }
    out
}

/// Register all pre-fusion canonicalization passes in dependency order.
pub fn register_canonicalize_passes(gpm: &mut GraphPassManager) {
    gpm.add(PatternRewritePass::single(LowerMacroOpsPattern));
    gpm.add(PatternRewritePass::single(LowerLayerNormPattern));
    gpm.add(PatternRewritePass::new(
        "LowerSoftmax",
        vec![
            Box::new(BatchContiguousSoftmaxHeadsPattern),
            Box::new(LowerSoftmaxPattern),
        ],
    ));
    gpm.add(PatternRewritePass::new(
        "LowerMatMulAndTranspose",
        vec![
            Box::new(LowerMatMulPattern),
            Box::new(LowerTransposePattern),
        ],
    ));
    gpm.add(PatternRewritePass::new(
        "FactorPool",
        vec![
            Box::new(FactorStridedAvgPoolPattern),
            Box::new(FactorLargePoolPyramidPattern),
            Box::new(CanonicalizeDegenerateMaxPoolPattern),
            Box::new(DecomposeLargeMaxPoolPattern),
        ],
    ));
    gpm.add(PatternRewritePass::single(LowerConcatPattern));
    gpm.add(PatternRewritePass::new(
        "LowerGemmPoolResize",
        vec![
            Box::new(LowerGemmAndPoolToConvPattern),
            Box::new(LowerResizeBilinearPattern),
            Box::new(ExpandResizeNearestPattern),
        ],
    ));
    gpm.add(PatternRewritePass::single(LowerSplitPattern));
    gpm.add(PatternRewritePass::new(
        "LowerReduceAndElemwise",
        vec![
            Box::new(LowerReduceSumMeanPattern),
            Box::new(LowerReduceMaxPattern),
            Box::new(LowerDivPattern),
            Box::new(ExpandChannelBroadcastPattern),
        ],
    ));
}

/// Register post-fusion canonicalization passes (`StandaloneAct`, `ConvOcSplit`).
pub fn register_post_fusion_passes(gpm: &mut GraphPassManager) {
    gpm.add(PatternRewritePass::single(LowerStandaloneActPattern));
    gpm.add(PatternRewritePass::single(SplitOversizedConvOcPattern));
}

/// CBUF row capacity depends on the final input element width.
pub(crate) fn register_post_precision_passes(gpm: &mut GraphPassManager) {
    gpm.add(PatternRewritePass::single(AbsorbConcatScalePattern));
    gpm.add(PatternRewritePass::single(SplitDepthwisePattern));
}
