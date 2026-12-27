/*
 * Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1.  Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2.  Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3.  Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

use crate::plan::packed::{Packed, Pair};
use crate::support::PRECISION;
use std::arch::aarch64::*;

// The two taps multiply the low and high halves of the vector.
pub(crate) const fn weight_index(lane: usize, tap: usize) -> usize {
    lane + 4 * tap
}

#[inline(always)]
fn gather(src: &[u8], pair: &Pair<1>) -> (uint8x8_t, int16x8_t) {
    unsafe {
        let input = vld1q_u8(src.as_ptr().add(pair.start));
        let samples = vqtbl1_u8(input, vld1_u8(pair.indices.as_ptr().cast()));
        (samples, vld1q_s16(pair.weights.as_ptr()))
    }
}

pub(crate) fn row_u8<const PAIRS: usize>(src: &[u8], dst: &mut [u8], plan: &Packed<1>, _: u32) {
    unsafe {
        for (x, block) in plan.blocks::<PAIRS>() {
            let mut acc = vdupq_n_s32(0);
            for pair in block {
                let (samples, weights) = gather(src, pair);
                let px = vreinterpretq_s16_u16(vmovl_u8(samples));
                acc = vmlal_s16(acc, vget_low_s16(px), vget_low_s16(weights));
                acc = vmlal_high_s16(acc, px, weights);
            }
            let px = vqrshrun_n_s32::<PRECISION>(acc);
            let bytes = vqmovn_u16(vcombine_u16(px, px));
            dst[x..x + 4]
                .copy_from_slice(&vget_lane_u32::<0>(vreinterpret_u32_u8(bytes)).to_ne_bytes());
        }
    }
}

#[cfg(feature = "rdm")]
pub(crate) fn row_u8_rdm<const PAIRS: usize>(src: &[u8], dst: &mut [u8], plan: &Packed<1>, _: u32) {
    // SAFETY: The same 16-byte load bound applies as in row_u8.
    unsafe {
        for (x, block) in plan.blocks::<PAIRS>() {
            let mut sum = vdupq_n_s16(0);
            for pair in block {
                let (samples, weights) = gather(src, pair);
                let px = super::utils::expand8_to_14(samples);
                sum = vaddq_s16(sum, vqrdmulhq_s16(px, weights));
            }
            let px = vadd_s16(vget_low_s16(sum), vget_high_s16(sum));
            let bytes = vqrshrun_n_s16::<6>(vcombine_s16(px, px));
            dst[x..x + 4]
                .copy_from_slice(&vget_lane_u32::<0>(vreinterpret_u32_u8(bytes)).to_ne_bytes());
        }
    }
}

#[inline(always)]
pub(crate) fn convolve_u16<const PAIRS: usize, const ROWS: usize>(
    src: &[u16],
    src_stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    plan: &Packed<2>,
    bit_depth: u32,
) {
    // SAFETY: Each planned start leaves eight samples in every active source row.
    unsafe {
        let max = vdup_n_u16(((1u32 << bit_depth) - 1) as u16);
        for (x, block) in plan.blocks::<PAIRS>() {
            let mut sums = [vdupq_n_s32(0); ROWS];
            for pair in block {
                let indices = vld1q_u8(pair.indices.as_ptr().cast());
                let weights = vld1q_s16(pair.weights.as_ptr());
                for (r, sum) in sums.iter_mut().enumerate() {
                    let input = vld1q_u8(src.as_ptr().add(r * src_stride + pair.start).cast());
                    let px = vreinterpretq_s16_u8(vqtbl1q_u8(input, indices));
                    *sum = vmlal_s16(*sum, vget_low_s16(px), vget_low_s16(weights));
                    *sum = vmlal_high_s16(*sum, px, weights);
                }
            }
            for (r, sum) in sums.into_iter().enumerate() {
                let out = vmin_u16(vqrshrun_n_s32::<PRECISION>(sum), max);
                let pos = r * dst_stride + x;
                vst1_u16(dst[pos..pos + 4].as_mut_ptr(), out);
            }
        }
    }
}

#[cfg(feature = "rdm")]
pub(crate) type HighWeight = i32;

#[cfg(feature = "rdm")]
#[target_feature(enable = "rdm")]
pub(crate) fn convolve_high<const PAIRS: usize, const ROWS: usize>(
    src: &[u16],
    src_stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    plan: &Packed<2, i32>,
    bit_depth: u32,
) {
    // Keep the six fractional bits of the existing Q31 path. Even six
    // full-scale products fit in i32, so regrouping cannot saturate.
    unsafe {
        let max = vdup_n_u16(((1u32 << bit_depth) - 1) as u16);
        for (x, block) in plan.blocks::<PAIRS>() {
            let mut sums = [vdupq_n_s32(0); ROWS];
            for pair in block {
                let indices = vld1q_u8(pair.indices.as_ptr().cast());
                let lo = vld1q_s32(pair.weights.as_ptr());
                let hi = vld1q_s32(pair.weights.as_ptr().add(4));
                for (r, sum) in sums.iter_mut().enumerate() {
                    let input = vld1q_u8(src.as_ptr().add(r * src_stride + pair.start).cast());
                    let px = vreinterpretq_u16_u8(vqtbl1q_u8(input, indices));
                    let a = vreinterpretq_s32_u32(vshll_n_u16::<6>(vget_low_u16(px)));
                    let b = vreinterpretq_s32_u32(vshll_high_n_u16::<6>(px));
                    *sum = vqrdmlahq_s32(*sum, a, lo);
                    *sum = vqrdmlahq_s32(*sum, b, hi);
                }
            }
            for (r, sum) in sums.into_iter().enumerate() {
                let pos = r * dst_stride + x;
                let out = vmin_u16(vqrshrun_n_s32::<6>(sum), max);
                vst1_u16(dst[pos..pos + 4].as_mut_ptr(), out);
            }
        }
    }
}

#[inline(always)]
pub(crate) fn convolve_f32<const PAIRS: usize, const ROWS: usize>(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    dst_stride: usize,
    plan: &Packed<4, f32>,
    _: u32,
) {
    const { assert!(PAIRS == 1 || PAIRS == 2) };
    // SAFETY: Each planned start leaves eight f32 samples in the active row.
    unsafe {
        let zero = vdupq_n_f32(0.);
        for (x, block) in plan.blocks::<PAIRS>() {
            for r in 0..ROWS {
                let gather = |pair: &Pair<4, f32>| {
                    let input = vld1q_u8_x2(src.as_ptr().add(r * src_stride + pair.start).cast());
                    let indices = vld1q_u8_x2(pair.indices.as_ptr().cast());
                    let lo = vreinterpretq_f32_u8(vqtbl2q_u8(input, indices.0));
                    let hi = vreinterpretq_f32_u8(vqtbl2q_u8(input, indices.1));
                    (lo, hi, vld1q_f32_x2(pair.weights.as_ptr()), indices.1)
                };
                let (a, b, weights, _) = gather(&block[0]);
                let lo = vfmaq_f32(zero, a, weights.0);
                let hi = vfmaq_f32(zero, b, weights.1);
                let sum = if PAIRS == 1 {
                    // Match the final addition of two empty lanes for signed zero.
                    vaddq_f32(vaddq_f32(lo, hi), zero)
                } else {
                    let (c, d, weights, indices) = gather(&block[1]);
                    // A missing fourth tap means the third product is fused
                    // into the first before the horizontal reduction.
                    let tail = vcltzq_s32(vreinterpretq_s32_u8(indices));
                    let a = vfmaq_f32(vbslq_f32(tail, lo, zero), c, weights.0);
                    let b = vfmaq_f32(vbslq_f32(tail, hi, zero), d, weights.1);
                    let first = vaddq_f32(vbslq_f32(tail, zero, lo), vbslq_f32(tail, zero, hi));
                    vaddq_f32(first, vaddq_f32(a, b))
                };
                let pos = r * dst_stride + x;
                vst1q_f32(dst[pos..pos + 4].as_mut_ptr(), sum);
            }
        }
    }
}
