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

use crate::convolution::RowFilter;
use crate::filter_weights::FilterWeights;
use crate::plan::HorizontalFiltering;
use crate::plan::periodic::{Periodic, for_each_pair, kernels, periodic};
use std::arch::aarch64::*;
use std::sync::Arc;

fn pack(a: i16, b: i16) -> [i16; 8] {
    [a, a, a, a, b, b, b, b]
}

#[cfg(feature = "rdm")]
pub(crate) fn periodic_rdm<const N: usize>(
    filter: &HorizontalFiltering<u8, FilterWeights<i16>, N>,
    src_width: usize,
) -> Option<Arc<dyn RowFilter<u8, N> + Send + Sync>> {
    let select = kernels!(rdm, N);
    periodic(filter, src_width, pack, select)
}

pub(crate) fn periodic_u16<const N: usize>(
    filter: &HorizontalFiltering<u16, FilterWeights<i16>, N>,
    src_width: usize,
) -> Option<Arc<dyn RowFilter<u16, N> + Send + Sync>> {
    // Large kernels have more live vectors than the four-output loop can
    // keep in registers. The ordinary RGBA kernel also needs no shuffles.
    let select = kernels!(low_depth, N,
        (1, 2), (1, 4) if N == 3, (1, 6),
        (3, 3), (3, 6) if N == 3, (3, 9) if N == 3,
        (4, 4), (4, 8), (4, 12),
        (6, 5), (6, 11) if N == 3,
        (8, 8) if N == 3, (8, 16) if N == 3,
    );
    periodic(filter, src_width, pack, select)
}

#[cfg(feature = "rdm")]
#[target_feature(enable = "rdm")]
fn rdm<const N: usize, const STEP: usize, const TAPS: usize>(
    src: &[u8],
    dst: &mut [u8],
    plan: &Periodic<u8>,
    _: u32,
) {
    unsafe {
        let pairs = TAPS.div_ceil(2);
        let weights = &plan.weights[..pairs];
        let expand = vld1_u8([0, 1, 2, 255, 3, 4, 5, 255].as_ptr());
        let pack = vld1q_u8([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 255, 255, 255, 255].as_ptr());
        let round = vcombine_s16(vdup_n_s16(32), vdup_n_s16(0));
        for (block, out) in dst.chunks_exact_mut(4 * N).enumerate() {
            let input = src.as_ptr().add(block * 2 * STEP * N);
            let mut acc = [round; 4];
            for_each_pair::<TAPS>(|j| {
                for (i, sum) in acc.iter_mut().enumerate() {
                    let p = input.add((i * STEP / 2 + j * 2) * N);
                    let px = if N == 3 {
                        vqtbl1_u8(vld1q_u8(p), expand)
                    } else {
                        vld1_u8(p)
                    };
                    let w = vld1q_s16(weights[j][i % 2].as_ptr());
                    // The RGBA kernel combines its two sums before the
                    // last odd tap. Preserve that saturation order.
                    if N == 4 && 2 * j + 1 == TAPS {
                        *sum = vcombine_s16(
                            vadd_s16(vget_low_s16(*sum), vget_high_s16(*sum)),
                            vdup_n_s16(0),
                        );
                    }
                    *sum = vqrdmlahq_s16(*sum, super::utils::expand8_to_14(px), w);
                }
            });
            let add = |a: int16x8_t, b: int16x8_t| {
                let a = vreinterpretq_s64_s16(a);
                let b = vreinterpretq_s64_s16(b);
                vaddq_s16(
                    vreinterpretq_s16_s64(vuzp1q_s64(a, b)),
                    vreinterpretq_s16_s64(vuzp2q_s64(a, b)),
                )
            };
            let pixels = vqshrun_high_n_s16::<6>(
                vqshrun_n_s16::<6>(add(acc[0], acc[1])),
                add(acc[2], acc[3]),
            );
            if N == 4 {
                vst1q_u8(out.as_mut_ptr(), pixels);
            } else {
                let rgb = vqtbl1q_u8(pixels, pack);
                vst1_u8(out.as_mut_ptr(), vget_low_u8(rgb));
                vst1q_lane_u32::<2>(out.as_mut_ptr().add(8).cast(), vreinterpretq_u32_u8(rgb));
            }
        }
    }
}

fn low_depth<const N: usize, const STEP: usize, const TAPS: usize>(
    src: &[u16],
    dst: &mut [u16],
    plan: &Periodic<u16>,
    depth: u32,
) {
    use crate::support::{PRECISION, ROUNDING_CONST};
    unsafe {
        let pairs = TAPS.div_ceil(2);
        let weights = &plan.weights[..pairs];
        let expand = vld1q_u8([0, 1, 2, 3, 4, 5, 255, 255, 6, 7, 8, 9, 10, 11, 255, 255].as_ptr());
        let pack = vld1q_u8([0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 255, 255, 255, 255].as_ptr());
        let max = vdupq_n_u16(((1u32 << depth) - 1) as u16);
        for (block, out) in dst.chunks_exact_mut(4 * N).enumerate() {
            let input = src.as_ptr().add(block * 2 * STEP * N);
            let mut acc = [vdupq_n_s32(ROUNDING_CONST); 4];
            for_each_pair::<TAPS>(|j| {
                for (i, sum) in acc.iter_mut().enumerate() {
                    let p = input.add((i * STEP / 2 + j * 2) * N);
                    let mut px = vld1q_u8(p.cast());
                    if N == 3 {
                        px = vqtbl1q_u8(px, expand);
                    }
                    let px = vreinterpretq_s16_u8(px);
                    let w = vld1q_s16(weights[j][i % 2].as_ptr());
                    *sum = vmlal_s16(*sum, vget_low_s16(px), vget_low_s16(w));
                    if 2 * j + 1 < TAPS {
                        *sum = vmlal_high_s16(*sum, px, w);
                    }
                }
            });
            for i in 0..2 {
                let pixels = vminq_u16(
                    vqshrun_high_n_s32::<PRECISION>(
                        vqshrun_n_s32::<PRECISION>(acc[2 * i]),
                        acc[2 * i + 1],
                    ),
                    max,
                );
                let ptr = out.as_mut_ptr().add(2 * i * N);
                if N == 4 {
                    vst1q_u16(ptr, pixels);
                } else {
                    let rgb = vqtbl1q_u8(vreinterpretq_u8_u16(pixels), pack);
                    vst1_u8(ptr.cast(), vget_low_u8(rgb));
                    vst1q_lane_u32::<2>(ptr.add(4).cast(), vreinterpretq_u32_u8(rgb));
                }
            }
        }
    }
}
