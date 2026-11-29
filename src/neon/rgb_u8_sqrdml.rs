/*
 * Copyright (c) Radzivon Bartoshyk. All rights reserved.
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

use crate::filter_weights::FilterWeights;
use crate::neon::utils::load_3b_as_u8x16;
use std::arch::aarch64::*;

// Select one byte and a zero for each u16 lane before the Q6 shift.
static RGB_SHUFFLE_45: [u8; 16] = [
    4, 255, 5, 255, 6, 255, 255, 255, 7, 255, 8, 255, 9, 255, 255, 255,
];
static RGB_SHUFFLE_67: [u8; 16] = [
    10, 255, 11, 255, 12, 255, 255, 255, 13, 255, 14, 255, 15, 255, 255, 255,
];
static WEIGHT_SHUFFLE_45: [u8; 16] = [8, 9, 8, 9, 8, 9, 255, 255, 10, 11, 10, 11, 10, 11, 255, 255];
static WEIGHT_SHUFFLE_67: [u8; 16] = [
    12, 13, 12, 13, 12, 13, 255, 255, 14, 15, 14, 15, 14, 15, 255, 255,
];

#[must_use]
#[inline]
#[target_feature(enable = "rdm")]
fn conv_horiz_rgb_8(
    start_x: usize,
    src: &[u8],
    weights: [int16x8_t; 4],
    store: int16x8_t,
    shuffles: [uint8x16_t; 4],
) -> int16x8_t {
    unsafe {
        let src = src.as_ptr().add(start_x * 3);
        // These windows span exactly 24 bytes, including at the end of a row.
        let first = vld1q_u8(src);
        let last = vld1q_u8(src.add(8));
        let pair_01 = vreinterpretq_s16_u16(vshlq_n_u16::<6>(vreinterpretq_u16_u8(vqtbl1q_u8(
            first,
            shuffles[0],
        ))));
        let pair_23 = vreinterpretq_s16_u16(vshlq_n_u16::<6>(vreinterpretq_u16_u8(vqtbl1q_u8(
            first,
            shuffles[1],
        ))));
        let pair_45 = vreinterpretq_s16_u16(vshlq_n_u16::<6>(vreinterpretq_u16_u8(vqtbl1q_u8(
            last,
            shuffles[2],
        ))));
        let pair_67 = vreinterpretq_s16_u16(vshlq_n_u16::<6>(vreinterpretq_u16_u8(vqtbl1q_u8(
            last,
            shuffles[3],
        ))));

        let store = vqrdmlahq_s16(store, pair_01, weights[0]);
        let store = vqrdmlahq_s16(store, pair_23, weights[1]);
        let store = vqrdmlahq_s16(store, pair_45, weights[2]);
        vqrdmlahq_s16(store, pair_67, weights[3])
    }
}

#[must_use]
#[inline]
#[target_feature(enable = "rdm")]
fn conv_horiz_rgb_4(
    start_x: usize,
    src: &[u8],
    w0: int16x8_t,
    w1: int16x8_t,
    store: int16x8_t,
    shuffle_lo: uint8x16_t,
    shuffle_hi: uint8x16_t,
) -> int16x8_t {
    unsafe {
        const CN: usize = 3;
        let src_ptr = src.get_unchecked((start_x * CN)..);

        let px_lo = vld1_u8(src_ptr.as_ptr());
        let px_hi_part = vset_lane_u32::<0>(
            src_ptr
                .get_unchecked(8..)
                .as_ptr()
                .cast::<u32>()
                .read_unaligned(),
            vdup_n_u32(0),
        );

        let rgb_pixel = vcombine_u8(px_lo, vreinterpret_u8_u32(px_hi_part));

        let hi = vshlq_n_u16::<6>(vreinterpretq_u16_u8(vqtbl1q_u8(rgb_pixel, shuffle_hi)));
        let lo = vshlq_n_u16::<6>(vreinterpretq_u16_u8(vqtbl1q_u8(rgb_pixel, shuffle_lo)));

        let p = vqrdmlahq_s16(store, vreinterpretq_s16_u16(lo), w0);
        vqrdmlahq_s16(p, vreinterpretq_s16_u16(hi), w1)
    }
}

#[must_use]
#[inline]
#[target_feature(enable = "rdm")]
fn conv_horiz_rgb_2(
    start_x: usize,
    src: &[u8],
    weights: int16x8_t,
    store: int16x8_t,
    shuffle: uint8x16_t,
) -> int16x8_t {
    unsafe {
        const CN: usize = 3;
        let src_ptr = src.get_unchecked((start_x * CN)..);
        let mut rgb_pixel = vsetq_lane_u32::<0>(
            src_ptr.as_ptr().cast::<u32>().read_unaligned(),
            vdupq_n_u32(0),
        );
        rgb_pixel = vreinterpretq_u32_u16(vsetq_lane_u16::<2>(
            src_ptr
                .get_unchecked(4..)
                .as_ptr()
                .cast::<u16>()
                .read_unaligned(),
            vreinterpretq_u16_u32(rgb_pixel),
        ));
        let pixel_14 = vshlq_n_u16::<6>(vreinterpretq_u16_u8(vqtbl1q_u8(
            vreinterpretq_u8_u32(rgb_pixel),
            shuffle,
        )));
        vqrdmlahq_s16(store, vreinterpretq_s16_u16(pixel_14), weights)
    }
}

#[must_use]
#[inline]
#[target_feature(enable = "rdm")]
fn conv_hor_rgb_1(
    start_x: usize,
    src: &[u8],
    w0: int16x8_t,
    store: int16x8_t,
    shuffle: uint8x16_t,
) -> int16x8_t {
    unsafe {
        const CN: usize = 3;
        let src_ptr = src.get_unchecked((start_x * CN)..);
        let rgb_pixel = vshlq_n_u16::<6>(vreinterpretq_u16_u8(vqtbl1q_u8(
            load_3b_as_u8x16(src_ptr.as_ptr()),
            shuffle,
        )));
        vqrdmlahq_s16(store, vreinterpretq_s16_u16(rgb_pixel), w0)
    }
}

#[inline(always)]
fn write_accumulator_u8(store: int16x8_t, dst: &mut [u8]) {
    unsafe {
        let store_16 = vqshrun_n_s16::<6>(vcombine_s16(
            vadd_s16(vget_low_s16(store), vget_high_s16(store)),
            vdup_n_s16(0),
        ));
        vst1_lane_u16::<0>(dst.as_mut_ptr() as *mut u16, vreinterpret_u16_u8(store_16));
        vst1_lane_u8::<2>(dst.as_mut_ptr().add(2), store_16);
    }
}

pub(crate) fn convolve_horizontal_rgb_neon_rdm_rows_4<const WIDE: bool>(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    unsafe {
        convolve_horizontal_rgb_neon_rdm_rows_4_impl::<WIDE>(
            src,
            src_stride,
            dst,
            dst_stride,
            filter_weights,
        );
    }
}

#[target_feature(enable = "rdm")]
fn convolve_horizontal_rgb_neon_rdm_rows_4_impl<const WIDE: bool>(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
) {
    unsafe {
        const CN: usize = 3;

        let shuf_table_lo: [u8; 16] = [
            0, 255, 1, 255, 2, 255, 255, 255, 3, 255, 4, 255, 5, 255, 255, 255,
        ];
        let shuffle_lo = vld1q_u8(shuf_table_lo.as_ptr());
        let shuf_table_hi: [u8; 16] = [
            6, 255, 7, 255, 8, 255, 255, 255, 9, 255, 10, 255, 11, 255, 255, 255,
        ];
        let shuffle_hi = vld1q_u8(shuf_table_hi.as_ptr());

        let weights01_shuf: [u8; 16] = [0, 1, 0, 1, 0, 1, 255, 255, 2, 3, 2, 3, 2, 3, 255, 255];
        let w01 = vld1q_u8(weights01_shuf.as_ptr());
        let weights23_shuf: [u8; 16] = [4, 5, 4, 5, 4, 5, 255, 255, 6, 7, 6, 7, 6, 7, 255, 255];
        let w23 = vld1q_u8(weights23_shuf.as_ptr());

        let wide_pixel_shuffles = [
            shuffle_lo,
            shuffle_hi,
            vld1q_u8(RGB_SHUFFLE_45.as_ptr()),
            vld1q_u8(RGB_SHUFFLE_67.as_ptr()),
        ];
        let wide_weight_shuffles = [
            w01,
            w23,
            vld1q_u8(WEIGHT_SHUFFLE_45.as_ptr()),
            vld1q_u8(WEIGHT_SHUFFLE_67.as_ptr()),
        ];

        const ROUNDING_CONST: i16 = 1 << 5;
        let base_values: [i16; 8] = [
            ROUNDING_CONST,
            ROUNDING_CONST,
            ROUNDING_CONST,
            0,
            0,
            0,
            0,
            0,
        ];
        let v_base = vld1q_s16(base_values.as_ptr());

        let (row0_ref, rest) = dst.split_at_mut(dst_stride);
        let (row1_ref, rest) = rest.split_at_mut(dst_stride);
        let (row2_ref, row3_ref) = rest.split_at_mut(dst_stride);

        let iter_row0 = row0_ref.as_chunks_mut::<CN>().0;
        let iter_row1 = row1_ref.as_chunks_mut::<CN>().0;
        let iter_row2 = row2_ref.as_chunks_mut::<CN>().0;
        let iter_row3 = row3_ref.as_chunks_mut::<CN>().0;

        for (((((chunk0, chunk1), chunk2), chunk3), &bounds), weights) in iter_row0
            .iter_mut()
            .zip(iter_row1.iter_mut())
            .zip(iter_row2.iter_mut())
            .zip(iter_row3.iter_mut())
            .zip(filter_weights.bounds.iter())
            .zip(
                filter_weights
                    .weights
                    .chunks_exact(filter_weights.aligned_size),
            )
        {
            let mut jx = 0usize;
            let mut store_0 = v_base;
            let mut store_1 = v_base;
            let mut store_2 = v_base;
            let mut store_3 = v_base;

            let src0 = src;
            let src1 = src0.get_unchecked(src_stride..);
            let src2 = src1.get_unchecked(src_stride..);
            let src3 = src2.get_unchecked(src_stride..);

            while WIDE && jx + 8 <= bounds.size {
                let start_x = bounds.start + jx;
                let weights = vreinterpretq_u8_s16(vld1q_s16(weights.as_ptr().add(jx)));
                let weights = wide_weight_shuffles
                    .map(|shuffle| vreinterpretq_s16_u8(vqtbl1q_u8(weights, shuffle)));
                store_0 = conv_horiz_rgb_8(start_x, src0, weights, store_0, wide_pixel_shuffles);
                store_1 = conv_horiz_rgb_8(start_x, src1, weights, store_1, wide_pixel_shuffles);
                store_2 = conv_horiz_rgb_8(start_x, src2, weights, store_2, wide_pixel_shuffles);
                store_3 = conv_horiz_rgb_8(start_x, src3, weights, store_3, wide_pixel_shuffles);
                jx += 8;
            }

            while jx + 4 <= bounds.size {
                let bounds_start = bounds.start + jx;
                let w_ptr = weights.get_unchecked(jx..);
                let weights = vcombine_s16(vld1_s16(w_ptr.as_ptr()), vdup_n_s16(0));
                let w0 = vreinterpretq_s16_u8(vqtbl1q_u8(vreinterpretq_u8_s16(weights), w01));
                let w1 = vreinterpretq_s16_u8(vqtbl1q_u8(vreinterpretq_u8_s16(weights), w23));
                store_0 =
                    conv_horiz_rgb_4(bounds_start, src0, w0, w1, store_0, shuffle_lo, shuffle_hi);
                store_1 =
                    conv_horiz_rgb_4(bounds_start, src1, w0, w1, store_1, shuffle_lo, shuffle_hi);
                store_2 =
                    conv_horiz_rgb_4(bounds_start, src2, w0, w1, store_2, shuffle_lo, shuffle_hi);
                store_3 =
                    conv_horiz_rgb_4(bounds_start, src3, w0, w1, store_3, shuffle_lo, shuffle_hi);
                jx += 4;
            }

            while jx + 2 <= bounds.size {
                let w_ptr = weights.get_unchecked(jx..);
                let bnds = bounds.start + jx;
                let ld_w = vdupq_n_s32(w_ptr.as_ptr().cast::<i32>().read_unaligned());
                let v_weight = vreinterpretq_s16_u8(vqtbl1q_u8(vreinterpretq_u8_s32(ld_w), w01));
                store_0 = conv_horiz_rgb_2(bnds, src0, v_weight, store_0, shuffle_lo);
                store_1 = conv_horiz_rgb_2(bnds, src1, v_weight, store_1, shuffle_lo);
                store_2 = conv_horiz_rgb_2(bnds, src2, v_weight, store_2, shuffle_lo);
                store_3 = conv_horiz_rgb_2(bnds, src3, v_weight, store_3, shuffle_lo);
                jx += 2;
            }

            while jx < bounds.size {
                let w_ptr = weights.get_unchecked(jx..);
                let bnds = bounds.start + jx;
                let weight0 = vcombine_s16(vld1_dup_s16(w_ptr.as_ptr()), vdup_n_s16(0));
                store_0 = conv_hor_rgb_1(bnds, src0, weight0, store_0, shuffle_lo);
                store_1 = conv_hor_rgb_1(bnds, src1, weight0, store_1, shuffle_lo);
                store_2 = conv_hor_rgb_1(bnds, src2, weight0, store_2, shuffle_lo);
                store_3 = conv_hor_rgb_1(bnds, src3, weight0, store_3, shuffle_lo);
                jx += 1;
            }

            write_accumulator_u8(store_0, chunk0);
            write_accumulator_u8(store_1, chunk1);
            write_accumulator_u8(store_2, chunk2);
            write_accumulator_u8(store_3, chunk3);
        }
    }
}

pub(crate) fn convolve_horizontal_rgb_neon_rdm_row_one<const WIDE: bool>(
    src: &[u8],
    dst: &mut [u8],
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    unsafe {
        convolve_horizontal_rgb_neon_row_rdm_one_impl::<WIDE>(src, dst, filter_weights);
    }
}

#[target_feature(enable = "rdm")]
fn convolve_horizontal_rgb_neon_row_rdm_one_impl<const WIDE: bool>(
    src: &[u8],
    dst: &mut [u8],
    filter_weights: &FilterWeights<i16>,
) {
    unsafe {
        const CN: usize = 3;

        let shuf_table_lo: [u8; 16] = [
            0, 255, 1, 255, 2, 255, 255, 255, 3, 255, 4, 255, 5, 255, 255, 255,
        ];
        let shuffle_lo = vld1q_u8(shuf_table_lo.as_ptr());
        let shuf_table_hi: [u8; 16] = [
            6, 255, 7, 255, 8, 255, 255, 255, 9, 255, 10, 255, 11, 255, 255, 255,
        ];
        let shuffle_hi = vld1q_u8(shuf_table_hi.as_ptr());

        let weights01_shuf: [u8; 16] = [0, 1, 0, 1, 0, 1, 255, 255, 2, 3, 2, 3, 2, 3, 255, 255];
        let w01 = vld1q_u8(weights01_shuf.as_ptr());
        let weights23_shuf: [u8; 16] = [4, 5, 4, 5, 4, 5, 255, 255, 6, 7, 6, 7, 6, 7, 255, 255];
        let w23 = vld1q_u8(weights23_shuf.as_ptr());

        let wide_pixel_shuffles = [
            shuffle_lo,
            shuffle_hi,
            vld1q_u8(RGB_SHUFFLE_45.as_ptr()),
            vld1q_u8(RGB_SHUFFLE_67.as_ptr()),
        ];
        let wide_weight_shuffles = [
            w01,
            w23,
            vld1q_u8(WEIGHT_SHUFFLE_45.as_ptr()),
            vld1q_u8(WEIGHT_SHUFFLE_67.as_ptr()),
        ];

        const ROUNDING_CONST: i16 = 1 << 5;

        let base_values: [i16; 8] = [
            ROUNDING_CONST,
            ROUNDING_CONST,
            ROUNDING_CONST,
            0,
            0,
            0,
            0,
            0,
        ];
        let v_base = vld1q_s16(base_values.as_ptr());

        for ((dst, bounds), weights) in dst
            .as_chunks_mut::<CN>()
            .0
            .iter_mut()
            .zip(filter_weights.bounds.iter())
            .zip(
                filter_weights
                    .weights
                    .chunks_exact(filter_weights.aligned_size),
            )
        {
            let bounds_size = bounds.size;

            let mut jx = 0usize;
            let mut store = v_base;

            while WIDE && jx + 8 <= bounds_size {
                let start_x = bounds.start + jx;
                let weights = vreinterpretq_u8_s16(vld1q_s16(weights.as_ptr().add(jx)));
                let weights = wide_weight_shuffles
                    .map(|shuffle| vreinterpretq_s16_u8(vqtbl1q_u8(weights, shuffle)));
                store = conv_horiz_rgb_8(start_x, src, weights, store, wide_pixel_shuffles);
                jx += 8;
            }

            while jx + 4 <= bounds_size {
                let bounds_start = bounds.start + jx;
                let w_ptr = weights.get_unchecked(jx..);
                let weights = vcombine_s16(vld1_s16(w_ptr.as_ptr()), vdup_n_s16(0));
                let w0 = vreinterpretq_s16_u8(vqtbl1q_u8(vreinterpretq_u8_s16(weights), w01));
                let w1 = vreinterpretq_s16_u8(vqtbl1q_u8(vreinterpretq_u8_s16(weights), w23));
                store = conv_horiz_rgb_4(bounds_start, src, w0, w1, store, shuffle_lo, shuffle_hi);
                jx += 4;
            }

            while jx + 2 <= bounds_size {
                let w_ptr = weights.get_unchecked(jx..);
                let bounds_start = bounds.start + jx;
                let ld_w = vdupq_n_s32(w_ptr.as_ptr().cast::<i32>().read_unaligned());
                let v_weight = vreinterpretq_s16_u8(vqtbl1q_u8(vreinterpretq_u8_s32(ld_w), w01));
                store = conv_horiz_rgb_2(bounds_start, src, v_weight, store, shuffle_lo);
                jx += 2;
            }

            while jx < bounds_size {
                let w_ptr = weights.get_unchecked(jx..);
                let weight0 = vcombine_s16(vld1_dup_s16(w_ptr.as_ptr()), vdup_n_s16(0));
                let bnds = bounds.start + jx;
                store = conv_hor_rgb_1(bnds, src, weight0, store, shuffle_lo);
                jx += 1;
            }

            write_accumulator_u8(store, dst);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        convolve_horizontal_rgb_neon_rdm_row_one, convolve_horizontal_rgb_neon_rdm_rows_4,
    };
    use crate::filter_weights::{FilterBounds, FilterWeights};

    fn scalar_row(src: &[u8], dst: &mut [u8], filter: &FilterWeights<i16>) {
        for (output, bounds) in filter.bounds.iter().enumerate() {
            let weights = &filter.weights[output * filter.aligned_size..];
            for channel in 0..3 {
                let mut sums = [32i16, 0i16];
                for (tap, &weight) in weights[..bounds.size].iter().enumerate() {
                    let pixel = i64::from(src[(bounds.start + tap) * 3 + channel]) << 6;
                    let product = (pixel * i64::from(weight) + (1 << 14)) >> 15;
                    let sum = i64::from(sums[tap % 2]) + product;
                    sums[tap % 2] = sum.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
                }
                dst[output * 3 + channel] =
                    (sums[0].wrapping_add(sums[1]) >> 6).clamp(0, 255) as u8;
            }
        }
    }

    #[test]
    fn packed_and_unpacked_rgb_match_scalar_q6() {
        if !std::arch::is_aarch64_feature_detected!("rdm") {
            return;
        }

        for taps in 1..=25 {
            let src_row_len = (taps + 2) * 3;
            let bounds = vec![
                FilterBounds::new(0, 1),
                FilterBounds::new(0, taps),
                FilterBounds::new(1, (taps - 1).max(1)),
                FilterBounds::new(2, taps),
            ];
            let dst_row_len = bounds.len() * 3;
            for saturating in [false, true] {
                let weights = (0..taps * bounds.len())
                    .map(|i| {
                        if saturating {
                            if i % taps < taps.div_ceil(2) {
                                i16::MAX
                            } else {
                                i16::MIN
                            }
                        } else {
                            (8293 + i * 10949) as i16
                        }
                    })
                    .collect();
                let filter = FilterWeights::new(
                    weights,
                    taps,
                    taps,
                    bounds.len(),
                    taps as i32,
                    bounds.clone(),
                );
                for padding in [0, 5] {
                    let src_stride = src_row_len + padding;
                    let dst_stride = dst_row_len + padding;
                    let src: Vec<u8> = (0..3 * src_stride + src_row_len)
                        .map(|i| {
                            if saturating {
                                255
                            } else {
                                (i * 101 + i / src_stride * 11) as u8
                            }
                        })
                        .collect();
                    let mut expected = vec![0xd3; 3 * dst_stride + dst_row_len];
                    for row in 0..4 {
                        scalar_row(
                            &src[row * src_stride..],
                            &mut expected[row * dst_stride..][..dst_row_len],
                            &filter,
                        );
                    }
                    let mut actual = vec![0xd3; expected.len()];
                    convolve_horizontal_rgb_neon_rdm_rows_4::<false>(
                        &src,
                        src_stride,
                        &mut actual,
                        dst_stride,
                        &filter,
                        0,
                    );
                    assert_eq!(
                        actual, expected,
                        "unpacked four rows, taps={taps}, padding={padding}, saturating={saturating}"
                    );
                    actual.fill(0xd3);
                    convolve_horizontal_rgb_neon_rdm_rows_4::<true>(
                        &src,
                        src_stride,
                        &mut actual,
                        dst_stride,
                        &filter,
                        0,
                    );
                    assert_eq!(
                        actual, expected,
                        "four rows, taps={taps}, padding={padding}"
                    );

                    let last_src = &src[3 * src_stride..];
                    let mut expected = vec![0xd3; dst_row_len];
                    scalar_row(last_src, &mut expected, &filter);
                    let mut actual = vec![0xd3; expected.len()];
                    convolve_horizontal_rgb_neon_rdm_row_one::<false>(
                        last_src,
                        &mut actual,
                        &filter,
                        0,
                    );
                    assert_eq!(
                        actual, expected,
                        "unpacked one row, taps={taps}, padding={padding}, saturating={saturating}"
                    );
                    actual.fill(0xd3);
                    convolve_horizontal_rgb_neon_rdm_row_one::<true>(
                        last_src,
                        &mut actual,
                        &filter,
                        0,
                    );
                    assert_eq!(actual, expected, "one row, taps={taps}, padding={padding}");
                }
            }
        }
    }

    #[test]
    fn rgb_rdm_preserves_constant_levels() {
        if !std::arch::is_aarch64_feature_detected!("rdm") {
            return;
        }
        let filter = FilterWeights::new(
            vec![16384, 16384],
            2,
            2,
            1,
            1,
            vec![FilterBounds::new(0, 2)],
        );
        for level in 0..=255 {
            let src = [level; 6];
            let mut actual = [0; 3];
            convolve_horizontal_rgb_neon_rdm_row_one::<true>(&src, &mut actual, &filter, 0);
            assert_eq!(actual, [level; 3]);
        }
    }
}
