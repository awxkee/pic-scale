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
use crate::support::PRECISION;
use crate::wasm32::utils::i32x4_pack_sat_u8x16;
use std::arch::wasm32::*;

/// Accumulates `TAPS` RGBA pixels at `src`, which is 1, 2 or 4.
#[must_use]
#[inline(always)]
fn accumulate<const TAPS: usize>(src: *const u8, w: *const i16, store: v128) -> v128 {
    unsafe {
        if TAPS == 1 {
            let pixel = u16x8_extend_low_u8x16(v128_load32_zero(src as *const u32));
            let w0 = v128_load16_splat(w as *const u16);
            return i32x4_add(store, i32x4_extmul_low_i16x8(pixel, w0));
        }
        let pixels = if TAPS == 4 {
            v128_load(src as *const v128)
        } else {
            v128_load64_zero(src as *const u64)
        };
        let lo = u16x8_extend_low_u8x16(pixels);
        let w0 = v128_load16_splat(w as *const u16);
        let w1 = v128_load16_splat(w.add(1) as *const u16);
        let acc = i32x4_add(store, i32x4_extmul_low_i16x8(lo, w0));
        let acc = i32x4_add(acc, i32x4_extmul_high_i16x8(lo, w1));
        if TAPS == 4 {
            let hi = u16x8_extend_high_u8x16(pixels);
            let w2 = v128_load16_splat(w.add(2) as *const u16);
            let w3 = v128_load16_splat(w.add(3) as *const u16);
            let acc = i32x4_add(acc, i32x4_extmul_low_i16x8(hi, w2));
            i32x4_add(acc, i32x4_extmul_high_i16x8(hi, w3))
        } else {
            acc
        }
    }
}

/// Fractional bits of the 16-bit accumulators.
const Q15_SCALE: u32 = 6;

/// Same as [accumulate] with Q0.15 rounding multiplies, the sum of a pixel is split
/// between the halves of a 16-bit accumulator.
#[must_use]
#[inline(always)]
fn accumulate_q15<const TAPS: usize>(src: *const u8, w: *const i16, store: v128) -> v128 {
    unsafe {
        if TAPS == 4 {
            let pixels = v128_load(src as *const v128);
            let weights = v128_load64_zero(w as *const u64);
            let w01 = i16x8_shuffle::<0, 0, 0, 0, 1, 1, 1, 1>(weights, weights);
            let w23 = i16x8_shuffle::<2, 2, 2, 2, 3, 3, 3, 3>(weights, weights);
            let lo = i16x8_shl(u16x8_extend_low_u8x16(pixels), Q15_SCALE);
            let hi = i16x8_shl(u16x8_extend_high_u8x16(pixels), Q15_SCALE);
            let acc = i16x8_add_sat(store, i16x8_q15mulr_sat(lo, w01));
            i16x8_add_sat(acc, i16x8_q15mulr_sat(hi, w23))
        } else if TAPS == 2 {
            let pixels = v128_load64_zero(src as *const u64);
            let weights = v128_load32_zero(w as *const u32);
            let w01 = i16x8_shuffle::<0, 0, 0, 0, 1, 1, 1, 1>(weights, weights);
            let lo = i16x8_shl(u16x8_extend_low_u8x16(pixels), Q15_SCALE);
            i16x8_add_sat(store, i16x8_q15mulr_sat(lo, w01))
        } else {
            let pixel = v128_load32_zero(src as *const u32);
            let lo = i16x8_shl(u16x8_extend_low_u8x16(pixel), Q15_SCALE);
            let w0 = v128_load16_splat(w as *const u16);
            i16x8_add_sat(store, i16x8_q15mulr_sat(lo, w0))
        }
    }
}

#[must_use]
#[inline(always)]
fn step<const Q15: bool, const TAPS: usize>(src: *const u8, w: *const i16, store: v128) -> v128 {
    if Q15 {
        accumulate_q15::<TAPS>(src, w, store)
    } else {
        accumulate::<TAPS>(src, w, store)
    }
}

#[inline(always)]
fn initial_sum<const Q15: bool>() -> v128 {
    if Q15 {
        // Rounding goes into one half only, the halves are added up at the end.
        i64x2(0x0020_0020_0020_0020, 0)
    } else {
        i32x4_splat(1 << (PRECISION - 1))
    }
}

/// Four RGBA pixels out of four sums.
#[inline(always)]
fn pack<const Q15: bool>(s0: v128, s1: v128, s2: v128, s3: v128) -> v128 {
    if Q15 {
        let fold = |a: v128, b: v128| {
            let sum = i16x8_add_sat(i64x2_shuffle::<0, 2>(a, b), i64x2_shuffle::<1, 3>(a, b));
            i16x8_shr(sum, Q15_SCALE)
        };
        u8x16_narrow_i16x8(fold(s0, s1), fold(s2, s3))
    } else {
        i32x4_pack_sat_u8x16::<PRECISION>(s0, s1, s2, s3)
    }
}

pub(crate) fn convolve_horizontal_rgba_wasm_rows_4_u8(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    convolve_horizontal_rgba_wasm_rows_4_u8_impl::<false>(
        src,
        src_stride,
        dst,
        dst_stride,
        filter_weights,
    );
}

/// Slightly lower precision, it is not meant for huge kernels.
pub(crate) fn convolve_horizontal_rgba_wasm_rows_4_u8_q15(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    convolve_horizontal_rgba_wasm_rows_4_u8_impl::<true>(
        src,
        src_stride,
        dst,
        dst_stride,
        filter_weights,
    );
}

#[target_feature(enable = "simd128")]
fn convolve_horizontal_rgba_wasm_rows_4_u8_impl<const Q15: bool>(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
) {
    unsafe {
        const CN: usize = 4;
        let init = initial_sum::<Q15>();

        let (row0_ref, rest) = dst.split_at_mut(dst_stride);
        let (row1_ref, rest) = rest.split_at_mut(dst_stride);
        let (row2_ref, row3_ref) = rest.split_at_mut(dst_stride);

        let iter_row0 = row0_ref.as_chunks_mut::<CN>().0.iter_mut();
        let iter_row1 = row1_ref.as_chunks_mut::<CN>().0.iter_mut();
        let iter_row2 = row2_ref.as_chunks_mut::<CN>().0.iter_mut();
        let iter_row3 = row3_ref.as_chunks_mut::<CN>().0.iter_mut();

        for (((((chunk0, chunk1), chunk2), chunk3), &bounds), weights) in iter_row0
            .zip(iter_row1)
            .zip(iter_row2)
            .zip(iter_row3)
            .zip(filter_weights.bounds.iter())
            .zip(
                filter_weights
                    .weights
                    .chunks_exact(filter_weights.aligned_size),
            )
        {
            let mut store_0 = init;
            let mut store_1 = init;
            let mut store_2 = init;
            let mut store_3 = init;

            let bounds_size = bounds.size;
            let mut jx = 0usize;

            let mut s0 = src.as_ptr().add(bounds.start * CN);
            let mut w = weights.as_ptr();

            macro_rules! taps {
                ($n: expr) => {{
                    store_0 = step::<Q15, $n>(s0, w, store_0);
                    store_1 = step::<Q15, $n>(s0.add(src_stride), w, store_1);
                    store_2 = step::<Q15, $n>(s0.add(src_stride * 2), w, store_2);
                    store_3 = step::<Q15, $n>(s0.add(src_stride * 3), w, store_3);
                    s0 = s0.add($n * CN);
                    w = w.add($n);
                    jx += $n;
                }};
            }

            while jx + 4 <= bounds_size {
                taps!(4);
            }
            if jx + 2 <= bounds_size {
                taps!(2);
            }
            if jx < bounds_size {
                taps!(1);
            }
            let _ = (s0, w, jx);

            let packed = pack::<Q15>(store_0, store_1, store_2, store_3);

            v128_store32_lane::<0>(packed, chunk0.as_mut_ptr() as *mut _);
            v128_store32_lane::<1>(packed, chunk1.as_mut_ptr() as *mut _);
            v128_store32_lane::<2>(packed, chunk2.as_mut_ptr() as *mut _);
            v128_store32_lane::<3>(packed, chunk3.as_mut_ptr() as *mut _);
        }
    }
}

pub(crate) fn convolve_horizontal_rgba_wasm_row(
    src: &[u8],
    dst: &mut [u8],
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    convolve_horizontal_rgba_wasm_row_impl::<false>(src, dst, filter_weights);
}

/// Slightly lower precision, it is not meant for huge kernels.
pub(crate) fn convolve_horizontal_rgba_wasm_row_q15(
    src: &[u8],
    dst: &mut [u8],
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    convolve_horizontal_rgba_wasm_row_impl::<true>(src, dst, filter_weights);
}

#[target_feature(enable = "simd128")]
fn convolve_horizontal_rgba_wasm_row_impl<const Q15: bool>(
    src: &[u8],
    dst: &mut [u8],
    filter_weights: &FilterWeights<i16>,
) {
    unsafe {
        const CN: usize = 4;
        let init = initial_sum::<Q15>();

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
            let mut store = init;

            let mut s0 = src.as_ptr().add(bounds.start * CN);
            let mut w = weights.as_ptr();

            macro_rules! taps {
                ($n: expr) => {{
                    store = step::<Q15, $n>(s0, w, store);
                    s0 = s0.add($n * CN);
                    w = w.add($n);
                    jx += $n;
                }};
            }

            while jx + 4 <= bounds_size {
                taps!(4);
            }
            if jx + 2 <= bounds_size {
                taps!(2);
            }
            if jx < bounds_size {
                taps!(1);
            }
            let _ = (s0, w, jx);

            let packed = pack::<Q15>(store, store, store, store);
            v128_store32_lane::<0>(packed, dst.as_mut_ptr() as *mut _);
        }
    }
}
