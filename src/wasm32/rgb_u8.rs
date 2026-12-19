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

/// Accumulates `TAPS` RGB pixels at `src`, which is 1, 2 or 4.
#[must_use]
#[inline(always)]
fn accumulate<const TAPS: usize>(src: *const u8, w: *const i16, store: v128) -> v128 {
    unsafe {
        if TAPS == 1 {
            let px_lo = v128_load16_splat(src as *const u16);
            let pixel = u16x8_extend_low_u8x16(v128_load8_lane::<2>(px_lo, src.add(2)));
            let w0 = v128_load16_splat(w as *const u16);
            return i32x4_add(store, i32x4_extmul_low_i16x8(pixel, w0));
        }
        let pixels = if TAPS == 4 {
            let px_lo = v128_load64_zero(src as *const u64);
            v128_load32_lane::<2>(px_lo, src.add(8) as *const u32)
        } else {
            let px_lo = v128_load32_zero(src as *const u32);
            v128_load16_lane::<2>(px_lo, src.add(4) as *const u16)
        };
        // (r0 r1) (g0 g1) (b0 b1) (_ _), one dot product weights a pair of pixels.
        let pairs = u8x16_swizzle(
            pixels,
            u8x16(0, 3, 1, 4, 2, 5, 255, 255, 6, 9, 7, 10, 8, 11, 255, 255),
        );
        let w01 = v128_load32_splat(w as *const u32);
        let acc = i32x4_add(store, i32x4_dot_i16x8(u16x8_extend_low_u8x16(pairs), w01));
        if TAPS == 4 {
            let w23 = v128_load32_splat(w.add(2) as *const u32);
            i32x4_add(acc, i32x4_dot_i16x8(u16x8_extend_high_u8x16(pairs), w23))
        } else {
            acc
        }
    }
}

pub(crate) fn convolve_horizontal_rgb_wasm_rows_4(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    convolve_horizontal_rgb_wasm_rows_4_impl(src, src_stride, dst, dst_stride, filter_weights);
}

#[target_feature(enable = "simd128")]
fn convolve_horizontal_rgb_wasm_rows_4_impl(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
) {
    unsafe {
        const CN: usize = 3;
        let init = i32x4_splat(1 << (PRECISION - 1));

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
                    store_0 = accumulate::<$n>(s0, w, store_0);
                    store_1 = accumulate::<$n>(s0.add(src_stride), w, store_1);
                    store_2 = accumulate::<$n>(s0.add(src_stride * 2), w, store_2);
                    store_3 = accumulate::<$n>(s0.add(src_stride * 3), w, store_3);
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

            let packed = i32x4_pack_sat_u8x16::<PRECISION>(store_0, store_1, store_2, store_3);

            // (r g b _) for each of the rows
            chunk0.copy_from_slice(&u32x4_extract_lane::<0>(packed).to_le_bytes()[..CN]);
            chunk1.copy_from_slice(&u32x4_extract_lane::<1>(packed).to_le_bytes()[..CN]);
            chunk2.copy_from_slice(&u32x4_extract_lane::<2>(packed).to_le_bytes()[..CN]);
            chunk3.copy_from_slice(&u32x4_extract_lane::<3>(packed).to_le_bytes()[..CN]);
        }
    }
}

pub(crate) fn convolve_horizontal_rgb_wasm_row_one(
    src: &[u8],
    dst: &mut [u8],
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    convolve_horizontal_rgb_wasm_row_one_impl(src, dst, filter_weights);
}

#[target_feature(enable = "simd128")]
fn convolve_horizontal_rgb_wasm_row_one_impl(
    src: &[u8],
    dst: &mut [u8],
    filter_weights: &FilterWeights<i16>,
) {
    unsafe {
        const CN: usize = 3;
        let init = i32x4_splat(1 << (PRECISION - 1));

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
                    store = accumulate::<$n>(s0, w, store);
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

            let packed = i32x4_pack_sat_u8x16::<PRECISION>(store, store, store, store);
            dst.copy_from_slice(&u32x4_extract_lane::<0>(packed).to_le_bytes()[..CN]);
        }
    }
}
