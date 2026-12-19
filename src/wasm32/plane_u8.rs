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
use crate::filter_weights::FilterWeights;
use crate::support::{PRECISION, ROUNDING_CONST};
use crate::wasm32::utils::i32x4_pack_sat_u8x16;
use std::arch::wasm32::*;

/// Weights have to be padded with zeros to a multiple of this.
pub(crate) const PLANE_WEIGHTS_ALIGNMENT: usize = 8;

/// Weighs `blocks` runs of eight samples into four partial sums.
#[must_use]
#[inline(always)]
fn weigh(src: *const u8, w: *const i16, blocks: usize) -> v128 {
    unsafe {
        let mut store = i32x4_splat(0);
        for b in 0..blocks {
            let pixels = u16x8_load_extend_u8x8(src.add(b * 8));
            let weights = v128_load(w.add(b * 8) as *const v128);
            store = i32x4_add(store, i32x4_dot_i16x8(pixels, weights));
        }
        store
    }
}

/// One sample at a time and bounds checked, for the windows whose padding would end
/// past the source or the weights.
#[inline(never)]
fn weigh_scalar(src: &[u8], start: usize, weights: &[i16], size: usize) -> u8 {
    let sum = src[start..][..size]
        .iter()
        .zip(weights[..size].iter())
        .fold(ROUNDING_CONST, |sum, (&v, &w)| sum + v as i32 * w as i32);
    (sum >> PRECISION).clamp(0, 255) as u8
}

/// Adds up the lanes of each of two vectors: (a01, a23, b01, b23).
#[inline(always)]
fn pairwise_add(a: v128, b: v128) -> v128 {
    i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(a, b),
        i32x4_shuffle::<1, 3, 5, 7>(a, b),
    )
}

pub(crate) fn convolve_horizontal_plane_wasm_rows_4_u8(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    convolve_horizontal_plane_wasm_rows_4_u8_impl(src, src_stride, dst, dst_stride, filter_weights);
}

#[target_feature(enable = "simd128")]
fn convolve_horizontal_plane_wasm_rows_4_u8_impl(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
) {
    assert_eq!(filter_weights.aligned_size % PLANE_WEIGHTS_ALIGNMENT, 0);
    let (row0_ref, rest) = dst.split_at_mut(dst_stride);
    let (row1_ref, rest) = rest.split_at_mut(dst_stride);
    let (row2_ref, row3_ref) = rest.split_at_mut(dst_stride);

    for (((((chunk0, chunk1), chunk2), chunk3), &bounds), weights) in row0_ref
        .iter_mut()
        .zip(row1_ref.iter_mut())
        .zip(row2_ref.iter_mut())
        .zip(row3_ref.iter_mut())
        .zip(filter_weights.bounds.iter())
        .zip(
            filter_weights
                .weights
                .chunks_exact(filter_weights.aligned_size),
        )
    {
        let blocks = bounds.size.div_ceil(PLANE_WEIGHTS_ALIGNMENT);
        if blocks * 8 > weights.len() || bounds.start + src_stride * 3 + blocks * 8 > src.len() {
            let (start, size) = (bounds.start, bounds.size);
            *chunk0 = weigh_scalar(src, start, weights, size);
            *chunk1 = weigh_scalar(src, start + src_stride, weights, size);
            *chunk2 = weigh_scalar(src, start + src_stride * 2, weights, size);
            *chunk3 = weigh_scalar(src, start + src_stride * 3, weights, size);
            continue;
        }
        unsafe {
            let s0 = src.as_ptr().add(bounds.start);
            let w = weights.as_ptr();

            let store_0 = weigh(s0, w, blocks);
            let store_1 = weigh(s0.add(src_stride), w, blocks);
            let store_2 = weigh(s0.add(src_stride * 2), w, blocks);
            let store_3 = weigh(s0.add(src_stride * 3), w, blocks);

            // One sum per row.
            let sums = pairwise_add(
                pairwise_add(store_0, store_1),
                pairwise_add(store_2, store_3),
            );
            let sums = i32x4_add(sums, i32x4_splat(ROUNDING_CONST));
            let packed = i32x4_pack_sat_u8x16::<PRECISION>(sums, sums, sums, sums);

            *chunk0 = u8x16_extract_lane::<0>(packed);
            *chunk1 = u8x16_extract_lane::<1>(packed);
            *chunk2 = u8x16_extract_lane::<2>(packed);
            *chunk3 = u8x16_extract_lane::<3>(packed);
        }
    }
}

pub(crate) fn convolve_horizontal_plane_wasm_row(
    src: &[u8],
    dst: &mut [u8],
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    convolve_horizontal_plane_wasm_row_impl(src, dst, filter_weights);
}

#[target_feature(enable = "simd128")]
fn convolve_horizontal_plane_wasm_row_impl(
    src: &[u8],
    dst: &mut [u8],
    filter_weights: &FilterWeights<i16>,
) {
    assert_eq!(filter_weights.aligned_size % PLANE_WEIGHTS_ALIGNMENT, 0);
    for ((dst, bounds), weights) in dst.iter_mut().zip(filter_weights.bounds.iter()).zip(
        filter_weights
            .weights
            .chunks_exact(filter_weights.aligned_size),
    ) {
        let blocks = bounds.size.div_ceil(PLANE_WEIGHTS_ALIGNMENT);
        if blocks * 8 > weights.len() || bounds.start + blocks * 8 > src.len() {
            *dst = weigh_scalar(src, bounds.start, weights, bounds.size);
            continue;
        }
        let store = weigh(
            unsafe { src.as_ptr().add(bounds.start) },
            weights.as_ptr(),
            blocks,
        );
        let halves = pairwise_add(store, store);
        let sum =
            i32x4_extract_lane::<0>(halves) + i32x4_extract_lane::<1>(halves) + ROUNDING_CONST;
        *dst = (sum >> PRECISION).clamp(0, 255) as u8;
    }
}
