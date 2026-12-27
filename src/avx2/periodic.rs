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
use crate::plan::periodic::{
    Periodic, fixed_offsets, for_each_pair, kernels, kernels3, periodic, periodic3,
};
use crate::support::{PRECISION, ROUNDING_CONST};
use std::arch::x86_64::*;
use std::sync::Arc;

// Both widths permit every bit pattern written by the packed stores.
pub(crate) trait Sample: Copy + Send + Sync + 'static {}
impl Sample for u8 {}
impl Sample for u16 {}

pub(crate) fn periodic_avx2<T: Sample, const N: usize>(
    filter: &HorizontalFiltering<T, FilterWeights<i16>, N>,
    src_width: usize,
) -> Option<Arc<dyn RowFilter<T, N> + Send + Sync>> {
    periodic2_avx2(filter, src_width).or_else(|| periodic3_avx2(filter, src_width))
}

fn pack(a: i16, b: i16) -> [i16; 8] {
    [a, b, a, b, a, b, a, b]
}

/// Filters that repeat every two output pixels.
pub(crate) fn periodic2_avx2<T: Sample, const N: usize>(
    filter: &HorizontalFiltering<T, FilterWeights<i16>, N>,
    src_width: usize,
) -> Option<Arc<dyn RowFilter<T, N> + Send + Sync>> {
    let select = kernels!(convolve::<T>, N);
    periodic(filter, src_width, pack, select)
}

/// Filters that repeat every three output pixels.
pub(crate) fn periodic3_avx2<T: Sample, const N: usize>(
    filter: &HorizontalFiltering<T, FilterWeights<i16>, N>,
    src_width: usize,
) -> Option<Arc<dyn RowFilter<T, N> + Send + Sync>> {
    let select = kernels3!(
        convolve3::<T>,
        N,
        (1, 0, 0, 1),
        (1, 0, 0, 2),
        (1, 0, 2, 2),
        (1, 0, 3, 3),
        (1, 0, 4, 4),
        (2, 0, 1, 2),
        (2, 0, 1, 4),
        (2, 1, 1, 1),
        (2, 1, 1, 2),
        (2, 1, 1, 3),
        (4, 1, 2, 2),
        (4, 1, 2, 3),
        (4, 1, 2, 4),
        (4, 1, 2, 6),
        (4, 2, 3, 3),
    );
    periodic3(filter, src_width, pack, select)
}

// Each 128-bit lane holds the two source pixels for one output. Arrange
// matching channels next to one another for the signed 16-bit dot product.
#[target_feature(enable = "avx2")]
fn convolve<T: Sample, const N: usize, const STEP: usize, const TAPS: usize>(
    src: &[T],
    dst: &mut [T],
    plan: &Periodic<T>,
    depth: u32,
) {
    // The planner leaves room for a 16-byte load at the last tap pair
    // of the fourth pixel, even when only its first tap contributes.
    unsafe {
        let bytes = size_of::<T>();
        let broadcast = bytes == 1 && STEP <= 4;
        let shuffle: [u8; 32] = std::array::from_fn(|i| {
            let channel = i % 16 / 4;
            let tap = i % 4 / 2;
            let byte = i % 2;
            let start = if broadcast { i / 16 * (STEP / 2) } else { 0 };
            if channel >= N || byte >= bytes {
                0x80
            } else {
                (((start + tap) * N + channel) * bytes + byte) as u8
            }
        });
        let shuffle = _mm256_loadu_si256(shuffle.as_ptr().cast());
        let weights = &plan.weights[..TAPS.div_ceil(2)];
        let round = _mm256_set1_epi32(ROUNDING_CONST);
        for (block, out) in dst.chunks_exact_mut(4 * N).enumerate() {
            let base = src.as_ptr().add(block * 2 * STEP * N);
            let mut acc = [round; 2];
            for_each_pair::<TAPS>(|j| {
                let w = _mm256_loadu_si256(weights[j].as_ptr().cast());
                for (i, sum) in acc.iter_mut().enumerate() {
                    let p = base.add((i * STEP + 2 * j) * N);
                    let a = _mm_loadu_si128(p.cast());
                    let input = if broadcast {
                        _mm256_broadcastsi128_si256(a)
                    } else {
                        let b = _mm_loadu_si128(p.add(STEP / 2 * N).cast());
                        _mm256_set_m128i(b, a)
                    };
                    let samples = _mm256_shuffle_epi8(input, shuffle);
                    *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(samples, w));
                }
            });
            let [a, b] = acc.map(|v| _mm256_srai_epi32::<PRECISION>(v));
            let packed = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(a, b));
            let ptr = out.as_mut_ptr();
            if bytes == 1 {
                let px = _mm_packus_epi16(
                    _mm256_castsi256_si128(packed),
                    _mm256_extracti128_si256::<1>(packed),
                );
                if N == 4 {
                    _mm_storeu_si128(ptr.cast(), px);
                } else {
                    let rgb = _mm_shuffle_epi8(
                        px,
                        _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1),
                    );
                    _mm_storeu_si64(ptr.cast(), rgb);
                    _mm_storeu_si32(ptr.add(8).cast(), _mm_srli_si128::<8>(rgb));
                }
            } else {
                let px = _mm256_min_epi16(packed, _mm256_set1_epi16(((1u32 << depth) - 1) as i16));
                if N == 4 {
                    _mm256_storeu_si256(ptr.cast(), px);
                } else {
                    let pack = _mm256_broadcastsi128_si256(_mm_setr_epi8(
                        0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, -1, -1, -1, -1,
                    ));
                    let rgb = _mm256_permutevar8x32_epi32(
                        _mm256_shuffle_epi8(px, pack),
                        _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 0, 0),
                    );
                    _mm_storeu_si128(ptr.cast(), _mm256_castsi256_si128(rgb));
                    _mm_storeu_si64(ptr.add(8).cast(), _mm256_extracti128_si256::<1>(rgb));
                }
            }
        }
    }
}

// Four outputs of a three-phase block. This expands inside the kernel: the
// intrinsics are only inlined into code built with their target feature. The
// group is a constant, so every output takes its phases without a lookup.
macro_rules! convolve3_group {
    ($t:ident, $n:ident, $taps:ident, $group:literal, $base:expr, $offsets:expr, $weights:expr, $out:expr, $depth:expr) => {{
        let base: *const $t = $base;
        let offsets: &[usize; 4] = $offsets;
        let weights: &[[i16; 8]] = $weights;
        let out: *mut $t = $out;
        let bytes = size_of::<$t>();
        let shuffle: [u8; 32] = std::array::from_fn(|i| {
            let channel = i % 16 / 4;
            let tap = i % 4 / 2;
            let byte = i % 2;
            if channel >= $n || byte >= bytes {
                0x80
            } else {
                ((tap * $n + channel) * bytes + byte) as u8
            }
        });
        let shuffle = _mm256_loadu_si256(shuffle.as_ptr().cast());
        let mut acc = [_mm256_set1_epi32(ROUNDING_CONST); 2];
        for_each_pair::<$taps>(|j| {
            for (i, sum) in acc.iter_mut().enumerate() {
                // Two adjacent phases, a group starting one phase after the
                // previous one.
                let phase = 4 * j + ($group + 2 * i) % 3;
                let w = _mm256_loadu_si256(weights[phase..phase + 2].as_ptr().cast());
                let a = _mm_loadu_si128(base.add(offsets[2 * i] + 2 * j * $n).cast());
                let b = _mm_loadu_si128(base.add(offsets[2 * i + 1] + 2 * j * $n).cast());
                let samples = _mm256_shuffle_epi8(_mm256_set_m128i(b, a), shuffle);
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(samples, w));
            }
        });
        let [a, b] = acc.map(|v| _mm256_srai_epi32::<PRECISION>(v));
        let packed = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(a, b));
        if bytes == 1 {
            let px = _mm_packus_epi16(
                _mm256_castsi256_si128(packed),
                _mm256_extracti128_si256::<1>(packed),
            );
            if $n == 4 {
                _mm_storeu_si128(out.cast(), px);
            } else {
                let rgb = _mm_shuffle_epi8(
                    px,
                    _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1),
                );
                _mm_storeu_si64(out.cast(), rgb);
                _mm_storeu_si32(out.add(8).cast(), _mm_srli_si128::<8>(rgb));
            }
        } else {
            let px = _mm256_min_epi16(packed, _mm256_set1_epi16(((1u32 << $depth) - 1) as i16));
            if $n == 4 {
                _mm256_storeu_si256(out.cast(), px);
            } else {
                let pack = _mm256_broadcastsi128_si256(_mm_setr_epi8(
                    0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, -1, -1, -1, -1,
                ));
                let rgb = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(px, pack),
                    _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 0, 0),
                );
                _mm_storeu_si128(out.cast(), _mm256_castsi256_si128(rgb));
                _mm_storeu_si64(out.add(8).cast(), _mm256_extracti128_si256::<1>(rgb));
            }
        }
    }};
}

/// [`convolve`] for three phases and one layout of the windows: twelve
/// outputs to a block. The offsets are constants, so outputs whose windows
/// overlap share their loads.
#[target_feature(enable = "avx2")]
fn convolve3<
    T: Sample,
    const N: usize,
    const STEP: usize,
    const SECOND: usize,
    const THIRD: usize,
    const TAPS: usize,
>(
    src: &[T],
    dst: &mut [T],
    plan: &Periodic<T>,
    depth: u32,
) {
    // The planner leaves room for a 16-byte load at every tap pair.
    debug_assert!(plan.loads_fit::<N>(src.len(), dst.len(), TAPS));
    let weights = &plan.weights.as_flattened()[..2 * TAPS];
    let offsets = fixed_offsets::<N, STEP, SECOND, THIRD>();
    for (block, out) in dst.chunks_exact_mut(12 * N).enumerate() {
        unsafe {
            let base = src.as_ptr().add(block * 4 * STEP * N);
            let out = out.as_mut_ptr();
            convolve3_group!(T, N, TAPS, 0, base, &offsets[0], weights, out, depth);
            convolve3_group!(
                T,
                N,
                TAPS,
                1,
                base,
                &offsets[1],
                weights,
                out.add(4 * N),
                depth
            );
            convolve3_group!(
                T,
                N,
                TAPS,
                2,
                base,
                &offsets[2],
                weights,
                out.add(8 * N),
                depth
            );
        }
    }
}
