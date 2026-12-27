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
use crate::support::{PRECISION, ROUNDING_CONST};
use std::arch::x86_64::*;

// PMADDWD adds the products of two adjacent taps.
pub(crate) const fn weight_index(lane: usize, tap: usize) -> usize {
    2 * lane + tap
}

pub(crate) fn row_u8<const PAIRS: usize>(src: &[u8], dst: &mut [u8], plan: &Packed<1>, _: u32) {
    // SAFETY: The planner checked AVX2 and the bounds of each 16-byte load.
    unsafe { convolve_u8::<PAIRS>(src, dst, plan) }
}

pub(crate) fn rows_4_u8<const PAIRS: usize>(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    plan: &Packed<1>,
    _: u32,
) {
    // SAFETY: Same as row_u8, with four rows of the same active width.
    unsafe { convolve_rows_4_u8::<PAIRS>(src, src_stride, dst, dst_stride, plan) }
}

#[target_feature(enable = "avx2")]
fn convolve_u8<const PAIRS: usize>(src: &[u8], dst: &mut [u8], plan: &Packed<1>) {
    for (x, block) in plan.blocks::<PAIRS>() {
        let mut acc = _mm_set1_epi32(ROUNDING_CONST);
        for pair in block {
            unsafe {
                let input = _mm_loadu_si128(src.as_ptr().add(pair.start).cast());
                let indices = _mm_loadl_epi64(pair.indices.as_ptr().cast());
                let pixels = _mm_cvtepu8_epi16(_mm_shuffle_epi8(input, indices));
                let weights = _mm_loadu_si128(pair.weights.as_ptr().cast());
                acc = _mm_add_epi32(acc, _mm_madd_epi16(pixels, weights));
            }
        }
        let shifted = _mm_srai_epi32::<PRECISION>(acc);
        let packed = _mm_packs_epi32(shifted, shifted);
        let bytes = _mm_cvtsi128_si32(_mm_packus_epi16(packed, packed)).to_le_bytes();
        dst[x..x + 4].copy_from_slice(&bytes);
    }
}

#[target_feature(enable = "avx2")]
fn convolve_rows_4_u8<const PAIRS: usize>(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    plan: &Packed<1>,
) {
    if PAIRS <= 2 {
        // Bound the stride so LLVM can prove all four stores fit in the window.
        assert!(dst_stride <= dst.len() / 3);
    }
    for (x, block) in plan.blocks::<PAIRS>() {
        let mut sums = [_mm_set1_epi32(ROUNDING_CONST); 4];
        for pair in block {
            unsafe {
                // PSHUFB clears bytes selected by -1. Interleave those selectors
                // once so the shuffle also widens the samples on all four rows.
                let indices = _mm_loadl_epi64(pair.indices.as_ptr().cast());
                let shuffle = _mm_unpacklo_epi8(indices, _mm_set1_epi8(-1));
                let weights = _mm_loadu_si128(pair.weights.as_ptr().cast());
                for (r, sum) in sums.iter_mut().enumerate() {
                    let ptr = src.as_ptr().add(r * src_stride + pair.start);
                    let pixels = _mm_shuffle_epi8(_mm_loadu_si128(ptr.cast()), shuffle);
                    *sum = _mm_add_epi32(*sum, _mm_madd_epi16(pixels, weights));
                }
            }
        }
        let [a, b, c, d] = sums.map(|sum| _mm_srai_epi32::<PRECISION>(sum));
        let bytes = _mm_packus_epi16(_mm_packs_epi32(a, b), _mm_packs_epi32(c, d));
        let rows = [
            _mm_cvtsi128_si32(bytes),
            _mm_extract_epi32::<1>(bytes),
            _mm_extract_epi32::<2>(bytes),
            _mm_extract_epi32::<3>(bytes),
        ];
        // Use one bounds check for short filters. With more taps, keeping the
        // window offset live causes register spills on Zen 3.
        let (out, offset) = if PAIRS <= 2 {
            (&mut dst[x..x + 3 * dst_stride + 4], 0)
        } else {
            (&mut *dst, x)
        };
        for (r, word) in rows.into_iter().enumerate() {
            let start = r * dst_stride + offset;
            out[start..start + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn convolve_u16<const PAIRS: usize, const ROWS: usize>(
    src: &[u16],
    src_stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    plan: &Packed<2>,
    bit_depth: u32,
) {
    let max = _mm_set1_epi16(((1u32 << bit_depth) - 1) as i16);
    for (x, block) in plan.blocks::<PAIRS>() {
        let mut sums = [_mm_set1_epi32(ROUNDING_CONST); ROWS];
        for pair in block {
            unsafe {
                let indices = _mm_loadu_si128(pair.indices.as_ptr().cast());
                let weights = _mm_loadu_si128(pair.weights.as_ptr().cast());
                for (r, sum) in sums.iter_mut().enumerate() {
                    let input =
                        _mm_loadu_si128(src.as_ptr().add(r * src_stride + pair.start).cast());
                    let px = _mm_shuffle_epi8(input, indices);
                    *sum = _mm_add_epi32(*sum, _mm_madd_epi16(px, weights));
                }
            }
        }
        for (r, sum) in sums.into_iter().enumerate() {
            let shifted = _mm_srai_epi32::<PRECISION>(sum);
            let out = _mm_min_epu16(_mm_packus_epi32(shifted, shifted), max);
            let pos = x + r * dst_stride;
            unsafe {
                _mm_storel_epi64(dst[pos..pos + 4].as_mut_ptr().cast(), out);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx")]
fn reduce_pair(v: __m256) -> __m128 {
    _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v))
}

// With three taps the original kernel fuses the third product into the
// first. With four it adds two independent pair sums. A missing fourth
// tap sets both halves of the tail mask for that output.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn finish_two_pairs(first: __m256, px: __m256, weights: __m256, tail: __m256) -> __m128 {
    let second = _mm256_fmadd_ps(px, weights, _mm256_and_ps(tail, first));
    _mm_add_ps(
        reduce_pair(_mm256_andnot_ps(tail, first)),
        reduce_pair(second),
    )
}

pub(crate) type HighWeight = f32;

#[target_feature(enable = "avx2,fma")]
pub(crate) fn convolve_high<const PAIRS: usize, const ROWS: usize>(
    src: &[u16],
    src_stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    plan: &Packed<2, f32>,
    bit_depth: u32,
) {
    const { assert!(PAIRS == 1 || PAIRS == 2) };
    let max = _mm_set1_epi32((1 << bit_depth) - 1);
    for (x, block) in plan.blocks::<PAIRS>() {
        for r in 0..ROWS {
            let gather = |pair: &Pair<2, f32>| unsafe {
                let input = _mm_loadu_si128(src.as_ptr().add(r * src_stride + pair.start).cast());
                let mask = _mm_loadu_si128(pair.indices.as_ptr().cast());
                let px = _mm256_cvtepu16_epi32(_mm_shuffle_epi8(input, mask));
                (
                    _mm256_cvtepi32_ps(px),
                    _mm256_loadu_ps(pair.weights.as_ptr()),
                    mask,
                )
            };
            let (px, weights, _) = gather(&block[0]);
            let first = _mm256_mul_ps(px, weights);
            let sum = if PAIRS == 1 {
                reduce_pair(first)
            } else {
                let (px, weights, mask) = gather(&block[1]);
                let missing = _mm_cmpgt_epi16(_mm_setzero_si128(), mask);
                let both = _mm_unpackhi_epi64(missing, missing);
                let tail = _mm256_castsi256_ps(_mm256_cvtepi16_epi32(both));
                finish_two_pairs(first, px, weights, tail)
            };
            let out = _mm_min_epi32(_mm_cvtps_epi32(sum), max);
            let pos = r * dst_stride + x;
            unsafe {
                _mm_storel_epi64(
                    dst[pos..pos + 4].as_mut_ptr().cast(),
                    _mm_packus_epi32(out, out),
                );
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn convolve_f32<const PAIRS: usize, const ROWS: usize>(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    dst_stride: usize,
    plan: &Packed<4, f32>,
    _: u32,
) {
    const { assert!(PAIRS == 1 || PAIRS == 2) };
    let zero = _mm256_setzero_ps();
    for (x, block) in plan.blocks::<PAIRS>() {
        for r in 0..ROWS {
            let gather = |pair: &Pair<4, f32>| unsafe {
                let input = _mm256_loadu_ps(src.as_ptr().add(r * src_stride + pair.start));
                let indices = _mm256_loadu_si256(pair.indices.as_ptr().cast());
                // VPERMPS ignores the high bit. Clear missing samples before
                // multiplication so a stray NaN or infinity cannot contribute.
                let px = _mm256_permutevar8x32_ps(input, indices);
                let px = _mm256_blendv_ps(px, zero, _mm256_castsi256_ps(indices));
                (px, _mm256_loadu_ps(pair.weights.as_ptr()), indices)
            };
            let (px, weights, _) = gather(&block[0]);
            let first = _mm256_fmadd_ps(px, weights, zero);
            let sum = if PAIRS == 1 {
                // Match the final addition of two empty lanes for signed zero.
                _mm_add_ps(reduce_pair(first), _mm_setzero_ps())
            } else {
                let (px, weights, indices) = gather(&block[1]);
                let both = _mm256_permute2x128_si256::<0x11>(indices, indices);
                let tail = _mm256_castsi256_ps(_mm256_srai_epi32::<31>(both));
                finish_two_pairs(first, px, weights, tail)
            };
            let pos = r * dst_stride + x;
            unsafe { _mm_storeu_ps(dst[pos..pos + 4].as_mut_ptr(), sum) };
        }
    }
}
