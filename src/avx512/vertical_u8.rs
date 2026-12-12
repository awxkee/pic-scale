/*
 * Copyright (c) Radzivon Bartoshyk 01/2025. All rights reserved.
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
use crate::filter_weights::FilterBounds;
use crate::support::{PRECISION, ROUNDING_CONST};
use std::arch::x86_64::*;

pub(crate) fn convolve_vertical_avx512_row(
    _: usize,
    bounds: &FilterBounds,
    src: &[u8],
    dst: &mut [u8],
    src_stride: usize,
    weights: &[i16],
    _: u32,
) {
    // SAFETY: The factory selects this kernel only when AVX-512BW is present.
    unsafe { row_bw(bounds, src, dst, src_stride, weights) }
}

pub(crate) fn convolve_vertical_avx512_row_vnni(
    _: usize,
    bounds: &FilterBounds,
    src: &[u8],
    dst: &mut [u8],
    src_stride: usize,
    weights: &[i16],
    _: u32,
) {
    // SAFETY: The factory selects this kernel only when AVX-512BW and VNNI are present.
    unsafe { row_vnni(bounds, src, dst, src_stride, weights) }
}

/// Every row of the window must hold `dst.len()` bytes and `weights` at least
/// `bounds.size` entries.
#[target_feature(enable = "avx512f", enable = "avx512bw")]
fn row_bw(bounds: &FilterBounds, src: &[u8], dst: &mut [u8], src_stride: usize, weights: &[i16]) {
    pass::<false>(bounds, src, dst, src_stride, weights)
}

#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vnni")]
fn row_vnni(bounds: &FilterBounds, src: &[u8], dst: &mut [u8], src_stride: usize, weights: &[i16]) {
    pass::<true>(bounds, src, dst, src_stride, weights)
}

#[inline(always)]
fn dot<const VNNI: bool>(acc: __m512i, pixels: __m512i, weights: __m512i) -> __m512i {
    unsafe {
        if VNNI {
            _mm512_dpwssd_epi32(acc, pixels, weights)
        } else {
            _mm512_add_epi32(acc, _mm512_madd_epi16(pixels, weights))
        }
    }
}

/// Adds two interleaved rows to the sums, so one multiply-add takes both taps.
#[inline(always)]
fn accumulate<const VNNI: bool>(
    acc: &mut [__m512i; 4],
    first: __m512i,
    second: __m512i,
    pair: __m512i,
) {
    unsafe {
        let zeros = _mm512_setzero_si512();
        let low = _mm512_unpacklo_epi8(first, second);
        let high = _mm512_unpackhi_epi8(first, second);
        acc[0] = dot::<VNNI>(acc[0], _mm512_unpacklo_epi8(low, zeros), pair);
        acc[1] = dot::<VNNI>(acc[1], _mm512_unpackhi_epi8(low, zeros), pair);
        acc[2] = dot::<VNNI>(acc[2], _mm512_unpacklo_epi8(high, zeros), pair);
        acc[3] = dot::<VNNI>(acc[3], _mm512_unpackhi_epi8(high, zeros), pair);
    }
}

/// Filters the 64 columns starting at `column`, reading only those under `mask`.
#[inline(always)]
fn convolve_block<const VNNI: bool>(
    column: *const u8,
    src_stride: usize,
    weights: &[i16],
    taps: usize,
    mask: __mmask64,
) -> __m512i {
    unsafe {
        let zeros = _mm512_setzero_si512();
        let rounding = _mm512_set1_epi32(ROUNDING_CONST);
        let mut acc = [rounding; 4];

        let mut tap = 0usize;
        while tap + 2 <= taps {
            let pair = weights.as_ptr().add(tap).cast::<i32>().read_unaligned();
            let first = _mm512_maskz_loadu_epi8(mask, column.add(tap * src_stride).cast());
            let second = _mm512_maskz_loadu_epi8(mask, column.add((tap + 1) * src_stride).cast());
            accumulate::<VNNI>(&mut acc, first, second, _mm512_set1_epi32(pair));
            tap += 2;
        }
        if tap < taps {
            let weight = *weights.get_unchecked(tap) as u16 as i32;
            let first = _mm512_maskz_loadu_epi8(mask, column.add(tap * src_stride).cast());
            accumulate::<VNNI>(&mut acc, first, zeros, _mm512_set1_epi32(weight));
        }

        const SHIFT: u32 = PRECISION as u32;
        _mm512_packus_epi16(
            _mm512_packs_epi32(
                _mm512_srai_epi32::<SHIFT>(acc[0]),
                _mm512_srai_epi32::<SHIFT>(acc[1]),
            ),
            _mm512_packs_epi32(
                _mm512_srai_epi32::<SHIFT>(acc[2]),
                _mm512_srai_epi32::<SHIFT>(acc[3]),
            ),
        )
    }
}

#[inline(always)]
fn pass<const VNNI: bool>(
    bounds: &FilterBounds,
    src: &[u8],
    dst: &mut [u8],
    src_stride: usize,
    weights: &[i16],
) {
    unsafe {
        let len = dst.len();
        let taps = bounds.size;
        let window = src.as_ptr().add(bounds.start * src_stride);
        let output = dst.as_mut_ptr();
        let mut x = 0usize;
        while x + 64 <= len {
            let pixels = convolve_block::<VNNI>(window.add(x), src_stride, weights, taps, !0);
            _mm512_storeu_si512(output.add(x).cast(), pixels);
            x += 64;
        }
        if x < len {
            // Masked loads and stores do not touch the bytes past the row.
            let mask: __mmask64 = (1u64 << (len - x)) - 1;
            let pixels = convolve_block::<VNNI>(window.add(x), src_stride, weights, taps, mask);
            _mm512_mask_storeu_epi8(output.add(x).cast(), mask, pixels);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_row(
        bounds: &FilterBounds,
        src: &[u8],
        dst: &mut [u8],
        src_stride: usize,
        weights: &[i16],
    ) {
        for (x, pixel) in dst.iter_mut().enumerate() {
            let mut sum = ROUNDING_CONST;
            for (tap, &weight) in weights[..bounds.size].iter().enumerate() {
                let sample = src[(bounds.start + tap) * src_stride + x] as i32;
                sum = sum.wrapping_add(sample * weight as i32);
            }
            *pixel = (sum >> PRECISION).clamp(0, 255) as u8;
        }
    }

    #[test]
    fn avx512_vertical_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx512bw") {
            return;
        }
        let vnni = std::arch::is_x86_feature_detected!("avx512vnni");
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for width in (1..=70).chain([127, 128, 129, 191, 192, 193, 255, 257]) {
            for taps in 1..=13usize {
                for mode in 0..3 {
                    let start = 2usize;
                    let stride = width + 3;
                    // The source ends with the last row, so a read past it would fault
                    // under a checker and show up in the padding otherwise.
                    let src: Vec<u8> = (0..(start + taps - 1) * stride + width)
                        .map(|_| match mode {
                            0 => next() as u8,
                            1 => 255,
                            _ => (next() % 3 * 127) as u8,
                        })
                        .collect();
                    let weights: Vec<i16> = (0..taps)
                        .map(|_| match mode {
                            0 => (next() % 20000) as i16 - 6000,
                            1 => i16::MAX,
                            _ => (next() as i16) >> 2,
                        })
                        .collect();
                    let bounds = FilterBounds::new(start, taps);
                    let mut expected = vec![0xa5u8; width + 2];
                    scalar_row(&bounds, &src, &mut expected[1..=width], stride, &weights);
                    for use_vnni in [false, true] {
                        if use_vnni && !vnni {
                            continue;
                        }
                        let mut actual = vec![0xa5u8; width + 2];
                        if use_vnni {
                            convolve_vertical_avx512_row_vnni(
                                width,
                                &bounds,
                                &src,
                                &mut actual[1..=width],
                                stride,
                                &weights,
                                8,
                            );
                        } else {
                            convolve_vertical_avx512_row(
                                width,
                                &bounds,
                                &src,
                                &mut actual[1..=width],
                                stride,
                                &weights,
                                8,
                            );
                        }
                        assert_eq!(
                            actual, expected,
                            "width={width}, taps={taps}, mode={mode}, vnni={use_vnni}"
                        );
                    }
                }
            }
        }
    }
}
