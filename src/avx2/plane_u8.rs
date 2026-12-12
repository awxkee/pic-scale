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
use std::arch::x86_64::*;

/// Sums `size` samples weighted by their coefficients into four partial sums.
///
/// Samples widen to 16 bits only, so one multiply-add covers sixteen taps.
///
/// # Safety
///
/// `src` and `weights` must be readable for `size` elements.
#[inline(always)]
fn accumulate(src: *const u8, weights: *const i16, size: usize) -> __m128i {
    unsafe {
        let mut jx = 0usize;
        let mut wide = _mm256_setzero_si256();
        while jx + 16 <= size {
            let pixels = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.add(jx).cast()));
            let coeffs = _mm256_loadu_si256(weights.add(jx).cast());
            wide = _mm256_add_epi32(wide, _mm256_madd_epi16(pixels, coeffs));
            jx += 16;
        }
        let mut sums = _mm_add_epi32(
            _mm256_castsi256_si128(wide),
            _mm256_extracti128_si256::<1>(wide),
        );
        if jx + 8 <= size {
            let pixels = _mm_cvtepu8_epi16(_mm_loadl_epi64(src.add(jx).cast()));
            let coeffs = _mm_loadu_si128(weights.add(jx).cast());
            sums = _mm_add_epi32(sums, _mm_madd_epi16(pixels, coeffs));
            jx += 8;
        }
        if jx + 4 <= size {
            let pixels = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(
                src.add(jx).cast::<i32>().read_unaligned(),
            ));
            let coeffs = _mm_loadl_epi64(weights.add(jx).cast());
            sums = _mm_add_epi32(sums, _mm_madd_epi16(pixels, coeffs));
            jx += 4;
        }
        let mut tail = 0i32;
        while jx < size {
            tail = tail.wrapping_add(*src.add(jx) as i32 * *weights.add(jx) as i32);
            jx += 1;
        }
        _mm_add_epi32(sums, _mm_cvtsi32_si128(tail))
    }
}

/// Selects the leading coefficients of a load that runs past the kernel.
static TAIL_MASK: [i16; 32] = [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
];

/// How far [`accumulate_padded`] reads for a kernel of `size` taps.
#[inline(always)]
fn padded_size(size: usize) -> usize {
    if size <= 8 {
        8
    } else {
        size.next_multiple_of(16)
    }
}

/// Same sums as [`accumulate`] without a tail: the last load runs past the
/// kernel and the coefficients it does not own are masked off.
///
/// # Safety
///
/// `src` and `weights` must be readable for `padded_size(size)` elements.
#[inline(always)]
fn accumulate_padded(src: *const u8, weights: *const i16, size: usize) -> __m128i {
    unsafe {
        if size <= 8 {
            let pixels = _mm_cvtepu8_epi16(_mm_loadl_epi64(src.cast()));
            let mask = _mm_loadu_si128(TAIL_MASK.as_ptr().add(16 - size).cast());
            let coeffs = _mm_and_si128(_mm_loadu_si128(weights.cast()), mask);
            return _mm_madd_epi16(pixels, coeffs);
        }
        let mut jx = 0usize;
        let mut wide = _mm256_setzero_si256();
        while jx + 16 <= size {
            let pixels = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.add(jx).cast()));
            let coeffs = _mm256_loadu_si256(weights.add(jx).cast());
            wide = _mm256_add_epi32(wide, _mm256_madd_epi16(pixels, coeffs));
            jx += 16;
        }
        if jx < size {
            let pixels = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.add(jx).cast()));
            let mask = _mm256_loadu_si256(TAIL_MASK.as_ptr().add(16 - (size - jx)).cast());
            let coeffs = _mm256_and_si256(_mm256_loadu_si256(weights.add(jx).cast()), mask);
            wide = _mm256_add_epi32(wide, _mm256_madd_epi16(pixels, coeffs));
        }
        _mm_add_epi32(
            _mm256_castsi256_si128(wide),
            _mm256_extracti128_si256::<1>(wide),
        )
    }
}

pub(crate) fn convolve_horizontal_plane_avx_rows_4_u8(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    unsafe {
        convolve_horizontal_plane_avx_rows_4_u8_impl(
            src,
            src_stride,
            dst,
            dst_stride,
            filter_weights,
        );
    }
}

#[target_feature(enable = "avx2")]
fn convolve_horizontal_plane_avx_rows_4_u8_impl(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
) {
    let (row0, rest) = dst.split_at_mut(dst_stride);
    let (row1, rest) = rest.split_at_mut(dst_stride);
    let (row2, row3) = rest.split_at_mut(dst_stride);

    let src0 = src;
    let src1 = &src0[src_stride..];
    let src2 = &src1[src_stride..];
    let src3 = &src2[src_stride..];

    let rounding = _mm_set1_epi32(ROUNDING_CONST);
    let aligned_size = filter_weights.aligned_size;
    let mut weights_left = filter_weights.weights.len();

    for (((((dst0, dst1), dst2), dst3), bounds), weights) in row0
        .iter_mut()
        .zip(row1.iter_mut())
        .zip(row2.iter_mut())
        .zip(row3.iter_mut())
        .zip(filter_weights.bounds.iter())
        .zip(filter_weights.weights.chunks_exact(aligned_size))
    {
        let size = bounds.size;
        let weights = weights[..size].as_ptr();
        let end = bounds.start + size;
        // The last row is the shortest, so it bounds the others.
        let px3 = src3[bounds.start..end].as_ptr();
        unsafe {
            let px0 = src0.as_ptr().add(bounds.start);
            let px1 = src1.as_ptr().add(bounds.start);
            let px2 = src2.as_ptr().add(bounds.start);
            let padded = padded_size(size);
            let totals = if bounds.start + padded <= src3.len() && padded <= weights_left {
                if size <= 4 {
                    // Two rows share a register, so one multiply-add serves both.
                    let mask = _mm_loadl_epi64(TAIL_MASK.as_ptr().add(16 - size).cast());
                    let coeffs = _mm_and_si128(_mm_loadl_epi64(weights.cast()), mask);
                    let coeffs = _mm_unpacklo_epi64(coeffs, coeffs);
                    let load = |a: *const u8, b: *const u8| {
                        _mm_cvtepu8_epi16(_mm_unpacklo_epi32(
                            _mm_cvtsi32_si128(a.cast::<i32>().read_unaligned()),
                            _mm_cvtsi32_si128(b.cast::<i32>().read_unaligned()),
                        ))
                    };
                    let s01 = _mm_madd_epi16(load(px0, px1), coeffs);
                    let s23 = _mm_madd_epi16(load(px2, px3), coeffs);
                    _mm_hadd_epi32(s01, s23)
                } else {
                    let s0 = accumulate_padded(px0, weights, size);
                    let s1 = accumulate_padded(px1, weights, size);
                    let s2 = accumulate_padded(px2, weights, size);
                    let s3 = accumulate_padded(px3, weights, size);
                    _mm_hadd_epi32(_mm_hadd_epi32(s0, s1), _mm_hadd_epi32(s2, s3))
                }
            } else {
                let s0 = accumulate(px0, weights, size);
                let s1 = accumulate(px1, weights, size);
                let s2 = accumulate(px2, weights, size);
                let s3 = accumulate(px3, weights, size);
                _mm_hadd_epi32(_mm_hadd_epi32(s0, s1), _mm_hadd_epi32(s2, s3))
            };
            // One total per row in each lane.
            let shifted = _mm_srai_epi32::<PRECISION>(_mm_add_epi32(totals, rounding));
            let narrow = _mm_packus_epi32(shifted, shifted);
            let bytes = _mm_cvtsi128_si32(_mm_packus_epi16(narrow, narrow)).to_le_bytes();
            *dst0 = bytes[0];
            *dst1 = bytes[1];
            *dst2 = bytes[2];
            *dst3 = bytes[3];
        }
        weights_left -= aligned_size;
    }
}

pub(crate) fn convolve_horizontal_plane_avx_row(
    src: &[u8],
    dst: &mut [u8],
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    unsafe {
        convolve_horizontal_plane_avx_row_impl(src, dst, filter_weights);
    }
}

#[target_feature(enable = "avx2")]
fn convolve_horizontal_plane_avx_row_impl(
    src: &[u8],
    dst: &mut [u8],
    filter_weights: &FilterWeights<i16>,
) {
    let aligned_size = filter_weights.aligned_size;
    let mut weights_left = filter_weights.weights.len();
    for ((dst, bounds), weights) in dst
        .iter_mut()
        .zip(filter_weights.bounds.iter())
        .zip(filter_weights.weights.chunks_exact(aligned_size))
    {
        let size = bounds.size;
        let weights = weights[..size].as_ptr();
        let pixels = src[bounds.start..bounds.start + size].as_ptr();
        let padded = padded_size(size);
        let sums = if bounds.start + padded <= src.len() && padded <= weights_left {
            accumulate_padded(pixels, weights, size)
        } else {
            accumulate(pixels, weights, size)
        };
        let pairs = _mm_hadd_epi32(sums, sums);
        let total = _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs));
        *dst = (total.wrapping_add(ROUNDING_CONST) >> PRECISION).clamp(0, 255) as u8;
        weights_left -= aligned_size;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter_weights::FilterBounds;

    #[test]
    fn avx_plane_rows_match_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for taps in 1..=41usize {
            for mode in 0..3 {
                let dst_width = 9usize;
                let aligned = taps.next_multiple_of(4);
                // The last window ends at the last source sample, so a read past
                // it leaves the buffer.
                let bounds: Vec<FilterBounds> = (0..dst_width)
                    .map(|x| FilterBounds::new(x * 3, if x % 4 == 3 { 1 + x % taps } else { taps }))
                    .collect();
                let src_width = bounds.last().map(|b| b.start + b.size).unwrap();
                let mut weights = vec![0i16; aligned * dst_width];
                for row in weights.chunks_exact_mut(aligned) {
                    for weight in row[..taps].iter_mut() {
                        *weight = match mode {
                            0 => (next() % 20000) as i16 - 6000,
                            1 => i16::MAX,
                            _ => (next() as i16) >> 2,
                        };
                    }
                }
                let src: Vec<u8> = (0..src_width * 4)
                    .map(|_| match mode {
                        0 => next() as u8,
                        1 => 255,
                        _ => (next() % 3 * 127) as u8,
                    })
                    .collect();
                let mut expected = vec![0u8; dst_width * 4];
                for (y, row) in expected.chunks_exact_mut(dst_width).enumerate() {
                    for ((pixel, bounds), weights) in row
                        .iter_mut()
                        .zip(&bounds)
                        .zip(weights.chunks_exact(aligned))
                    {
                        let mut sum = ROUNDING_CONST;
                        for tap in 0..bounds.size {
                            let sample = src[y * src_width + bounds.start + tap] as i32;
                            sum = sum.wrapping_add(sample * weights[tap] as i32);
                        }
                        *pixel = (sum >> PRECISION).clamp(0, 255) as u8;
                    }
                }
                let filter = FilterWeights::new(weights, taps, aligned, 0, 0, bounds);
                let mut four = vec![0xa5u8; dst_width * 4];
                convolve_horizontal_plane_avx_rows_4_u8(
                    &src, src_width, &mut four, dst_width, &filter, 8,
                );
                assert_eq!(four, expected, "four rows, taps {taps}, mode {mode}");
                let mut one = vec![0xa5u8; dst_width * 4];
                for (y, row) in one.chunks_exact_mut(dst_width).enumerate() {
                    let source = &src[y * src_width..(y + 1) * src_width];
                    convolve_horizontal_plane_avx_row(source, row, &filter, 8);
                }
                assert_eq!(one, expected, "one row, taps {taps}, mode {mode}");
            }
        }
    }
}
