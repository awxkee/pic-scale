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
use crate::filter_weights::FilterWeights;
use crate::support::{PRECISION, ROUNDING_CONST};
use std::arch::x86_64::*;

pub(crate) fn convolve_horizontal_rgba_avx512_rows_4(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    // SAFETY: The factory selects this kernel only when the features are present.
    unsafe { rows_4_bw(src, src_stride, dst, dst_stride, filter_weights) }
}

pub(crate) fn convolve_horizontal_rgba_avx512_rows_4_vnni(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
    _: u32,
) {
    // SAFETY: The factory selects this kernel only when the features are present.
    unsafe { rows_4_vnni(src, src_stride, dst, dst_stride, filter_weights) }
}

#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
fn rows_4_bw(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
) {
    rows_4::<false>(src, src_stride, dst, dst_stride, filter_weights)
}

#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
fn rows_4_vnni(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
) {
    rows_4::<true>(src, src_stride, dst, dst_stride, filter_weights)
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

/// Four pixels from each of the four rows, one row to a 128-bit lane.
#[inline(always)]
fn join_rows(rows: [__m128i; 4]) -> __m512i {
    unsafe {
        let low = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(rows[0]), rows[1]);
        let high = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(rows[2]), rows[3]);
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high)
    }
}

/// One output pixel takes its taps four at a time from all four rows at once:
/// each row sits in its own lane, so a group costs two shuffles and two
/// multiply-adds whatever the row count.
#[inline(always)]
fn rows_4<const VNNI: bool>(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    filter_weights: &FilterWeights<i16>,
) {
    unsafe {
        const CN: usize = 4;
        const SHIFT: u32 = PRECISION as u32;
        // Interleaves the channels of pixels 0 and 1, then of pixels 2 and 3, as
        // 16-bit values ready for a multiply-add with two weights.
        let first_pair = _mm512_broadcast_i32x4(_mm_setr_epi8(
            0, -1, 4, -1, 1, -1, 5, -1, 2, -1, 6, -1, 3, -1, 7, -1,
        ));
        let second_pair = _mm512_broadcast_i32x4(_mm_setr_epi8(
            8, -1, 12, -1, 9, -1, 13, -1, 10, -1, 14, -1, 11, -1, 15, -1,
        ));
        let rounding = _mm512_set1_epi32(ROUNDING_CONST);
        let zeros = _mm512_setzero_si512();

        let rows: [*const u8; 4] = std::array::from_fn(|row| src.as_ptr().add(row * src_stride));
        let outputs: [*mut u8; 4] =
            std::array::from_fn(|row| dst.as_mut_ptr().add(row * dst_stride));

        for (x, (bounds, weights)) in filter_weights
            .bounds
            .iter()
            .zip(
                filter_weights
                    .weights
                    .chunks_exact(filter_weights.aligned_size),
            )
            .enumerate()
        {
            let offset = bounds.start * CN;
            let taps = bounds.size;
            let mut acc0 = rounding;
            let mut acc1 = zeros;
            let mut tap = 0usize;
            while tap + 4 <= taps {
                let group = weights.as_ptr().add(tap).cast::<u64>().read_unaligned();
                let position = offset + tap * CN;
                let pixels = join_rows(rows.map(|row| _mm_loadu_si128(row.add(position).cast())));
                acc0 = dot::<VNNI>(
                    acc0,
                    _mm512_shuffle_epi8(pixels, first_pair),
                    _mm512_set1_epi32(group as i32),
                );
                acc1 = dot::<VNNI>(
                    acc1,
                    _mm512_shuffle_epi8(pixels, second_pair),
                    _mm512_set1_epi32((group >> 32) as i32),
                );
                tap += 4;
            }
            if tap < taps {
                let (group, pixels) = if taps >= 4 {
                    // The last four taps are read whole. Those already summed get a
                    // zero weight, which keeps every load inside the row.
                    let counted = 4 - (taps - tap);
                    let last = taps - 4;
                    let group = weights.as_ptr().add(last).cast::<u64>().read_unaligned();
                    let position = offset + last * CN;
                    (
                        group & (u64::MAX << (16 * counted)),
                        join_rows(rows.map(|row| _mm_loadu_si128(row.add(position).cast()))),
                    )
                } else {
                    // Masked loads keep a window of one to three taps inside the row
                    // and inside the weights.
                    let mask: __mmask8 = (1u8 << taps) - 1;
                    let group =
                        _mm_cvtsi128_si64(_mm_maskz_loadu_epi16(mask, weights.as_ptr())) as u64;
                    (
                        group,
                        join_rows(
                            rows.map(|row| _mm_maskz_loadu_epi32(mask, row.add(offset).cast())),
                        ),
                    )
                };
                acc0 = dot::<VNNI>(
                    acc0,
                    _mm512_shuffle_epi8(pixels, first_pair),
                    _mm512_set1_epi32(group as i32),
                );
                acc1 = dot::<VNNI>(
                    acc1,
                    _mm512_shuffle_epi8(pixels, second_pair),
                    _mm512_set1_epi32((group >> 32) as i32),
                );
            }

            let sum = _mm512_srai_epi32::<SHIFT>(_mm512_add_epi32(acc0, acc1));
            let pixels = _mm512_cvtusepi32_epi8(_mm512_max_epi32(sum, zeros));
            let x = x * CN;
            outputs[0]
                .add(x)
                .cast::<i32>()
                .write_unaligned(_mm_cvtsi128_si32(pixels));
            outputs[1]
                .add(x)
                .cast::<i32>()
                .write_unaligned(_mm_extract_epi32::<1>(pixels));
            outputs[2]
                .add(x)
                .cast::<i32>()
                .write_unaligned(_mm_extract_epi32::<2>(pixels));
            outputs[3]
                .add(x)
                .cast::<i32>()
                .write_unaligned(_mm_extract_epi32::<3>(pixels));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter_weights::FilterBounds;
    use crate::handler_provider::handle_fixed_rows_4_u8;

    #[test]
    fn avx512_rgba_rows_match_scalar_at_row_end() {
        if !std::arch::is_x86_feature_detected!("avx512bw")
            || !std::arch::is_x86_feature_detected!("avx512vl")
        {
            return;
        }
        let vnni = std::arch::is_x86_feature_detected!("avx512vnni");
        for taps in (2..=14).chain([16, 23, 24, 28, 31, 32, 33]) {
            // The source row ends on the last tap of the last window, and the
            // image ends on its last row.
            let src_row_len = (taps + 1) * 4;
            let src_stride = src_row_len + 3;
            let src: Vec<u8> = (0..3 * src_stride + src_row_len)
                .map(|i| (i * 73 + i / src_stride * 19) as u8)
                .collect();
            let bounds = vec![
                FilterBounds::new(0, taps - 1),
                FilterBounds::new(0, taps),
                FilterBounds::new(1, taps),
                FilterBounds::new(2, taps - 1),
                FilterBounds::new(taps, 1),
            ];
            let dst_row_len = bounds.len() * 4;
            let dst_stride = dst_row_len + 5;
            for aligned in [taps, taps + 3] {
                let weights = (0..aligned * bounds.len())
                    .map(|i| (9_431 + i * 12_457) as i16 >> 1)
                    .collect();
                let filter = FilterWeights::new(
                    weights,
                    taps,
                    aligned,
                    bounds.len(),
                    taps as i32,
                    bounds.clone(),
                );
                let mut expected = vec![0xd3; 3 * dst_stride + dst_row_len];
                handle_fixed_rows_4_u8::<4>(
                    &src,
                    src_stride,
                    &mut expected,
                    dst_stride,
                    &filter,
                    0,
                );
                let mut actual = vec![0xd3; 3 * dst_stride + dst_row_len];
                convolve_horizontal_rgba_avx512_rows_4(
                    &src,
                    src_stride,
                    &mut actual,
                    dst_stride,
                    &filter,
                    0,
                );
                assert_eq!(actual, expected, "taps={taps}, aligned={aligned}");
                if vnni {
                    actual.fill(0xd3);
                    convolve_horizontal_rgba_avx512_rows_4_vnni(
                        &src,
                        src_stride,
                        &mut actual,
                        dst_stride,
                        &filter,
                        0,
                    );
                    assert_eq!(actual, expected, "vnni, taps={taps}, aligned={aligned}");
                }
            }
        }
    }
}
