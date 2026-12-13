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

use crate::WorkloadStrategy;
use crate::sse::{sse_deinterleave_rgba, sse_interleave_rgba};
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline(always)]
pub(crate) fn _mm_select_si128(mask: __m128i, true_vals: __m128i, false_vals: __m128i) -> __m128i {
    unsafe { _mm_blendv_epi8(false_vals, true_vals, mask) }
}

/// Exact division by 255 with rounding to nearest
#[inline(always)]
pub(crate) fn _mm_div_by_255_epi16(v: __m128i) -> __m128i {
    unsafe {
        let biased = _mm_add_epi16(v, _mm_set1_epi16(128));
        _mm_srli_epi16::<8>(_mm_add_epi16(biased, _mm_srli_epi16::<8>(biased)))
    }
}

#[inline(always)]
fn sse_unpremultiply_channel<const FAST: bool>(color: __m128, alpha: __m128) -> __m128i {
    unsafe {
        if FAST {
            // PreferSpeed deliberately keeps the unrefined reciprocal estimate.
            _mm_cvtps_epi32(_mm_mul_ps(color, _mm_rcp_ps(alpha)))
        } else {
            // Match the scalar table's rounding of nonnegative half values upward.
            _mm_cvttps_epi32(_mm_add_ps(_mm_div_ps(color, alpha), _mm_set1_ps(0.5)))
        }
    }
}

#[inline(always)]
fn sse_unpremultiply_row<const FAST: bool>(x: __m128i, a: __m128i) -> __m128i {
    unsafe {
        let zeros = _mm_setzero_si128();
        let lo = _mm_unpacklo_epi8(x, zeros);
        let hi = _mm_unpackhi_epi8(x, zeros);

        let is_zero_mask = _mm_cmpeq_epi8(a, zeros);

        let scale_ps = _mm_set1_ps(255f32);

        let llw = _mm_unpacklo_epi16(lo, zeros);
        let lhw = _mm_unpackhi_epi16(lo, zeros);
        let hlw = _mm_unpacklo_epi16(hi, zeros);
        let hhw = _mm_unpackhi_epi16(hi, zeros);

        let llwc = _mm_cvtepi32_ps(llw);
        let lhwc = _mm_cvtepi32_ps(lhw);
        let hlwc = _mm_cvtepi32_ps(hlw);
        let hhwc = _mm_cvtepi32_ps(hhw);

        let lo_lo = _mm_mul_ps(llwc, scale_ps);
        let lo_hi = _mm_mul_ps(lhwc, scale_ps);
        let hi_lo = _mm_mul_ps(hlwc, scale_ps);
        let hi_hi = _mm_mul_ps(hhwc, scale_ps);

        let a_lo = _mm_unpacklo_epi8(a, zeros);
        let a_hi = _mm_unpackhi_epi8(a, zeros);

        let allw = _mm_unpacklo_epi16(a_lo, zeros);
        let alhw = _mm_unpackhi_epi16(a_lo, zeros);
        let ahlw = _mm_unpacklo_epi16(a_hi, zeros);
        let ahhw = _mm_unpackhi_epi16(a_hi, zeros);

        let allf = _mm_cvtepi32_ps(allw);
        let alhf = _mm_cvtepi32_ps(alhw);
        let ahlf = _mm_cvtepi32_ps(ahlw);
        let ahhf = _mm_cvtepi32_ps(ahhw);

        let lo_lo = sse_unpremultiply_channel::<FAST>(lo_lo, allf);
        let lo_hi = sse_unpremultiply_channel::<FAST>(lo_hi, alhf);
        let hi_lo = sse_unpremultiply_channel::<FAST>(hi_lo, ahlf);
        let hi_hi = sse_unpremultiply_channel::<FAST>(hi_hi, ahhf);

        let lo = _mm_packs_epi32(lo_lo, lo_hi);
        let hi = _mm_packs_epi32(hi_lo, hi_hi);
        _mm_select_si128(is_zero_mask, _mm_setzero_si128(), _mm_packus_epi16(lo, hi))
    }
}

pub(crate) fn sse_premultiply_alpha_rgba(dst: &mut [u8], src: &[u8]) {
    unsafe {
        sse_premultiply_alpha_rgba_impl(dst, src);
    }
}

trait Sse41PremultiplyExecutorRgba8 {
    unsafe fn premultiply(&self, dst: &mut [u8], src: &[u8]);
}

#[derive(Default)]
struct Sse41PremultiplyExecutor8Default {}

impl Sse41PremultiplyExecutor8Default {
    #[inline(always)]
    fn premultiply_chunk(&self, dst: &mut [u8], src: &[u8]) {
        unsafe {
            let zeros = _mm_setzero_si128();
            let src_ptr = src.as_ptr();
            let rgba0 = _mm_loadu_si128(src_ptr as *const __m128i);
            let rgba1 = _mm_loadu_si128(src_ptr.add(16) as *const __m128i);
            let rgba2 = _mm_loadu_si128(src_ptr.add(32) as *const __m128i);
            let rgba3 = _mm_loadu_si128(src_ptr.add(48) as *const __m128i);
            let (rrr, ggg, bbb, aaa) = sse_deinterleave_rgba(rgba0, rgba1, rgba2, rgba3);

            let mut rrr_low = _mm_unpacklo_epi8(rrr, zeros);
            let mut rrr_high = _mm_unpackhi_epi8(rrr, zeros);

            let mut ggg_low = _mm_unpacklo_epi8(ggg, zeros);
            let mut ggg_high = _mm_unpackhi_epi8(ggg, zeros);

            let mut bbb_low = _mm_unpacklo_epi8(bbb, zeros);
            let mut bbb_high = _mm_unpackhi_epi8(bbb, zeros);

            let aaa_low = _mm_unpacklo_epi8(aaa, zeros);
            let aaa_high = _mm_unpackhi_epi8(aaa, zeros);

            rrr_low = _mm_mullo_epi16(rrr_low, aaa_low);
            rrr_high = _mm_mullo_epi16(rrr_high, aaa_high);
            ggg_low = _mm_mullo_epi16(ggg_low, aaa_low);
            ggg_high = _mm_mullo_epi16(ggg_high, aaa_high);
            bbb_low = _mm_mullo_epi16(bbb_low, aaa_low);
            bbb_high = _mm_mullo_epi16(bbb_high, aaa_high);

            rrr_low = _mm_div_by_255_epi16(rrr_low);
            rrr_high = _mm_div_by_255_epi16(rrr_high);
            ggg_low = _mm_div_by_255_epi16(ggg_low);
            ggg_high = _mm_div_by_255_epi16(ggg_high);
            bbb_low = _mm_div_by_255_epi16(bbb_low);
            bbb_high = _mm_div_by_255_epi16(bbb_high);

            let rrr = _mm_packus_epi16(rrr_low, rrr_high);
            let ggg = _mm_packus_epi16(ggg_low, ggg_high);
            let bbb = _mm_packus_epi16(bbb_low, bbb_high);

            let (rgba0, rgba1, rgba2, rgba3) = sse_interleave_rgba(rrr, ggg, bbb, aaa);

            let dst_ptr = dst.as_mut_ptr();
            _mm_storeu_si128(dst_ptr as *mut __m128i, rgba0);
            _mm_storeu_si128(dst_ptr.add(16) as *mut __m128i, rgba1);
            _mm_storeu_si128(dst_ptr.add(32) as *mut __m128i, rgba2);
            _mm_storeu_si128(dst_ptr.add(48) as *mut __m128i, rgba3);
        }
    }
}

impl Sse41PremultiplyExecutorRgba8 for Sse41PremultiplyExecutor8Default {
    #[target_feature(enable = "sse4.1")]
    unsafe fn premultiply(&self, dst: &mut [u8], src: &[u8]) {
        unsafe {
            let mut rem = dst;
            let mut src_rem = src;

            for (dst, src) in rem
                .as_chunks_mut::<64>()
                .0
                .iter_mut()
                .zip(src_rem.as_chunks::<64>().0.iter())
            {
                self.premultiply_chunk(dst, src);
            }

            rem = rem.as_chunks_mut::<64>().1;
            src_rem = src_rem.as_chunks::<64>().1;

            if !rem.is_empty() {
                const PART_SIZE: usize = 16 * 4;
                assert!(src_rem.len() < PART_SIZE);
                assert!(rem.len() < PART_SIZE);
                assert_eq!(src_rem.len(), rem.len());

                let mut buffer: [u8; PART_SIZE] = [0u8; PART_SIZE];
                let mut dst_buffer: [u8; PART_SIZE] = [0u8; PART_SIZE];

                std::ptr::copy_nonoverlapping(src_rem.as_ptr(), buffer.as_mut_ptr(), src_rem.len());

                self.premultiply_chunk(&mut dst_buffer, &buffer);

                std::ptr::copy_nonoverlapping(dst_buffer.as_ptr(), rem.as_mut_ptr(), rem.len());
            }
        }
    }
}

#[target_feature(enable = "sse4.1")]
fn sse_premultiply_alpha_rgba_impl_row(
    dst: &mut [u8],
    src: &[u8],
    executor: impl Sse41PremultiplyExecutorRgba8,
) {
    unsafe {
        executor.premultiply(dst, src);
    }
}

#[inline]
#[target_feature(enable = "sse4.1")]
fn sse_premultiply_alpha_rgba_impl(dst: &mut [u8], src: &[u8]) {
    sse_premultiply_alpha_rgba_impl_row(dst, src, Sse41PremultiplyExecutor8Default::default());
}

pub(crate) fn sse_unpremultiply_alpha_rgba(in_place: &mut [u8], strategy: WorkloadStrategy) {
    unsafe {
        match strategy {
            WorkloadStrategy::PreferQuality => sse_unpremultiply_alpha_rgba_impl_row(
                in_place,
                SseDisassociateAlpha::<false>::default(),
            ),
            WorkloadStrategy::PreferSpeed => sse_unpremultiply_alpha_rgba_impl_row(
                in_place,
                SseDisassociateAlpha::<true>::default(),
            ),
        }
    }
}

trait DisassociateAlpha {
    unsafe fn disassociate(&self, in_place: &mut [u8]);
}

#[derive(Default)]
struct SseDisassociateAlpha<const FAST: bool> {}

impl<const FAST: bool> SseDisassociateAlpha<FAST> {
    #[inline(always)]
    fn disassociate_chunk(&self, in_place: &mut [u8]) {
        unsafe {
            let src_ptr = in_place.as_ptr();
            let rgba0 = _mm_loadu_si128(src_ptr as *const __m128i);
            let rgba1 = _mm_loadu_si128(src_ptr.add(16) as *const __m128i);
            let rgba2 = _mm_loadu_si128(src_ptr.add(32) as *const __m128i);
            let rgba3 = _mm_loadu_si128(src_ptr.add(48) as *const __m128i);

            // Pixels with alpha 255 and entirely zero pixels come back unchanged,
            // so leave such blocks as they are.
            let all = _mm_and_si128(_mm_and_si128(rgba0, rgba1), _mm_and_si128(rgba2, rgba3));
            let any = _mm_or_si128(_mm_or_si128(rgba0, rgba1), _mm_or_si128(rgba2, rgba3));
            if _mm_testc_si128(all, _mm_set1_epi32(0xff000000u32 as i32)) != 0
                || _mm_testz_si128(any, any) != 0
            {
                return;
            }

            let (rrr, ggg, bbb, aaa) = sse_deinterleave_rgba(rgba0, rgba1, rgba2, rgba3);

            let rrr = sse_unpremultiply_row::<FAST>(rrr, aaa);
            let ggg = sse_unpremultiply_row::<FAST>(ggg, aaa);
            let bbb = sse_unpremultiply_row::<FAST>(bbb, aaa);

            let (rgba0, rgba1, rgba2, rgba3) = sse_interleave_rgba(rrr, ggg, bbb, aaa);

            let dst_ptr = in_place.as_mut_ptr();
            _mm_storeu_si128(dst_ptr as *mut __m128i, rgba0);
            _mm_storeu_si128(dst_ptr.add(16) as *mut __m128i, rgba1);
            _mm_storeu_si128(dst_ptr.add(32) as *mut __m128i, rgba2);
            _mm_storeu_si128(dst_ptr.add(48) as *mut __m128i, rgba3);
        }
    }
}

impl<const FAST: bool> DisassociateAlpha for SseDisassociateAlpha<FAST> {
    #[target_feature(enable = "sse4.1")]
    unsafe fn disassociate(&self, in_place: &mut [u8]) {
        unsafe {
            let mut rem = in_place;

            for dst in rem.as_chunks_mut::<64>().0.iter_mut() {
                self.disassociate_chunk(dst);
            }

            rem = rem.as_chunks_mut::<64>().1;

            if !rem.is_empty() {
                const PART_SIZE: usize = 16 * 4;
                assert!(rem.len() < PART_SIZE);

                let mut buffer: [u8; PART_SIZE] = [0u8; PART_SIZE];

                std::ptr::copy_nonoverlapping(rem.as_ptr(), buffer.as_mut_ptr(), rem.len());

                self.disassociate_chunk(&mut buffer);

                std::ptr::copy_nonoverlapping(buffer.as_ptr(), rem.as_mut_ptr(), rem.len());
            }
        }
    }
}

#[target_feature(enable = "sse4.1")]
fn sse_unpremultiply_alpha_rgba_impl_row(in_place: &mut [u8], executor: impl DisassociateAlpha) {
    unsafe {
        executor.disassociate(in_place);
    }
}

#[cfg(test)]
mod tests {
    use super::{sse_premultiply_alpha_rgba, sse_unpremultiply_alpha_rgba};
    use crate::WorkloadStrategy;
    use crate::alpha_handle_u8::{
        premultiply_alpha_rgba_row_impl, unpremultiply_alpha_rgba_row_impl,
    };

    fn check_unpremultiply(strategy: WorkloadStrategy) {
        let mut src = Vec::with_capacity(256 * 256 * 4);
        for color in u8::MIN..=u8::MAX {
            for alpha in u8::MIN..=u8::MAX {
                let mut rgb = [color, color.rotate_left(3), 255 - color];
                if strategy == WorkloadStrategy::PreferSpeed {
                    // The approximate path is checked on valid premultiplied colors.
                    rgb.iter_mut().for_each(|c| *c = (*c).min(alpha));
                }
                src.extend_from_slice(&[rgb[0], rgb[1], rgb[2], alpha]);
            }
        }

        // Exercise full vectors, every tail length, empty rows, and mixed alpha lanes.
        for width in (0..=33).chain([256 * 256]) {
            let input = if width == 256 * 256 {
                src.clone()
            } else {
                (0..width)
                    .flat_map(|i| {
                        let offset = ((i * 7919 + 1) % (256 * 256)) * 4;
                        src[offset..offset + 4].iter().copied()
                    })
                    .collect::<Vec<_>>()
            };
            let mut expected = input.clone();
            unpremultiply_alpha_rgba_row_impl(&mut expected);
            let mut actual = input.clone();
            sse_unpremultiply_alpha_rgba(&mut actual, strategy);

            for ((actual, expected), input) in actual
                .as_chunks::<4>()
                .0
                .iter()
                .zip(expected.as_chunks::<4>().0)
                .zip(input.as_chunks::<4>().0)
            {
                assert_eq!(actual[3], input[3]);
                for c in 0..3 {
                    let tolerance = u8::from(strategy == WorkloadStrategy::PreferSpeed);
                    assert!(
                        actual[c].abs_diff(expected[c]) <= tolerance,
                        "{strategy:?}, width={width}, input={input:?}, actual={actual:?}, expected={expected:?}",
                    );
                }
                if input[3] == 0 {
                    assert_eq!(&actual[..3], &[0, 0, 0]);
                }
            }
            if strategy == WorkloadStrategy::PreferSpeed && width == 256 * 256 {
                assert!(
                    actual != expected,
                    "speed must retain approximate arithmetic"
                );
            }
        }
    }

    #[test]
    fn sse_unpremultiply_quality_matches_scalar_reference() {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            check_unpremultiply(WorkloadStrategy::PreferQuality);
        }
    }

    #[test]
    fn sse_unpremultiply_speed_stays_within_one_of_scalar_reference() {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            check_unpremultiply(WorkloadStrategy::PreferSpeed);
        }
    }

    #[test]
    fn sse_unpremultiply_keeps_opaque_pixels_in_unskipped_blocks() {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return;
        }
        // Fully opaque blocks are skipped, so opaque pixels must also come back unchanged
        // from a block that is processed because of one translucent pixel.
        for strategy in [
            WorkloadStrategy::PreferSpeed,
            WorkloadStrategy::PreferQuality,
        ] {
            for translucent_at in 0..16usize {
                let mut src = Vec::new();
                for color in u8::MIN..=u8::MAX {
                    let alpha = if color as usize % 16 == translucent_at {
                        128
                    } else if color >= 128 {
                        // Zero alpha next to a translucent pixel, the block is not skipped.
                        0
                    } else {
                        255
                    };
                    let rgb = [color, color.rotate_left(3), 255 - color].map(|c| c.min(alpha));
                    src.extend_from_slice(&[rgb[0], rgb[1], rgb[2], alpha]);
                }
                let mut actual = src.clone();
                sse_unpremultiply_alpha_rgba(&mut actual, strategy);
                for (actual, src) in actual.as_chunks::<4>().0.iter().zip(src.as_chunks::<4>().0) {
                    if src[3] == 255 || src == &[0, 0, 0, 0] {
                        assert_eq!(actual, src, "{strategy:?}");
                    } else {
                        assert_ne!(actual, src, "{strategy:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn sse_premultiply_matches_scalar_reference() {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return;
        }

        let mut src = Vec::with_capacity(256 * 256 * 4);
        for alpha in u8::MIN..=u8::MAX {
            for color in u8::MIN..=u8::MAX {
                src.extend_from_slice(&[color, color, color, alpha]);
            }
        }

        let mut expected = vec![0; src.len()];
        premultiply_alpha_rgba_row_impl(&mut expected, &src);
        let mut actual = vec![0; src.len()];
        sse_premultiply_alpha_rgba(&mut actual, &src);

        assert_eq!(actual, expected);
    }
}
