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
use crate::avx2::utils::avx2_div_by255;
use std::arch::x86_64::*;

pub(crate) fn avx_premultiply_alpha_rgba(dst: &mut [u8], src: &[u8]) {
    unsafe {
        avx_premultiply_alpha_rgba_impl(dst, src);
    }
}

trait AssociateAlpha {
    unsafe fn associate(&self, dst: &mut [u8], src: &[u8]);
}

#[derive(Default)]
struct AssociateAlphaDefault {}

impl AssociateAlphaDefault {
    #[inline(always)]
    fn associate_chunk(&self, dst: &mut [u8; 32], src: &[u8; 32]) {
        unsafe {
            let shuffle = _mm256_setr_epi8(
                3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 3, 3, 3, 3, 7, 7, 7, 7, 11,
                11, 11, 11, 15, 15, 15, 15,
            );
            let blend_mask = _mm256_setr_epi8(
                0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0,
                0, -1, 0, 0, 0, -1,
            );
            let src_ptr = src.as_ptr();
            let rgba0 = _mm256_loadu_si256(src_ptr as *const __m256i);
            let multiplicand = _mm256_shuffle_epi8(rgba0, shuffle);

            let zeros = _mm256_setzero_si256();

            let mut v_ll = _mm256_unpacklo_epi8(rgba0, zeros);
            let mut v_hi = _mm256_unpackhi_epi8(rgba0, zeros);

            let a_lo = _mm256_unpacklo_epi8(multiplicand, zeros);
            let a_hi = _mm256_unpackhi_epi8(multiplicand, zeros);

            let la_lo = _mm256_mullo_epi16(v_ll, a_lo);
            let la_hi = _mm256_mullo_epi16(v_hi, a_hi);

            v_ll = avx2_div_by255(la_lo);
            v_hi = avx2_div_by255(la_hi);

            let values = _mm256_blendv_epi8(_mm256_packus_epi16(v_ll, v_hi), rgba0, blend_mask);

            let dst_ptr = dst.as_mut_ptr();
            _mm256_storeu_si256(dst_ptr as *mut __m256i, values);
        }
    }
}

impl AssociateAlpha for AssociateAlphaDefault {
    #[target_feature(enable = "avx2")]
    unsafe fn associate(&self, dst: &mut [u8], src: &[u8]) {
        let mut rem = dst;
        let mut src_rem = src;

        for (dst, src) in rem
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(src_rem.as_chunks::<32>().0.iter())
        {
            self.associate_chunk(dst, src);
        }

        rem = rem.as_chunks_mut::<32>().1;
        src_rem = src_rem.as_chunks::<32>().1;

        if !rem.is_empty() {
            const PART_SIZE: usize = 32;
            assert!(src_rem.len() < PART_SIZE);
            assert!(rem.len() < PART_SIZE);
            assert_eq!(src_rem.len(), rem.len());

            let mut buffer: [u8; PART_SIZE] = [0u8; PART_SIZE];
            let mut dst_buffer: [u8; PART_SIZE] = [0u8; PART_SIZE];
            buffer[..rem.len()].copy_from_slice(src_rem);

            self.associate_chunk(&mut dst_buffer, &buffer);

            rem.copy_from_slice(&dst_buffer[..rem.len()]);
        }
    }
}

#[target_feature(enable = "avx2")]
fn avx_premultiply_alpha_rgba_impl_row(dst: &mut [u8], src: &[u8], executor: impl AssociateAlpha) {
    unsafe {
        executor.associate(dst, src);
    }
}

#[target_feature(enable = "avx2")]
fn avx_premultiply_alpha_rgba_impl(dst: &mut [u8], src: &[u8]) {
    avx_premultiply_alpha_rgba_impl_row(dst, src, AssociateAlphaDefault::default());
}

/// The row kernel for the strategy on this CPU, to be picked once per image.
/// AVX2 must be available.
pub(crate) fn avx_unpremultiply_alpha_rgba(
    strategy: WorkloadStrategy,
) -> fn(&mut [u8], WorkloadStrategy) {
    match strategy {
        WorkloadStrategy::PreferQuality if std::arch::is_x86_feature_detected!("fma") => {
            avx_unpremultiply_alpha_rgba_quality_fma
        }
        WorkloadStrategy::PreferQuality => avx_unpremultiply_alpha_rgba_quality,
        WorkloadStrategy::PreferSpeed => avx_unpremultiply_alpha_rgba_fast,
    }
}

fn avx_unpremultiply_alpha_rgba_quality_fma(in_place: &mut [u8], _: WorkloadStrategy) {
    // SAFETY: Selected only when AVX2 and FMA are present.
    unsafe { Avx2DisassociateAlpha::<true>.disassociate(in_place) }
}

fn avx_unpremultiply_alpha_rgba_quality(in_place: &mut [u8], _: WorkloadStrategy) {
    // SAFETY: Selected only when AVX2 is present.
    unsafe { Avx2DisassociateAlpha::<false>.disassociate(in_place) }
}

fn avx_unpremultiply_alpha_rgba_fast(in_place: &mut [u8], _: WorkloadStrategy) {
    // SAFETY: Selected only when AVX2 is present.
    unsafe { avx_unpremultiply_alpha_rgba_impl_row(in_place, Avx2DisassociateAlphaFast::default()) }
}

trait DisassociateAlpha {
    unsafe fn disassociate(&self, in_place: &mut [u8]);
}

struct Avx2DisassociateAlpha<const FMA: bool>;

impl<const FMA: bool> Avx2DisassociateAlpha<FMA> {
    #[inline(always)]
    unsafe fn disassociate_chunk(&self, in_place: &mut [u8; 32]) {
        unsafe {
            let rgba = _mm256_loadu_si256(in_place.as_ptr().cast());
            let alpha = _mm256_srli_epi32::<24>(rgba);
            let denominator = _mm256_cvtepi32_ps(_mm256_max_epu32(alpha, _mm256_set1_epi32(1)));
            let factor = _mm256_div_ps(_mm256_set1_ps(255.), denominator);

            // Clamping colors to alpha gives saturation at 255 and zero RGB at alpha zero.
            // The extra bias covers f32 rounding error at ties. Non-ties are at least
            // 1 / (2 * 255) away from a half-integer, so their rounding is unaffected.
            let rounding_bias = _mm256_set1_ps(0.5 + 1.0 / 4096.0);
            let scale_channel = |channel| {
                let clamped = _mm256_cvtepi32_ps(_mm256_min_epu32(channel, alpha));
                let biased = if FMA {
                    _mm256_fmadd_ps(clamped, factor, rounding_bias)
                } else {
                    _mm256_add_ps(_mm256_mul_ps(clamped, factor), rounding_bias)
                };
                _mm256_cvttps_epi32(biased)
            };
            let channel_mask = _mm256_set1_epi32(255);
            let r = scale_channel(_mm256_and_si256(rgba, channel_mask));
            let g = scale_channel(_mm256_and_si256(_mm256_srli_epi32::<8>(rgba), channel_mask));
            let b = scale_channel(_mm256_and_si256(
                _mm256_srli_epi32::<16>(rgba),
                channel_mask,
            ));
            let rb = _mm256_or_si256(r, _mm256_slli_epi32::<16>(b));
            let ga = _mm256_or_si256(
                _mm256_slli_epi32::<8>(g),
                _mm256_and_si256(rgba, _mm256_set1_epi32(0xff000000u32 as i32)),
            );
            _mm256_storeu_si256(in_place.as_mut_ptr().cast(), _mm256_or_si256(rb, ga));
        }
    }

    #[inline(always)]
    unsafe fn disassociate_row(&self, in_place: &mut [u8]) {
        let (chunks, rem) = in_place.as_chunks_mut::<32>();
        let opaque = unsafe { _mm256_set1_epi32(0xff000000u32 as i32) };
        for dst in chunks {
            unsafe {
                // Pixels with alpha 255 and entirely zero pixels come back unchanged,
                // so leave such blocks as they are.
                let rgba = _mm256_loadu_si256(dst.as_ptr().cast());
                if _mm256_testc_si256(rgba, opaque) != 0 || _mm256_testz_si256(rgba, rgba) != 0 {
                    continue;
                }
                self.disassociate_chunk(dst)
            };
        }

        if !rem.is_empty() {
            let mut buffer = [0; 32];
            buffer[..rem.len()].copy_from_slice(rem);
            unsafe { self.disassociate_chunk(&mut buffer) };
            rem.copy_from_slice(&buffer[..rem.len()]);
        }
    }
}

impl DisassociateAlpha for Avx2DisassociateAlpha<false> {
    #[target_feature(enable = "avx2")]
    unsafe fn disassociate(&self, in_place: &mut [u8]) {
        unsafe { self.disassociate_row(in_place) };
    }
}

impl DisassociateAlpha for Avx2DisassociateAlpha<true> {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn disassociate(&self, in_place: &mut [u8]) {
        unsafe { self.disassociate_row(in_place) };
    }
}

#[derive(Default)]
struct Avx2DisassociateAlphaFast {}

impl Avx2DisassociateAlphaFast {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn disassociate_chunk(&self, in_place: &mut [u8; 32]) {
        let alpha_mask = _mm256_setr_epi8(
            3, -1, -1, -1, 7, -1, -1, -1, 11, -1, -1, -1, 15, -1, -1, -1, 3, -1, -1, -1, 7, -1, -1,
            -1, 11, -1, -1, -1, 15, -1, -1, -1,
        );
        let alpha_spread = _mm256_setr_epi8(
            3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 3, 3, 3, 3, 7, 7, 7, 7, 11, 11,
            11, 11, 15, 15, 15, 15,
        );

        let rgba = unsafe { _mm256_loadu_si256(in_place.as_ptr().cast()) };

        // Pixels with alpha 255 and entirely zero pixels come back unchanged,
        // so leave such blocks as they are.
        let opaque = _mm256_set1_epi32(0xff000000u32 as i32);
        if _mm256_testc_si256(rgba, opaque) != 0 || _mm256_testz_si256(rgba, rgba) != 0 {
            return;
        }

        let alpha_u32 = _mm256_shuffle_epi8(rgba, alpha_mask);
        let alpha_f32 = _mm256_cvtepi32_ps(alpha_u32);

        // PreferSpeed deliberately keeps the unrefined reciprocal estimate.
        // Zero alpha gives a negative integer here, which the pack below turns into zero.
        let recip_f32 = _mm256_mul_ps(_mm256_set1_ps(65280.0), _mm256_rcp_ps(alpha_f32));
        let recip_i32 = _mm256_cvtps_epi32(recip_f32);

        // Colors are clamped to alpha, so `color * (65280 / alpha)` stays within 16 bits.
        // This also saturates invalid colors at 255 and gives zero at zero alpha.
        let clamped = _mm256_min_epu8(rgba, _mm256_shuffle_epi8(rgba, alpha_spread));
        let lo = _mm256_unpacklo_epi8(clamped, _mm256_setzero_si256());
        let hi = _mm256_unpackhi_epi8(clamped, _mm256_setzero_si256());

        let recip_packed = _mm256_packus_epi32(recip_i32, recip_i32);
        let shuf_lo = _mm256_setr_epi8(
            0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2,
            3, 2, 3,
        );
        let shuf_hi = _mm256_setr_epi8(
            4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6,
            7, 6, 7,
        );

        let recip_lo_full = _mm256_shuffle_epi8(recip_packed, shuf_lo);
        let recip_hi_full = _mm256_shuffle_epi8(recip_packed, shuf_hi);

        // Round to nearest, the saturating add covers the reciprocal estimate error.
        let rounding = _mm256_set1_epi16(128);
        let res_lo = _mm256_srli_epi16::<8>(_mm256_adds_epu16(
            _mm256_mullo_epi16(lo, recip_lo_full),
            rounding,
        ));
        let res_hi = _mm256_srli_epi16::<8>(_mm256_adds_epu16(
            _mm256_mullo_epi16(hi, recip_hi_full),
            rounding,
        ));

        let mut packed = _mm256_packus_epi16(res_lo, res_hi);

        packed = _mm256_blendv_epi8(packed, rgba, opaque);

        unsafe {
            _mm256_storeu_si256(in_place.as_mut_ptr().cast(), packed);
        }
    }
}

impl DisassociateAlpha for Avx2DisassociateAlphaFast {
    #[target_feature(enable = "avx2")]
    unsafe fn disassociate(&self, in_place: &mut [u8]) {
        let mut rem = in_place;

        for dst in rem.as_chunks_mut::<32>().0.iter_mut() {
            self.disassociate_chunk(dst);
        }

        rem = rem.as_chunks_mut::<32>().1;

        if !rem.is_empty() {
            const PART_SIZE: usize = 32;
            assert!(rem.len() < PART_SIZE);

            let mut buffer: [u8; PART_SIZE] = [0u8; PART_SIZE];

            buffer[..rem.len()].copy_from_slice(rem);

            self.disassociate_chunk(&mut buffer);

            rem.copy_from_slice(&buffer[..rem.len()]);
        }
    }
}

#[target_feature(enable = "avx2")]
fn avx_unpremultiply_alpha_rgba_impl_row(in_place: &mut [u8], executor: impl DisassociateAlpha) {
    unsafe {
        executor.disassociate(in_place);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Avx2DisassociateAlpha, DisassociateAlpha, avx_premultiply_alpha_rgba,
        avx_unpremultiply_alpha_rgba,
    };
    use crate::WorkloadStrategy;
    use crate::alpha_handle_u8::{
        premultiply_alpha_rgba_row_impl, unpremultiply_alpha_rgba_row_impl,
    };

    fn check_unpremultiply(strategy: WorkloadStrategy, unpremultiply: impl Fn(&mut [u8])) {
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
            unpremultiply(&mut actual);

            for ((actual, expected), input) in actual
                .as_chunks::<4>()
                .0
                .iter()
                .zip(expected.as_chunks::<4>().0)
                .zip(input.as_chunks::<4>().0)
            {
                assert_eq!(actual[3], input[3]);
                for c in 0..3 {
                    // Reciprocal estimation plus fixed-point rounding can be off by one.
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
    fn avx2_unpremultiply_quality_matches_scalar_reference() {
        if std::arch::is_x86_feature_detected!("avx2") {
            check_unpremultiply(WorkloadStrategy::PreferQuality, |row| unsafe {
                Avx2DisassociateAlpha::<false>.disassociate(row)
            });
            check_unpremultiply(WorkloadStrategy::PreferQuality, |row| {
                avx_unpremultiply_alpha_rgba(WorkloadStrategy::PreferQuality)(
                    row,
                    WorkloadStrategy::PreferQuality,
                )
            });
        }
    }

    #[test]
    fn avx2_unpremultiply_quality_skips_only_unchanged_blocks() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let kernel = avx_unpremultiply_alpha_rgba(WorkloadStrategy::PreferQuality);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 24) as u32
        };
        for width in (0..=70).chain([256, 1021]) {
            for opaque_run in [1usize, 7, 8, 9, 40, 100] {
                let mut src = Vec::with_capacity(width * 4);
                for x in 0..width {
                    // Opaque runs, zero alpha runs and other alpha.
                    let alpha = match (x / opaque_run) % 4 {
                        0 => 255,
                        2 => 0,
                        _ => next() as u8,
                    };
                    if alpha == 0 && next() % 8 != 0 {
                        src.extend_from_slice(&[0, 0, 0, 0]);
                        continue;
                    }
                    src.extend_from_slice(&[next() as u8, next() as u8, next() as u8, alpha]);
                }
                let mut expected = src.clone();
                unpremultiply_alpha_rgba_row_impl(&mut expected);
                let mut actual = src.clone();
                kernel(&mut actual, WorkloadStrategy::PreferQuality);
                assert_eq!(actual, expected, "width={width}, run={opaque_run}");
            }
        }
    }

    #[test]
    fn avx2_unpremultiply_speed_stays_within_one_of_scalar_reference() {
        if std::arch::is_x86_feature_detected!("avx2") {
            check_unpremultiply(WorkloadStrategy::PreferSpeed, |row| {
                avx_unpremultiply_alpha_rgba(WorkloadStrategy::PreferSpeed)(
                    row,
                    WorkloadStrategy::PreferSpeed,
                )
            });
        }
    }

    #[test]
    fn avx2_unpremultiply_speed_keeps_opaque_pixels_in_unskipped_blocks() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // Fully opaque blocks are skipped, so opaque pixels must also come back unchanged
        // from a block that is processed because of one translucent pixel.
        let strategy = WorkloadStrategy::PreferSpeed;
        for translucent_at in 0..8usize {
            let mut src = Vec::new();
            for color in u8::MIN..=u8::MAX {
                let alpha = if color as usize % 8 == translucent_at {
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
            avx_unpremultiply_alpha_rgba(strategy)(&mut actual, strategy);
            for (actual, src) in actual.as_chunks::<4>().0.iter().zip(src.as_chunks::<4>().0) {
                if src[3] == 255 || src == &[0, 0, 0, 0] {
                    assert_eq!(actual, src);
                } else {
                    assert_ne!(actual, src);
                }
            }
        }
    }

    #[test]
    fn avx2_premultiply_matches_scalar_reference() {
        if !std::arch::is_x86_feature_detected!("avx2") {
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
        avx_premultiply_alpha_rgba(&mut actual, &src);

        assert_eq!(actual, expected);
    }
}
