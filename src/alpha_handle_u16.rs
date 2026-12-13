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
 *
 */
#![forbid(unsafe_code)]

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
use crate::avx2::{avx_premultiply_alpha_rgba_u16, avx_unpremultiply_alpha_rgba_u16};
use crate::mixed_storage::CpuRound;
#[cfg(all(target_arch = "aarch64", feature = "neon",))]
use crate::neon::{neon_premultiply_alpha_rgba_u16, neon_unpremultiply_alpha_rgba_u16};
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
use crate::sse::{premultiply_alpha_sse_rgba_u16, unpremultiply_alpha_sse_rgba_u16};
use crate::threading_policy::ScalingPool;
#[cfg(feature = "threading")]
use novtb::{ParallelZonedIterator, TbSliceMut};

#[inline]
/// Divides value by 1023 with rounding to nearest
pub(crate) fn div_by_1023(v: u32) -> u16 {
    let round = 1 << 9;
    let v = v.wrapping_add(round);
    (((v >> 10).wrapping_add(v)) >> 10) as u16
}

#[inline]
/// Divides value by 4095 with rounding to nearest
pub(crate) fn div_by_4095(v: u32) -> u16 {
    let round = 1 << 11;
    let v = v.wrapping_add(round);
    (((v >> 12).wrapping_add(v)) >> 12) as u16
}

#[inline]
/// Divides value by 655353 with rounding to nearest
pub(crate) fn div_by_65535(v: u32) -> u16 {
    let round = 1 << 15;
    let v_expand = v;
    let v = v_expand + round;
    (((v >> 16) + v) >> 16) as u16
}

pub(crate) fn premultiply_alpha_rgba_row(dst: &mut [u16], src: &[u16], bit_depth: usize) {
    let max_colors = (1u32 << bit_depth) - 1;
    if max_colors == 1023 {
        for (dst, src) in dst
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<4>().0.iter())
        {
            let a = src[3] as u32;
            dst[0] = div_by_1023((src[0] as u32).wrapping_mul(a));
            dst[1] = div_by_1023((src[1] as u32).wrapping_mul(a));
            dst[2] = div_by_1023((src[2] as u32).wrapping_mul(a));
            dst[3] = div_by_1023((src[3] as u32).wrapping_mul(1023));
        }
    } else if max_colors == 4095 {
        for (dst, src) in dst
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<4>().0.iter())
        {
            let a = src[3] as u32;
            dst[0] = div_by_4095((src[0] as u32).wrapping_mul(a));
            dst[1] = div_by_4095((src[1] as u32).wrapping_mul(a));
            dst[2] = div_by_4095((src[2] as u32).wrapping_mul(a));
            dst[3] = div_by_4095((src[3] as u32).wrapping_mul(4095));
        }
    } else if max_colors == 65535 {
        for (dst, src) in dst
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<4>().0.iter())
        {
            let a = src[3] as u32;
            dst[0] = div_by_65535((src[0] as u32).wrapping_mul(a));
            dst[1] = div_by_65535((src[1] as u32).wrapping_mul(a));
            dst[2] = div_by_65535((src[2] as u32).wrapping_mul(a));
            dst[3] = div_by_65535((src[3] as u32).wrapping_mul(65535));
        }
    } else {
        let recip_max_colors = 1. / max_colors as f32;
        for (dst, src) in dst
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<4>().0.iter())
        {
            let a = src[3] as u32;
            dst[0] = (((src[0] as u32).wrapping_mul(a) as f32 * recip_max_colors).cpu_round()
                as u32)
                .min(max_colors) as u16;
            dst[1] = (((src[1] as u32).wrapping_mul(a) as f32 * recip_max_colors).cpu_round()
                as u32)
                .min(max_colors) as u16;
            dst[2] = (((src[2] as u32).wrapping_mul(a) as f32 * recip_max_colors).cpu_round()
                as u32)
                .min(max_colors) as u16;
            dst[3] = ((a.wrapping_mul(max_colors) as f32 * recip_max_colors).cpu_round() as u32)
                .min(max_colors) as u16;
        }
    }
}

pub(crate) fn premultiply_alpha_gray_alpha_row(dst: &mut [u16], src: &[u16], max_colors: u32) {
    if max_colors == 1023 {
        for (dst, src) in dst
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<2>().0.iter())
        {
            let a = src[1] as u32;
            dst[0] = div_by_1023((src[0] as u32).wrapping_mul(a));
            dst[1] = div_by_1023(a.wrapping_mul(1023));
        }
    } else if max_colors == 4095 {
        for (dst, src) in dst
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<2>().0.iter())
        {
            let a = src[1] as u32;
            dst[0] = div_by_4095((src[0] as u32).wrapping_mul(a));
            dst[1] = div_by_4095(a.wrapping_mul(4095));
        }
    } else if max_colors == 65535 {
        for (dst, src) in dst
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<2>().0.iter())
        {
            let a = src[1] as u32;
            dst[0] = div_by_65535((src[0] as u32).wrapping_mul(a));
            dst[1] = div_by_65535(a.wrapping_mul(65535));
        }
    } else {
        let recip_max_colors = 1. / max_colors as f32;
        for (dst, src) in dst
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<2>().0.iter())
        {
            let a = src[1] as u32;
            dst[0] = (((src[0] as u32).wrapping_mul(a) as f32 * recip_max_colors).cpu_round()
                as u32)
                .min(max_colors) as u16;
            dst[1] = ((a.wrapping_mul(max_colors) as f32 * recip_max_colors).cpu_round() as u32)
                .min(max_colors) as u16;
        }
    }
}

pub(crate) fn unpremultiply_alpha_rgba_row(in_place: &mut [u16], bit_depth: usize) {
    let max_colors = (1 << bit_depth) - 1;
    for dst in in_place.as_chunks_mut::<4>().0.iter_mut() {
        let a = dst[3] as u32;
        if a != 0 {
            let a_recip = max_colors as f32 / a as f32;
            dst[0] = (dst[0] as f32 * a_recip).cpu_round().min(max_colors as f32) as u16;
            dst[1] = (dst[1] as f32 * a_recip).cpu_round().min(max_colors as f32) as u16;
            dst[2] = (dst[2] as f32 * a_recip).cpu_round().min(max_colors as f32) as u16;
        }
    }
}

pub(crate) fn unpremultiply_alpha_gray_alpha_row(in_place: &mut [u16], max_colors: u32) {
    for dst in in_place.as_chunks_mut::<2>().0.iter_mut() {
        let a = dst[1] as u32;
        if a != 0 {
            let a_recip = max_colors as f32 / a as f32;
            dst[0] = (dst[0] as f32 * a_recip).cpu_round().min(max_colors as f32) as u16;
            dst[1] = (a as f32 * a_recip).cpu_round().min(max_colors as f32) as u16;
        }
    }
}

fn premultiply_alpha_gray_alpha_impl(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    width: usize,
    _: usize,
    src_stride: usize,
    bit_depth: usize,
    _pool: &ScalingPool,
) {
    let max_colors = (1 << bit_depth) - 1;
    #[cfg(feature = "threading")]
    dst.tb_par_chunks_mut(dst_stride)
        .zip(src.chunks(src_stride))
        .for_each(_pool, |(dst, src)| {
            premultiply_alpha_gray_alpha_row(&mut dst[..width * 2], &src[..width * 2], max_colors);
        });
    #[cfg(not(feature = "threading"))]
    dst.chunks_mut(dst_stride)
        .zip(src.chunks(src_stride))
        .for_each(|(dst, src)| {
            premultiply_alpha_gray_alpha_row(&mut dst[..width * 2], &src[..width * 2], max_colors);
        });
}

fn unpremultiply_alpha_gray_alpha_impl(
    in_place: &mut [u16],
    src_stride: usize,
    width: usize,
    _: usize,
    bit_depth: usize,
    _pool: &ScalingPool,
) {
    let max_colors = (1 << bit_depth) - 1;
    #[cfg(feature = "threading")]
    in_place
        .tb_par_chunks_mut(src_stride)
        .for_each(_pool, |row| {
            unpremultiply_alpha_gray_alpha_row(&mut row[..width * 2], max_colors);
        });
    #[cfg(not(feature = "threading"))]
    in_place.chunks_mut(src_stride).for_each(|row| {
        unpremultiply_alpha_gray_alpha_row(&mut row[..width * 2], max_colors);
    });
}

pub(crate) fn premultiply_alpha_rgba_u16(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    width: usize,
    _: usize,
    src_stride: usize,
    bit_depth: usize,
    _pool: &ScalingPool,
) {
    #[allow(clippy::type_complexity)]
    let mut _dispatcher: fn(&mut [u16], &[u16], usize) = premultiply_alpha_rgba_row;
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            _dispatcher = premultiply_alpha_sse_rgba_u16;
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            _dispatcher = avx_premultiply_alpha_rgba_u16;
        }
    }
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        _dispatcher = neon_premultiply_alpha_rgba_u16;
    }
    #[cfg(feature = "threading")]
    dst.tb_par_chunks_mut(dst_stride)
        .zip(src.chunks(src_stride))
        .for_each(_pool, |(dst, src)| {
            _dispatcher(&mut dst[..width * 4], &src[..width * 4], bit_depth);
        });
    #[cfg(not(feature = "threading"))]
    dst.chunks_mut(dst_stride)
        .zip(src.chunks(src_stride))
        .for_each(|(dst, src)| {
            _dispatcher(&mut dst[..width * 4], &src[..width * 4], bit_depth);
        });
}

pub(crate) fn premultiply_alpha_gray_alpha_u16(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[u16],
    width: usize,
    height: usize,
    src_stride: usize,
    bit_depth: usize,
    pool: &ScalingPool,
) {
    #[allow(clippy::type_complexity)]
    let mut _dispatcher: fn(
        &mut [u16],
        usize,
        &[u16],
        usize,
        usize,
        usize,
        usize,
        &ScalingPool,
    ) = premultiply_alpha_gray_alpha_impl;
    _dispatcher(
        dst, dst_stride, src, width, height, src_stride, bit_depth, pool,
    );
}

pub(crate) fn unpremultiply_alpha_rgba_u16(
    in_place: &mut [u16],
    src_stride: usize,
    width: usize,
    _: usize,
    bit_depth: usize,
    _pool: &ScalingPool,
) {
    #[allow(clippy::type_complexity)]
    let mut _dispatcher: fn(&mut [u16], usize) = unpremultiply_alpha_rgba_row;
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            _dispatcher = unpremultiply_alpha_sse_rgba_u16;
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            _dispatcher = avx_unpremultiply_alpha_rgba_u16;
        }
    }
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        _dispatcher = neon_unpremultiply_alpha_rgba_u16;
    }
    #[cfg(feature = "threading")]
    in_place
        .tb_par_chunks_mut(src_stride)
        .for_each(_pool, |row| {
            _dispatcher(&mut row[..width * 4], bit_depth);
        });
    #[cfg(not(feature = "threading"))]
    in_place.chunks_mut(src_stride).for_each(|row| {
        _dispatcher(&mut row[..width * 4], bit_depth);
    });
}

pub(crate) fn unpremultiply_alpha_gray_alpha_u16(
    in_place: &mut [u16],
    src_stride: usize,
    width: usize,
    height: usize,
    bit_depth: usize,
    pool: &ScalingPool,
) {
    #[allow(clippy::type_complexity)]
    let mut _dispatcher: fn(&mut [u16], usize, usize, usize, usize, &ScalingPool) =
        unpremultiply_alpha_gray_alpha_impl;
    _dispatcher(in_place, src_stride, width, height, bit_depth, pool);
}

/// Checks that a row kernel which skips unchanged blocks leaves opaque and zero pixels as
/// they are in blocks it does process, and gives every other pixel what it gives in a row
/// where no block can be skipped.
#[cfg(test)]
#[allow(dead_code)] // No kernel uses it without SIMD features.
pub(crate) fn check_unpremultiply_block_skip_u16(kernel: fn(&mut [u16], usize)) {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 24) as u32
    };
    for bit_depth in [10usize, 12, 16] {
        let max = ((1u32 << bit_depth) - 1) as u16;
        let filler = [max / 8, max / 4, max / 3, max / 2];
        for width in (0..=40).chain([255, 1021]) {
            for run in [1usize, 3, 4, 5, 8, 9, 33, 100] {
                let mut src = Vec::with_capacity(width * 4);
                for x in 0..width {
                    let mut color = |limit: u16| (next() % (limit as u32 + 1)) as u16;
                    match (x / run) % 4 {
                        0 => src.extend_from_slice(&[color(max), color(max), color(max), max]),
                        2 if color(9) != 0 => src.extend_from_slice(&[0; 4]),
                        2 => src.extend_from_slice(&[color(max), color(max), color(max), 0]),
                        // Colors above the bit depth at the highest alpha are clamped.
                        3 if bit_depth < 16 && color(9) == 0 => {
                            src.extend_from_slice(&[u16::MAX, color(max), max + 1, max])
                        }
                        _ => {
                            let alpha = color(max - 1).max(1);
                            src.extend_from_slice(&[
                                color(alpha),
                                color(alpha),
                                color(alpha),
                                alpha,
                            ]);
                        }
                    }
                }
                let unchanged =
                    |px: &[u16; 4]| px == &[0; 4] || (px[3] == max && px.iter().all(|&c| c <= max));
                // The same row with every pixel that may be skipped replaced, so no block is.
                let mut twin = src.clone();
                for px in twin.as_chunks_mut::<4>().0 {
                    if unchanged(px) {
                        *px = filler;
                    }
                }
                let mut actual = src.clone();
                kernel(&mut actual, bit_depth);
                kernel(&mut twin, bit_depth);
                for (x, ((actual, src), twin)) in actual
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(src.as_chunks::<4>().0)
                    .zip(twin.as_chunks::<4>().0)
                    .enumerate()
                {
                    let expected = if unchanged(src) { src } else { twin };
                    assert_eq!(
                        actual, expected,
                        "bit_depth={bit_depth}, width={width}, run={run}, x={x}, src={src:?}"
                    );
                }
            }
        }
    }
}
