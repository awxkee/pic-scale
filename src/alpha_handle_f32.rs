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
#![forbid(unsafe_code)]

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
use crate::avx2::{avx_premultiply_alpha_rgba_f32, avx_unpremultiply_alpha_rgba_f32};
#[cfg(all(target_arch = "aarch64", feature = "neon",))]
use crate::neon::{neon_premultiply_alpha_rgba_f32, neon_unpremultiply_alpha_rgba_f32};
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
use crate::sse::{sse_premultiply_alpha_rgba_f32, sse_unpremultiply_alpha_rgba_f32};
use crate::threading_policy::ScalingPool;
#[cfg(feature = "threading")]
use novtb::{ParallelZonedIterator, TbSliceMut};

pub(crate) fn unpremultiply_rgba_f32_row(in_place: &mut [f32]) {
    for dst in in_place.as_chunks_mut::<4>().0.iter_mut() {
        let mut r = dst[0];
        let mut g = dst[1];
        let mut b = dst[2];
        let a = dst[3];
        if a != 0. {
            let scale_alpha = 1. / a;
            r *= scale_alpha;
            g *= scale_alpha;
            b *= scale_alpha;
        } else {
            r = 0.;
            g = 0.;
            b = 0.;
        }
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        dst[3] = a;
    }
}

pub(crate) fn unpremultiply_gray_alpha_f32_row(in_place: &mut [f32]) {
    for dst in in_place.as_chunks_mut::<2>().0.iter_mut() {
        let mut r = dst[0];
        let a = dst[1];
        if a != 0. {
            let scale_alpha = 1. / a;
            r *= scale_alpha;
        } else {
            r = 0.;
        }
        dst[0] = r;
        dst[1] = a;
    }
}

pub(crate) fn premultiply_rgba_f32_row(dst: &mut [f32], src: &[f32]) {
    for (dst, src) in dst
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<4>().0.iter())
    {
        let mut r = src[0];
        let mut g = src[1];
        let mut b = src[2];
        let a = src[3];
        r *= a;
        g *= a;
        b *= a;
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        dst[3] = a;
    }
}

pub(crate) fn premultiply_gray_alpha_f32_row(dst: &mut [f32], src: &[f32]) {
    for (dst, src) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<2>().0.iter())
    {
        let mut r = src[0];
        let a = src[1];
        r *= a;
        dst[0] = r;
        dst[1] = a;
    }
}

fn premultiply_alpha_gray_alpha_impl_f32(
    dst: &mut [f32],
    dst_stride: usize,
    src: &[f32],
    src_stride: usize,
    width: usize,
    _: usize,
    _pool: &ScalingPool,
) {
    #[cfg(feature = "threading")]
    dst.tb_par_chunks_mut(dst_stride)
        .zip(src.chunks(src_stride))
        .for_each(_pool, |(dst, src)| {
            premultiply_gray_alpha_f32_row(&mut dst[..width * 2], &src[..width * 2]);
        });
    #[cfg(not(feature = "threading"))]
    dst.chunks_mut(dst_stride)
        .zip(src.chunks(src_stride))
        .for_each(|(dst, src)| {
            premultiply_gray_alpha_f32_row(&mut dst[..width * 2], &src[..width * 2]);
        });
}

fn unpremultiply_alpha_gray_alpha_impl_f32(
    in_place: &mut [f32],
    stride: usize,
    width: usize,
    _: usize,
    _pool: &ScalingPool,
) {
    #[cfg(feature = "threading")]
    in_place.tb_par_chunks_mut(stride).for_each(_pool, |row| {
        unpremultiply_gray_alpha_f32_row(&mut row[..width * 2]);
    });
    #[cfg(not(feature = "threading"))]
    in_place.chunks_mut(stride).for_each(|row| {
        unpremultiply_gray_alpha_f32_row(&mut row[..width * 2]);
    });
}

pub(crate) fn premultiply_alpha_rgba_f32(
    dst: &mut [f32],
    dst_stride: usize,
    src: &[f32],
    src_stride: usize,
    width: usize,
    _: usize,
    _pool: &ScalingPool,
) {
    #[allow(clippy::type_complexity)]
    let mut _dispatcher: fn(&mut [f32], &[f32]) = premultiply_rgba_f32_row;
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        _dispatcher = neon_premultiply_alpha_rgba_f32;
    }
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            _dispatcher = sse_premultiply_alpha_rgba_f32;
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            _dispatcher = avx_premultiply_alpha_rgba_f32;
        }
    }
    #[cfg(feature = "threading")]
    dst.tb_par_chunks_mut(dst_stride)
        .zip(src.chunks(src_stride))
        .for_each(_pool, |(dst, src)| {
            _dispatcher(&mut dst[..width * 4], &src[..width * 4]);
        });
    #[cfg(not(feature = "threading"))]
    dst.chunks_mut(dst_stride)
        .zip(src.chunks(src_stride))
        .for_each(|(dst, src)| {
            _dispatcher(&mut dst[..width * 4], &src[..width * 4]);
        });
}

pub(crate) fn premultiply_alpha_gray_alpha_f32(
    dst: &mut [f32],
    dst_stride: usize,
    src: &[f32],
    src_stride: usize,
    width: usize,
    height: usize,
    pool: &ScalingPool,
) {
    #[allow(clippy::type_complexity)]
    let mut _dispatcher: fn(&mut [f32], usize, &[f32], usize, usize, usize, &ScalingPool) =
        premultiply_alpha_gray_alpha_impl_f32;
    _dispatcher(dst, dst_stride, src, src_stride, width, height, pool);
}

pub(crate) fn unpremultiply_alpha_rgba_f32(
    in_place: &mut [f32],
    stride: usize,
    width: usize,
    _: usize,
    _pool: &ScalingPool,
) {
    let mut _dispatcher: fn(&mut [f32]) = unpremultiply_rgba_f32_row;
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        _dispatcher = neon_unpremultiply_alpha_rgba_f32;
    }
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            _dispatcher = sse_unpremultiply_alpha_rgba_f32;
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            _dispatcher = avx_unpremultiply_alpha_rgba_f32;
        }
    }
    #[cfg(feature = "threading")]
    in_place.tb_par_chunks_mut(stride).for_each(_pool, |row| {
        _dispatcher(&mut row[..width * 4]);
    });
    #[cfg(not(feature = "threading"))]
    in_place.chunks_mut(stride).for_each(|row| {
        _dispatcher(&mut row[..width * 4]);
    });
}

pub(crate) fn unpremultiply_alpha_gray_alpha_f32(
    in_place: &mut [f32],
    stride: usize,
    width: usize,
    height: usize,
    pool: &ScalingPool,
) {
    let mut _dispatcher: fn(&mut [f32], usize, usize, usize, &ScalingPool) =
        unpremultiply_alpha_gray_alpha_impl_f32;
    _dispatcher(in_place, stride, width, height, pool);
}

/// Checks that a row kernel which skips unchanged blocks leaves opaque and zero pixels as
/// they are in blocks it does process, and gives every other pixel what it gives in a row
/// where no block can be skipped.
#[cfg(test)]
#[allow(dead_code)] // No kernel uses it without SIMD features.
pub(crate) fn check_unpremultiply_block_skip_f32(kernel: fn(&mut [f32])) {
    const FILLER: [f32; 4] = [0.125, 0.25, 0.375, 0.5];
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    for width in (0..=40).chain([255, 1021]) {
        for run in [1usize, 3, 4, 5, 8, 9, 33, 100] {
            let mut src = Vec::with_capacity(width * 4);
            for x in 0..width {
                match (x / run) % 4 {
                    0 => src.extend_from_slice(&[next(), next(), next(), 1.]),
                    2 if next() < 0.9 => src.extend_from_slice(&[0.; 4]),
                    2 => src.extend_from_slice(&[next(), next(), next(), 0.]),
                    _ => {
                        let alpha = next().max(1. / 1024.);
                        src.extend_from_slice(&[
                            next() * alpha,
                            next() * alpha,
                            next() * alpha,
                            alpha,
                        ]);
                    }
                }
            }
            let unchanged = |px: &[f32; 4]| px[3] == 1. || px == &[0.; 4];
            // The same row with every pixel that may be skipped replaced, so no block is.
            let mut twin = src.clone();
            for px in twin.as_chunks_mut::<4>().0 {
                if unchanged(px) {
                    *px = FILLER;
                }
            }
            let mut actual = src.clone();
            kernel(&mut actual);
            kernel(&mut twin);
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
                    actual.map(f32::to_bits),
                    expected.map(f32::to_bits),
                    "width={width}, run={run}, x={x}, src={src:?}"
                );
            }
        }
    }
}
