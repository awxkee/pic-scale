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
use crate::wasm32::utils::{
    wasm_unpackhi_i8x16, wasm_unpacklo_i8x16, wasm_unzip_even_i8x16, wasm_unzip_odd_i8x16,
};
use std::arch::wasm32::*;

/// The alpha of each pixel in all four of its bytes.
#[inline(always)]
fn spread_alpha(pixels: v128) -> v128 {
    u8x16_swizzle(
        pixels,
        u8x16(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15),
    )
}

/// Divides by 255 with rounding to nearest.
#[inline(always)]
fn u16x8_div_by_255(v: v128) -> v128 {
    let biased = u16x8_add(v, u16x8_splat(128));
    u16x8_shr(u16x8_add(biased, u16x8_shr(biased, 8)), 8)
}

/// Premultiplies four RGBA pixels.
#[inline(always)]
fn premultiply_vec(pixels: v128) -> v128 {
    // Alpha itself is scaled by 255, which leaves it as it is.
    let alpha = v128_or(spread_alpha(pixels), u32x4_splat(0xff00_0000));
    let lo = u16x8_div_by_255(u16x8_extmul_low_u8x16(pixels, alpha));
    let hi = u16x8_div_by_255(u16x8_extmul_high_u8x16(pixels, alpha));
    u8x16_narrow_i16x8(lo, hi)
}

/// Unpremultiplies one colour plane of 16 pixels.
#[inline(always)]
fn unpremultiply_plane(
    color: v128,
    half_alpha: (v128, v128),
    reciprocals: &[v128; 4],
    has_alpha: v128,
) -> v128 {
    let scale = u8x16_splat(255);
    let lo = u16x8_add(u16x8_extmul_low_u8x16(color, scale), half_alpha.0);
    let hi = u16x8_add(u16x8_extmul_high_u8x16(color, scale), half_alpha.1);

    let q0 = f32x4_mul(
        f32x4_convert_i32x4(u32x4_extend_low_u16x8(lo)),
        reciprocals[0],
    );
    let q1 = f32x4_mul(
        f32x4_convert_i32x4(u32x4_extend_high_u16x8(lo)),
        reciprocals[1],
    );
    let q2 = f32x4_mul(
        f32x4_convert_i32x4(u32x4_extend_low_u16x8(hi)),
        reciprocals[2],
    );
    let q3 = f32x4_mul(
        f32x4_convert_i32x4(u32x4_extend_high_u16x8(hi)),
        reciprocals[3],
    );

    let packed = u8x16_narrow_i16x8(
        i16x8_narrow_i32x4(i32x4_trunc_sat_f32x4(q0), i32x4_trunc_sat_f32x4(q1)),
        i16x8_narrow_i32x4(i32x4_trunc_sat_f32x4(q2), i32x4_trunc_sat_f32x4(q3)),
    );
    v128_and(packed, has_alpha)
}

/// Unpremultiplies 16 RGBA pixels: `(v * 255 + a / 2) / a` saturated, zero for a zero alpha.
#[inline(always)]
fn unpremultiply_16(pixels: &mut [u8; 64]) {
    unsafe {
        let ptr = pixels.as_mut_ptr() as *mut v128;
        let u0 = v128_load(ptr);
        let u1 = v128_load(ptr.add(1));
        let u2 = v128_load(ptr.add(2));
        let u3 = v128_load(ptr.add(3));

        // Even and odd bytes, twice.
        let rb0 = wasm_unzip_even_i8x16(u0, u1);
        let ga0 = wasm_unzip_odd_i8x16(u0, u1);
        let rb1 = wasm_unzip_even_i8x16(u2, u3);
        let ga1 = wasm_unzip_odd_i8x16(u2, u3);
        let r = wasm_unzip_even_i8x16(rb0, rb1);
        let b = wasm_unzip_odd_i8x16(rb0, rb1);
        let g = wasm_unzip_even_i8x16(ga0, ga1);
        let a = wasm_unzip_odd_i8x16(ga0, ga1);

        // The numerator stays below 2^16 and its quotient by alpha is a multiple of
        // 1 / a, so a reciprocal that is slightly too large makes the product truncate
        // exactly: the excess outweighs the rounding and stays under one such step.
        let one = f32x4_splat(1. + 1. / (1 << 18) as f32);
        let a_lo = u16x8_extend_low_u8x16(a);
        let a_hi = u16x8_extend_high_u8x16(a);
        let reciprocals = [
            f32x4_div(one, f32x4_convert_i32x4(u32x4_extend_low_u16x8(a_lo))),
            f32x4_div(one, f32x4_convert_i32x4(u32x4_extend_high_u16x8(a_lo))),
            f32x4_div(one, f32x4_convert_i32x4(u32x4_extend_low_u16x8(a_hi))),
            f32x4_div(one, f32x4_convert_i32x4(u32x4_extend_high_u16x8(a_hi))),
        ];
        let half = u8x16_shr(a, 1);
        let half_alpha = (u16x8_extend_low_u8x16(half), u16x8_extend_high_u8x16(half));
        let has_alpha = i8x16_ne(a, i8x16_splat(0));

        let r = unpremultiply_plane(r, half_alpha, &reciprocals, has_alpha);
        let g = unpremultiply_plane(g, half_alpha, &reciprocals, has_alpha);
        let b = unpremultiply_plane(b, half_alpha, &reciprocals, has_alpha);

        let rb_lo = wasm_unpacklo_i8x16(r, b);
        let rb_hi = wasm_unpackhi_i8x16(r, b);
        let ga_lo = wasm_unpacklo_i8x16(g, a);
        let ga_hi = wasm_unpackhi_i8x16(g, a);

        v128_store(ptr, wasm_unpacklo_i8x16(rb_lo, ga_lo));
        v128_store(ptr.add(1), wasm_unpackhi_i8x16(rb_lo, ga_lo));
        v128_store(ptr.add(2), wasm_unpacklo_i8x16(rb_hi, ga_hi));
        v128_store(ptr.add(3), wasm_unpackhi_i8x16(rb_hi, ga_hi));
    }
}

pub(crate) fn wasm_unpremultiply_alpha_rgba(in_place: &mut [u8], _: WorkloadStrategy) {
    wasm_unpremultiply_alpha_rgba_impl(in_place);
}

#[target_feature(enable = "simd128")]
fn wasm_unpremultiply_alpha_rgba_impl(in_place: &mut [u8]) {
    let (chunks, rem) = in_place.as_chunks_mut::<64>();
    for chunk in chunks.iter_mut() {
        unpremultiply_16(chunk);
    }
    if !rem.is_empty() {
        let mut buffer = [0u8; 64];
        buffer[..rem.len()].copy_from_slice(rem);
        unpremultiply_16(&mut buffer);
        rem.copy_from_slice(&buffer[..rem.len()]);
    }
}

pub(crate) fn wasm_premultiply_alpha_rgba(dst: &mut [u8], src: &[u8]) {
    wasm_premultiply_alpha_rgba_impl(dst, src);
}

#[target_feature(enable = "simd128")]
fn wasm_premultiply_alpha_rgba_impl(dst: &mut [u8], src: &[u8]) {
    let (src_chunks, src_rem) = src.as_chunks::<16>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<16>();
    for (dst, src) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
        unsafe {
            let v = premultiply_vec(v128_load(src.as_ptr() as *const v128));
            v128_store(dst.as_mut_ptr() as *mut v128, v);
        }
    }
    let len = src_rem.len().min(dst_rem.len());
    if len != 0 {
        let mut buffer = [0u8; 16];
        buffer[..len].copy_from_slice(&src_rem[..len]);
        unsafe {
            let v = premultiply_vec(v128_load(buffer.as_ptr() as *const v128));
            v128_store(buffer.as_mut_ptr() as *mut v128, v);
        }
        dst_rem[..len].copy_from_slice(&buffer[..len]);
    }
}

/// Checks if alpha is not constant across the image.
pub(crate) fn wasm_has_non_constant_cap_alpha_rgba8(
    store: &[u8],
    width: usize,
    stride: usize,
) -> bool {
    wasm_has_non_constant_cap_alpha_rgba8_impl(store, width, stride)
}

#[target_feature(enable = "simd128")]
fn wasm_has_non_constant_cap_alpha_rgba8_impl(store: &[u8], width: usize, stride: usize) -> bool {
    if store.is_empty() {
        return false;
    }
    let first = store[3];
    let v_first = u32x4_splat((first as u32) << 24);
    let alpha_mask = u32x4_splat(0xff00_0000);
    for row in store.chunks(stride) {
        let (chunks, rem) = row[..width * 4].as_chunks::<16>();
        let mut diff = u32x4_splat(0);
        for chunk in chunks.iter() {
            let pixels = unsafe { v128_load(chunk.as_ptr() as *const v128) };
            diff = v128_or(diff, v128_xor(pixels, v_first));
        }
        if v128_any_true(v128_and(diff, alpha_mask)) {
            return true;
        }
        if rem.as_chunks::<4>().0.iter().any(|px| px[3] != first) {
            return true;
        }
    }
    false
}
