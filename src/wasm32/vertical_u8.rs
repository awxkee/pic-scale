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
use crate::filter_weights::FilterBounds;
use crate::support::{PRECISION, ROUNDING_CONST};
use crate::wasm32::utils::i32x4_pack_sat_u8x16;
use std::arch::wasm32::*;

/// Convolves `16 * BLOCKS` bytes of one output row, `ACC` is `4 * BLOCKS`.
#[inline(always)]
fn consume<const BLOCKS: usize, const ACC: usize>(
    px: usize,
    src: *const u8,
    src_stride: usize,
    dst: *mut u8,
    filter: &[i16],
    bounds: &FilterBounds,
) {
    unsafe {
        let mut store = [i32x4_splat(ROUNDING_CONST); ACC];

        let mut s_ptr = src.add(src_stride * bounds.start + px);
        let mut w_ptr = filter.as_ptr();
        for _ in 0..bounds.size {
            let v_weight = v128_load16_splat(w_ptr as *const u16);
            for b in 0..BLOCKS {
                let row = v128_load(s_ptr.add(b * 16) as *const v128);

                let lo = u16x8_extend_low_u8x16(row);
                let hi = u16x8_extend_high_u8x16(row);

                let acc = &mut store[b * 4..b * 4 + 4];
                acc[0] = i32x4_add(acc[0], i32x4_extmul_low_i16x8(lo, v_weight));
                acc[1] = i32x4_add(acc[1], i32x4_extmul_high_i16x8(lo, v_weight));
                acc[2] = i32x4_add(acc[2], i32x4_extmul_low_i16x8(hi, v_weight));
                acc[3] = i32x4_add(acc[3], i32x4_extmul_high_i16x8(hi, v_weight));
            }
            s_ptr = s_ptr.add(src_stride);
            w_ptr = w_ptr.add(1);
        }

        for b in 0..BLOCKS {
            let acc = &store[b * 4..b * 4 + 4];
            let packed = i32x4_pack_sat_u8x16::<PRECISION>(acc[0], acc[1], acc[2], acc[3]);
            v128_store(dst.add(px + b * 16) as *mut v128, packed);
        }
    }
}

/// Fractional bits of the 16-bit accumulators.
const Q15_SCALE: u32 = 6;

/// Same as [consume], with Q0.15 rounding multiplies into 16-bit accumulators.
#[inline(always)]
fn consume_q15<const BLOCKS: usize, const ACC: usize>(
    px: usize,
    src: *const u8,
    src_stride: usize,
    dst: *mut u8,
    filter: &[i16],
    bounds: &FilterBounds,
) {
    unsafe {
        let mut store = [i16x8_splat(1 << (Q15_SCALE - 1)); ACC];

        let mut s_ptr = src.add(src_stride * bounds.start + px);
        let mut w_ptr = filter.as_ptr();
        for _ in 0..bounds.size {
            let v_weight = v128_load16_splat(w_ptr as *const u16);
            for b in 0..BLOCKS {
                let row = v128_load(s_ptr.add(b * 16) as *const v128);
                let lo = i16x8_shl(u16x8_extend_low_u8x16(row), Q15_SCALE);
                let hi = i16x8_shl(u16x8_extend_high_u8x16(row), Q15_SCALE);
                let acc = &mut store[b * 2..b * 2 + 2];
                acc[0] = i16x8_add_sat(acc[0], i16x8_q15mulr_sat(lo, v_weight));
                acc[1] = i16x8_add_sat(acc[1], i16x8_q15mulr_sat(hi, v_weight));
            }
            s_ptr = s_ptr.add(src_stride);
            w_ptr = w_ptr.add(1);
        }

        for b in 0..BLOCKS {
            let packed = u8x16_narrow_i16x8(
                i16x8_shr(store[b * 2], Q15_SCALE),
                i16x8_shr(store[b * 2 + 1], Q15_SCALE),
            );
            v128_store(dst.add(px + b * 16) as *mut v128, packed);
        }
    }
}

pub(crate) fn wasm_vertical_neon_row(
    _: usize,
    bounds: &FilterBounds,
    src: &[u8],
    dst: &mut [u8],
    src_stride: usize,
    weight: &[i16],
    _: u32,
) {
    convolve_vertical_wasm_row_impl::<false>(bounds, src, dst, src_stride, weight);
}

/// Slightly lower precision, it is not meant for huge kernels.
pub(crate) fn wasm_vertical_row_q15(
    _: usize,
    bounds: &FilterBounds,
    src: &[u8],
    dst: &mut [u8],
    src_stride: usize,
    weight: &[i16],
    _: u32,
) {
    convolve_vertical_wasm_row_impl::<true>(bounds, src, dst, src_stride, weight);
}

#[target_feature(enable = "simd128")]
fn convolve_vertical_wasm_row_impl<const Q15: bool>(
    bounds: &FilterBounds,
    src: &[u8],
    dst: &mut [u8],
    src_stride: usize,
    weight: &[i16],
) {
    let dst_width = dst.len();
    let weight = &weight[..bounds.size];
    if bounds.size == 0 {
        // An empty sum, as the other kernels store it.
        dst.fill(0);
        return;
    }
    // Every tap reads `dst_width` bytes of its row.
    assert!(src.len() >= src_stride * (bounds.start + bounds.size - 1) + dst_width);

    if dst_width >= 16 {
        let (src, dst) = (src.as_ptr(), dst.as_mut_ptr());
        let block = |cx: usize, wide: bool| match (Q15, wide) {
            (false, true) => consume::<2, 8>(cx, src, src_stride, dst, weight, bounds),
            (false, false) => consume::<1, 4>(cx, src, src_stride, dst, weight, bounds),
            (true, true) => consume_q15::<2, 4>(cx, src, src_stride, dst, weight, bounds),
            (true, false) => consume_q15::<1, 2>(cx, src, src_stride, dst, weight, bounds),
        };
        let mut cx = 0usize;
        // Wide blocks first: a long kernel touches a cache line of every row it reads.
        while cx + 32 <= dst_width {
            block(cx, true);
            cx += 32;
        }
        if cx + 16 <= dst_width {
            block(cx, false);
            cx += 16;
        }
        if cx < dst_width {
            // The source and the destination never overlap, so the last block may be
            // recomputed over the end of the previous one.
            block(dst_width - 16, false);
        }
    } else {
        for (x, dst) in dst.iter_mut().enumerate() {
            let taps = weight
                .iter()
                .enumerate()
                .map(|(j, &w)| (src[src_stride * (bounds.start + j) + x] as i32, w as i32));
            *dst = if Q15 {
                let sum = taps.fold(1 << (Q15_SCALE - 1), |sum: i32, (v, w)| {
                    (sum + (((v << Q15_SCALE) * w + (1 << 14)) >> 15)).clamp(-32768, 32767)
                });
                (sum >> Q15_SCALE).clamp(0, 255) as u8
            } else {
                let sum = taps.fold(ROUNDING_CONST, |sum, (v, w)| sum + v * w);
                (sum >> PRECISION).clamp(0, 255) as u8
            };
        }
    }
}
