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

//! Horizontal filters whose interior repeats every two output pixels.
//! Four outputs share overlapping input pairs. Clipped edges and the final
//! partial block still use the original single-row kernel.

use crate::convolution::RowFilter;
use crate::filter_weights::FilterWeights;
use crate::plan::HorizontalFiltering;
use std::sync::Arc;

type Edge<T> = fn(&[T], &mut [T], &FilterWeights<i16>, u32);
pub(crate) type Interior<T> = unsafe fn(&[T], &mut [T], &Periodic<T>, u32);

pub(crate) struct Periodic<T> {
    left: FilterWeights<i16>,
    right: FilterWeights<i16>,
    edge: Edge<T>,
    start: usize,
    width: usize,
    pub(crate) weights: Vec<[[i16; 8]; 2]>,
    interior: Interior<T>,
}

fn filter_row<T, const N: usize>(src: &[T], dst: &mut [T], plan: &Periodic<T>, depth: u32) {
    let (left, rest) = dst.split_at_mut(plan.left.bounds.len() * N);
    let (middle, right) = rest.split_at_mut(plan.width * N);
    (plan.edge)(src, left, &plan.left, depth);
    // SAFETY: The planner checked the window positions and the last full
    // vector load against the active row width. The factory checks CPU features.
    unsafe {
        (plan.interior)(&src[plan.start * N..], middle, plan, depth);
    }
    (plan.edge)(
        src,
        &mut right[..plan.right.bounds.len() * N],
        &plan.right,
        depth,
    );
}

fn filter_rows<T, const N: usize>(
    src: &[T],
    src_stride: usize,
    dst: &mut [T],
    dst_stride: usize,
    plan: &Periodic<T>,
    depth: u32,
) {
    for (src, dst) in src
        .chunks(src_stride)
        .zip(dst.chunks_mut(dst_stride))
        .take(4)
    {
        filter_row::<T, N>(src, dst, plan, depth);
    }
}

// Bind the kernel's const parameters to the same step and tap count
// used by the planner to check each load.
macro_rules! kernels {
    ($kernel:ident $(::<$ty:ty>)?, $n:ident) => {
        kernels!($kernel $(::<$ty>)?, $n,
            (1, 2), (1, 4), (1, 6),
            (3, 3), (3, 6), (3, 9),
            (4, 4), (4, 8), (4, 12),
            (6, 5), (6, 11), (6, 17),
            (8, 8), (8, 16), (8, 24),
        )
    };
    ($kernel:ident $(::<$ty:ty>)?, $n:ident, $(($step:literal, $taps:literal) $(if $guard:expr)?),+ $(,)?) => {
        |step, taps| {
            macro_rules! instantiate {
                ($s:literal, $t:literal) => { $kernel::<$($ty,)? $n, $s, $t> };
            }
            let kernel: $crate::plan::periodic::Interior<_> = match (step, taps) {
                $(($step, $taps) $(if $guard)? => instantiate!($step, $taps),)+
                _ => return None,
            };
            Some(kernel)
        }
    };
}

pub(crate) use kernels;

pub(crate) fn periodic<T: Copy + Send + Sync + 'static, const N: usize>(
    filter: &HorizontalFiltering<T, FilterWeights<i16>, N>,
    src_width: usize,
    pack: fn(i16, i16) -> [i16; 8],
    select: impl FnOnce(usize, usize) -> Option<Interior<T>>,
) -> Option<Arc<dyn RowFilter<T, N> + Send + Sync>> {
    const { assert!(N == 3 || N == 4) };
    let f = &filter.filter_weights;
    let width = f.bounds.len();
    let twice_src = src_width.checked_mul(2)?;
    // The setup and two separate edges cost too much on short rows.
    if width < 128 || !twice_src.is_multiple_of(width) {
        return None;
    }
    // A pair of output pixels advances by exactly STEP source pixels.
    let step = twice_src / width;
    let taps = f.aligned_size;
    let interior = select(step, taps)?;
    let first = f.bounds.iter().position(|b| b.size == taps)?;
    let start = f.bounds[first].start;
    // Allow a full 16-byte load even for an odd last tap. The final row
    // may end at its last sample, with no stride padding.
    let load_pixels = 16usize.div_ceil(N * size_of::<T>());
    let span = ((taps - 1) / 2) * 2 + load_pixels;
    let limit = src_width.checked_sub(span)?;
    let last = f
        .bounds
        .iter()
        .rposition(|b| b.size == taps && b.start <= limit)?
        + 1;
    let count = (last.checked_sub(first)? / 4) * 4;
    if count < 64 || start + (count - 1) * step / 2 > limit {
        return None;
    }
    let end = first + count;
    // The scale alone does not guarantee a regular filter. Check the
    // actual positions, lengths and quantized coefficients once per plan.
    let weights = &f.weights[first * taps..(first + 2) * taps];
    for (i, bound) in f.bounds[first..end].iter().enumerate() {
        let x = first + i;
        let phase = i % 2;
        if bound.size != taps
            || bound.start != start + i * step / 2
            || f.weights[x * taps..(x + 1) * taps] != weights[phase * taps..(phase + 1) * taps]
        {
            return None;
        }
    }
    // Each tap pair has two phases, one for each output of the pair.
    // The unused coefficient in an odd kernel must be zero.
    let phases = weights.split_at(taps);
    let weights = phases
        .0
        .chunks(2)
        .zip(phases.1.chunks(2))
        .map(|(a, b)| [a, b].map(|pair| pack(pair[0], pair.get(1).copied().unwrap_or(0))))
        .collect();
    let edge = |range: std::ops::Range<usize>| {
        FilterWeights::new(
            f.weights[range.start * taps..range.end * taps].to_vec(),
            taps,
            taps,
            range.len(),
            f.coeffs_size,
            f.bounds[range].to_vec(),
        )
    };
    Some(Arc::new(HorizontalFiltering {
        filter_weights: Periodic {
            left: edge(0..first),
            right: edge(end..width),
            edge: filter.filter_row,
            start,
            width: end - first,
            weights,
            interior,
        },
        filter_4_rows: Some(filter_rows::<T, N>),
        filter_row: filter_row::<T, N>,
        _threading_policy: filter._threading_policy,
    }))
}

// Keep adjacent outputs in the same unrolled loop so LLVM can reuse loads
// and shuffles wherever their source windows overlap.
#[inline(always)]
pub(crate) fn for_each_pair<const TAPS: usize>(mut f: impl FnMut(usize)) {
    const { assert!(TAPS <= 24) };
    macro_rules! visit {
        ($($pair:literal),+) => {
            $(if 2 * $pair < TAPS { f($pair); })+
        };
    }
    visit!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    use crate::avx2::{
        convolve_horizontal_rgb_avx_row_one as rgb8,
        convolve_horizontal_rgb_avx_u16lp_row as rgb16,
        convolve_horizontal_rgba_avx_row_1 as rgba8,
        convolve_horizontal_rgba_avx_u16lp_row as rgba16, periodic_avx2 as periodic_u8,
        periodic_avx2 as periodic_u16,
    };
    use crate::math::WeightsGenerator;
    #[cfg(all(target_arch = "aarch64", feature = "rdm"))]
    use crate::neon::{
        convolve_horizontal_rgb_neon_rdm_row_one as rgb8,
        convolve_horizontal_rgba_neon_row_i16 as rgba8, periodic_rdm as periodic_u8,
    };
    #[cfg(target_arch = "aarch64")]
    use crate::neon::{
        convolve_horizontal_rgb_neon_u16_lb_row as rgb16,
        convolve_horizontal_rgba_neon_u16_lb_row as rgba16, periodic_u16,
    };
    use crate::{ResamplingFunction, ThreadingPolicy};
    use ResamplingFunction::{Bilinear, CatmullRom, Lanczos3};

    fn filter<T, const N: usize>(
        function: ResamplingFunction,
        src: usize,
        dst: usize,
        row: Edge<T>,
    ) -> HorizontalFiltering<T, FilterWeights<i16>, N> {
        let weights = u8::make_weights(function, src, dst).unwrap();
        HorizontalFiltering {
            filter_weights: weights.numerical_approximation_i16::<15>(0),
            filter_row: row,
            filter_4_rows: None,
            _threading_policy: ThreadingPolicy::Single,
        }
    }

    fn compare<T: Copy + Default + Eq + Send + Sync + std::fmt::Debug, const N: usize>(
        original: &HorizontalFiltering<T, FilterWeights<i16>, N>,
        fast: &dyn RowFilter<T, N>,
        width: usize,
        depth: u32,
        sample: impl Fn(usize) -> T,
    ) {
        let src_stride = width * N + 7;
        let dst_width = original.filter_weights.bounds.len() * N;
        let dst_stride = dst_width + 9;
        // No padding on the fourth row. Test the single row entry point
        // separately with the same short last row.
        let src: Vec<_> = (0..4 * src_stride - 7).map(sample).collect();
        let mut expected = vec![T::default(); 4 * dst_stride - 9];
        for (src, dst) in src.chunks(src_stride).zip(expected.chunks_mut(dst_stride)) {
            original.run_on_row(src, &mut dst[..dst_width], depth);
        }
        let mut out = vec![T::default(); expected.len()];
        fast.run_on_4_rows(&src, src_stride, &mut out, dst_stride, depth);
        assert_eq!(out, expected);
        let mut last = vec![T::default(); dst_width];
        fast.run_on_row(&src[3 * src_stride..], &mut last, depth);
        assert_eq!(last, expected[3 * dst_stride..]);
    }

    #[cfg(any(target_arch = "x86_64", feature = "rdm"))]
    #[test]
    fn repeating_u8_matches_ordinary_rows() {
        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if !std::arch::is_aarch64_feature_detected!("rdm") {
            return;
        }
        for dst in [128, 130, 258] {
            for step in [1, 3, 4, 6, 8] {
                let src = dst * step / 2;
                for fun in [Bilinear, CatmullRom, Lanczos3] {
                    let rgb = filter::<_, 3>(fun, src, dst, rgb8::<true>);
                    let rgba = filter::<_, 4>(
                        fun,
                        src,
                        dst,
                        #[cfg(target_arch = "aarch64")]
                        rgba8,
                        #[cfg(target_arch = "x86_64")]
                        rgba8::<false>,
                    );
                    let sample = |i: usize| (i * 217 + i / 13) as u8;
                    compare(
                        &rgb,
                        periodic_u8(&rgb, src).unwrap().as_ref(),
                        src,
                        8,
                        sample,
                    );
                    compare(
                        &rgba,
                        periodic_u8(&rgba, src).unwrap().as_ref(),
                        src,
                        8,
                        sample,
                    );
                }
            }
        }
    }

    #[test]
    fn repeating_u16_matches_ordinary_rows() {
        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for dst in [128, 130, 258] {
            for step in [1, 3, 4, 6, 8] {
                let src = dst * step / 2;
                for fun in [Bilinear, CatmullRom, Lanczos3] {
                    let rgb = filter::<_, 3>(
                        fun,
                        src,
                        dst,
                        #[cfg(target_arch = "aarch64")]
                        rgb16::<false>,
                        #[cfg(target_arch = "x86_64")]
                        rgb16,
                    );
                    let rgba = filter::<_, 4>(fun, src, dst, rgba16);
                    let rgb_plan = periodic_u16(&rgb, src);
                    let rgba_plan = periodic_u16(&rgba, src);
                    if step == 4 {
                        assert!(rgb_plan.is_some() && rgba_plan.is_some());
                    }
                    for depth in [10, 12] {
                        let sample = |i: usize| (i * 2389 + i / 7) as u16 & ((1 << depth) - 1);
                        if let Some(plan) = &rgb_plan {
                            compare(&rgb, plan.as_ref(), src, depth, sample);
                        }
                        if let Some(plan) = &rgba_plan {
                            compare(&rgba, plan.as_ref(), src, depth, sample);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn irregular_interior_uses_ordinary_filter() {
        let mut f = filter::<_, 4>(Bilinear, 512, 256, rgba16);
        assert!(periodic_u16(&f, 512).is_some());
        f.filter_weights.weights[100 * 4] += 1;
        assert!(periodic_u16(&f, 512).is_none());
        f.filter_weights.weights[100 * 4] -= 1;
        f.filter_weights.bounds[100].start += 1;
        assert!(periodic_u16(&f, 512).is_none());
    }
}
