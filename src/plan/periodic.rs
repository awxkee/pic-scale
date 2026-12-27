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
//!
//! Filters that repeat every three output pixels have a second set of kernels:
//! their three windows differ in length and need not start in order, so those
//! kernels read where each output of a block of twelve starts.

use crate::convolution::RowFilter;
use crate::filter_weights::FilterWeights;
use crate::plan::HorizontalFiltering;
use std::sync::Arc;

// The setup and two separate edges cost too much on short rows.
pub(crate) const MIN_WIDTH: usize = 128;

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
    /// Three-phase kernels only: the first source pixel of each output in a
    /// block of three groups of four, and the source pixels from one block to
    /// the next.
    pub(crate) offsets: [[usize; 4]; 3],
    pub(crate) advance: usize,
}

impl<T> Periodic<T> {
    /// Whether every 16-byte load of a three-phase kernel with `taps` taps
    /// stays inside a row of `src_len` samples while it writes `dst_len`.
    pub(crate) fn loads_fit<const N: usize>(
        &self,
        src_len: usize,
        dst_len: usize,
        taps: usize,
    ) -> bool {
        let Some(last_block) = (dst_len / (12 * N)).checked_sub(1) else {
            return true;
        };
        let offset = self
            .offsets
            .as_flattened()
            .iter()
            .max()
            .copied()
            .unwrap_or(0);
        let last_pair = last_block * self.advance + offset + taps - 2;
        last_pair * N + 16usize.div_ceil(size_of::<T>()) <= src_len
    }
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

// Three-phase kernels for the listed layouts of the windows, each a step
// with the offsets of the second and third phase and the tap pairs. Their
// offsets are constants, so outputs share the loads of overlapping windows.
macro_rules! kernels3 {
    (
        $kernel:ident $(::<$ty:ty>)?, $n:ident,
        $(($step:literal, $a:literal, $b:literal, $pairs:literal) $(if $guard:expr)?),+ $(,)?
    ) => {
        |layout: $crate::plan::periodic::Layout| {
            macro_rules! instantiate {
                ($s:literal, $x:literal, $y:literal, $p:literal) => {
                    $kernel::<$($ty,)? $n, $s, $x, $y, { 2 * $p }>
                };
            }
            let kernel: $crate::plan::periodic::Interior<_> =
                match (layout.step, layout.second, layout.third, layout.pairs) {
                    $(($step, $a, $b, $pairs) $(if $guard)? => instantiate!($step, $a, $b, $pairs),)+
                    _ => return None,
                };
            Some(kernel)
        }
    };
}

// Three-phase kernels that read the offsets from the plan, by tap pairs.
#[allow(unused_macros)]
macro_rules! kernels3_any {
    ($kernel:ident, $n:ident, $($pairs:literal),+ $(,)?) => {
        |pairs: usize| {
            let kernel: $crate::plan::periodic::Interior<_> = match pairs {
                $($pairs => $kernel::<$n, { 2 * $pairs }>,)+
                _ => return None,
            };
            Some(kernel)
        }
    };
}

#[allow(unused_imports)]
pub(crate) use kernels3_any;

/// How the windows of a three-phase filter lie, starting at the phase whose
/// window comes first: the source pixels three outputs advance by, where the
/// other two windows start after the first, and the tap pairs.
#[derive(Debug, Copy, Clone)]
pub(crate) struct Layout {
    pub(crate) step: usize,
    pub(crate) second: usize,
    pub(crate) third: usize,
    pub(crate) pairs: usize,
}

/// Sample offsets of the twelve outputs of a block for one layout.
#[inline(always)]
pub(crate) fn fixed_offsets<
    const N: usize,
    const STEP: usize,
    const SECOND: usize,
    const THIRD: usize,
>() -> [[usize; 4]; 3] {
    std::array::from_fn(|group| {
        std::array::from_fn(|i| {
            let output = 4 * group + i;
            (output / 3 * STEP + [0, SECOND, THIRD][output % 3]) * N
        })
    })
}

pub(crate) use kernels3;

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
    if width < MIN_WIDTH || !twice_src.is_multiple_of(width) {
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
    Some(assemble(
        filter,
        first..end,
        Periodic {
            left: edge(f, 0..first),
            right: edge(f, end..width),
            edge: filter.filter_row,
            start,
            width: end - first,
            weights,
            interior,
            offsets: [[0; 4]; 3],
            advance: 0,
        },
    ))
}

/// The ordinary filter for the outputs `range`, which an edge clips.
fn edge(f: &FilterWeights<i16>, range: std::ops::Range<usize>) -> FilterWeights<i16> {
    let taps = f.aligned_size;
    FilterWeights::new(
        f.weights[range.start * taps..range.end * taps].to_vec(),
        taps,
        taps,
        range.len(),
        f.coeffs_size,
        f.bounds[range].to_vec(),
    )
}

fn assemble<T: Copy + Send + Sync + 'static, const N: usize>(
    filter: &HorizontalFiltering<T, FilterWeights<i16>, N>,
    interior: std::ops::Range<usize>,
    plan: Periodic<T>,
) -> Arc<dyn RowFilter<T, N> + Send + Sync> {
    debug_assert_eq!(plan.width, interior.len());
    Arc::new(HorizontalFiltering {
        filter_weights: plan,
        filter_4_rows: Some(filter_rows::<T, N>),
        filter_row: filter_row::<T, N>,
        _threading_policy: filter._threading_policy,
    })
}

/// Plans a filter whose interior repeats every three output pixels, which
/// covers every ratio of a whole number of source pixels to three outputs.
pub(crate) fn periodic3<T: Copy + Send + Sync + 'static, const N: usize>(
    filter: &HorizontalFiltering<T, FilterWeights<i16>, N>,
    src_width: usize,
    pack: fn(i16, i16) -> [i16; 8],
    select: impl FnOnce(Layout) -> Option<Interior<T>>,
) -> Option<Arc<dyn RowFilter<T, N> + Send + Sync>> {
    const { assert!(N == 3 || N == 4) };
    let f = &filter.filter_weights;
    let width = f.bounds.len();
    let triple_src = src_width.checked_mul(3)?;
    if width < MIN_WIDTH || !triple_src.is_multiple_of(width) {
        return None;
    }
    // Three output pixels advance by exactly `step` source pixels.
    let step = triple_src / width;
    let taps = f.aligned_size;
    let pairs = taps.div_ceil(2);
    let row = |x: usize| &f.weights[x * taps..(x + 1) * taps];
    // Every tap pair is a full 16-byte load, as in the two-phase kernels.
    let load_pixels = 16usize.div_ceil(N * size_of::<T>());
    let limit = src_width.checked_sub((pairs - 1) * 2 + load_pixels)?;
    // The scale alone does not guarantee a regular filter. An output repeats
    // the one three before it when its window lies one step further and holds
    // the same quantized coefficients.
    let repeats = |x: usize| {
        let (earlier, bound) = (f.bounds[x - 3], f.bounds[x]);
        bound.size == earlier.size
            && bound.start == earlier.start + step
            && bound.start <= limit
            && row(x) == row(x - 3)
    };
    // The longest run of repeating outputs, with the three it repeats.
    let mut region = 0..0;
    let mut begin = 0;
    for x in 3..=width {
        if x == width || !repeats(x) {
            if x - begin > region.len() {
                region = begin..x;
            }
            begin = x - 2;
        }
    }
    if region.len() < 64 {
        return None;
    }
    // Windows are not in order when zero taps were trimmed from one of them.
    // Start at the phase whose window comes first, so no offset is negative.
    let start = region.clone().take(3).map(|x| f.bounds[x].start).min()?;
    let first = region.clone().find(|&x| f.bounds[x].start == start)?;
    let count = (region.end - first) / 12 * 12;
    if count < 64 {
        return None;
    }
    let layout = Layout {
        step,
        second: f.bounds[first + 1].start - start,
        third: f.bounds[first + 2].start - start,
        pairs,
    };
    let interior = select(layout)?;
    // The kernels run every window to the full tap count, so the coefficients
    // past a shorter window have to be zero.
    let phases = first..first + 3;
    if phases
        .clone()
        .any(|x| row(x)[f.bounds[x].size..].iter().any(|&w| w != 0))
    {
        return None;
    }
    let offsets = std::array::from_fn(|group| {
        std::array::from_fn(|output| f.bounds[first + 4 * group + output].start - start)
    });
    // Four phases for every tap pair, the last one repeating the first, so two
    // adjacent phases can be loaded together wherever a block starts.
    let weights = (0..pairs)
        .flat_map(|pair| {
            let phase = |phase: usize| {
                let row = row(first + phase % 3);
                pack(row[2 * pair], row.get(2 * pair + 1).copied().unwrap_or(0))
            };
            [[phase(0), phase(1)], [phase(2), phase(3)]]
        })
        .collect();
    let end = first + count;
    Some(assemble(
        filter,
        first..end,
        Periodic {
            left: edge(f, 0..first),
            right: edge(f, end..width),
            edge: filter.filter_row,
            start,
            width: count,
            weights,
            interior,
            offsets,
            advance: 4 * step,
        },
    ))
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

    // Whole numbers of source pixels to three outputs, from a 3x upscale to a
    // 6x downscale. The windows of the three phases differ in length, and
    // trimmed zero taps leave some of them out of order.
    const THIRDS: [usize; 9] = [1, 2, 4, 5, 7, 8, 10, 15, 18];
    // Between them these take every layout the kernels list at steps 1, 2 and 4.
    const FILTERS: [ResamplingFunction; 9] = [
        Bilinear,
        CatmullRom,
        ResamplingFunction::MitchellNetravalli,
        ResamplingFunction::BSpline,
        ResamplingFunction::Lanczos2,
        Lanczos3,
        ResamplingFunction::Spline36,
        ResamplingFunction::Lanczos4,
        ResamplingFunction::Box,
    ];

    #[cfg(any(target_arch = "x86_64", feature = "rdm"))]
    #[test]
    fn three_phase_u8_matches_ordinary_rows() {
        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if !std::arch::is_aarch64_feature_detected!("rdm") {
            return;
        }
        for dst in [129, 255, 300] {
            for step in THIRDS {
                let src = dst * step / 3;
                for fun in FILTERS {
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
                    let rgb_plan = periodic_u8(&rgb, src);
                    let rgba_plan = periodic_u8(&rgba, src);
                    let case = format!("{fun:?} {src}->{dst}");
                    if step <= 4 {
                        assert!(rgba_plan.is_some(), "{case}");
                        // Packed windows take the short 4:3 kernel here. With
                        // AVX2 the factory tries them before this filter.
                        #[cfg(target_arch = "aarch64")]
                        assert_eq!(rgb_plan.is_some(), (step, fun) != (4, Bilinear), "{case}");
                        #[cfg(target_arch = "x86_64")]
                        assert!(rgb_plan.is_some(), "{case}");
                    }
                    // Other layouts read their offsets from the plan. The
                    // windows of Box do not always repeat.
                    #[cfg(target_arch = "aarch64")]
                    if rgba.filter_weights.aligned_size <= 20 && fun != ResamplingFunction::Box {
                        assert!(rgba_plan.is_some(), "{case}");
                    }
                    let sample = |i: usize| (i * 217 + i / 13) as u8;
                    if let Some(plan) = &rgb_plan {
                        compare(&rgb, plan.as_ref(), src, 8, sample);
                    }
                    if let Some(plan) = &rgba_plan {
                        compare(&rgba, plan.as_ref(), src, 8, sample);
                    }
                }
            }
        }
    }

    #[test]
    fn three_phase_u16_matches_ordinary_rows() {
        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let (mut rgb_plans, mut rgba_plans) = (0, 0);
        for dst in [129, 255, 300] {
            for step in [1, 2, 4] {
                let src = dst * step / 3;
                for fun in FILTERS {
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
                    if matches!(fun, Bilinear | CatmullRom | Lanczos3) {
                        assert!(rgb_plan.is_some(), "{fun:?} {src}->{dst}");
                    }
                    rgb_plans += usize::from(rgb_plan.is_some());
                    rgba_plans += usize::from(rgba_plan.is_some());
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
        // Nine filters at three steps and three widths. Some long kernels are
        // left to the ordinary filter.
        assert!(
            rgb_plans >= 75 && rgba_plans >= 45,
            "{rgb_plans} {rgba_plans}"
        );
    }

    // One odd window splits the interior. The longer side still repeats, and
    // the ordinary kernel takes the rest.
    #[test]
    fn three_phase_keeps_the_longest_regular_run() {
        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let (src, dst) = (400, 300);
        let mut f = filter::<_, 4>(CatmullRom, src, dst, rgba16);
        let taps = f.filter_weights.aligned_size;
        f.filter_weights.weights[120 * taps] += 1;
        let sample = |i: usize| (i * 2389 + i / 7) as u16 & 1023;
        compare(&f, periodic_u16(&f, src).unwrap().as_ref(), src, 10, sample);
        // No run between these is long enough to be worth the setup.
        for x in [60, 180, 240] {
            f.filter_weights.weights[x * taps] += 1;
        }
        assert!(periodic_u16(&f, src).is_none());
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
