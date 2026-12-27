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

//! Horizontal filtering for short, potentially irregular windows.
//! Pack the source offsets and weights for four consecutive output samples
//! together. RGB blocks can span two pixels, even across channel boundaries.

use crate::ThreadingPolicy;
#[cfg(target_arch = "x86_64")]
use crate::avx2::packed as kernel;
use crate::convolution::{ConvolutionOptions, RowFilter};
use crate::filter_weights::FilterWeights;
#[cfg(target_arch = "aarch64")]
use crate::neon::packed as kernel;
use crate::plan::HorizontalFiltering;
use std::sync::Arc;

// Two taps for each of four outputs. The input window holds 16 u8 samples
// or eight u16 or f32 samples. Each selector has the same width as a sample.
pub(crate) struct Pair<const BYTES: usize, W = i16> {
    pub(crate) start: usize,
    pub(crate) indices: [[u8; BYTES]; 8],
    pub(crate) weights: [W; 8],
}

pub(crate) struct Packed<const BYTES: usize, W = i16> {
    width: usize,
    pairs: Vec<Pair<BYTES, W>>,
}

impl<const BYTES: usize, W> Packed<BYTES, W> {
    // The final block overlaps its predecessor when the row ends with 1–3 samples.
    #[inline]
    pub(crate) fn blocks<const PAIRS: usize>(
        &self,
    ) -> impl Iterator<Item = (usize, &[Pair<BYTES, W>; PAIRS])> {
        self.pairs
            .as_chunks::<PAIRS>()
            .0
            .iter()
            .enumerate()
            .map(|(i, block)| ((i * 4).min(self.width - 4), block))
    }
}

fn pack<const N: usize, const BYTES: usize, W: Copy + Default>(
    f: &FilterWeights<W>,
    options: ConvolutionOptions,
    weight_index: impl Fn(usize, usize) -> usize,
) -> Option<Packed<BYTES, W>> {
    const { assert!(matches!((N, BYTES), (1, 1) | (1, 2) | (3, 1) | (1, 4))) };
    let window = if BYTES == 1 { 16 } else { 8 };
    #[cfg(target_arch = "x86_64")]
    if !std::arch::is_x86_feature_detected!("avx2") {
        return None;
    }
    let source = options.src_size.width.checked_mul(N)?;
    let width = f.bounds.len().checked_mul(N)?;
    let count = f.aligned_size.div_ceil(2);
    // Amortize packing over multiple rows.
    if source < window || f.bounds.len() < 32 || options.dst_size.height < 32 {
        return None;
    }
    // Eight samples rarely cover four outputs past a 2x reduction.
    if BYTES >= 2 && source > width.saturating_mul(2) {
        return None;
    }
    let mut pairs = Vec::new();
    pairs
        .try_reserve_exact(width.div_ceil(4).checked_mul(count)?)
        .ok()?;
    for i in (0..width).step_by(4) {
        let x = i.min(width - 4);
        for j in 0..count {
            let start = ((f.bounds[x / N].start + 2 * j) * N + x % N).min(source - window);
            let mut pair = Pair {
                start,
                // A missing tap shuffles to zero. The high bit also identifies
                // incomplete pairs in the floating-point kernel.
                indices: [[0x80; BYTES]; 8],
                weights: [W::default(); 8],
            };
            for lane in 0..4 {
                let pixel = (x + lane) / N;
                let bound = f.bounds[pixel];
                for k in 0..2 {
                    let tap = 2 * j + k;
                    if tap >= bound.size {
                        continue;
                    }
                    let pos = (bound.start + tap) * N + (x + lane) % N;
                    if !(start..start + window).contains(&pos) {
                        return None;
                    }
                    let idx = weight_index(lane, k);
                    let offset = pos - start;
                    // AVX2 permutes f32 lanes directly. The other shuffles select bytes.
                    pair.indices[idx] = if cfg!(target_arch = "x86_64") && BYTES == 4 {
                        std::array::from_fn(|b| (offset as u32).to_le_bytes()[b])
                    } else {
                        std::array::from_fn(|b| (offset * BYTES + b) as u8)
                    };
                    pair.weights[idx] = f.weights[pixel * f.aligned_size + tap];
                }
            }
            pairs.push(pair);
        }
    }
    Some(Packed { width, pairs })
}

pub(crate) fn plan_u8<const N: usize>(
    filter: &HorizontalFiltering<u8, FilterWeights<i16>, N>,
    options: ConvolutionOptions,
    rdm: bool,
) -> Option<Arc<dyn RowFilter<u8, N> + Send + Sync>> {
    let f = &filter.filter_weights;
    let count = f.aligned_size.div_ceil(2);
    let make = match count {
        1 => make_u8::<N, 1>,
        2 => make_u8::<N, 2>,
        3 => make_u8::<N, 3>,
        4 => make_u8::<N, 4>,
        _ => return None,
    };
    // RGB repeats weights per channel, so restrict it to the tap counts
    // that amortize packing in benchmarks.
    if N == 3 && (options.dst_size.height < 96 || !(count == 2 || count == 3 && !rdm)) {
        return None;
    }
    // Changing the grouping of rounded products is exact only when no
    // partial sum saturates. 255 * 64 * 65_535 / 32768 + 8 * 0.5 + 32 < 32767.
    if rdm
        && f.weights
            .chunks_exact(f.aligned_size)
            .any(|row| row.iter().map(|w| u32::from(w.unsigned_abs())).sum::<u32>() > 65_535)
    {
        return None;
    }
    let packed = pack::<N, 1, _>(f, options, kernel::weight_index)?;
    Some(Arc::new(make(packed, filter._threading_policy, rdm)))
}

fn make_u8<const N: usize, const PAIRS: usize>(
    packed: Packed<1>,
    threading: ThreadingPolicy,
    _rdm: bool,
) -> HorizontalFiltering<u8, Packed<1>, N> {
    let filter_row = kernel::row_u8::<PAIRS>;
    #[cfg(all(target_arch = "aarch64", feature = "rdm"))]
    let filter_row = if _rdm {
        kernel::row_u8_rdm::<PAIRS>
    } else {
        filter_row
    };
    HorizontalFiltering {
        filter_weights: packed,
        filter_row,
        #[cfg(target_arch = "x86_64")]
        filter_4_rows: Some(kernel::rows_4_u8::<PAIRS>),
        #[cfg(target_arch = "aarch64")]
        filter_4_rows: None,
        _threading_policy: threading,
    }
}

pub(crate) fn plan_u16(
    f: &FilterWeights<i16>,
    options: ConvolutionOptions,
    threading: ThreadingPolicy,
) -> Option<Arc<dyn RowFilter<u16, 1> + Send + Sync>> {
    if !(10..=12).contains(&options.bit_depth) {
        return None;
    }
    let make = match f.aligned_size.div_ceil(2) {
        1 => make_u16::<1>,
        2 => make_u16::<2>,
        3 => make_u16::<3>,
        4 => make_u16::<4>,
        _ => return None,
    };
    let packed = pack::<1, 2, _>(f, options, kernel::weight_index)?;
    Some(Arc::new(make(packed, threading)))
}

// Bind the same tap count to both row entry points.
macro_rules! plane_kernel {
    ($make:ident, $sample:ty, $packed:ty, $convolve:ident) => {
        #[allow(unused_unsafe)]
        fn $make<const PAIRS: usize>(
            packed: $packed,
            threading: ThreadingPolicy,
        ) -> HorizontalFiltering<$sample, $packed, 1> {
            HorizontalFiltering {
                filter_weights: packed,
                // SAFETY: pack checks the load bounds and AVX2 on x86.
                // The caller checks FMA or RDM for kernels that require it.
                filter_row: |src, dst, plan, depth| unsafe {
                    kernel::$convolve::<PAIRS, 1>(src, 0, dst, 0, plan, depth)
                },
                filter_4_rows: Some(|src, ss, dst, ds, plan, depth| unsafe {
                    kernel::$convolve::<PAIRS, 4>(src, ss, dst, ds, plan, depth)
                }),
                _threading_policy: threading,
            }
        }
    };
}

plane_kernel!(make_u16, u16, Packed<2>, convolve_u16);
#[cfg(any(target_arch = "x86_64", feature = "rdm"))]
plane_kernel!(make_high, u16, Packed<2, kernel::HighWeight>, convolve_high);
plane_kernel!(make_f32, f32, Packed<4, f32>, convolve_f32);

#[cfg(any(target_arch = "x86_64", feature = "rdm"))]
pub(crate) fn plan_u16_high(
    f: &FilterWeights<kernel::HighWeight>,
    options: ConvolutionOptions,
    threading: ThreadingPolicy,
) -> Option<Arc<dyn RowFilter<u16, 1> + Send + Sync>> {
    if !(13..=16).contains(&options.bit_depth) {
        return None;
    }
    let make = match f.aligned_size.div_ceil(2) {
        1 => make_high::<1>,
        2 => make_high::<2>,
        #[cfg(target_arch = "aarch64")]
        3 => make_high::<3>,
        _ => return None,
    };
    // Each tap occupies one four-lane vector of 32-bit coefficients.
    let packed = pack::<1, 2, _>(f, options, |lane, tap| lane + 4 * tap)?;
    Some(Arc::new(make(packed, threading)))
}

pub(crate) fn plan_f32(
    f: &FilterWeights<f32>,
    options: ConvolutionOptions,
    threading: ThreadingPolicy,
) -> Option<Arc<dyn RowFilter<f32, 1> + Send + Sync>> {
    #[cfg(target_arch = "x86_64")]
    if !std::arch::is_x86_feature_detected!("fma") {
        return None;
    }
    let make = match f.aligned_size.div_ceil(2) {
        1 => make_f32::<1>,
        2 => make_f32::<2>,
        _ => return None,
    };
    let packed = pack::<1, 4, _>(f, options, |lane, tap| lane + 4 * tap)?;
    Some(Arc::new(make(packed, threading)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handler_provider::handle_fixed_row_u8;
    use crate::math::WeightsGenerator;
    use crate::support::{PRECISION, ROUNDING_CONST};
    use crate::{ImageSize, ResamplingFunction};

    fn check<const N: usize>(src: usize, dst: usize, rdm: bool) {
        let f = u8::make_weights(ResamplingFunction::Hermite, src, dst).unwrap();
        let filter = HorizontalFiltering {
            filter_weights: f.numerical_approximation_i16::<PRECISION>(0),
            filter_row: handle_fixed_row_u8::<N>,
            filter_4_rows: None,
            _threading_policy: ThreadingPolicy::Single,
        };
        let options = options(src, dst, 8);
        let plan = plan_u8::<N>(&filter, options, rdm).unwrap();
        let ss = src * N + 5;
        let ds = dst * N + 7;
        let input: Vec<_> = (0..ss * 4 - 5).map(|i| (i * 229 + i / 11) as u8).collect();
        let mut expected = vec![0xab; ds * 4 - 7];
        let mut out = expected.clone();
        let w = &filter.filter_weights;
        for (row, output) in expected.chunks_mut(ds).enumerate() {
            let pixels = &input[row * ss..row * ss + src * N];
            if rdm {
                for (i, px) in output[..dst * N].iter_mut().enumerate() {
                    let b = w.bounds[i / N];
                    let weights = &w.weights[(i / N) * w.aligned_size..];
                    let mut sum = 32;
                    for (j, &weight) in weights[..b.size].iter().enumerate() {
                        let v = i32::from(pixels[(b.start + j) * N + i % N]);
                        sum += (v * 64 * i32::from(weight) + ROUNDING_CONST) >> PRECISION;
                    }
                    *px = (sum >> 6).clamp(0, 255) as u8;
                }
            } else {
                filter.run_on_row(pixels, &mut output[..dst * N], 8);
            }
            plan.run_on_row(pixels, &mut out[row * ds..row * ds + dst * N], 8);
        }
        assert_eq!(out, expected);
        if plan.can_do_4_rows() {
            out.fill(0xab);
            plan.run_on_4_rows(&input, ss, &mut out, ds, 8);
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn fractional_hermite_matches_original_rounding_and_preserves_padding() {
        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for dst in 96..100 {
            check::<1>(60, dst, false);
            check::<1>(163, dst, false);
            check::<1>(255, dst, false);
            check::<1>(4 * dst, dst, false);
            check::<3>(163, dst, false);
            check::<3>(255, dst, false);
            #[cfg(all(target_arch = "aarch64", feature = "rdm"))]
            {
                check::<1>(255, dst, true);
                check::<3>(163, dst, true);
            }
        }
    }

    fn options(src: usize, dst: usize, bit_depth: usize) -> ConvolutionOptions {
        ConvolutionOptions {
            src_size: ImageSize::new(src, 128),
            dst_size: ImageSize::new(dst, 128),
            bit_depth,
            workload_strategy: Default::default(),
        }
    }

    fn check_u16<W>(
        options: ConvolutionOptions,
        plan: &dyn RowFilter<u16, 1>,
        weights: &FilterWeights<W>,
        reference: fn(&[u16], &mut [u16], &FilterWeights<W>, u32),
    ) {
        let src = options.src_size.width;
        let dst = options.dst_size.width;
        let depth = options.bit_depth as u32;
        let max = ((1u32 << depth) - 1) as u16;
        let ss = src + 5;
        let ds = dst + 7;
        // Padded strides with no padding after the last active row.
        let input: Vec<_> = (0..3 * ss + src)
            .map(|i| match i % 7 {
                0 | 1 => 0,
                2 | 3 => max,
                _ => (i * 997 + i / 11) as u16 & max,
            })
            .collect();
        let mut expected = vec![0xabcd; 3 * ds + dst];
        let mut out = expected.clone();
        for r in 0..4 {
            let row = &input[r * ss..r * ss + src];
            let range = r * ds..r * ds + dst;
            reference(row, &mut expected[range.clone()], weights, depth);
            plan.run_on_row(row, &mut out[range], depth);
        }
        assert_eq!(out, expected);
        out.fill(0xabcd);
        plan.run_on_4_rows(&input, ss, &mut out, ds, depth);
        assert_eq!(out, expected);
    }

    #[test]
    fn planar_u16_matches_scalar_for_all_pair_counts_and_tails() {
        use crate::fixed_point_horizontal::convolve_row_handler_fixed_point as scalar;
        use ResamplingFunction::{Bilinear, CatmullRom, Hermite};

        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for dst in 96..100 {
            for (src, filter) in [
                (8, Bilinear),
                (163, Hermite),
                (dst * 3 / 2, CatmullRom),
                (dst * 2, CatmullRom),
            ] {
                let weights = u16::make_weights(filter, src, dst)
                    .unwrap()
                    .numerical_approximation_i16::<PRECISION>(0);
                for depth in 10..=12 {
                    let opts = options(src, dst, depth);
                    let plan = plan_u16(&weights, opts, ThreadingPolicy::Single).unwrap();
                    check_u16(opts, plan.as_ref(), &weights, scalar::<u16, i32, 1>);
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86_64", feature = "rdm"))]
    #[test]
    fn high_depth_planes_match_the_original_rounding() {
        #[cfg(target_arch = "x86_64")]
        use crate::avx2::convolve_horizontal_plane_avx_u16_row_fma as reference;
        #[cfg(target_arch = "aarch64")]
        use crate::neon::convolve_horizontal_plane_neon_u16_hb_row as reference;
        use ResamplingFunction::{Bilinear, CatmullRom, Hermite};

        #[cfg(target_arch = "x86_64")]
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if !std::arch::is_aarch64_feature_detected!("rdm") {
            return;
        }
        for (depth, dst) in (13..=16).zip(96..100) {
            for (src, filter) in [
                (8, Bilinear),
                // At 14 bits, 144 -> 97 catches a one-unit error if the
                // three-tap x86 tail uses separate multiply and add.
                (144, Bilinear),
                (163, Hermite),
                (72, CatmullRom),
                #[cfg(target_arch = "aarch64")]
                (144, CatmullRom),
            ] {
                let opts = options(src, dst, depth);
                let weights = u16::make_weights(filter, src, dst).unwrap();
                #[cfg(target_arch = "aarch64")]
                let weights = weights.numerical_approximation::<i32, 31>(0);
                let plan = plan_u16_high(&weights, opts, ThreadingPolicy::Single).unwrap();
                check_u16(opts, plan.as_ref(), &weights, reference);
            }
        }
    }

    #[test]
    fn planar_u16_rejects_unsupported_windows_and_depths() {
        use ResamplingFunction::{Hermite, Lanczos3};
        for (src, filter, bit_depth) in [
            (7, Hermite, 10),
            (193, Hermite, 12),
            (192, Lanczos3, 12),
            (163, Hermite, 16),
        ] {
            let weights = u16::make_weights(filter, src, 96)
                .unwrap()
                .numerical_approximation_i16::<PRECISION>(0);
            let options = options(src, 96, bit_depth);
            assert!(plan_u16(&weights, options, ThreadingPolicy::Single).is_none());
        }
    }

    #[test]
    fn planar_f32_preserves_rounding_and_ignores_missing_taps() {
        #[cfg(target_arch = "x86_64")]
        use crate::avx2::convolve_horizontal_plane_avx_row_one_f32_fma as reference;
        #[cfg(target_arch = "aarch64")]
        use crate::neon::convolve_horizontal_plane_neon_row_one as reference;
        use ResamplingFunction::{Bilinear, CatmullRom, Hermite};

        #[cfg(target_arch = "x86_64")]
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        for dst in 96..100 {
            for (src, filter) in [
                (8, Bilinear),
                (144, Bilinear),
                (163, Hermite),
                (72, CatmullRom),
            ] {
                let weights = f32::make_weights(filter, src, dst).unwrap();
                let plan =
                    plan_f32(&weights, options(src, dst, 8), ThreadingPolicy::Single).unwrap();
                let ss = src + 5;
                let ds = dst + 7;
                let mut input: Vec<_> = (0..3 * ss + src)
                    .map(|i| ((i * 997 % 233) as f32 - 116.) / 37.)
                    .collect();
                // Invalid selectors must not pick up the first sample of a window.
                input[ss] = f32::NAN;
                input[2 * ss + 2] = f32::INFINITY;
                input[3 * ss..].fill(-f32::from_bits(1));
                let mut expected = vec![-42.; 3 * ds + dst];
                let mut out = expected.clone();
                for r in 0..4 {
                    let row = &input[r * ss..r * ss + src];
                    let range = r * ds..r * ds + dst;
                    reference(row, &mut expected[range.clone()], &weights, 8);
                    plan.run_on_row(row, &mut out[range], 8);
                }
                let check = |out: &[f32]| {
                    for (&a, &b) in out.iter().zip(&expected) {
                        assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
                    }
                };
                check(&out);
                out.fill(-42.);
                plan.run_on_4_rows(&input, ss, &mut out, ds, 8);
                check(&out);
            }
        }
    }

    #[test]
    fn planar_f32_rejects_short_rows_and_wide_filters() {
        use ResamplingFunction::{Bilinear, Lanczos3};
        for (src, dst, filter) in [(7, 96, Bilinear), (32, 31, Bilinear), (72, 96, Lanczos3)] {
            let weights = f32::make_weights(filter, src, dst).unwrap();
            assert!(plan_f32(&weights, options(src, dst, 8), ThreadingPolicy::Single).is_none());
        }
    }
}
