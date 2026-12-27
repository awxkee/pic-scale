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
use crate::filter_weights::{FilterBounds, FilterWeights};
use crate::math::ResamplingSample;
use crate::validation::try_vec;
use crate::{PicScaleError, ResamplingFunction};
use num_traits::{AsPrimitive, Float};
use std::ops::{Add, AddAssign, Div, Mul, Sub};

pub(crate) trait WeightsGenerator<R> {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<R>, PicScaleError>;

    /// Weights of the exact area average, see [`generate_exact_area_weights`].
    fn make_area_weights(
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<R>, PicScaleError>;
}

impl WeightsGenerator<f32> for u8 {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, in_size, out_size, true, true)
    }

    fn make_area_weights(
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_exact_area_weights(in_size, out_size)
    }
}

impl WeightsGenerator<f32> for u16 {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, in_size, out_size, true, true)
    }

    fn make_area_weights(
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_exact_area_weights(in_size, out_size)
    }
}

impl WeightsGenerator<f32> for i16 {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, in_size, out_size, true, true)
    }

    fn make_area_weights(
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_exact_area_weights(in_size, out_size)
    }
}

impl WeightsGenerator<f32> for f32 {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, in_size, out_size, true, true)
    }

    fn make_area_weights(
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_exact_area_weights(in_size, out_size)
    }
}

impl WeightsGenerator<f64> for f32 {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f64>, PicScaleError> {
        generate_weights::<f64, DoubleDouble>(function, in_size, out_size, true, true)
    }

    fn make_area_weights(
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f64>, PicScaleError> {
        generate_exact_area_weights(in_size, out_size)
    }
}

use crate::math::dd::DoubleDouble;
use crate::math::fast_divide::DividerI64;
#[cfg(feature = "nightly_f16")]
use core::f16;

#[cfg(feature = "nightly_f16")]
impl WeightsGenerator<f32> for f16 {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, in_size, out_size, true, true)
    }

    fn make_area_weights(
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_exact_area_weights(in_size, out_size)
    }
}

/// Triangle weights for one downscaled row, with positions in units of
/// `1 / (2 * out_size)`. Returns the first tap and the tap count.
macro_rules! bilinear_downscale_row {
    ($int:ty, $center:expr, $support:expr, $denominator:expr, $in_size:expr, $kernel:expr) => {{
        let center: $int = $center;
        let support: $int = $support;
        let denominator: $int = $denominator;
        let start = center
            .checked_sub(support)
            .map_or(0, |lower| lower / denominator + 1) as usize;
        let end = (center + support)
            .div_ceil(denominator)
            .min($in_size as $int) as usize;
        let size = end - start;
        let values = (start..end)
            .map(|sample| (support - center.abs_diff(sample as $int * denominator)) as f64);
        let inverse_sum = values.clone().sum::<f64>().recip();
        for (weight, value) in $kernel[..size].iter_mut().zip(values) {
            *weight = (value * inverse_sum).as_();
        }
        (start, size)
    }};
}

fn generate_bilinear_weights<T>(
    in_size: usize,
    out_size: usize,
    replay_phases: bool,
) -> Result<FilterWeights<T>, PicScaleError>
where
    T: Copy + Default + AsPrimitive<f64> + 'static,
    f64: AsPrimitive<T>,
{
    let scale = in_size as f64 / out_size as f64;
    let support = 2 * in_size as u128;
    let kernel_size = usize::try_from(support.div_ceil(out_size as u128).max(2))
        .map_err(|_| PicScaleError::DestinationImageIsTooLarge)?;
    let weight_count = kernel_size
        .checked_mul(out_size)
        .ok_or(PicScaleError::DestinationImageIsTooLarge)?;
    let mut weights = try_vec![T::default(); weight_count];
    let mut bounds = try_vec![FilterBounds::new(0, 0); out_size];
    // Rows a period apart sit at the same offset between source pixels, see
    // `generate_weights`.
    let period = out_size / gcd(in_size, out_size);
    let source_period = in_size / gcd(in_size, out_size);
    let replay_phase = replay_phases && in_size > out_size && period * 2 <= out_size;
    let mut replayed: Vec<bool> = if replay_phase {
        try_vec![false; out_size]
    } else {
        Vec::new()
    };

    if in_size < out_size {
        // Two taps cost less to compute and quantize than to look up and copy.
        let last = in_size - 1;
        let kernels = bounds.iter_mut().zip(weights.chunks_exact_mut(kernel_size));
        for (i, (bound, kernel)) in kernels.enumerate() {
            let center = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, last as f64);
            let left = center as usize;
            let fraction = center - left as f64;
            if left == last || fraction == 0.0 {
                *bound = FilterBounds::new(left, 1);
                kernel[0] = 1.0.as_();
            } else {
                *bound = FilterBounds::new(left, 2);
                kernel[0] = (1.0 - fraction).as_();
                kernel[1] = fraction.as_();
            }
        }
    } else {
        // Express centers and the radius in units of 1 / (2 * out_size).
        // Integer bounds keep even the smallest positive taps at fractional ratios.
        let denominator = 2 * out_size as u128;
        // The largest position is the last center plus the support.
        let narrow = denominator
            .checked_mul(in_size as u128)
            .and_then(|span| span.checked_add(2 * support))
            .is_some_and(|span| span <= u64::MAX as u128);
        let mut center = (in_size - out_size) as u128;
        for i in 0..out_size {
            let earlier = i.wrapping_sub(period);
            let kernel = &mut weights[i * kernel_size..][..kernel_size];
            let (start, size) = if narrow {
                // Same arithmetic without the 128-bit division and conversions.
                bilinear_downscale_row!(
                    u64,
                    center as u64,
                    support as u64,
                    denominator as u64,
                    in_size,
                    kernel
                )
            } else {
                bilinear_downscale_row!(u128, center, support, denominator, in_size, kernel)
            };
            bounds[i] = FilterBounds::new(start, size);
            center += support;
            if replay_phase
                && i >= period
                && bounds[earlier].size == size
                && bounds[earlier].start + source_period == start
            {
                replayed[i] = true;
            }
        }
    }

    let mut filter_weights = FilterWeights::new(
        weights,
        kernel_size,
        kernel_size,
        out_size,
        scale.max(1.0) as i32,
        bounds,
    );
    if replay_phase {
        filter_weights.replayed_phases = Some((period, replayed));
    }
    Ok(filter_weights)
}

/// Area weights for upscaling, which follow OpenCV's INTER_AREA: two taps per
/// output pixel, computed differently from every other kernel.
fn generate_area_upscale_weights<T, W>(
    in_size: usize,
    out_size: usize,
) -> Result<FilterWeights<T>, PicScaleError>
where
    T: Float + Default + 'static + AsPrimitive<W> + AsPrimitive<usize> + AsPrimitive<i32>,
    W: AddAssign + Mul<W, Output = W> + Div<W, Output = W> + PartialEq + Copy + AsPrimitive<T>,
    f32: AsPrimitive<T> + AsPrimitive<W>,
    i64: AsPrimitive<T>,
    i32: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    let scale: T = in_size.as_() / out_size.as_();
    let mut bounds: Vec<FilterBounds> = try_vec![FilterBounds::new(0, 0); out_size];
    // Simulating INTER_AREA from OpenCV, for up scaling here,
    // this is necessary because weight computation is different
    // from any other func
    let inv_scale: T = 1.as_() / scale;
    let kernel_size = 2;
    let filter_radius: T = 1.as_();
    let mut weights: Vec<T> = try_vec![T::default(); kernel_size * out_size];
    let mut local_filters = try_vec![T::default(); kernel_size];
    let mut filter_position = 0usize;

    for (i, bound) in bounds.iter_mut().enumerate() {
        let mut weights_sum: W = 0f32.as_();

        let sx: T = (i.as_() * scale).floor();
        let fx = (i as i64 + 1).as_() - (sx + 1.as_()) * inv_scale;
        let dx = if fx <= 0.as_() {
            0.as_()
        } else {
            fx - fx.floor()
        };
        let dx = dx.abs();
        let weight0 = 1.as_() - dx;
        let weight1: T = dx;
        local_filters[0] = weight0;
        local_filters[1] = weight1;

        let start: usize = sx.floor().max(0f32.as_()).as_();
        let end: usize = (sx + kernel_size.as_())
            .ceil()
            .min(start.as_() + kernel_size.as_())
            .min(in_size.as_())
            .as_();

        let size = end - start;

        weights_sum += weight0.as_();
        if size > 1 {
            weights_sum += weight1.as_();
        }
        *bound = FilterBounds::new(start, size);

        if weights_sum != 0f32.as_() {
            let ones_w: W = 1f32.as_();
            let recpeq = ones_w / weights_sum;

            for (dst, src) in weights
                .iter_mut()
                .skip(filter_position)
                .take(size)
                .zip(local_filters.iter().take(size))
            {
                let src_w: W = src.as_();
                *dst = (src_w * recpeq).as_();
            }
        } else {
            weights[filter_position] = 1.as_();
        }

        filter_position += kernel_size;
    }

    Ok(FilterWeights::new(
        weights,
        kernel_size,
        kernel_size,
        out_size,
        filter_radius.as_(),
        bounds,
    ))
}

/// Weights of the exact area average: an output pixel covers `in_size / out_size`
/// source pixels and weighs each by the share of it that lies inside.
///
/// The window is the covered span itself, so a whole ratio gives the plain block
/// mean and no window is cut at an image edge. [`ResamplingFunction::Box`] and
/// [`ResamplingFunction::Area`] average a wider window when downscaling.
fn generate_exact_area_weights<T>(
    in_size: usize,
    out_size: usize,
) -> Result<FilterWeights<T>, PicScaleError>
where
    T: Copy + Default + 'static,
    f64: AsPrimitive<T>,
{
    if in_size == 0 || out_size == 0 {
        return Err(PicScaleError::ZeroImageDimensions);
    }
    // Positions are whole numbers in units of `1 / out_size` of a source pixel:
    // a source pixel spans `out_size` of them and an output pixel `in_size`.
    let (input, output) = (in_size as u64, out_size as u64);
    input
        .checked_mul(output)
        .ok_or(PicScaleError::DestinationImageIsTooLarge)?;
    let kernel_size = in_size.div_ceil(out_size) + usize::from(!in_size.is_multiple_of(out_size));
    let kernel_size = kernel_size.min(in_size);
    let weight_count = kernel_size
        .checked_mul(out_size)
        .ok_or(PicScaleError::DestinationImageIsTooLarge)?;
    let mut weights = try_vec![T::default(); weight_count];
    let mut bounds = try_vec![FilterBounds::new(0, 0); out_size];
    let share = (input as f64).recip();
    let kernels = bounds.iter_mut().zip(weights.chunks_exact_mut(kernel_size));
    for (i, (bound, kernel)) in kernels.enumerate() {
        let low = i as u64 * input;
        let high = low + input;
        let start = low / output;
        let end = high.div_ceil(output);
        *bound = FilterBounds::new(start as usize, (end - start) as usize);
        for (weight, pixel) in kernel.iter_mut().zip(start..end) {
            let covered = high.min((pixel + 1) * output) - low.max(pixel * output);
            *weight = (covered as f64 * share).as_();
        }
    }
    Ok(FilterWeights::new(
        weights,
        kernel_size,
        kernel_size,
        out_size,
        (in_size / out_size).max(1) as i32,
        bounds,
    ))
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn generate_weights<
    T,
    W: AddAssign
        + Mul<W, Output = W>
        + Add<W, Output = W>
        + Sub<W, Output = W>
        + Div<W, Output = W>
        + 'static
        + Copy
        + Clone
        + AsPrimitive<T>
        + AsPrimitive<f32>
        + PartialOrd
        + PartialEq,
>(
    function: ResamplingFunction,
    in_size: usize,
    out_size: usize,
    trim_zero_taps: bool,
    replay_phases: bool,
) -> Result<FilterWeights<T>, PicScaleError>
where
    T: ResamplingSample + Default + AsPrimitive<i32> + AsPrimitive<W>,
    f32: AsPrimitive<T> + AsPrimitive<W>,
    f64: AsPrimitive<T>,
    i64: AsPrimitive<T>,
    i32: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    if in_size == 0 || out_size == 0 {
        return Err(PicScaleError::ZeroImageDimensions);
    }
    if function == ResamplingFunction::Bilinear {
        // Integer downscales already use the full support and keep their existing coefficients.
        if !in_size.is_multiple_of(out_size) {
            return generate_bilinear_weights(in_size, out_size, replay_phases);
        }
    }
    let resampling_filter = function.get_resampling_filter();
    let scale: T = in_size.as_() / out_size.as_();
    let filter_base_size: T = (resampling_filter.min_kernel_size as f64 * 2f64).as_();
    let resampling_function = resampling_filter.kernel;

    let is_area = resampling_filter.is_area && scale < 1.as_();

    if is_area {
        return generate_area_upscale_weights::<T, W>(in_size, out_size);
    }

    let mut bounds: Vec<FilterBounds> = try_vec![FilterBounds::new(0, 0); out_size];

    {
        let window_func = resampling_filter.window;
        // Positions are computed in f64, which keeps half-pixel centers exact
        // where f32 would round them onto a whole pixel.
        let precise_scale = in_size as f64 / out_size as f64;
        let filter_scale_cutoff = if resampling_filter.is_resizable_kernel {
            precise_scale.max(1.0)
        } else {
            1.0
        };
        // True support of the (possibly stretched) kernel, in source pixels. Used to
        // size the kernel and to guess each window; `in_support` settles the boundary.
        let radius = resampling_filter.min_kernel_size as f64 * filter_scale_cutoff;
        // `|k - center| < radius` with both sides multiplied by `denominator`, which
        // turns the stretched cutoff back into a product of whole numbers:
        // `2 * min_kernel_size * in_size` when the kernel stretches for downscale and
        // `2 * min_kernel_size * out_size` otherwise. Both are exact in f64 for every
        // kernel whose support spans a whole number of pixels, so a tap sitting exactly
        // on the boundary is excluded by the rule rather than by rounding.
        let support_span = if resampling_filter.is_resizable_kernel && in_size > out_size {
            in_size
        } else {
            out_size
        };
        let support = 2f64 * support_span as f64 * resampling_filter.min_kernel_size as f64;
        // Positions stay below 2^53, so a support beyond that covers every tap.
        let support_bound = support.ceil().min((1i64 << 54) as f64) as i64;
        let ones_t: T = 1f32.as_();
        let filter_scale: T = filter_scale_cutoff.recip().as_();

        // Box and Area weigh every tap equally, so their result is defined by the
        // window itself: they keep the pixel-coverage window.
        let box_window = matches!(function, ResamplingFunction::Box | ResamplingFunction::Area);
        let kernel_size: usize = if box_window {
            (filter_base_size * scale.max(ones_t)).round().as_()
        } else {
            // Enough room for every tap strictly inside the support.
            ((2.0 * radius).ceil() as usize).min(in_size).max(1)
        };
        let box_radius: T = kernel_size.as_() / 2.as_();
        // Positions are exact integers in units of 1 / (2 * out_size); the largest one
        // is 2 * in_size * out_size, which has to stay exactly representable as f64.
        const MAX_EXACT_POSITION: i64 = 1 << 52;
        let denominator = i64::try_from(out_size)
            .ok()
            .and_then(|out| out.checked_mul(2))
            .filter(|d| {
                i64::try_from(in_size)
                    .is_ok_and(|n| d.checked_mul(n).is_some_and(|p| p <= MAX_EXACT_POSITION))
            })
            .ok_or(PicScaleError::DestinationImageIsTooLarge)?;
        let denominator_f = denominator as f64;
        let tap_divider = DividerI64::new(denominator);
        let mut weights: Vec<T> = try_vec![T::default(); kernel_size * out_size];
        let mut local_filters = try_vec![T::default(); kernel_size];
        let mut filter_position = 0usize;
        // Output pixels a whole period apart sit at the same offset between
        // source pixels: their centers differ by `in_size / gcd` source pixels. Taps
        // are derived from exact integers, so equal offsets give equal weights and a
        // window that was not clipped differently can be copied instead of computed.
        let period = out_size / gcd(in_size, out_size);
        let replay_phase = replay_phases && period * 2 <= out_size;
        let mut phases: Vec<(i64, usize)> = if replay_phase {
            try_vec![(0, 0); out_size]
        } else {
            Vec::new()
        };
        let mut replayed: Vec<bool> = if replay_phase {
            try_vec![false; out_size]
        } else {
            Vec::new()
        };
        let blur_scale: T = match window_func {
            None => 1f32.as_(),
            Some(window) => {
                let window_blur_t: T = window.blur.as_();
                if window_blur_t > 0f32.as_() {
                    ones_t / window_blur_t
                } else {
                    0f32.as_()
                }
            }
        };
        for (i, bound) in bounds.iter_mut().enumerate() {
            // Source samples sit at pixel centers, so output pixel `i` maps to
            // `(i + 0.5) * scale - 0.5` in source-index space (sample `k` is at `k`).
            // Offsets are kept exact in units of 1 / (2 * out_size), so a tap and its
            // mirror image get exactly negated values.
            let center_num = (2 * i as i64 + 1) * in_size as i64 - out_size as i64;
            let tap_num = |k: usize| k as i64 * denominator - center_num;
            let tap_dx = |k: usize| tap_num(k) as f64 / denominator_f;
            let mut weights_sum: W = 0f32.as_();
            let mut local_filter_iteration = 0usize;

            let (start, end) = if box_window {
                let center_x = ((i.as_() + 0.5.as_()) * scale).min(in_size.as_());
                let start: usize = (center_x - box_radius).floor().max(0f32.as_()).as_();
                let end: usize = (center_x + box_radius)
                    .ceil()
                    .min(start.as_() + kernel_size.as_())
                    .min(in_size.as_())
                    .as_();
                (start, end)
            } else {
                // Taps are the positions strictly within the support:
                // `|k - center| < radius`, that is `|tap_num(k)| < support`. Tap
                // offsets are whole numbers, so the bound is as good as its ceiling
                // and both ends follow from two exact divisions. They derive from
                // the center, so clamping at the image edges cannot widen the window.
                let first = tap_divider.div_floor(center_num - support_bound) + 1;
                let last = tap_divider.div_floor(center_num + support_bound - 1);
                let start = first.clamp(0, in_size as i64) as usize;
                let end = (last + 1).clamp(start as i64, in_size as i64) as usize;
                (start, end.min(start + kernel_size))
            };

            let size = end - start;
            // Centers stay within half a pixel of a valid index and every kernel has a
            // radius of at least one pixel, so the window always holds a tap.
            debug_assert!(size > 0, "empty window for {in_size}->{out_size} row {i}");
            *bound = FilterBounds::new(start, size);

            if replay_phase {
                let phase = (start as i64 * denominator - center_num, size);
                phases[i] = phase;
                if i >= period && phases[i - period] == phase {
                    let source = filter_position - period * kernel_size;
                    weights.copy_within(source..source + kernel_size, filter_position);
                    filter_position += kernel_size;
                    replayed[i] = true;
                    continue;
                }
            }

            for (k, filter) in (start..end).zip(local_filters.iter_mut()) {
                let dx: T = tap_dx(k).as_();
                let weight;
                if let Some(resampling_window) = window_func {
                    let mut x = dx.abs();
                    let resampling_blur_t: T = resampling_window.blur.as_();
                    let resampling_taper_t: T = resampling_window.taper.as_();
                    x = if resampling_blur_t > 0f32.as_() {
                        x * blur_scale
                    } else {
                        x
                    };
                    x = if x <= resampling_taper_t {
                        0f32.as_()
                    } else {
                        (x - resampling_taper_t) / (ones_t - resampling_taper_t)
                    };
                    let window_producer = resampling_window.window;
                    let x_kernel_scaled = x * filter_scale;
                    let window = if x < resampling_window.window_size.as_() {
                        window_producer(x_kernel_scaled * resampling_window.window_size.as_())
                    } else {
                        0f32.as_()
                    };
                    weight = window * resampling_function(x_kernel_scaled);
                } else {
                    let dx = dx.abs();
                    weight = resampling_function(dx * filter_scale);
                }
                weights_sum += weight.as_();
                *filter = weight;
                local_filter_iteration += 1;
            }

            if resampling_filter.is_ewa && !local_filters.is_empty() {
                weights_sum = 0f32.as_();
                for (j, filter) in local_filters
                    .iter_mut()
                    .take(local_filter_iteration)
                    .enumerate()
                {
                    // recompute weight using 2D radial distance from center
                    // dx is the 1D offset we already computed per tap; treat it as the radial r
                    let dx: T = tap_dx(start + j).abs().as_();
                    // r² = dx² — in 1D separable EWA pass, r = |dx|, but we weight
                    // using jinc(r) * window(r) so it behaves as a slice through
                    // the 2D circular kernel rather than an outer product of 1D kernels
                    let r = dx * filter_scale;
                    let ewa_weight = if r < resampling_filter.min_kernel_size.as_() {
                        T::jinc(r)
                            * match window_func {
                                Some(w) => {
                                    let wr = r / resampling_filter.min_kernel_size.as_();
                                    (w.window)(wr * w.window_size.as_())
                                }
                                None => 1f32.as_(),
                            }
                    } else {
                        0f32.as_()
                    };
                    *filter = ewa_weight;
                    weights_sum += ewa_weight.as_();
                }
            }

            if weights_sum != 0f32.as_() {
                let ones_w: W = 1f32.as_();
                let recpeq = ones_w / weights_sum;

                for (dst, src) in weights
                    .iter_mut()
                    .skip(filter_position)
                    .take(size)
                    .zip(local_filters.iter().take(size))
                {
                    let src_w: W = src.as_();
                    *dst = (src_w * recpeq).as_();
                }
            }

            filter_position += kernel_size;
        }

        // Box and Area weigh every tap equally, so they never have a zero tap to drop.
        let kernel_size = if trim_zero_taps && !box_window {
            trim_zero_edge_taps(&mut weights, &mut bounds, kernel_size)
        } else {
            kernel_size
        };

        let mut filter_weights = FilterWeights::<T>::new(
            weights,
            kernel_size,
            kernel_size,
            out_size,
            if box_window {
                box_radius.as_()
            } else {
                radius as i32
            },
            bounds,
        );
        if replay_phase {
            filter_weights.replayed_phases = Some((period, replayed));
        }
        Ok(filter_weights)
    }
}

/// Removes taps that are exactly zero at either end of every window and repacks the
/// rows to the widest remaining window, returning the new kernel size.
///
/// Many kernels have a smaller true support than the radius used to size their
/// window (Hermite, Hanning, Welch, Kaiser and Bohman vanish past a radius of 1,
/// Quadric past 1.5, ...), so their outer taps are always zero. A zero tap adds
/// nothing to the sum, but the convolution still has to load the pixel and multiply.
fn trim_zero_edge_taps<T: Copy + Default + PartialEq>(
    weights: &mut Vec<T>,
    bounds: &mut [FilterBounds],
    kernel_size: usize,
) -> usize {
    let zero = T::default();
    let mut trimmed_size = 1usize;
    for (bound, row) in bounds.iter_mut().zip(weights.chunks_exact_mut(kernel_size)) {
        let taps = &row[..bound.size];
        // A window whose weights all vanished keeps its taps as they are.
        if let (Some(first), Some(last)) = (
            taps.iter().position(|&w| w != zero),
            taps.iter().rposition(|&w| w != zero),
        ) {
            let size = last + 1 - first;
            if size < bound.size {
                row.copy_within(first..=last, 0);
                row[size..].fill(zero);
                *bound = FilterBounds::new(bound.start + first, size);
            }
        }
        trimmed_size = trimmed_size.max(bound.size);
    }
    if trimmed_size < kernel_size {
        for i in 1..bounds.len() {
            let src = i * kernel_size;
            weights.copy_within(src..src + trimmed_size, i * trimmed_size);
        }
        weights.truncate(bounds.len() * trimmed_size);
    }
    trimmed_size
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bilinear(in_size: usize, out_size: usize) -> FilterWeights<f32> {
        u8::make_weights(ResamplingFunction::Bilinear, in_size, out_size).unwrap()
    }

    fn assert_taps(weights: &FilterWeights<f32>, output: usize, start: usize, expected: &[f32]) {
        assert_eq!(
            weights.bounds[output],
            FilterBounds::new(start, expected.len())
        );
        let offset = output * weights.aligned_size;
        for (&actual, &expected) in weights.weights[offset..].iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
        }
    }

    #[test]
    fn bilinear_upscale_uses_both_interior_taps_and_clamps_edges() {
        let weights = bilinear(4, 6);
        assert_eq!(weights.kernel_size, 2);
        assert_taps(&weights, 0, 0, &[1.0]);
        assert_taps(&weights, 2, 1, &[5.0 / 6.0, 1.0 / 6.0]);
        assert_taps(&weights, 3, 1, &[1.0 / 6.0, 5.0 / 6.0]);
        assert_taps(&weights, 5, 3, &[1.0]);
    }

    #[test]
    fn bilinear_fractional_downscale_keeps_full_triangle() {
        let weights = bilinear(15, 10);
        assert_taps(&weights, 0, 0, &[5.0 / 8.0, 3.0 / 8.0]);
        assert_taps(&weights, 1, 1, &[1.0 / 3.0, 5.0 / 9.0, 1.0 / 9.0]);
        assert_taps(&weights, 9, 13, &[3.0 / 8.0, 5.0 / 8.0]);

        let weights = bilinear(12, 10);
        assert_eq!(weights.kernel_size, 3);
        assert_taps(&weights, 4, 4, &[1.0 / 5.0, 11.0 / 15.0, 1.0 / 15.0]);
    }

    #[test]
    fn bilinear_integer_downscale_keeps_existing_kernel() {
        let weights = bilinear(8, 4);
        assert_eq!(weights.kernel_size, 4);
        assert_taps(&weights, 0, 0, &[3.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0]);
        assert_taps(&weights, 1, 1, &[0.125, 0.375, 0.375, 0.125]);
    }

    #[test]
    fn handles_single_sample_and_rejects_empty_axes() {
        let weights = bilinear(1, 5);
        for output in 0..5 {
            assert_taps(&weights, output, 0, &[1.0]);
        }
        for (input, output) in [(0, 5), (5, 0), (0, 0)] {
            for function in GENERAL_FILTERS
                .iter()
                .copied()
                .chain([ResamplingFunction::Box, ResamplingFunction::Area])
            {
                assert!(
                    matches!(
                        u8::make_weights(function, input, output),
                        Err(PicScaleError::ZeroImageDimensions)
                    ),
                    "{function:?} {input}->{output} accepted an empty axis"
                );
            }
        }
    }

    #[test]
    fn a_tap_exactly_on_the_support_boundary_is_dropped() {
        // 9 -> 7 puts output 0 at source 1/7 and stretches Lanczos3's radius to 27/7,
        // so tap 4 lands exactly on the boundary, where the kernel is already zero.
        let weights = u8::make_weights(ResamplingFunction::Lanczos3, 9, 7).unwrap();
        assert_eq!(weights.bounds[0], FilterBounds::new(0, 4));
        assert_eq!(weights.bounds[6], FilterBounds::new(5, 4));
    }

    fn bounds_of(weights: &FilterWeights<f32>) -> Vec<(usize, usize)> {
        weights.bounds.iter().map(|b| (b.start, b.size)).collect()
    }

    // Box and Area keep the legacy pixel-coverage window rather than the strict
    // support every other kernel now uses. `box_weight` is 1 for every tap, so the
    // window *is* the result: narrowing it would change the average instead of
    // dropping a zero weight. These are the windows master produces.
    #[test]
    fn box_and_area_keep_the_legacy_coverage_window() {
        let downscales: [(usize, usize, usize, &[(usize, usize)]); 5] = [
            (4, 3, 5, &[(0, 4), (0, 4), (0, 4)]),
            (7, 3, 9, &[(0, 6), (0, 7), (1, 6)]),
            (7, 5, 6, &[(0, 4), (0, 6), (0, 6), (1, 6), (3, 4)]),
            (5, 2, 10, &[(0, 5), (0, 5)]),
            (9, 4, 9, &[(0, 6), (0, 8), (1, 8), (3, 6)]),
        ];
        // Downscale takes the same window for both, Area only diverging below 1:1.
        for function in [ResamplingFunction::Box, ResamplingFunction::Area] {
            for (in_size, out_size, kernel_size, expected) in downscales {
                let weights = u8::make_weights(function, in_size, out_size).unwrap();
                let case = format!("{function:?} {in_size}->{out_size}");
                assert_eq!(weights.kernel_size, kernel_size, "{case} kernel size");
                assert_eq!(bounds_of(&weights), expected, "{case} window");
                assert_uniform_taps(&weights, &case);
            }
        }

        // Box has no area variant, so it upscales through the same window.
        let weights = u8::make_weights(ResamplingFunction::Box, 3, 4).unwrap();
        assert_eq!(weights.kernel_size, 4);
        assert_eq!(bounds_of(&weights), [(0, 3), (0, 3), (0, 3), (0, 3)]);
        assert_uniform_taps(&weights, "Box 3->4");

        // Area below 1:1 is the separate area kernel, which this window never sees.
        let weights = u8::make_weights(ResamplingFunction::Area, 3, 4).unwrap();
        assert_eq!(weights.kernel_size, 2);
        assert_taps(&weights, 0, 0, &[1.0, 0.0]);
        assert_taps(&weights, 1, 0, &[1.0 / 3.0, 2.0 / 3.0]);
        assert_taps(&weights, 2, 1, &[2.0 / 3.0, 1.0 / 3.0]);
        assert_taps(&weights, 3, 2, &[1.0]);
    }

    // Every tap in the window carries the same share, and the row still sums to one:
    // with equal taps that pins each weight to `1 / size`.
    fn assert_uniform_taps(weights: &FilterWeights<f32>, case: &str) {
        for (row, bound) in weights.bounds.iter().enumerate() {
            let offset = row * weights.aligned_size;
            let taps = &weights.weights[offset..offset + bound.size];
            let first = taps[0];
            for (j, &tap) in taps.iter().enumerate() {
                assert_eq!(tap, first, "{case} row {row} tap {j} is not uniform");
            }
            let sum: f32 = taps.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "{case} row {row} sums to {sum}");
        }
    }

    // Filters going through the general (non-Box, non-Area) window, including
    // windowed and EWA ones and Bilinear at integer downscales.
    static GENERAL_FILTERS: [ResamplingFunction; 12] = [
        ResamplingFunction::Bilinear,
        ResamplingFunction::Cubic,
        ResamplingFunction::CatmullRom,
        ResamplingFunction::Lanczos3,
        ResamplingFunction::Gaussian,
        ResamplingFunction::Spline36,
        ResamplingFunction::Lanczos3Jinc,
        ResamplingFunction::EwaLanczos3,
        ResamplingFunction::Ginseng,
        ResamplingFunction::HaasnSoft,
        ResamplingFunction::MagicKernelSharp2013,
        ResamplingFunction::MagicKernelSharp2021,
    ];

    fn dense_row(weights: &FilterWeights<f32>, row: usize, in_size: usize) -> Vec<f32> {
        let mut dense = vec![0f32; in_size];
        let bound = weights.bounds[row];
        let offset = row * weights.aligned_size;
        dense[bound.start..bound.start + bound.size]
            .copy_from_slice(&weights.weights[offset..offset + bound.size]);
        dense
    }

    #[test]
    fn general_window_is_mirror_symmetric() {
        for function in GENERAL_FILTERS {
            for in_size in 1..40 {
                for out_size in 1..40 {
                    let weights = u8::make_weights(function, in_size, out_size).unwrap();
                    for row in 0..out_size {
                        let forward = dense_row(&weights, row, in_size);
                        let mut mirrored = dense_row(&weights, out_size - 1 - row, in_size);
                        mirrored.reverse();
                        for (k, (a, b)) in forward.iter().zip(&mirrored).enumerate() {
                            assert!(
                                (a - b).abs() < 1e-5,
                                "{function:?} {in_size}->{out_size} row {row} tap {k}: {a} != {b}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn general_window_covers_the_whole_support() {
        for function in GENERAL_FILTERS {
            let filter = function.get_resampling_filter::<f32>();
            for in_size in 1..40 {
                for out_size in 1..40 {
                    // The window before zero taps are trimmed off its ends.
                    let weights =
                        generate_weights::<f32, f64>(function, in_size, out_size, false, true)
                            .unwrap();
                    if function == ResamplingFunction::Bilinear && !in_size.is_multiple_of(out_size)
                    {
                        continue; // exact Bilinear path, tested above
                    }
                    // Whole integers, so the support test below never has to round.
                    assert_eq!(
                        filter.min_kernel_size,
                        filter.min_kernel_size.trunc(),
                        "{function:?} has a fractional min_kernel_size"
                    );
                    let min_kernel_size = filter.min_kernel_size as i64;
                    // `radius * 2 * out_size`, the stretched cutoff cleared of division.
                    let span = if filter.is_resizable_kernel && in_size > out_size {
                        in_size
                    } else {
                        out_size
                    } as i64;
                    let support = 2 * span * min_kernel_size;
                    for (row, bound) in weights.bounds.iter().enumerate() {
                        for k in 0..in_size {
                            // Exact `k - ((row + 0.5) * scale - 0.5)`, in units of
                            // 1 / (2 * out_size).
                            let numerator = (2 * k as i64 + 1) * out_size as i64
                                - (2 * row as i64 + 1) * in_size as i64;
                            let inside = numerator.abs() < support;
                            let taken = (bound.start..bound.start + bound.size).contains(&k);
                            assert_eq!(
                                inside, taken,
                                "{function:?} {in_size}->{out_size} row {row} tap {k}: {bound:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn trimming_drops_only_zero_edge_taps() {
        use ResamplingFunction::*;
        let functions = [
            Bilinear,
            Cubic,
            MitchellNetravalli,
            CatmullRom,
            Hermite,
            BSpline,
            Hann,
            Bicubic,
            Hamming,
            Hanning,
            EwaHanning,
            Blackman,
            Welch,
            Quadric,
            EwaQuadric,
            Gaussian,
            Sphinx,
            Bartlett,
            Robidoux,
            Spline16,
            Spline36,
            Spline64,
            Kaiser,
            BartlettHann,
            Bohman,
            Lanczos2,
            Lanczos3,
            Lanczos6,
            Lanczos3Jinc,
            EwaLanczos3,
            Ginseng,
            HaasnSoft,
            Lagrange2,
            Lagrange3,
            EwaCatmullRom,
            MagicKernelSharp2013,
            MagicKernelSharp2021,
            Box,
            Area,
        ];
        for function in functions {
            for in_size in (1..40).chain([128, 255]) {
                for out_size in (1..40).chain([32, 100]) {
                    let case = format!("{function:?} {in_size}->{out_size}");
                    let full =
                        generate_weights::<f32, f64>(function, in_size, out_size, false, true)
                            .unwrap();
                    let trimmed = u8::make_weights(function, in_size, out_size).unwrap();
                    assert_eq!(trimmed.aligned_size, trimmed.kernel_size, "{case}");
                    assert_eq!(
                        trimmed.weights.len(),
                        out_size * trimmed.kernel_size,
                        "{case}"
                    );
                    // Box, Area and the exact Bilinear path keep their kernel as it is.
                    let untouched = matches!(function, Box | Area)
                        || (function == Bilinear && !in_size.is_multiple_of(out_size));
                    let expected_kernel_size = if untouched {
                        full.kernel_size
                    } else {
                        trimmed.bounds.iter().map(|b| b.size).max().unwrap()
                    };
                    assert_eq!(
                        trimmed.kernel_size, expected_kernel_size,
                        "{case} kernel size"
                    );
                    for row in 0..out_size {
                        // Every source pixel keeps exactly the coefficient it had.
                        assert_eq!(
                            dense_row(&trimmed, row, in_size),
                            dense_row(&full, row, in_size),
                            "{case} row {row}"
                        );
                        let bound = trimmed.bounds[row];
                        let offset = row * trimmed.aligned_size;
                        let taps = &trimmed.weights[offset..offset + bound.size];
                        if taps.iter().any(|&w| w != 0.) && !matches!(function, Box | Area) {
                            assert_ne!(taps[0], 0., "{case} row {row} starts with a zero tap");
                            assert_ne!(taps[taps.len() - 1], 0., "{case} row {row} ends with one");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hermite_drops_its_zero_outer_lobes() {
        // Hermite vanishes past a radius of 1 but is windowed with a radius of 2.
        let full = generate_weights::<f32, f64>(ResamplingFunction::Hermite, 128, 32, false, true)
            .unwrap();
        let trimmed = u8::make_weights(ResamplingFunction::Hermite, 128, 32).unwrap();
        assert_eq!(full.bounds[16], FilterBounds::new(58, 16));
        assert_eq!(trimmed.bounds[16], FilterBounds::new(62, 8));
        assert_eq!(trimmed.kernel_size, 8);
    }

    #[test]
    fn trim_keeps_a_window_without_weight_and_repacks_rows() {
        let mut weights = vec![
            0., 0.25, 0.75, 0., //
            0., 0., 0., 0., //
            1., 0., 0., 0., //
        ];
        let mut bounds = vec![
            FilterBounds::new(4, 4),
            FilterBounds::new(0, 2),
            FilterBounds::new(9, 3),
        ];
        let kernel_size = trim_zero_edge_taps(&mut weights, &mut bounds, 4);
        assert_eq!(kernel_size, 2);
        assert_eq!(
            bounds,
            [
                FilterBounds::new(5, 2),
                FilterBounds::new(0, 2),
                FilterBounds::new(9, 1)
            ]
        );
        assert_eq!(weights, [0.25, 0.75, 0., 0., 1., 0.]);
    }

    #[test]
    fn catmull_rom_2x_upscale_window_is_centered() {
        // Output 9 of 8->16 sits at source 4.25: taps 3..=6, not 2..=5.
        let weights = u8::make_weights(ResamplingFunction::CatmullRom, 8, 16).unwrap();
        assert_eq!(weights.bounds[9], FilterBounds::new(3, 4));
        assert_eq!(weights.bounds[6], FilterBounds::new(1, 4));
    }

    /// Every kernel family, at ratios that repeat with periods from 1 to 13.
    #[test]
    fn replayed_phases_match_direct_generation() {
        use ResamplingFunction::*;
        let functions = [
            Bilinear,
            CatmullRom,
            Hermite,
            BSpline,
            Box,
            Area,
            Gaussian,
            Hann,
            Quadric,
            Lanczos2,
            Lanczos3,
            Lanczos6,
            Lanczos3Jinc,
            EwaLanczos3,
            EwaRobidoux,
            Spline64,
            Kaiser,
        ];
        let sizes = [
            (126, 63),
            (252, 63),
            (63, 252),
            (1920, 1280),
            (1280, 1920),
            (250, 100),
            (100, 250),
            (1300, 1000),
            (1000, 1300),
            (64, 48),
            (21, 7),
            (7, 21),
            (4000, 400),
            (333, 111),
        ];
        let mut replayed_any = false;
        for function in functions {
            for (in_size, out_size) in sizes {
                for trim in [false, true] {
                    let case = format!("{function:?} {in_size}->{out_size} trim={trim}");
                    let direct =
                        generate_weights::<f32, f64>(function, in_size, out_size, trim, false)
                            .unwrap();
                    let replayed =
                        generate_weights::<f32, f64>(function, in_size, out_size, trim, true)
                            .unwrap();
                    assert_eq!(direct.bounds, replayed.bounds, "{case}");
                    assert_eq!(direct.kernel_size, replayed.kernel_size, "{case}");
                    let bits = |w: &FilterWeights<f32>| -> Vec<u32> {
                        w.weights.iter().map(|w| w.to_bits()).collect()
                    };
                    assert_eq!(bits(&direct), bits(&replayed), "{case}");
                    assert!(direct.replayed_phases.is_none(), "{case}");
                    replayed_any |= replayed.replayed_phases.is_some();

                    let wide = generate_weights::<f64, DoubleDouble>(
                        function, in_size, out_size, trim, true,
                    )
                    .unwrap();
                    let wide_direct = generate_weights::<f64, DoubleDouble>(
                        function, in_size, out_size, trim, false,
                    )
                    .unwrap();
                    assert!(
                        wide.weights
                            .iter()
                            .map(|w| w.to_bits())
                            .eq(wide_direct.weights.iter().map(|w| w.to_bits())),
                        "{case} f64"
                    );
                }
            }
        }
        assert!(replayed_any);
    }

    /// The window is every tap strictly inside the support, found here by trying
    /// each source pixel with the rule as it is written for real numbers.
    #[test]
    fn windows_match_an_exhaustive_search() {
        use ResamplingFunction::*;
        let sizes = [
            (1, 1),
            (1, 7),
            (7, 1),
            (2, 3),
            (3, 2),
            (5, 5),
            (16, 4),
            (4, 16),
            (17, 5),
            (5, 17),
            (100, 33),
            (33, 100),
            (64, 96),
            (96, 64),
            (255, 256),
            (256, 255),
            (1000, 3),
            (3, 1000),
            (641, 479),
            (1920, 853),
            (853, 1920),
        ];
        // Radii of 1, 1.5, 2, 3 and 6 pixels, some of which put taps on the boundary.
        for function in [
            Hermite, Quadric, CatmullRom, Lanczos3, Lanczos6, Gaussian, Bilinear,
        ] {
            let filter = function.get_resampling_filter::<f32>();
            for (in_size, out_size) in sizes {
                let weights =
                    generate_weights::<f32, f64>(function, in_size, out_size, false, true).unwrap();
                if function == Bilinear && !in_size.is_multiple_of(out_size) {
                    continue;
                }
                let stretch = if filter.is_resizable_kernel {
                    (in_size as f64 / out_size as f64).max(1.0)
                } else {
                    1.0
                };
                // In units of 1 / (2 * out_size * in_size), where every term is whole.
                let radius = filter.min_kernel_size as f64 * 2.0 * out_size as f64 * stretch;
                let kernel_size = ((2.0 * filter.min_kernel_size as f64 * stretch).ceil() as usize)
                    .min(in_size)
                    .max(1);
                for (i, bound) in weights.bounds.iter().enumerate() {
                    let center = (2 * i as i64 + 1) * in_size as i64 - out_size as i64;
                    let inside: Vec<usize> = (0..in_size)
                        .filter(|&k| {
                            let offset = 2 * (k * out_size) as i64 - center;
                            (offset.abs() as f64) < radius
                        })
                        .collect();
                    let start = inside[0];
                    let size = inside.len().min(kernel_size);
                    assert_eq!(
                        (bound.start, bound.size),
                        (start, size),
                        "{function:?} {in_size}->{out_size} row {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn coprime_sizes_have_no_period() {
        let weights =
            generate_weights::<f32, f64>(ResamplingFunction::Lanczos3, 1920, 853, true, true)
                .unwrap();
        assert!(weights.replayed_phases.is_none());
        let weights =
            generate_weights::<f32, f64>(ResamplingFunction::Lanczos3, 1920, 1280, true, true)
                .unwrap();
        let (period, replayed) = weights.replayed_phases.unwrap();
        assert_eq!(period, 2);
        // Only windows clipped by the image edges are computed after the first two.
        let computed = replayed.iter().filter(|&&copied| !copied).count();
        assert!((2..=12).contains(&computed), "{computed} kernels computed");
    }

    // Every unit of a fine grid lies in one source pixel and one output pixel, so
    // counting the units of each pair gives the shares without the formula under test.
    #[test]
    fn exact_area_weights_are_the_covered_shares() {
        let sizes = [
            (32, 8),
            (32, 10),
            (30, 10),
            (28, 8),
            (7, 3),
            (9, 4),
            (5, 5),
            (3, 4),
            (1, 1),
            (4928, 1232),
            (3279, 818),
        ];
        for (in_size, out_size) in sizes {
            let case = format!("{in_size}->{out_size}");
            let weights: FilterWeights<f32> = u8::make_area_weights(in_size, out_size).unwrap();
            assert_eq!(weights.bounds.len(), out_size, "{case}");
            let mut units = vec![0u32; weights.kernel_size];
            for (output, bound) in weights.bounds.iter().enumerate() {
                let first = output * in_size;
                assert_eq!(bound.start, first / out_size, "{case} row {output} start");
                units.fill(0);
                for unit in first..first + in_size {
                    units[unit / out_size - bound.start] += 1;
                }
                let size = units.iter().take_while(|&&count| count != 0).count();
                assert_eq!(bound.size, size, "{case} row {output} size");
                let row = &weights.weights[output * weights.aligned_size..][..weights.kernel_size];
                for (tap, (&weight, &count)) in row.iter().zip(&units).enumerate() {
                    let expected = count as f32 / in_size as f32;
                    assert!(
                        (weight - expected).abs() < 1e-6,
                        "{case} row {output} tap {tap}: {weight} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn exact_area_weights_take_whole_blocks_and_split_shared_pixels() {
        let weights: FilterWeights<f32> = u8::make_area_weights(32, 8).unwrap();
        assert_eq!(weights.kernel_size, 4);
        assert_taps(&weights, 0, 0, &[0.25; 4]);
        assert_taps(&weights, 1, 4, &[0.25; 4]);
        assert_taps(&weights, 7, 28, &[0.25; 4]);

        let weights: FilterWeights<f64> = f32::make_area_weights(7, 3).unwrap();
        assert_eq!(weights.kernel_size, 4);
        let rows: [(usize, [f64; 3]); 3] = [
            (0, [3.0, 3.0, 1.0]),
            (2, [2.0, 3.0, 2.0]),
            (4, [1.0, 3.0, 3.0]),
        ];
        for (output, (start, sevenths)) in rows.into_iter().enumerate() {
            assert_eq!(weights.bounds[output], FilterBounds::new(start, 3));
            for (tap, share) in sevenths.into_iter().enumerate() {
                let weight = weights.weights[output * weights.aligned_size + tap];
                assert!(
                    (weight - share / 7.0).abs() < 1e-15,
                    "row {output} tap {tap}"
                );
            }
        }
    }
}
