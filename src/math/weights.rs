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
use crate::math::gaussian::Exponential;
use crate::math::kaiser::BesselI0;
use crate::math::sinc::{Sinc, Trigonometry};
use crate::math::{ConstPI, ConstSqrt2, Jinc};
use crate::validation::try_vec;
use crate::{PicScaleError, ResamplingFunction};
use num_traits::{AsPrimitive, Float, MulAdd, Signed};
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub};

pub(crate) trait WeightsGenerator<R> {
    fn make_weights(
        function: ResamplingFunction,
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
        generate_weights::<f32, f64>(function, in_size, out_size)
    }
}

impl WeightsGenerator<f32> for u16 {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, in_size, out_size)
    }
}

impl WeightsGenerator<f32> for i16 {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, in_size, out_size)
    }
}

impl WeightsGenerator<f32> for f32 {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, in_size, out_size)
    }
}

impl WeightsGenerator<f64> for f32 {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f64>, PicScaleError> {
        generate_weights::<f64, DoubleDouble>(function, in_size, out_size)
    }
}

use crate::math::dd::DoubleDouble;
#[cfg(feature = "nightly_f16")]
use core::f16;

#[cfg(feature = "nightly_f16")]
impl WeightsGenerator<f32> for f16 {
    fn make_weights(
        function: ResamplingFunction,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, in_size, out_size)
    }
}

fn generate_bilinear_weights<T>(
    in_size: usize,
    out_size: usize,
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
    let kernels = bounds.iter_mut().zip(weights.chunks_exact_mut(kernel_size));

    if in_size < out_size {
        let last = in_size - 1;
        for (i, (bound, kernel)) in kernels.enumerate() {
            let center = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, last as f64);
            let left = center.floor() as usize;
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
        let mut center = (in_size - out_size) as u128;
        for (bound, kernel) in kernels {
            let start = center
                .checked_sub(support)
                .map_or(0, |lower| lower / denominator + 1) as usize;
            let end = (center + support)
                .div_ceil(denominator)
                .min(in_size as u128) as usize;
            let size = end - start;
            *bound = FilterBounds::new(start, size);
            let values = (start..end)
                .map(|sample| (support - center.abs_diff(sample as u128 * denominator)) as f64);
            let inverse_sum = values.clone().sum::<f64>().recip();
            for (weight, value) in kernel[..size].iter_mut().zip(values) {
                *weight = (value * inverse_sum).as_();
            }
            center += support;
        }
    }

    Ok(FilterWeights::new(
        weights,
        kernel_size,
        kernel_size,
        out_size,
        scale.max(1.0) as i32,
        bounds,
    ))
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
) -> Result<FilterWeights<T>, PicScaleError>
where
    T: Copy
        + Neg
        + Signed
        + Float
        + 'static
        + ConstPI
        + MulAssign<T>
        + AddAssign<T>
        + AsPrimitive<f64>
        + AsPrimitive<usize>
        + Jinc<T>
        + ConstSqrt2
        + Default
        + AsPrimitive<i32>
        + Trigonometry
        + Exponential
        + Sinc
        + BesselI0
        + MulAdd<Output = T>
        + AsPrimitive<W>,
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
            return generate_bilinear_weights(in_size, out_size);
        }
    }
    let resampling_filter = function.get_resampling_filter();
    let scale = in_size.as_() / out_size.as_();
    let is_resizable_kernel = resampling_filter.is_resizable_kernel;
    let filter_scale_cutoff = match is_resizable_kernel {
        true => scale.max(1f32.as_()),
        false => 1f32.as_(),
    };
    let filter_base_size: T = (resampling_filter.min_kernel_size as f64 * 2f64).as_();
    let resampling_function = resampling_filter.kernel;

    let is_area = resampling_filter.is_area && scale < 1.as_();

    let mut bounds: Vec<FilterBounds> = try_vec![FilterBounds::new(0, 0); out_size];

    if !is_area {
        let window_func = resampling_filter.window;
        let is_integer_multiple = in_size.is_multiple_of(out_size);
        let exact_radius = if !is_integer_multiple
            && window_func.is_none()
            && resampling_filter.min_kernel_size >= 1.0
            && (resampling_filter.min_kernel_size as i128) as f32
                == resampling_filter.min_kernel_size
        {
            Some(resampling_filter.min_kernel_size as i128)
        } else {
            None
        };
        let scale_f64 = in_size as f64 / out_size as f64;
        let cutoff_f64 = if is_resizable_kernel {
            scale_f64.max(1.0)
        } else {
            1.0
        };
        let blur_max = window_func.map_or(1.0, |w| (w.blur as f64).max(1.0));
        let true_radius_f64 = resampling_filter.min_kernel_size as f64 * cutoff_f64 * blur_max;

        let (kernel_size, filter_radius, rational_support): (usize, T, Option<(i128, i128)>) =
            if is_integer_multiple {
                let base_size: usize = (filter_base_size * filter_scale_cutoff).round().as_();
                (base_size, base_size.as_() / 2.as_(), None)
            } else if let Some(r0) = exact_radius {
                // Express centers and support radius in units of 1 / (2 * out_size) so fractional
                // ratios keep every tap strictly inside (center - radius, center + radius).
                let denom = 2i128
                    .checked_mul(out_size as i128)
                    .ok_or(PicScaleError::DestinationImageIsTooLarge)?;
                let (support, ks) = if is_resizable_kernel && in_size > out_size {
                    let support = 2i128
                        .checked_mul(r0)
                        .and_then(|v| v.checked_mul(in_size as i128))
                        .ok_or(PicScaleError::DestinationImageIsTooLarge)?;
                    let ks = usize::try_from((support as u128).div_ceil(out_size as u128))
                        .map_err(|_| PicScaleError::DestinationImageIsTooLarge)?;
                    (support, ks)
                } else {
                    let support = 2i128
                        .checked_mul(r0)
                        .and_then(|v| v.checked_mul(out_size as i128))
                        .ok_or(PicScaleError::DestinationImageIsTooLarge)?;
                    let ks = usize::try_from(2 * r0)
                        .map_err(|_| PicScaleError::DestinationImageIsTooLarge)?;
                    (support, ks)
                };
                (ks, true_radius_f64.ceil().as_(), Some((denom, support)))
            } else {
                let ks = usize::try_from((2.0 * true_radius_f64).ceil() as u64 + 1)
                    .map_err(|_| PicScaleError::DestinationImageIsTooLarge)?;
                (ks, true_radius_f64.ceil().as_(), None)
            };

        let weight_count = kernel_size
            .checked_mul(out_size)
            .ok_or(PicScaleError::DestinationImageIsTooLarge)?;
        let ones_t: T = 1f32.as_();
        let filter_scale = ones_t / filter_scale_cutoff;
        let mut weights: Vec<T> = try_vec![T::default(); weight_count];
        let mut local_filters = try_vec![T::default(); kernel_size];
        let mut filter_position = 0usize;
        // At these integral scales, all tap coordinates and centers are exactly
        // representable, including half-integer centers in the f32 generator.
        let replay_phase = kernel_size >= 8 && in_size <= (1 << 22) && is_integer_multiple;
        let mut previous_phase = None;
        let mut repeated_phase: Option<std::ops::Range<usize>> = None;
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
            let center_x = ((i.as_() + 0.5.as_()) * scale).min(in_size.as_());
            let mut weights_sum: W = 0f32.as_();
            let mut local_filter_iteration = 0usize;

            let (start, end): (usize, usize) = if is_integer_multiple {
                let start: usize = (center_x - filter_radius).floor().max(0f32.as_()).as_();
                let end: usize = (center_x + filter_radius)
                    .ceil()
                    .min(start.as_() + kernel_size.as_())
                    .min(in_size.as_())
                    .as_();
                (start, end)
            } else if let Some((denom, support)) = rational_support {
                let center_num = (2 * i as i128 + 1) * in_size as i128 - out_size as i128;
                let lower = center_num - support;
                let start = if lower < 0 {
                    0
                } else {
                    (lower / denom + 1) as usize
                };
                let upper = center_num + support;
                let end = ((upper + denom - 1) / denom).min(in_size as i128) as usize;
                (start, end)
            } else {
                let center_f64 = (i as f64 + 0.5) * scale_f64 - 0.5;
                let start = ((center_f64 - true_radius_f64).floor() as isize + 1).max(0) as usize;
                let end = ((center_f64 + true_radius_f64).ceil() as usize)
                    .min(start + kernel_size)
                    .min(in_size);
                (start, end)
            };

            let center = center_x - 0.5.as_();
            let size = end - start;
            *bound = FilterBounds::new(start, size);

            if replay_phase {
                let phase = (start.as_() - center, size);
                if previous_phase == Some(phase) {
                    weights.copy_within(
                        filter_position - kernel_size..filter_position,
                        filter_position,
                    );
                    filter_position += kernel_size;

                    match &mut repeated_phase {
                        Some(span) if span.end == i => span.end += 1,
                        None => repeated_phase = Some(i - 1..i + 1),
                        _ => {}
                    }
                    continue;
                }
                previous_phase = Some(phase);
            }

            for (k, filter) in (start..end).zip(local_filters.iter_mut()) {
                let dx = k.as_() - center;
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
                    let tap_pos: T = (start + j).as_();
                    let dx = (tap_pos - center).abs();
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

        let mut filter_weights = FilterWeights::<T>::new(
            weights,
            kernel_size,
            kernel_size,
            out_size,
            filter_radius.as_(),
            bounds,
        );
        filter_weights.repeated_phase = repeated_phase;
        Ok(filter_weights)
    } else {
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
    fn bilinear_handles_single_sample_and_rejects_empty_axes() {
        let weights = bilinear(1, 5);
        for output in 0..5 {
            assert_taps(&weights, output, 0, &[1.0]);
        }
        for (input, output) in [(0, 5), (5, 0)] {
            assert!(matches!(
                u8::make_weights(ResamplingFunction::Bilinear, input, output),
                Err(PicScaleError::ZeroImageDimensions)
            ));
            assert!(matches!(
                u8::make_weights(ResamplingFunction::Lanczos3, input, output),
                Err(PicScaleError::ZeroImageDimensions)
            ));
        }
    }

    #[test]
    fn lanczos3_fractional_downscale_and_upscale_keep_all_nonzero_taps() {
        use crate::{
            ImageSize, ImageStore, ImageStoreMut, Scaler, ThreadingPolicy, WorkloadStrategy,
        };

        let w15_10 = u16::make_weights(ResamplingFunction::Lanczos3, 15, 10).unwrap();
        assert_eq!(w15_10.kernel_size, 9);
        assert_eq!(w15_10.bounds[5], FilterBounds::new(4, 9));
        let tap12 = w15_10.weights[5 * w15_10.aligned_size + 8];
        assert!((tap12 - 0.002198175).abs() < 1e-5, "tap 12 weight {tap12}");

        let w14_10 = u16::make_weights(ResamplingFunction::Lanczos3, 14, 10).unwrap();
        assert_eq!(w14_10.kernel_size, 9);
        assert_eq!(w14_10.bounds[3], FilterBounds::new(1, 8));
        let tap8 = w14_10.weights[3 * w14_10.aligned_size + 7];
        assert!((tap8 - 0.013915003).abs() < 1e-5, "tap 8 weight {tap8}");

        let w10_15 = u16::make_weights(ResamplingFunction::Lanczos3, 10, 15).unwrap();
        assert_eq!(w10_15.kernel_size, 6);
        assert_eq!(w10_15.bounds[5], FilterBounds::new(1, 6));
        let tap6 = w10_15.weights[5 * w10_15.aligned_size + 5];
        assert!((tap6 - 0.003292734).abs() < 1e-5, "tap 6 weight {tap6}");

        let mut scaler = Scaler::new(ResamplingFunction::Lanczos3);
        scaler.set_workload_strategy(WorkloadStrategy::PreferQuality);
        scaler.set_threading_policy(ThreadingPolicy::Single);

        // 15 -> 10 horizontal 10-bit impulse at source[12] = 1023 -> destination[5] == 2.
        let mut src_15 = vec![0u16; 15];
        src_15[12] = 1023;
        let plan_h = scaler
            .plan_planar_resampling16(ImageSize::new(15, 1), ImageSize::new(10, 1), 10)
            .unwrap();
        let src_store = ImageStore::<u16, 1>::from_slice(&src_15, 15, 1).unwrap();
        let mut dst_store = ImageStoreMut::<u16, 1>::alloc_with_depth(10, 1, 10);
        plan_h.resample(&src_store, &mut dst_store).unwrap();
        assert_eq!(dst_store.as_bytes()[5], 2);

        // 15 -> 10 vertical 10-bit impulse at source[12] = 1023 -> destination[5] == 2.
        let plan_v = scaler
            .plan_planar_resampling16(ImageSize::new(1, 15), ImageSize::new(1, 10), 10)
            .unwrap();
        let src_store_v = ImageStore::<u16, 1>::from_slice(&src_15, 1, 15).unwrap();
        let mut dst_store_v = ImageStoreMut::<u16, 1>::alloc_with_depth(1, 10, 10);
        plan_v.resample(&src_store_v, &mut dst_store_v).unwrap();
        assert_eq!(dst_store_v.as_bytes()[5], 2);

        // 14 -> 10 horizontal 10-bit impulse at source[8] = 1023 -> destination[3] == 14.
        let mut src_14 = vec![0u16; 14];
        src_14[8] = 1023;
        let plan_14 = scaler
            .plan_planar_resampling16(ImageSize::new(14, 1), ImageSize::new(10, 1), 10)
            .unwrap();
        let src_store_14 = ImageStore::<u16, 1>::from_slice(&src_14, 14, 1).unwrap();
        let mut dst_store_14 = ImageStoreMut::<u16, 1>::alloc_with_depth(10, 1, 10);
        plan_14.resample(&src_store_14, &mut dst_store_14).unwrap();
        assert_eq!(dst_store_14.as_bytes()[3], 14);

        // 10 -> 15 upscale 10-bit impulse at source[6] = 1023 -> destination[5] == 3.
        let mut src_10 = vec![0u16; 10];
        src_10[6] = 1023;
        let plan_up = scaler
            .plan_planar_resampling16(ImageSize::new(10, 1), ImageSize::new(15, 1), 10)
            .unwrap();
        let src_store_10 = ImageStore::<u16, 1>::from_slice(&src_10, 10, 1).unwrap();
        let mut dst_store_up = ImageStoreMut::<u16, 1>::alloc_with_depth(15, 1, 10);
        plan_up.resample(&src_store_10, &mut dst_store_up).unwrap();
        assert_eq!(dst_store_up.as_bytes()[5], 3);
    }

    #[test]
    fn fractional_support_bounds_never_omit_interior_taps() {
        for (function, r0) in [
            (ResamplingFunction::Lanczos3, 3.0f64),
            (ResamplingFunction::MitchellNetravalli, 2.0f64),
        ] {
            for in_size in 1..=24usize {
                for out_size in 1..=24usize {
                    let weights = u8::make_weights(function, in_size, out_size).unwrap();
                    let scale = in_size as f64 / out_size as f64;
                    let radius = r0 * scale.max(1.0);
                    for (i, bound) in weights.bounds.iter().enumerate() {
                        assert!(bound.size > 0 && bound.start + bound.size <= in_size);
                        assert!(bound.size <= weights.kernel_size);
                        let center = (i as f64 + 0.5) * scale - 0.5;
                        for k in 0..in_size {
                            if ((k as f64) - center).abs() < radius - 1e-6 {
                                assert!(
                                    k >= bound.start && k < bound.start + bound.size,
                                    "{function:?} {in_size}->{out_size} i={i}: omitted tap {k} from {bound:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
