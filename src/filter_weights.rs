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
use num_traits::{AsPrimitive, Bounded};
use std::ops::Range;

#[derive(Debug, Clone)]
pub(crate) struct FilterWeights<T> {
    pub weights: Vec<T>,
    pub bounds: Vec<FilterBounds>,
    pub kernel_size: usize,
    pub aligned_size: usize,
    pub distinct_elements: usize,
    pub coeffs_size: i32,
    /// Hermite has zero outer lobes. Floating-point kernels must keep their SIMD reduction order.
    pub(crate) trim_fixed_point: bool,
    /// Output indices whose normalized weights and tap counts are identical.
    pub(crate) repeated_phase: Option<Range<usize>>,
}

#[derive(Debug, Copy, Clone, Ord, PartialOrd, Eq, PartialEq)]
pub(crate) struct FilterBounds {
    pub start: usize,
    pub size: usize,
}

impl FilterBounds {
    pub(crate) fn new(start: usize, size: usize) -> FilterBounds {
        FilterBounds { start, size }
    }
}

impl<T> FilterWeights<T> {
    /// A normalized one-tap filter needs an exact unit coefficient, which does
    /// not fit in signed Q7 or Q15. Dispatch can select a wider coefficient type.
    #[allow(dead_code)]
    pub(crate) fn has_single_tap(&self) -> bool {
        self.bounds.iter().any(|bounds| bounds.size == 1)
    }

    pub(crate) fn new(
        slice_ref: Vec<T>,
        kernel_size: usize,
        aligned_size: usize,
        distinct_elements: usize,
        coeffs_size: i32,
        bounds: Vec<FilterBounds>,
    ) -> FilterWeights<T> {
        FilterWeights::<T> {
            weights: slice_ref,
            bounds,
            kernel_size,
            aligned_size,
            distinct_elements,
            coeffs_size,
            repeated_phase: None,
            trim_fixed_point: false,
        }
    }
}

/// Quantizes one kernel into fixed point, keeping the tap sum at exactly `precision_scale`.
fn quantize_kernel(
    weights: &[f32],
    taps: usize,
    precision_scale: f64,
    lower_bound: f64,
    upper_bound: f64,
    scratch: &mut [f64],
    order: &mut Vec<usize>,
) {
    let mut sum = 0f64;
    for (i, (&weight, dst)) in weights.iter().zip(scratch.iter_mut()).enumerate() {
        let q = (weight as f64 * precision_scale)
            .round()
            .min(upper_bound)
            .max(lower_bound);
        *dst = q;
        if i < taps {
            sum += q;
        }
    }

    let mut residual = precision_scale - sum;
    if residual == 0. || taps == 0 {
        return;
    }

    order.clear();
    order.extend(0..taps);
    order.sort_unstable_by(|&a, &b| {
        scratch[b]
            .abs()
            .partial_cmp(&scratch[a].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    for &i in order.iter() {
        let delta = if residual > 0. {
            residual.min(upper_bound - scratch[i])
        } else {
            residual.max(lower_bound - scratch[i])
        };
        scratch[i] += delta;
        residual -= delta;
        if residual == 0. {
            break;
        }
    }
}

impl FilterWeights<f32> {
    pub(crate) fn numerical_approximation_i16<const PRECISION: i32>(
        &self,
        alignment: usize,
    ) -> FilterWeights<i16> {
        self.numerical_approximation::<i16, PRECISION>(alignment)
    }

    pub(crate) fn numerical_approximation<
        J: Clone + Default + Copy + 'static + Bounded + AsPrimitive<f64>,
        const PRECISION: i32,
    >(
        &self,
        alignment: usize,
    ) -> FilterWeights<J>
    where
        f64: AsPrimitive<J>,
    {
        let align = if alignment != 0 {
            (self.kernel_size.div_ceil(alignment)) * alignment
        } else {
            self.kernel_size
        };
        let precision_scale: f64 = (1i64 << PRECISION) as f64;

        let mut output_kernel = vec![J::default(); self.distinct_elements * align];

        let lower_bound = J::min_value().as_();
        let upper_bound = J::max_value().as_();

        let mut scratch = vec![0f64; self.kernel_size];
        let mut order: Vec<usize> = Vec::with_capacity(self.kernel_size);

        let mut rows = self
            .weights
            .chunks_exact(self.kernel_size)
            .zip(output_kernel.chunks_exact_mut(align))
            .zip(self.bounds.iter());
        let mut convert = |chunk: &[f32], kernel_chunk: &mut [J], bounds: &FilterBounds| {
            quantize_kernel(
                chunk,
                bounds.size.min(self.kernel_size),
                precision_scale,
                lower_bound,
                upper_bound,
                &mut scratch,
                &mut order,
            );
            for (kernel, &value) in kernel_chunk.iter_mut().zip(scratch.iter()) {
                *kernel = value.as_();
            }
        };

        if let Some(phase) = &self.repeated_phase {
            for ((chunk, kernel_chunk), bounds) in rows.by_ref().take(phase.start) {
                convert(chunk, kernel_chunk, bounds);
            }
            let ((chunk, reference), bounds) = rows
                .next()
                .expect("Repeated phase must have a first kernel");
            convert(chunk, reference, bounds);
            for ((_, kernel_chunk), _) in rows.by_ref().take(phase.len() - 1) {
                kernel_chunk.copy_from_slice(reference);
            }
        }
        for ((chunk, kernel_chunk), bounds) in rows {
            convert(chunk, kernel_chunk, bounds);
        }

        let mut bounds = self.bounds.clone();
        let mut kernel_size = self.kernel_size;
        let mut stride = align;
        if self.trim_fixed_point && std::any::TypeId::of::<J>() == std::any::TypeId::of::<i16>() {
            // The residual correction can make an initially zero tap nonzero.
            for (bound, row) in bounds.iter_mut().zip(output_kernel.chunks_exact(align)) {
                // Rounded source endpoints can span more taps than the generated kernel.
                let taps = &row[..bound.size.min(self.kernel_size)];
                let first = taps.iter().position(|w| w.as_() != 0.).unwrap_or(0);
                let end = taps
                    .iter()
                    .rposition(|w| w.as_() != 0.)
                    .map_or(taps.len(), |i| i + 1);
                bound.start += first;
                bound.size = end - first;
            }
            kernel_size = bounds
                .iter()
                .map(|b| b.size)
                .max()
                .unwrap_or(self.kernel_size);
            let alignment = alignment.max(1);
            stride = kernel_size.div_ceil(alignment) * alignment;
            for (i, bound) in bounds.iter().enumerate() {
                let start = i * align + (bound.start - self.bounds[i].start);
                output_kernel.copy_within(start..start + bound.size, i * stride);
                output_kernel[i * stride + bound.size..(i + 1) * stride].fill(J::default());
            }
            output_kernel.truncate(bounds.len() * stride);
            output_kernel.shrink_to_fit();
        }

        FilterWeights::new(
            output_kernel,
            kernel_size,
            stride,
            self.distinct_elements,
            self.coeffs_size,
            bounds,
        )
    }

    #[allow(dead_code)]
    pub(crate) fn numerical_approximation_q0_7(&self, alignment: usize) -> FilterWeights<i8> {
        self.numerical_approximation::<i8, 7>(alignment)
    }
}

pub(crate) trait WeightsConverter<V> {
    fn prepare_weights(&self, weights: &FilterWeights<f32>) -> FilterWeights<V>;
}

#[derive(Default)]
pub(crate) struct DefaultWeightsConverter {}

impl<V: Default + Copy + 'static + Clone + Bounded + AsPrimitive<f64>> WeightsConverter<V>
    for DefaultWeightsConverter
where
    f64: AsPrimitive<V>,
{
    fn prepare_weights(&self, weights: &FilterWeights<f32>) -> FilterWeights<V> {
        use crate::support::PRECISION;
        weights.numerical_approximation::<V, PRECISION>(0)
    }
}

#[derive(Default)]
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
#[cfg(feature = "nightly_f16")]
pub(crate) struct WeightFloat16Converter {}

#[cfg(feature = "nightly_f16")]
#[allow(unused)]
use core::f16;

#[cfg(feature = "nightly_f16")]
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
impl WeightsConverter<f16> for WeightFloat16Converter {
    fn prepare_weights(&self, weights: &FilterWeights<f32>) -> FilterWeights<f16> {
        use crate::neon::convert_weights_to_f16_fhm;
        let converted_weights = convert_weights_to_f16_fhm(&weights.weights);

        let new_bounds = weights.bounds.to_vec();

        FilterWeights::new(
            converted_weights,
            weights.kernel_size,
            weights.kernel_size,
            weights.distinct_elements,
            weights.coeffs_size,
            new_bounds,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::ResamplingFunction;
    use crate::math::WeightsGenerator;

    #[test]
    fn trim_uses_only_generated_taps_when_bounds_round_up() {
        use super::{FilterBounds, FilterWeights};
        let mut filter = FilterWeights::new(
            vec![0., 0.5, 0.5, 0.],
            4,
            4,
            1,
            0,
            vec![FilterBounds::new(7, 5)],
        );
        filter.trim_fixed_point = true;
        let actual = filter.numerical_approximation_i16::<15>(0);
        assert_eq!(actual.bounds, [FilterBounds::new(8, 2)]);
        assert_eq!(actual.weights, [16384, 16384]);
    }

    #[test]
    fn trimmed_hermite_keeps_quantized_coefficients_at_each_source_pixel() {
        for src in 1..=17 {
            for dst in 1..=17 {
                let mut filter = <u8 as WeightsGenerator<f32>>::make_weights(
                    ResamplingFunction::Hermite,
                    src,
                    dst,
                )
                .unwrap();
                for alignment in [0, 8] {
                    filter.trim_fixed_point = true;
                    let actual = filter.numerical_approximation_i16::<15>(alignment);
                    filter.trim_fixed_point = false;
                    let reference = filter.numerical_approximation_i16::<15>(alignment);
                    for y in 0..dst {
                        let coeff = |f: &super::FilterWeights<i16>, x| {
                            let b = f.bounds[y];
                            if (b.start..b.start + b.size).contains(&x) {
                                f.weights[y * f.aligned_size + (x - b.start)]
                            } else {
                                0
                            }
                        };
                        for x in 0..src {
                            assert_eq!(
                                coeff(&actual, x),
                                coeff(&reference, x),
                                "{src} -> {dst}, destination {y}, source {x}"
                            );
                        }
                        if (src, dst, y) == (6, 4, 1) {
                            assert!(coeff(&actual, 3) > 0);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn convolution_matches_untrimmed_weights() {
        use crate::convolution::{
            ConvolutionOptions, HorizontalFilterPass, VerticalConvolutionPass,
        };
        use crate::{ImageStore, ImageStoreMut, ThreadingPolicy};
        use std::fmt::Debug;

        fn check<T: Copy + Debug + Default + WeightsGenerator<f32>, const N: usize>(
            depth: usize,
            pixel: impl Fn(usize) -> T,
            bits: impl Fn(T) -> u32,
        ) where
            for<'a> ImageStore<'a, T, N>:
                HorizontalFilterPass<T, f32, N> + VerticalConvolutionPass<T, f32, N>,
        {
            for n in 1..=17 {
                for m in 1..=17 {
                    for function in [
                        ResamplingFunction::Hermite,
                        ResamplingFunction::Lanczos3,
                        ResamplingFunction::Bilinear,
                    ] {
                        let weights = T::make_weights(function, n, m).unwrap();
                        let mut reference = weights.clone();
                        reference.trim_fixed_point = false;
                        for horizontal in [true, false] {
                            let (w, h, dw, dh) = if horizontal {
                                (n, 5, m, 5)
                            } else {
                                (5, n, 5, m)
                            };
                            let data = (0..w * h * N).map(&pixel).collect::<Vec<_>>();
                            let source = ImageStore::<T, N>::from_slice(&data, w, h).unwrap();
                            let run = |weights| {
                                let mut dest =
                                    ImageStoreMut::<T, N>::alloc_with_depth(dw, dh, depth);
                                let options = ConvolutionOptions {
                                    bit_depth: depth,
                                    workload_strategy: Default::default(),
                                    src_size: source.size(),
                                    dst_size: dest.size(),
                                };
                                if horizontal {
                                    ImageStore::horizontal_plan(
                                        weights,
                                        ThreadingPolicy::Single,
                                        options,
                                    )
                                    .filter(&source, &mut dest);
                                } else {
                                    ImageStore::vertical_plan(
                                        weights,
                                        ThreadingPolicy::Single,
                                        options,
                                    )
                                    .filter(&source, &mut dest);
                                }
                                dest.buffer
                                    .borrow()
                                    .iter()
                                    .copied()
                                    .map(&bits)
                                    .collect::<Vec<_>>()
                            };
                            assert_eq!(
                                run(weights.clone()),
                                run(reference.clone()),
                                "{function:?} {w}x{h} -> {dw}x{dh}, {N} channels, {depth} bits"
                            );
                        }
                    }
                }
            }
        }

        macro_rules! channels {
            ($n:literal) => {{
                check::<u8, $n>(8, |i| (97 * i + 173) as u8, u32::from);
                check::<u16, $n>(10, |i| ((613 * i + 73) % 1024) as u16, u32::from);
                check::<f32, $n>(32, |i| ((6841 * i + 123) % 251) as f32 / 251., f32::to_bits);
            }};
        }
        channels!(1);
        channels!(2);
        channels!(3);
        channels!(4);
    }

    #[test]
    fn hermite_halves_interior_fixed_point_support() {
        let filter =
            <u8 as WeightsGenerator<f32>>::make_weights(ResamplingFunction::Hermite, 128, 32)
                .unwrap();
        let actual = filter.numerical_approximation_i16::<15>(0);
        assert_eq!(filter.bounds[16].size, 16);
        assert_eq!(actual.bounds[16].size, 8);
        assert_eq!(actual.aligned_size, 8);
        assert_eq!(actual.weights.len(), 32 * 8);
    }

    #[test]
    fn repeated_lanczos_phase_matches_per_kernel_quantization() {
        for (source_size, destination_size) in [(126, 63), (252, 63)] {
            let filter = <u8 as WeightsGenerator<f32>>::make_weights(
                ResamplingFunction::Lanczos3,
                source_size,
                destination_size,
            )
            .unwrap();
            let phase = filter.repeated_phase.clone().unwrap();
            assert!(phase.start > 0 && phase.end < destination_size);

            let mut reference = filter.clone();
            reference.repeated_phase = None;
            for alignment in [0, 16] {
                let expected = reference.numerical_approximation_i16::<15>(alignment);
                let actual = filter.numerical_approximation_i16::<15>(alignment);
                assert_eq!(expected.weights, actual.weights);
                assert_eq!(expected.bounds, actual.bounds);
                assert_eq!(
                    reference.numerical_approximation_q0_7(alignment).weights,
                    filter.numerical_approximation_q0_7(alignment).weights
                );
            }
        }
    }

    #[test]
    fn fractional_lanczos_scale_has_no_repeated_phase() {
        let filter =
            <u8 as WeightsGenerator<f32>>::make_weights(ResamplingFunction::Lanczos3, 125, 63)
                .unwrap();
        assert!(filter.repeated_phase.is_none());
    }
}
