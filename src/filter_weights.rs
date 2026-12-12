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

#[derive(Debug, Clone)]
pub(crate) struct FilterWeights<T> {
    pub weights: Vec<T>,
    pub bounds: Vec<FilterBounds>,
    pub kernel_size: usize,
    pub aligned_size: usize,
    pub distinct_elements: usize,
    pub coeffs_size: i32,
    /// The distance in output indices at which weights repeat, with a flag for
    /// every index whose kernel is a copy of the one that far before it. Windows
    /// clipped by an image edge are not copies.
    pub(crate) replayed_phases: Option<(usize, Vec<bool>)>,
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
            replayed_phases: None,
        }
    }
}

/// Rounds half away from zero.
///
/// `round` is a library call on baseline x86. The scaled weight is a product of an
/// f32 and a power of two, so it is exact and far inside the range of i64, and
/// adding a half before truncating gives the same result.
#[inline(always)]
fn round_scaled_weight(scaled: f64) -> f64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        (scaled + 0.5f64.copysign(scaled)) as i64 as f64
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        scaled.round()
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
        let rounded = round_scaled_weight(weight as f64 * precision_scale);
        let q = rounded.min(upper_bound).max(lower_bound);
        *dst = q;
        if i < taps {
            sum += q;
        }
    }

    let mut residual = precision_scale - sum;
    if residual == 0. || taps == 0 {
        return;
    }

    // The whole residual nearly always fits the largest tap. When that tap is the
    // only one of its magnitude the ordering below would pick it first as well.
    let quantized = &mut scratch[..taps];
    let largest = quantized.iter().fold(0f64, |max, q| max.max(q.abs()));
    let mut holders = quantized.iter_mut().filter(|q| q.abs() == largest);
    if let (Some(tap), None) = (holders.next(), holders.next()) {
        let adjusted = *tap + residual;
        if (lower_bound..=upper_bound).contains(&adjusted) {
            *tap = adjusted;
            return;
        }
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

        // Equal kernels quantize to the same taps.
        let (period, replayed) = match &self.replayed_phases {
            Some((period, replayed)) => (*period, replayed.as_slice()),
            None => (0, [].as_slice()),
        };
        for (index, (chunk, bounds)) in self
            .weights
            .chunks_exact(self.kernel_size)
            .zip(self.bounds.iter())
            .enumerate()
        {
            let (done, rest) = output_kernel.split_at_mut(index * align);
            let kernel_chunk = &mut rest[..align];
            if replayed.get(index) == Some(&true) {
                kernel_chunk.copy_from_slice(&done[(index - period) * align..][..align]);
                continue;
            }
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
        }

        let mut new_bounds = vec![FilterBounds::new(0, 0); self.bounds.len()];

        for (dst, src) in new_bounds.iter_mut().zip(self.bounds.iter()) {
            *dst = *src;
        }

        FilterWeights::new(
            output_kernel,
            self.kernel_size,
            align,
            self.distinct_elements,
            self.coeffs_size,
            new_bounds,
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
    use super::*;
    use crate::ResamplingFunction;
    use crate::math::WeightsGenerator;

    /// The quantizer as it was before the largest tap took the residual directly.
    fn quantize_kernel_by_sorting(
        weights: &[f32],
        taps: usize,
        precision_scale: f64,
        lower_bound: f64,
        upper_bound: f64,
    ) -> Vec<f64> {
        let mut scratch: Vec<f64> = weights
            .iter()
            // `clamp` rather than `min` and `max`: Rosetta 2 mistranslates the NaN
            // check those compile to (`vcmpunordsd` of a register with itself,
            // followed by a reload of that register).
            .map(|&w| {
                (w as f64 * precision_scale)
                    .round()
                    .clamp(lower_bound, upper_bound)
            })
            .collect();
        let mut residual = precision_scale - scratch[..taps].iter().sum::<f64>();
        if residual == 0. || taps == 0 {
            return scratch;
        }
        let mut order: Vec<usize> = (0..taps).collect();
        order.sort_unstable_by(|&a, &b| {
            scratch[b]
                .abs()
                .partial_cmp(&scratch[a].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for i in order {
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
        scratch
    }

    #[test]
    fn quantization_matches_the_sorting_reference() {
        use ResamplingFunction::*;
        let mut checked = 0usize;
        for function in [
            Bilinear, CatmullRom, Lanczos3, Lanczos6, Gaussian, Box, Hermite,
        ] {
            for (source_size, destination_size) in [
                (1920, 853),
                (853, 1920),
                (126, 63),
                (1000, 1300),
                (4000, 301),
                (301, 4000),
                (64, 47),
            ] {
                let filter = <u8 as WeightsGenerator<f32>>::make_weights(
                    function,
                    source_size,
                    destination_size,
                )
                .unwrap();
                // Q15 in i16 and Q7 in i8 both saturate a tap of one, which sends the
                // residual past the largest tap.
                for (precision, lower, upper) in [
                    (15, i16::MIN as f64, i16::MAX as f64),
                    (7, i8::MIN as f64, i8::MAX as f64),
                    (6, i16::MIN as f64, i16::MAX as f64),
                ] {
                    let scale = (1i64 << precision) as f64;
                    let mut scratch = vec![0f64; filter.kernel_size];
                    let mut order = Vec::new();
                    for (row, bounds) in filter
                        .weights
                        .chunks_exact(filter.kernel_size)
                        .zip(&filter.bounds)
                    {
                        quantize_kernel(
                            row,
                            bounds.size,
                            scale,
                            lower,
                            upper,
                            &mut scratch,
                            &mut order,
                        );
                        let expected =
                            quantize_kernel_by_sorting(row, bounds.size, scale, lower, upper);
                        assert_eq!(
                            scratch, expected,
                            "{function:?} {source_size}->{destination_size} Q{precision}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 10_000);
    }

    #[test]
    fn periodic_phases_match_per_kernel_quantization() {
        use ResamplingFunction::*;
        for (function, source_size, destination_size) in [
            (Lanczos3, 126, 63),
            (Lanczos3, 252, 63),
            (Lanczos3, 1920, 1280),
            (Lanczos3, 100, 250),
            (Bilinear, 1920, 1280),
            (Bilinear, 250, 100),
            (Bilinear, 21, 14),
        ] {
            let filter = <u8 as WeightsGenerator<f32>>::make_weights(
                function,
                source_size,
                destination_size,
            )
            .unwrap();
            assert!(filter.replayed_phases.is_some());

            let mut reference = filter.clone();
            reference.replayed_phases = None;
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
}
