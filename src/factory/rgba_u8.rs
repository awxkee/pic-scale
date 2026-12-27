/*
 * Copyright (c) Radzivon Bartoshyk 3/2026. All rights reserved.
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

use crate::convolution::{
    ColumnFilter, ConvolutionOptions, HorizontalFilterPass, RowFilter, VerticalConvolutionPass,
};
use crate::factory::rgb_u8::vertical_strategy_u8;
use crate::filter_weights::FilterWeights;
use crate::handler_provider::{handle_fixed_row_u8, handle_fixed_rows_4_u8};
#[cfg(all(target_arch = "aarch64", feature = "neon",))]
use crate::neon::*;
use crate::plan::HorizontalFiltering;
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
use crate::sse::{convolve_horizontal_rgba_sse_rows_4, convolve_horizontal_rgba_sse_rows_one};
use crate::{ImageStore, ThreadingPolicy};
use std::sync::Arc;

// USDOT takes four pixels at a time. At the right edge, move the window
// left and the weights right so the last load stays inside the row.
#[cfg(any(test, all(target_arch = "aarch64", feature = "nightly_i8mm")))]
fn rgba_dot_weights(weights: &FilterWeights<f32>, width: usize) -> FilterWeights<i8> {
    let mut filter = weights.numerical_approximation_q0_7(4);
    let taps = filter.aligned_size;
    let Some(last) = width.checked_sub(taps) else {
        return filter;
    };
    for (bounds, weights) in filter
        .bounds
        .iter_mut()
        .zip(filter.weights.chunks_exact_mut(taps))
    {
        if bounds.size == taps {
            continue;
        }
        let shift = bounds.start.saturating_sub(last);
        if shift != 0 {
            weights.copy_within(..bounds.size, shift);
            weights[..shift].fill(0);
            bounds.start = last;
        }
        weights[shift + bounds.size..].fill(0);
        bounds.size = taps;
        // Q7 rounding can leave the last padded USDOT group empty. Check
        // after the edge shift, and leave short kernels on the uniform path.
        if taps > 16 && weights[taps - 4..] == [0; 4] {
            bounds.size -= 4;
        }
    }
    filter
}

#[test]
fn rgba_dot_skips_empty_groups_but_keeps_shifted_edge_weights() {
    use crate::ResamplingFunction::MitchellNetravalli;
    use crate::math::WeightsGenerator;

    let weights = u8::make_weights(MitchellNetravalli, 6000, 1440).unwrap();
    let filter = rgba_dot_weights(&weights, 6000);
    assert_eq!(filter.aligned_size, 20);
    assert_eq!(filter.bounds[720].size, 16);
    assert_eq!(filter.bounds[1439].size, 20);
    for (bounds, row) in filter.bounds.iter().zip(filter.weights.chunks_exact(20)) {
        assert!(row[bounds.size..].iter().all(|&w| w == 0));
    }
}

impl HorizontalFilterPass<u8, f32, 4> for ImageStore<'_, u8, 4> {
    fn horizontal_plan(
        filter_weights: FilterWeights<f32>,
        threading_policy: ThreadingPolicy,
        _options: ConvolutionOptions,
    ) -> Arc<dyn RowFilter<u8, 4> + Send + Sync> {
        #[cfg(all(target_arch = "aarch64", feature = "rdm"))]
        let mut use_rdm = false;
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        let mut use_avx2 = false;
        let _scale_factor = _options.src_size.width as f32 / _options.dst_size.width as f32;
        #[allow(clippy::type_complexity)]
        let mut _dispatcher_4_rows: Option<
            fn(&[u8], usize, &mut [u8], usize, &FilterWeights<i16>, u32),
        > = Some(handle_fixed_rows_4_u8::<4>);
        #[allow(clippy::type_complexity)]
        let mut _dispatcher_1_row: fn(&[u8], &mut [u8], &FilterWeights<i16>, u32) =
            handle_fixed_row_u8::<4>;
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            match _options.workload_strategy {
                crate::WorkloadStrategy::PreferQuality => {
                    _dispatcher_4_rows = Some(convolve_horizontal_rgba_neon_rows_4_u8);
                    _dispatcher_1_row = convolve_horizontal_rgba_neon_row;
                }
                crate::WorkloadStrategy::PreferSpeed => {
                    // The Q0.15 rounding of this kernel adds up with the tap count:
                    // flat colors stay exact up to ~33x, the first one drifts at 36x.
                    #[cfg(feature = "rdm")]
                    if _scale_factor < 24. && std::arch::is_aarch64_feature_detected!("rdm") {
                        use_rdm = true;
                        _dispatcher_4_rows = Some(convolve_horizontal_rgba_neon_rows_4_u8_i16);
                        _dispatcher_1_row = convolve_horizontal_rgba_neon_row_i16;
                    } else {
                        _dispatcher_4_rows = Some(convolve_horizontal_rgba_neon_rows_4_u8);
                        _dispatcher_1_row = convolve_horizontal_rgba_neon_row;
                    }
                    #[cfg(not(feature = "rdm"))]
                    {
                        _dispatcher_4_rows = Some(convolve_horizontal_rgba_neon_rows_4_u8);
                        _dispatcher_1_row = convolve_horizontal_rgba_neon_row;
                    }
                }
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                _dispatcher_4_rows = Some(convolve_horizontal_rgba_sse_rows_4);
                _dispatcher_1_row = convolve_horizontal_rgba_sse_rows_one;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let has_avx = std::arch::is_x86_feature_detected!("avx2");
            if has_avx {
                use_avx2 = true;
                use crate::avx2::{
                    convolve_horizontal_rgba_avx_row_1, convolve_horizontal_rgba_row_4,
                };
                let kernel_size = filter_weights.kernel_size;
                let broadcast_remainder = kernel_size >= 12 && kernel_size % 8 >= 4;
                _dispatcher_4_rows = if kernel_size == 4 {
                    Some(convolve_horizontal_rgba_row_4::<true, false>)
                } else if broadcast_remainder {
                    Some(convolve_horizontal_rgba_row_4::<false, true>)
                } else {
                    Some(convolve_horizontal_rgba_row_4::<false, false>)
                };
                _dispatcher_1_row = if broadcast_remainder {
                    convolve_horizontal_rgba_avx_row_1::<true>
                } else {
                    convolve_horizontal_rgba_avx_row_1::<false>
                };
            }
        }
        #[cfg(all(feature = "avx512", target_arch = "x86_64"))]
        {
            // Measured on Ice Lake and Skylake: the AVX2 rows are faster below four
            // taps and with their dedicated path around six.
            let kernel_size = filter_weights.kernel_size;
            if (kernel_size == 4 || kernel_size >= 8)
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                use_avx2 = false;
                use crate::avx512::{
                    convolve_horizontal_rgba_avx512_rows_4,
                    convolve_horizontal_rgba_avx512_rows_4_vnni,
                };
                _dispatcher_4_rows = if std::arch::is_x86_feature_detected!("avx512vnni") {
                    Some(convolve_horizontal_rgba_avx512_rows_4_vnni)
                } else {
                    Some(convolve_horizontal_rgba_avx512_rows_4)
                };
            }
        }
        #[cfg(all(feature = "avx512", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avxvnni")
                && _options.workload_strategy != crate::WorkloadStrategy::PreferSpeed
            {
                use_avx2 = false;
                use crate::avx512::{
                    convolve_horizontal_rgba_vnni_row_1, convolve_horizontal_rgba_vnni_row_4,
                };
                _dispatcher_4_rows = Some(convolve_horizontal_rgba_vnni_row_4);
                _dispatcher_1_row = convolve_horizontal_rgba_vnni_row_1;
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use crate::wasm32::{
                convolve_horizontal_rgba_wasm_row, convolve_horizontal_rgba_wasm_row_q15,
                convolve_horizontal_rgba_wasm_rows_4_u8,
                convolve_horizontal_rgba_wasm_rows_4_u8_q15,
            };
            // The Q0.15 rounding of the 16-bit kernel adds up with the tap count.
            if _options.workload_strategy == crate::WorkloadStrategy::PreferSpeed
                && _scale_factor < 24.
            {
                _dispatcher_4_rows = Some(convolve_horizontal_rgba_wasm_rows_4_u8_q15);
                _dispatcher_1_row = convolve_horizontal_rgba_wasm_row_q15;
            } else {
                _dispatcher_4_rows = Some(convolve_horizontal_rgba_wasm_rows_4_u8);
                _dispatcher_1_row = convolve_horizontal_rgba_wasm_row;
            }
        }
        use crate::support::PRECISION;
        let q15 = || HorizontalFiltering {
            filter_weights: filter_weights.numerical_approximation_i16::<PRECISION>(0),
            filter_4_rows: _dispatcher_4_rows,
            filter_row: _dispatcher_1_row,
            _threading_policy: threading_policy,
        };
        #[cfg(all(target_arch = "aarch64", feature = "nightly_i8mm"))]
        if _options.workload_strategy == crate::WorkloadStrategy::PreferSpeed
            && _scale_factor < 10.
            && std::arch::is_aarch64_feature_detected!("i8mm")
            && !filter_weights.has_single_tap()
        {
            let width = _options.src_size.width;
            // The 4:3 RDM kernel shares loads across overlapping windows.
            // Keep Q7 for other ratios and when the three phases don't repeat.
            #[cfg(feature = "rdm")]
            if use_rdm
                && _options.dst_size.width >= crate::plan::periodic::MIN_WIDTH
                && width.is_multiple_of(4)
                && width / 4 * 3 == _options.dst_size.width
                && let Some(plan) = periodic_rdm(&q15(), width)
            {
                return plan;
            }
            return Arc::new(HorizontalFiltering {
                filter_weights: rgba_dot_weights(&filter_weights, width),
                filter_4_rows: Some(convolve_horizontal_rgba_neon_rows_4_u8_dot),
                filter_row: convolve_horizontal_rgba_neon_row_dot,
                _threading_policy: threading_policy,
            });
        }
        let filter = q15();
        #[cfg(all(target_arch = "aarch64", feature = "rdm"))]
        if use_rdm && let Some(plan) = periodic_rdm(&filter, _options.src_size.width) {
            return plan;
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        if use_avx2 && let Some(plan) = crate::avx2::periodic_avx2(&filter, _options.src_size.width)
        {
            return plan;
        }
        Arc::new(filter)
    }
}

impl VerticalConvolutionPass<u8, f32, 4> for ImageStore<'_, u8, 4> {
    fn vertical_plan(
        filter_weights: FilterWeights<f32>,
        threading_policy: ThreadingPolicy,
        options: ConvolutionOptions,
    ) -> Arc<dyn ColumnFilter<u8, 4> + Send + Sync> {
        vertical_strategy_u8(filter_weights, threading_policy, options)
    }
}
