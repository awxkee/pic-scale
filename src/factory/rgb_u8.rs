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
use crate::ThreadingPolicy;
#[cfg(all(target_arch = "x86_64", feature = "avx"))]
use crate::avx2::convolve_vertical_avx_row;
use crate::convolution::{
    ColumnFilter, ConvolutionOptions, HorizontalFilterPass, RowFilter, VerticalConvolutionPass,
};
use crate::filter_weights::{FilterBounds, FilterWeights};
use crate::handler_provider::{
    handle_fixed_column_u8, handle_fixed_row_u8, handle_fixed_rows_4_u8,
};
use crate::image_store::ImageStore;
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
use crate::neon::*;
use crate::plan::{HorizontalFiltering, VerticalFiltering};
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
use crate::sse::{
    convolve_horizontal_rgb_sse_row_one, convolve_horizontal_rgb_sse_rows_4,
    convolve_vertical_sse_row,
};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::wasm32::wasm_vertical_neon_row;
use std::sync::Arc;

impl HorizontalFilterPass<u8, f32, 3> for ImageStore<'_, u8, 3> {
    fn horizontal_plan(
        filter_weights: FilterWeights<f32>,
        threading_policy: ThreadingPolicy,
        _options: ConvolutionOptions,
    ) -> Arc<dyn RowFilter<u8, 3> + Send + Sync> {
        #[cfg(all(target_arch = "aarch64", feature = "rdm"))]
        let mut use_rdm = false;
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        let mut use_avx2 = false;
        let _scale_factor = _options.src_size.width as f32 / _options.dst_size.width as f32;
        let mut _dispatcher_4_rows: Option<
            fn(&[u8], usize, &mut [u8], usize, &FilterWeights<i16>, u32),
        > = Some(handle_fixed_rows_4_u8::<3>);
        let mut _dispatcher_1_row: fn(&[u8], &mut [u8], &FilterWeights<i16>, u32) =
            handle_fixed_row_u8::<3>;
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            match _options.workload_strategy {
                crate::WorkloadStrategy::PreferQuality => {
                    _dispatcher_4_rows = Some(convolve_horizontal_rgb_neon_rows_4);
                    _dispatcher_1_row = convolve_horizontal_rgb_neon_row_one;
                }
                crate::WorkloadStrategy::PreferSpeed => {
                    _dispatcher_4_rows = Some(convolve_horizontal_rgb_neon_rows_4);
                    _dispatcher_1_row = convolve_horizontal_rgb_neon_row_one;
                    #[cfg(all(target_arch = "aarch64", feature = "sve"))]
                    if _scale_factor < 10.
                        && std::arch::is_aarch64_feature_detected!("sve2")
                        && std::arch::is_aarch64_feature_detected!("i8mm")
                        && !filter_weights.has_single_tap()
                    {
                        use crate::sve2::{
                            sve_convolve_horizontal_rgb_neon_row_one_dot,
                            sve_convolve_horizontal_rgb_neon_rows_4_dot,
                        };

                        let i_weights = filter_weights.numerical_approximation_q0_7(0);
                        return Arc::new(HorizontalFiltering {
                            filter_weights: i_weights,
                            filter_4_rows: Some(sve_convolve_horizontal_rgb_neon_rows_4_dot),
                            filter_row: sve_convolve_horizontal_rgb_neon_row_one_dot,
                            _threading_policy: threading_policy,
                        });
                    }
                    // The Q0.15 rounding of this kernel adds up with the tap count:
                    // flat colors stay exact up to ~33x, the first one drifts at 36x.
                    #[cfg(feature = "rdm")]
                    if _scale_factor < 24. && std::arch::is_aarch64_feature_detected!("rdm") {
                        use_rdm = true;
                        use crate::neon::{
                            convolve_horizontal_rgb_neon_rdm_row_one,
                            convolve_horizontal_rgb_neon_rdm_rows_4,
                        };
                        if filter_weights.kernel_size >= 8 {
                            _dispatcher_4_rows =
                                Some(convolve_horizontal_rgb_neon_rdm_rows_4::<true>);
                            _dispatcher_1_row = convolve_horizontal_rgb_neon_rdm_row_one::<true>;
                        } else {
                            _dispatcher_4_rows =
                                Some(convolve_horizontal_rgb_neon_rdm_rows_4::<false>);
                            _dispatcher_1_row = convolve_horizontal_rgb_neon_rdm_row_one::<false>;
                        }
                    }
                    #[cfg(feature = "nightly_i8mm")]
                    if _scale_factor < 10.
                        && std::arch::is_aarch64_feature_detected!("i8mm")
                        && !filter_weights.has_single_tap()
                    {
                        use crate::neon::{
                            convolve_horizontal_rgb_neon_row_one_dot,
                            convolve_horizontal_rgb_neon_rows_4_dot,
                        };
                        let i_weights = filter_weights.numerical_approximation_q0_7(0);
                        return Arc::new(HorizontalFiltering {
                            filter_weights: i_weights,
                            filter_4_rows: Some(convolve_horizontal_rgb_neon_rows_4_dot),
                            filter_row: convolve_horizontal_rgb_neon_row_one_dot,
                            _threading_policy: threading_policy,
                        });
                    }
                }
            }
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                _dispatcher_4_rows = Some(convolve_horizontal_rgb_sse_rows_4);
                _dispatcher_1_row = convolve_horizontal_rgb_sse_row_one;
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                use_avx2 = true;
                use crate::avx2::{
                    convolve_horizontal_rgb_avx_row_one, convolve_horizontal_rgb_avx_rows_4,
                };
                _dispatcher_4_rows = if filter_weights.kernel_size == 4 {
                    Some(convolve_horizontal_rgb_avx_rows_4::<true, false>)
                } else if filter_weights.kernel_size == 12 {
                    Some(convolve_horizontal_rgb_avx_rows_4::<false, true>)
                } else {
                    Some(convolve_horizontal_rgb_avx_rows_4::<false, false>)
                };
                _dispatcher_1_row = if filter_weights.kernel_size == 12 {
                    convolve_horizontal_rgb_avx_row_one::<true>
                } else {
                    convolve_horizontal_rgb_avx_row_one::<false>
                };
            }
            #[cfg(feature = "avx512")]
            if std::arch::is_x86_feature_detected!("avxvnni") {
                use_avx2 = false;
                use crate::avx2::{
                    convolve_horizontal_rgb_avx_row_one_dot, convolve_horizontal_rgb_avx_rows_4_dot,
                };
                _dispatcher_4_rows = if filter_weights.kernel_size == 4 {
                    Some(convolve_horizontal_rgb_avx_rows_4_dot::<true, false>)
                } else if filter_weights.kernel_size == 12 {
                    Some(convolve_horizontal_rgb_avx_rows_4_dot::<false, true>)
                } else {
                    Some(convolve_horizontal_rgb_avx_rows_4_dot::<false, false>)
                };
                _dispatcher_1_row = if filter_weights.kernel_size == 12 {
                    convolve_horizontal_rgb_avx_row_one_dot::<true>
                } else {
                    convolve_horizontal_rgb_avx_row_one_dot::<false>
                };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use crate::wasm32::{
                convolve_horizontal_rgb_wasm_row_one, convolve_horizontal_rgb_wasm_rows_4,
            };
            _dispatcher_4_rows = Some(convolve_horizontal_rgb_wasm_rows_4);
            _dispatcher_1_row = convolve_horizontal_rgb_wasm_row_one;
        }
        use crate::support::PRECISION;
        let i_weights = filter_weights.numerical_approximation::<i16, PRECISION>(0);
        let filter = HorizontalFiltering {
            filter_weights: i_weights,
            filter_4_rows: _dispatcher_4_rows,
            filter_row: _dispatcher_1_row,
            _threading_policy: threading_policy,
        };
        #[cfg(all(target_arch = "aarch64", feature = "rdm"))]
        if use_rdm && let Some(plan) = periodic_rdm(&filter, _options.src_size.width) {
            return plan;
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        if use_avx2
            && let Some(plan) = crate::avx2::periodic2_avx2(&filter, _options.src_size.width)
        {
            return plan;
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon", not(feature = "rdm")))]
        let use_rdm = false;
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        if let Some(plan) = crate::plan::packed::plan_u8(&filter, _options, use_rdm) {
            return plan;
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        if use_avx2 && let Some(plan) = crate::plan::packed::plan_u8(&filter, _options, false) {
            return plan;
        }
        // Packed windows are the faster of the two for the short kernels they take.
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        if use_avx2
            && let Some(plan) = crate::avx2::periodic3_avx2(&filter, _options.src_size.width)
        {
            return plan;
        }
        Arc::new(filter)
    }
}

impl VerticalConvolutionPass<u8, f32, 3> for ImageStore<'_, u8, 3> {
    fn vertical_plan(
        filter_weights: FilterWeights<f32>,
        threading_policy: ThreadingPolicy,
        options: ConvolutionOptions,
    ) -> Arc<dyn ColumnFilter<u8, 3> + Send + Sync> {
        vertical_strategy_u8(filter_weights, threading_policy, options)
    }
}

pub(crate) fn vertical_strategy_u8<const N: usize>(
    filter_weights: FilterWeights<f32>,
    threading_policy: ThreadingPolicy,
    _options: ConvolutionOptions,
) -> Arc<dyn ColumnFilter<u8, N> + Send + Sync> {
    let _scale_factor = _options.src_size.height as f32 / _options.dst_size.height as f32;
    #[cfg(all(target_arch = "aarch64", feature = "rdm"))]
    let mut use_rdm = false;
    #[allow(clippy::type_complexity)]
    let mut _dispatcher: fn(usize, &FilterBounds, &[u8], &mut [u8], usize, &[i16], u32) =
        handle_fixed_column_u8;
    // For more downscaling better to use more precise version
    #[cfg(all(target_arch = "aarch64", feature = "sve"))]
    match _options.workload_strategy {
        crate::WorkloadStrategy::PreferQuality => {}
        crate::WorkloadStrategy::PreferSpeed => {
            if _scale_factor < 10.
                && filter_weights.kernel_size >= 12
                && std::arch::is_aarch64_feature_detected!("sve2")
                && std::arch::is_aarch64_feature_detected!("i8mm")
                && !filter_weights.has_single_tap()
            {
                use crate::sve2::convolve_vertical_sve2_i8_dot;
                let i_weights = filter_weights.numerical_approximation_q0_7(0);
                return Arc::new(VerticalFiltering {
                    filter_weights: i_weights,
                    filter_row: convolve_vertical_sve2_i8_dot,
                    threading_policy,
                });
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        match _options.workload_strategy {
            crate::WorkloadStrategy::PreferQuality => {
                use crate::neon::convolve_vertical_neon_i32_precision;
                _dispatcher = convolve_vertical_neon_i32_precision;
            }
            crate::WorkloadStrategy::PreferSpeed => {
                // The Q0.15 rounding of this kernel adds up with the tap count:
                // flat colors stay exact up to ~33x, the first one drifts at 36x.
                #[cfg(feature = "rdm")]
                if _scale_factor < 24. && std::arch::is_aarch64_feature_detected!("rdm") {
                    use crate::neon::convolve_vertical_neon_i16_precision;
                    _dispatcher = convolve_vertical_neon_i16_precision;
                    use_rdm = true;
                } else {
                    use crate::neon::convolve_vertical_neon_i32_precision;
                    _dispatcher = convolve_vertical_neon_i32_precision;
                }
                #[cfg(feature = "nightly_i8mm")]
                // On a Neoverse V2 the dot product only beats the 16-bit kernel from 12 taps up.
                if _scale_factor < 10.
                    && filter_weights.kernel_size >= 12
                    && std::arch::is_aarch64_feature_detected!("i8mm")
                    && !filter_weights.has_single_tap()
                {
                    use crate::neon::convolve_vertical_neon_i8_dot;
                    let i_weights = filter_weights.numerical_approximation_q0_7(0);
                    return Arc::new(VerticalFiltering {
                        filter_weights: i_weights,
                        filter_row: convolve_vertical_neon_i8_dot,
                        threading_policy,
                    });
                }
                #[cfg(not(feature = "rdm"))]
                {
                    use crate::neon::convolve_vertical_neon_i32_precision;
                    _dispatcher = convolve_vertical_neon_i32_precision;
                }
            }
        }
    }
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            _dispatcher = convolve_vertical_sse_row;
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            _dispatcher = convolve_vertical_avx_row;
        }
        #[cfg(feature = "avx512")]
        {
            use crate::avx512::{convolve_vertical_avx512_row, convolve_vertical_avx512_row_vnni};
            if std::arch::is_x86_feature_detected!("avx512bw") {
                _dispatcher = if std::arch::is_x86_feature_detected!("avx512vnni") {
                    convolve_vertical_avx512_row_vnni
                } else {
                    convolve_vertical_avx512_row
                };
            } else if std::arch::is_x86_feature_detected!("avxvnni") {
                _dispatcher = crate::avx2::convolve_vertical_avx_row_vnni;
            }
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // The Q0.15 rounding of the 16-bit kernel adds up with the tap count.
        _dispatcher = if _options.workload_strategy == crate::WorkloadStrategy::PreferSpeed
            && _scale_factor < 24.
        {
            crate::wasm32::wasm_vertical_row_q15
        } else {
            wasm_vertical_neon_row
        };
    }
    use crate::support::PRECISION;
    let i_weights = filter_weights.numerical_approximation::<i16, PRECISION>(0);
    let filter = VerticalFiltering {
        filter_weights: i_weights,
        filter_row: _dispatcher,
        threading_policy,
    };
    #[cfg(all(target_arch = "aarch64", feature = "rdm"))]
    if use_rdm
        && (N == 3 || N == 4)
        && (filter.filter_weights.kernel_size <= 12 || filter.filter_weights.kernel_size == 24)
        && _options.src_size.width != _options.dst_size.width
        && _options.dst_size.height >= 4
    {
        return Arc::new(crate::neon::PairedRdmVertical(filter));
    }
    Arc::new(filter)
}
