/*
 * Copyright (c) Radzivon Bartoshyk 4/2026. All rights reserved.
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
use crate::{ImageSize, ResamplingFunction, Scaler};

/// Whether a downscale is large enough for a pre-filter pass to pay off.
pub(crate) fn needs_supersampling(ratio_w: f64, ratio_h: f64) -> bool {
    ratio_w.max(ratio_h) >= 3.0
}

/// The scaler of the supersampling first pass.
///
/// It reduces the source to ~2× the target size with an exact area average,
/// which takes a few taps per pixel and still removes what the smaller image
/// cannot hold. Dropping pixels instead would alias.
pub(crate) fn prefilter_scaler(scaler: &Scaler) -> Scaler {
    Scaler {
        function: ResamplingFunction::Area,
        threading_policy: scaler.threading_policy,
        workload_strategy: scaler.workload_strategy,
        multi_step_upscaling: false,
        supersampling: false,
        exact_area: true,
    }
}

/// Compute the intermediate size for a supersampling pre-pass.
///
/// We target ~2× the destination in each axis, clamped to [dst, src].
/// This gives the quality filter a ~2× downscale to work with, which is
/// within every filter's optimal range.
pub(crate) fn supersampling_intermediate_size(src: ImageSize, dst: ImageSize) -> ImageSize {
    // 2× the destination, but never larger than source or smaller than dst.
    let w = (dst.width * 2).min(src.width).max(dst.width);
    let h = (dst.height * 2).min(src.height).max(dst.height);
    ImageSize::new(w, h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ImageStore, ImageStoreMut};

    fn sample(i: usize) -> f32 {
        ((i * 2_654_435_761) >> 7 & 0xff) as f32
    }

    /// Shares of the source pixels in each output pixel along one axis, counted
    /// on a grid where both kinds of pixel span a whole number of units.
    fn shares(in_size: usize, out_size: usize) -> Vec<Vec<f64>> {
        let mut shares = vec![vec![0.0; in_size]; out_size];
        for unit in 0..in_size * out_size {
            shares[unit / in_size][unit / out_size] += 1.0 / in_size as f64;
        }
        shares
    }

    fn area_mean(pixels: &[f32], source: ImageSize, target: ImageSize, n: usize) -> Vec<f64> {
        let columns = shares(source.width, target.width);
        let rows = shares(source.height, target.height);
        let mut out = vec![0.0; target.width * target.height * n];
        for (y, row) in rows.iter().enumerate() {
            for (x, column) in columns.iter().enumerate() {
                for (sy, wy) in row.iter().enumerate().filter(|(_, w)| **w != 0.0) {
                    for (sx, wx) in column.iter().enumerate().filter(|(_, w)| **w != 0.0) {
                        for c in 0..n {
                            out[(y * target.width + x) * n + c] +=
                                wy * wx * pixels[(sy * source.width + sx) * n + c] as f64;
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn prefilter_is_the_area_mean() {
        // The speed kernels of some builds round the weights to seven bits.
        let mut scaler = Scaler::new(ResamplingFunction::Lanczos3);
        scaler.set_workload_strategy(crate::WorkloadStrategy::PreferQuality);
        let scaler = prefilter_scaler(&scaler);
        for (source, target) in [
            (ImageSize::new(64, 48), ImageSize::new(16, 12)),
            (ImageSize::new(30, 21), ImageSize::new(10, 7)),
            (ImageSize::new(31, 23), ImageSize::new(9, 7)),
            (ImageSize::new(40, 9), ImageSize::new(7, 9)),
            (ImageSize::new(131, 97), ImageSize::new(40, 33)),
        ] {
            let case = format!("{source:?} -> {target:?}");
            let pixels: Vec<f32> = (0..source.width * source.height * 3).map(sample).collect();
            let expected = area_mean(&pixels, source, target, 3);

            let store = ImageStore::<f32, 3>::from_slice(&pixels, source.width, source.height);
            let mut out = ImageStoreMut::<f32, 3>::alloc(target.width, target.height);
            scaler
                .build_single_step_plan::<f32, f32, 3>(source, target, 8)
                .unwrap()
                .resample(&store.unwrap(), &mut out)
                .unwrap();
            for (i, (&actual, &expected)) in out.as_bytes().iter().zip(&expected).enumerate() {
                assert!(
                    (actual as f64 - expected).abs() < 1e-3,
                    "{case} f32 sample {i}: {actual} != {expected}"
                );
            }

            let bytes: Vec<u8> = pixels.iter().map(|&v| v as u8).collect();
            let store = ImageStore::<u8, 3>::from_slice(&bytes, source.width, source.height);
            let mut out = ImageStoreMut::<u8, 3>::alloc(target.width, target.height);
            scaler
                .build_single_step_plan::<u8, f32, 3>(source, target, 8)
                .unwrap()
                .resample(&store.unwrap(), &mut out)
                .unwrap();
            for (i, (&actual, &expected)) in out.as_bytes().iter().zip(&expected).enumerate() {
                assert!(
                    (actual as f64 - expected).abs() <= 1.0,
                    "{case} u8 sample {i}: {actual} != {expected}"
                );
            }
        }
    }

    // Taking every fourth pixel of this wave turns it into a slow one of full
    // height, which the quality pass then keeps. The target cannot hold the wave
    // at all, so what is left of it shows how much the first pass let through.
    #[test]
    fn supersampling_removes_a_wave_the_target_cannot_hold() {
        let source = ImageSize::new(512, 64);
        let target = ImageSize::new(64, 8);
        let wave = |x: usize| 128.0 + 100.0 * (std::f64::consts::TAU * 0.26 * x as f64).sin();
        let pixels: Vec<u8> = (0..source.width * source.height)
            .map(|i| wave(i % source.width).round() as u8)
            .collect();
        let store = ImageStore::<u8, 1>::from_slice(&pixels, source.width, source.height).unwrap();
        let mut scaler = Scaler::new(ResamplingFunction::Lanczos3);
        scaler.set_supersampling(true);
        let mut out = ImageStoreMut::<u8, 1>::alloc(target.width, target.height);
        scaler
            .plan_planar_resampling(source, target)
            .unwrap()
            .resample(&store, &mut out)
            .unwrap();
        for (i, &value) in out.as_bytes().iter().enumerate() {
            assert!(value.abs_diff(128) <= 8, "sample {i} is {value}");
        }
    }

    #[test]
    fn supersampling_keeps_transparent_colour_out() {
        let source = ImageSize::new(96, 80);
        let target = ImageSize::new(12, 10);
        let pixels: Vec<u8> = (0..source.width * source.height)
            .flat_map(|i| {
                if sample(i) < 128.0 {
                    [255, 0, 0, 0]
                } else {
                    [0, 0, 255, 255]
                }
            })
            .collect();
        let store = ImageStore::<u8, 4>::from_slice(&pixels, source.width, source.height).unwrap();
        let mut scaler = Scaler::new(ResamplingFunction::Lanczos3);
        scaler.set_supersampling(true);
        let mut out = ImageStoreMut::<u8, 4>::alloc(target.width, target.height);
        scaler
            .plan_rgba_resampling(source, target, true)
            .unwrap()
            .resample(&store, &mut out)
            .unwrap();
        for (i, pixel) in out.as_bytes().as_chunks::<4>().0.iter().enumerate() {
            assert!(
                (64..192).contains(&pixel[3]),
                "pixel {i} alpha {}",
                pixel[3]
            );
            assert!(pixel[0] <= 1, "pixel {i} red {}", pixel[0]);
            assert!(pixel[2] >= 254, "pixel {i} blue {}", pixel[2]);
        }
    }
}
