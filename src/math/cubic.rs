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

use crate::math::mla;
use crate::math::sample::ResamplingSample;
use num_traits::AsPrimitive;

/// Keys cubic convolution with `a = -0.75`, the kernel OpenCV's `INTER_CUBIC` uses.
///
/// `(a+2)|x|³ - (a+3)|x|² + 1` on `[0, 1)` and `a|x|³ - 5a|x|² + 8a|x| - 4a` on
/// `[1, 2)`. It interpolates (`w(0) = 1`, `w(1) = w(2) = 0`) and is sharper than
/// Catmull-Rom (`a = -0.5`), with a deeper negative lobe.
pub(crate) fn cubic_spline<V: ResamplingSample>(d: V) -> V
where
    f32: AsPrimitive<V>,
{
    let x = d.abs();
    if x < 1f32.as_() {
        // 1.25|x|³ - 2.25|x|² + 1
        mla(x * x, mla(1.25f32.as_(), x, (-2.25f32).as_()), 1f32.as_())
    } else if x < 2f32.as_() {
        // -0.75|x|³ + 3.75|x|² - 6|x| + 3
        mla(
            mla(mla((-0.75f32).as_(), x, 3.75f32.as_()), x, (-6f32).as_()),
            x,
            3f32.as_(),
        )
    } else {
        0f32.as_()
    }
}

pub(crate) fn bicubic_spline<V: ResamplingSample>(d: V) -> V
where
    f32: AsPrimitive<V>,
{
    let x = d;
    let a: V = (-0.5f32).as_();
    let modulo = x.abs();
    if modulo >= 2f32.as_() {
        return 0f32.as_();
    }
    let floatd = modulo * modulo; // |x|²
    let triplet = floatd * modulo; // |x|³
    if modulo <= 1f32.as_() {
        // (a+2)|x|³ - (a+3)|x|² + 1   with a = -0.5:
        // = 1.5|x|³ - 2.5|x|² + 1
        return mla(
            a + 2f32.as_(),
            triplet,
            mla(-(a + 3f32.as_()), floatd, 1f32.as_()),
        );
    }
    // a|x|³ - 5a|x|² + 8a|x| - 4a   with a = -0.5:
    // = -0.5|x|³ + 2.5|x|² - 4|x| + 2
    mla(
        a,
        triplet,
        mla(
            -(5f32.as_() * a),
            floatd,
            mla(8f32.as_() * a, modulo, -(4f32.as_() * a)),
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// OpenCV's `interpolateCubic` with `A = -0.75`: the four tap weights for a
    /// sample at fraction `t` past the second tap.
    fn opencv_cubic_coeffs(t: f64) -> [f64; 4] {
        const A: f64 = -0.75;
        let c0 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
        let c1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
        let c2 = ((A + 2.0) * (1.0 - t) - (A + 3.0)) * (1.0 - t) * (1.0 - t) + 1.0;
        [c0, c1, c2, 1.0 - c0 - c1 - c2]
    }

    #[test]
    fn cubic_matches_opencv_inter_cubic() {
        for i in 0..=1000 {
            let t = i as f64 / 1000.0;
            let want = opencv_cubic_coeffs(t);
            let got = [
                cubic_spline(t + 1.0),
                cubic_spline(t),
                cubic_spline(1.0 - t),
                cubic_spline(2.0 - t),
            ];
            for (k, (g, w)) in got.iter().zip(want).enumerate() {
                assert!((g - w).abs() < 1e-12, "t = {t} tap {k}: {g} != {w}");
            }
        }
        // The half-pixel case people check by hand.
        let half = [cubic_spline(1.5f64), cubic_spline(0.5f64)];
        assert_eq!(half, [-0.09375, 0.59375]);
    }

    #[test]
    fn cubic_interpolates() {
        assert_eq!(cubic_spline(0f64), 1.0);
        assert_eq!(cubic_spline(1f64), 0.0);
        assert_eq!(cubic_spline(2f64), 0.0);
        assert_eq!(cubic_spline(-1f64), 0.0);
    }

    #[test]
    fn cubic_and_bicubic_are_partitions_of_unity() {
        for i in 0..64 {
            let phase = i as f64 / 64.0;
            for (name, f) in [
                ("cubic", cubic_spline::<f64> as fn(f64) -> f64),
                ("bicubic", bicubic_spline::<f64>),
            ] {
                let sum: f64 = (-2..=2).map(|k| f(k as f64 + phase)).sum();
                assert!((sum - 1.0).abs() < 1e-12, "{name} phase {phase}: {sum}");
            }
        }
    }
}
