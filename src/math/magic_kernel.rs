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

//! Magic Kernel Sharp, after John Costella.
//!
//! The base Magic Kernel is the quadratic B-spline (support ±1.5). The "Sharp"
//! variants convolve it with a small discrete sharpening filter at unit spacing:
//!
//! - MKS2013: `[-1, 6, -1] / 4`, support ±2.5
//! - MKS2021: `[-1, 6, -35, 204, -35, 6, -1] / 144`, support ±4.5

use crate::math::mla;
use crate::math::sample::ResamplingSample;
use num_traits::AsPrimitive;

pub(crate) fn magic_kernel_sharp_2013<V: ResamplingSample>(x: V) -> V
where
    f64: AsPrimitive<V>,
{
    let x = x.abs();
    if x < 0.5f64.as_() {
        // 17/16 - 7/4 x²
        mla(x * x, (-7f64 / 4f64).as_(), (17f64 / 16f64).as_())
    } else if x < 1.5f64.as_() {
        // (4x² - 11x + 7) / 4
        mla(x - (11f64 / 4f64).as_(), x, (7f64 / 4f64).as_())
    } else if x < 2.5f64.as_() {
        // -(x - 5/2)² / 8
        let t = x - 2.5f64.as_();
        t * t * (-1f64 / 8f64).as_()
    } else {
        0f64.as_()
    }
}

pub(crate) fn magic_kernel_sharp_2021<V: ResamplingSample>(x: V) -> V
where
    f64: AsPrimitive<V>,
{
    let x = x.abs();
    if x < 0.5f64.as_() {
        // 577/576 - 239/144 x²
        mla(x * x, (-239f64 / 144f64).as_(), (577f64 / 576f64).as_())
    } else if x < 1.5f64.as_() {
        // (140x² - 379x + 239) / 144
        mla(
            mla(x, (140f64 / 144f64).as_(), (-379f64 / 144f64).as_()),
            x,
            (239f64 / 144f64).as_(),
        )
    } else if x < 2.5f64.as_() {
        // -(24x² - 113x + 130) / 144
        mla(
            mla(x, (-24f64 / 144f64).as_(), (113f64 / 144f64).as_()),
            x,
            (-130f64 / 144f64).as_(),
        )
    } else if x < 3.5f64.as_() {
        // (4x² - 27x + 45) / 144
        mla(
            mla(x, (4f64 / 144f64).as_(), (-27f64 / 144f64).as_()),
            x,
            (45f64 / 144f64).as_(),
        )
    } else if x < 4.5f64.as_() {
        // -(4x² - 36x + 81) / 1152 = -(x - 9/2)² / 288
        let t = x - 4.5f64.as_();
        t * t * (-1f64 / 288f64).as_()
    } else {
        0f64.as_()
    }
}
