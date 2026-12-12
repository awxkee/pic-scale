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
use crate::convolution::{ColumnFilter, ColumnSource};
use crate::filter_weights::FilterBounds;
use std::ops::Range;

/// Output rows resolved from one tile. A multiple of four keeps the batched
/// horizontal kernels busy in the interleaved path.
const BATCH_ROWS: usize = 16;
const CACHE_LINE: usize = 64;
/// Shorter kernels gain nothing from tiles: their rows are few enough for the
/// hardware prefetchers to follow, and tiles cut those streams short.
const MIN_TAPS: usize = 32;

/// Rows this many bytes apart share their first level cache sets, so a kernel
/// with more taps than the cache has ways keeps evicting its own window.
#[cfg(target_arch = "aarch64")]
const ALIASING_STRIDE: usize = 16384;
#[cfg(not(target_arch = "aarch64"))]
const ALIASING_STRIDE: usize = 4096;

/// Rows a multiple of this apart land on a few cache sets only, which is
/// enough for the long kernels of a tiled pass to collide.
const PARTIAL_ALIASING_STRIDE: usize = 4096;
/// Narrower tiles spend more on entering the kernels than they save.
const MIN_TILE_SIZE: usize = 1024;

#[derive(Debug, Copy, Clone)]
struct CacheProfile {
    /// Source bytes a vertical kernel may walk for one output row before tiling
    /// pays off. A kernel reads one row per tap for every block of columns; once
    /// those rows no longer fit the second level cache, every output row fetches
    /// its whole window from further away again.
    ///
    /// Virtual machines report made up cache sizes, so the limits follow what
    /// the vendors ship instead: a megabyte and more per core on Intel, half
    /// of that on AMD.
    window_limit: usize,
    /// Bytes of source rows that the output rows of one batch share per tile.
    tile_budget: usize,
    /// Taps from which aliased rows are copied even if the window is small.
    aliasing_taps: usize,
    /// Taps up to which copying still beats reading aliased rows in place.
    packing_taps: usize,
    /// Whether copying aliased tiles into a compact buffer is worth its cost.
    packs_aliased: bool,
    /// Source bytes a floating point vertical kernel may walk for one output
    /// row before filtering rows first is the faster order. These kernels are
    /// not tiled, so past this size every output row reloads its whole window.
    float_window_limit: usize,
}

impl CacheProfile {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
    const SMALL_L2: Self = Self {
        window_limit: 448 * 1024,
        tile_budget: 192 * 1024,
        aliasing_taps: 12,
        packing_taps: usize::MAX,
        packs_aliased: true,
        float_window_limit: 320 * 1024,
    };
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    const LARGE_L2: Self = Self {
        window_limit: 896 * 1024,
        tile_budget: 384 * 1024,
        aliasing_taps: usize::MAX,
        packing_taps: 0,
        packs_aliased: false,
        float_window_limit: 640 * 1024,
    };

    #[cfg(target_arch = "aarch64")]
    fn get() -> Option<Self> {
        Some(Self {
            aliasing_taps: 24,
            packing_taps: 64,
            float_window_limit: 800 * 1024,
            ..Self::SMALL_L2
        })
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    fn get() -> Option<Self> {
        use std::sync::OnceLock;
        static IS_AMD: OnceLock<bool> = OnceLock::new();
        let is_amd = *IS_AMD.get_or_init(|| {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::__cpuid;
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::__cpuid;
            #[allow(unused_unsafe)]
            let vendor = unsafe { __cpuid(0) };
            // "AuthenticAMD". These cores also predict the cache way from a hash
            // of the address, which aliased rows defeat already with short kernels.
            (vendor.ebx, vendor.edx, vendor.ecx) == (0x6874_7541, 0x6974_6e65, 0x444d_4163)
        });
        Some(if is_amd {
            Self::SMALL_L2
        } else {
            Self::LARGE_L2
        })
    }

    /// Tiling was only measured on the targets above.
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86")))]
    fn get() -> Option<Self> {
        None
    }
}

/// Whether a floating point vertical pass that reads `window` bytes of source
/// rows for every output row has outgrown the cache.
pub(crate) fn float_window_exceeds_cache(window: usize) -> bool {
    CacheProfile::get().is_some_and(|profile| window > profile.float_window_limit)
}

/// Resolves the vertical pass tile by tile over a batch of output rows.
///
/// The output rows of a batch reuse most of each other's source rows, so a tile
/// narrow enough to keep that window in cache reads the source only once.
/// For widths whose rows alias in the cache the tile is copied into a compact
/// buffer first, which gives its rows a stride that does not alias.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct ColumnTiling {
    pub(crate) batch_rows: usize,
    /// Tile width in pixels.
    tile_width: usize,
    /// Distance between packed rows in samples, zero when tiles are read in place.
    pack_stride: usize,
    /// Most source rows any batch reads.
    rows: usize,
}

fn batch_source_rows(bounds: &impl Fn(usize) -> FilterBounds, rows: Range<usize>) -> Range<usize> {
    let (start, end) = rows.fold((usize::MAX, 0), |(start, end), row| {
        let bounds = bounds(row);
        (start.min(bounds.start), end.max(bounds.start + bounds.size))
    });
    start..end.max(start)
}

impl ColumnTiling {
    /// Returns the tiling for a vertical pass over `width` pixels of `N` samples
    /// of type `T`, or `None` when the kernels should run over whole rows.
    pub(crate) fn plan<T, const N: usize>(
        bounds: impl Fn(usize) -> FilterBounds,
        width: usize,
        target_height: usize,
    ) -> Option<Self> {
        // Floating point kernels were measured to lose from tiles, and the
        // scalar half float kernel converts its whole source on every call.
        // The name stands in for a type id, which would ask every filter for
        // a `'static` sample type.
        let integer = matches!(std::any::type_name::<T>(), "u8" | "u16" | "i16");
        if !integer || width == 0 {
            return None;
        }
        let sample_size = size_of::<T>();
        let pixel_size = N * sample_size;
        let row_size = width * pixel_size;
        let taps = (0..target_height).map(|row| bounds(row).size).max()?;
        let profile = CacheProfile::get()?;
        let aliased = profile.packs_aliased && row_size.is_multiple_of(ALIASING_STRIDE);
        let packed = profile.packs_aliased
            && taps <= profile.packing_taps
            && row_size.is_multiple_of(PARTIAL_ALIASING_STRIDE);
        let large = taps >= MIN_TAPS && taps * row_size > profile.window_limit;
        if !large && !(packed && aliased && taps >= profile.aliasing_taps) {
            return None;
        }
        let rows = (0..target_height)
            .step_by(BATCH_ROWS)
            .map(|start| {
                batch_source_rows(&bounds, start..(start + BATCH_ROWS).min(target_height)).len()
            })
            .max()?;
        // Whole vectors of every kernel fit a tile that is a multiple of 64 pixels.
        let tile_width = (profile.tile_budget / (rows * pixel_size) / 64 * 64)
            .max(MIN_TILE_SIZE.div_ceil(pixel_size).next_multiple_of(64))
            .min(width);
        // An odd number of cache lines spreads the packed rows over all cache sets.
        let lines = (tile_width * pixel_size).div_ceil(CACHE_LINE) | 1;
        Some(Self {
            batch_rows: BATCH_ROWS,
            tile_width,
            pack_stride: if packed {
                lines * CACHE_LINE / sample_size
            } else {
                0
            },
            rows,
        })
    }

    /// Samples needed by the buffer handed to [`Self::filter_rows`].
    pub(crate) fn scratch_size(&self) -> usize {
        self.rows * self.pack_stride
    }

    /// Filters output rows `rows`, at most [`Self::batch_rows`] of them, into `dst`.
    ///
    /// `dst` starts at the first of these rows and its rows are `dst_stride` apart.
    pub(crate) fn filter_rows<T: Clone, const N: usize>(
        &self,
        filter: &(impl ColumnFilter<T, N> + ?Sized),
        source: &ColumnSource<'_, T>,
        dst: &mut [T],
        dst_stride: usize,
        rows: Range<usize>,
        bit_depth: u32,
        pack: &mut [T],
    ) where
        [T]: ToOwned<Owned = Vec<T>>,
    {
        let window = batch_source_rows(&|row| filter.source_bounds(row), rows.clone());
        let pack = &mut pack[..window.len() * self.pack_stride];
        for x in (0..source.width).step_by(self.tile_width) {
            let tile_len = self.tile_width.min(source.width - x) * N;
            let tile = if self.pack_stride == 0 {
                ColumnSource {
                    pixels: &source.pixels[x * N..],
                    width: tile_len / N,
                    stride: source.stride,
                    first_row: source.first_row,
                }
            } else {
                let first = (window.start - source.first_row) * source.stride + x * N;
                for (packed, row) in pack.chunks_mut(self.pack_stride).zip(0..) {
                    packed[..tile_len].clone_from_slice(
                        &source.pixels[first + row * source.stride..][..tile_len],
                    );
                }
                ColumnSource {
                    pixels: pack,
                    width: tile_len / N,
                    stride: self.pack_stride,
                    first_row: window.start,
                }
            };
            for (y, row) in rows.clone().zip(0..) {
                filter.run_on_band_row(
                    &tile,
                    &mut dst[row * dst_stride + x * N..][..tile_len],
                    y,
                    bit_depth,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ImageSize, ImageStore, ImageStoreMut, ResamplingFunction, ResamplingPlan, Scaler,
        ThreadingPolicy,
    };
    use std::fmt::Debug;
    use std::sync::Arc;

    type Plan<T, const N: usize> = Arc<dyn ResamplingPlan<T, N> + Send + Sync>;

    fn resample<T: Copy + Default + Debug, const N: usize>(
        plan: &Plan<T, N>,
        pixels: &[T],
        source_size: ImageSize,
        target_size: ImageSize,
        bit_depth: usize,
    ) -> Vec<T> {
        let mut source =
            ImageStore::<T, N>::from_slice(pixels, source_size.width, source_size.height).unwrap();
        source.bit_depth = bit_depth;
        let mut out = vec![T::default(); target_size.width * target_size.height * N];
        let mut target =
            ImageStoreMut::<T, N>::from_slice(&mut out, target_size.width, target_size.height)
                .unwrap();
        target.bit_depth = bit_depth;
        plan.resample(&source, &mut target).unwrap();
        out
    }

    /// Checks a tiled pass against the same image filtered in narrow strips,
    /// which stay below every tiling limit, and against the other code paths.
    fn check<T: Copy + Default + Debug + PartialEq, const N: usize>(
        make: impl Fn(&Scaler, ImageSize, ImageSize) -> Plan<T, N>,
        width: usize,
        target_height: usize,
        bit_depth: usize,
        sample: impl Fn(usize) -> T,
    ) {
        const STRIP: usize = 256;
        let height = 700;
        let source_size = ImageSize::new(width, height);
        let target_size = ImageSize::new(width, target_height);
        let pixels: Vec<T> = (0..width * height * N).map(sample).collect();
        let mut scaler = Scaler::new(ResamplingFunction::Lanczos3);

        let whole = resample(
            &make(&scaler, source_size, target_size),
            &pixels,
            source_size,
            target_size,
            bit_depth,
        );
        for x in (0..width).step_by(STRIP) {
            let strip_width = STRIP.min(width - x);
            let strip: Vec<T> = pixels
                .chunks_exact(width * N)
                .flat_map(|row| row[x * N..(x + strip_width) * N].iter().copied())
                .collect();
            let (strip_source, strip_target) = (
                ImageSize::new(strip_width, height),
                ImageSize::new(strip_width, target_height),
            );
            let expected = resample(
                &make(&scaler, strip_source, strip_target),
                &strip,
                strip_source,
                strip_target,
                bit_depth,
            );
            for (y, (row, expected)) in whole
                .chunks_exact(width * N)
                .zip(expected.chunks_exact(strip_width * N))
                .enumerate()
            {
                assert_eq!(
                    row[x * N..(x + strip_width) * N],
                    *expected,
                    "width {width}, {N} channels: row {y} differs in the strip at {x}"
                );
            }
        }

        // Both passes: tiles feed the interleaved pass and the threaded one.
        let narrow = ImageSize::new(width / 5 + 1, target_height);
        let [streamed, threaded] = [ThreadingPolicy::Single, ThreadingPolicy::Fixed(3)].map(|p| {
            let plan = make(&scaler.set_threading_policy(p), source_size, narrow);
            resample(&plan, &pixels, source_size, narrow, bit_depth)
        });
        assert_eq!(
            streamed, threaded,
            "width {width}, {N} channels: interleaved and threaded passes differ"
        );
    }

    fn noise(i: usize) -> usize {
        (i.wrapping_mul(2654435761) >> 7) ^ (i / 3)
    }

    #[test]
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
    fn long_kernels_over_wide_rows_are_tiled() {
        // 16.3x down with Lanczos3 walks about a hundred rows per output row.
        let bounds = |row: usize| FilterBounds {
            start: row * 16,
            size: 98,
        };
        for width in [4000, 4096] {
            let tiling = ColumnTiling::plan::<u8, 4>(bounds, width, 43).unwrap();
            assert!(tiling.tile_width >= 256 && tiling.tile_width < width);
            assert!(ColumnTiling::plan::<u16, 4>(bounds, width, 43).is_some());
            assert!(ColumnTiling::plan::<u8, 3>(bounds, width, 43).is_some());
        }
        assert_eq!(ColumnTiling::plan::<u8, 4>(bounds, 256, 43), None);
        assert_eq!(ColumnTiling::plan::<f32, 4>(bounds, 4000, 43), None);
        // Half floats are as wide as `u16`, but their kernels are not tiled.
        #[cfg(feature = "nightly_f16")]
        assert_eq!(ColumnTiling::plan::<f16, 4>(bounds, 4000, 43), None);
        let short = |row: usize| FilterBounds {
            start: row * 2,
            size: 12,
        };
        assert_eq!(ColumnTiling::plan::<u8, 4>(short, 6000, 1500), None);
    }

    #[test]
    fn single_tiled_row_accepts_any_destination_stride() {
        // Rows wide enough to be tiled, resolved into one output row whose
        // stride times the batch size does not fit `usize` on any target.
        let (width, height) = (32768, 32);
        let pixels: Vec<u8> = (0..width * height).map(|i| noise(i) as u8).collect();
        let source = ImageStore::<u8, 1>::from_slice(&pixels, width, height).unwrap();
        let plan = Scaler::new(ResamplingFunction::Lanczos3)
            .plan_planar_resampling(ImageSize::new(width, height), ImageSize::new(width, 1))
            .unwrap();
        let mut expected = ImageStoreMut::<u8, 1>::alloc(width, 1);
        plan.resample(&source, &mut expected).unwrap();
        let mut actual = ImageStoreMut::<u8, 1>::alloc(width, 1);
        actual.stride = 1 << (usize::BITS - 4);
        plan.resample(&source, &mut actual).unwrap();
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }

    // 43 rows need kernels of about a hundred taps, 85 rows about fifty,
    // which is where aliased widths are still copied on every target.
    const TARGET_HEIGHTS: [usize; 2] = [43, 85];

    #[test]
    fn tiled_vertical_pass_matches_strips_u8() {
        for width in [4000, 4096, 4133] {
            for target_height in TARGET_HEIGHTS {
                check::<u8, 4>(
                    |s, a, b| s.plan_rgba_resampling(a, b, false).unwrap(),
                    width,
                    target_height,
                    8,
                    |i| noise(i) as u8,
                );
                check::<u8, 3>(
                    |s, a, b| s.plan_rgb_resampling(a, b).unwrap(),
                    width,
                    target_height,
                    8,
                    |i| noise(i) as u8,
                );
            }
        }
    }

    #[test]
    fn tiled_vertical_pass_matches_strips_u16() {
        for (width, bit_depth) in [(2048, 10), (2100, 16)] {
            for target_height in TARGET_HEIGHTS {
                check::<u16, 4>(
                    |s, a, b| s.plan_rgba_resampling16(a, b, false, bit_depth).unwrap(),
                    width,
                    target_height,
                    bit_depth,
                    |i| (noise(i) & ((1 << bit_depth) - 1)) as u16,
                );
            }
        }
    }

    #[test]
    fn tiled_pass_with_premultiplied_alpha_matches_threaded_path() {
        for target_height in TARGET_HEIGHTS {
            check::<u8, 4>(
                |s, a, b| s.plan_rgba_resampling(a, b, true).unwrap(),
                4096,
                target_height,
                8,
                |i| noise(i) as u8,
            );
        }
    }
}
