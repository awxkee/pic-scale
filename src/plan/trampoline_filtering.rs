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
use crate::convolution::{ColumnFilter, ColumnSource, RowFilter, TrampolineFilter};
use crate::plan::{ColumnTiling, float_window_exceeds_cache};
use crate::{ImageSize, ImageStore, ImageStoreMut};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

/// Rows of the horizontally filtered band, either read or written per step,
/// when the horizontal pass runs first. Rows shared by two bands are moved
/// between them, so small bands spend their time copying.
const HORIZONTAL_FIRST_BAND_ROWS: usize = 64;

/// Source rows handed to the horizontal pass per step when they are staged.
/// A multiple of four keeps the batched horizontal kernels busy.
const STAGED_ROWS: usize = 16;

/// Decides whether filtering rows before columns is the cheaper order.
pub(crate) fn prefers_horizontal_first<T, const N: usize>(
    source_size: ImageSize,
    target_size: ImageSize,
    horizontal_taps: usize,
    vertical_taps: usize,
) -> bool {
    // A float kernel filtering columns first walks one source row per tap for
    // every output row. Once those rows outgrow the cache, narrowing the image
    // first is two to four times faster, whatever the counts below say.
    if std::any::type_name::<T>() == "f32"
        && target_size.width * 2 <= source_size.width
        && target_size.height < source_size.height
        && float_window_exceeds_cache(vertical_taps * source_size.width * N * size_of::<T>())
    {
        return true;
    }
    let (src_width, src_height) = (source_size.width as f64, source_size.height as f64);
    let (dst_width, dst_height) = (target_size.width as f64, target_size.height as f64);
    if let Some([horizontal, vertical]) = measured_costs::<T, N>() {
        let horizontal = horizontal.pixel + horizontal.tap * horizontal_taps as f64;
        let vertical = vertical.pixel + vertical.tap * vertical_taps as f64;
        let vertical_first =
            src_width * dst_height * vertical + dst_width * dst_height * horizontal;
        let horizontal_first =
            dst_width * src_height * horizontal + dst_width * dst_height * vertical;
        return horizontal_first < vertical_first;
    }
    const HORIZONTAL_PIXEL_COST: f64 = 32.;
    // Switching is only worth it for a clear win.
    const REQUIRED_GAIN: f64 = 0.9;
    let channels = N as f64;
    let vertical = channels * (1. + vertical_taps as f64);
    let horizontal = if size_of::<T>() == 1 {
        let tap_channels = if N == 3 { 4. } else { channels };
        HORIZONTAL_PIXEL_COST + tap_channels * horizontal_taps as f64
    } else {
        channels * (1. + horizontal_taps as f64)
    };
    let vertical_first = src_width * dst_height * vertical + dst_width * dst_height * horizontal;
    let horizontal_first = dst_width * src_height * horizontal + dst_width * dst_height * vertical;
    horizontal_first < REQUIRED_GAIN * vertical_first
}

/// What one output pixel of a pass costs: a fixed part and a part for every
/// tap. Only the ratios between the four numbers of a type matter.
struct PassCost {
    pixel: f64,
    tap: f64,
}

/// Costs of the horizontal and the vertical pass in picoseconds, fitted to
/// both orders of 81 source shapes and three filters: on an Apple M3 for
/// aarch64 and on a Zen 3 with AVX2 for x86_64. They also picked the faster
/// order more often on larger targets. A type is left out where they did not,
/// and it keeps the counts below, as do all other types and targets.
fn measured_costs<T, const N: usize>() -> Option<[PassCost; 2]> {
    let sample = std::any::type_name::<T>();
    let (horizontal, vertical) = if cfg!(target_arch = "aarch64") {
        match (sample, N) {
            ("u8", 1) => ((85., 41.), (16., 17.)),
            ("u8", 3) => ((211., 87.), (96., 43.)),
            ("u8", 4) => ((169., 56.), (80., 61.)),
            ("u16", 1) => ((53., 40.), (56., 17.)),
            ("u16", 3) => ((231., 112.), (147., 60.)),
            ("u16", 4) => ((187., 86.), (151., 83.)),
            ("f32", 1) => ((93., 56.), (39., 31.)),
            ("f32", 3) => ((294., 120.), (94., 97.)),
            ("f32", 4) => ((312., 103.), (70., 133.)),
            _ => return None,
        }
    } else if cfg!(target_arch = "x86_64") {
        match (sample, N) {
            ("u8", 3) => ((340., 95.), (118., 56.)),
            ("u8", 4) => ((275., 79.), (146., 79.)),
            ("u16", 1) => ((10., 81.), (91., 18.)),
            ("u16", 3) => ((383., 114.), (157., 67.)),
            ("u16", 4) => ((340., 94.), (125., 96.)),
            ("f32", 1) => ((181., 88.), (44., 52.)),
            ("f32", 3) => ((516., 205.), (75., 161.)),
            _ => return None,
        }
    } else {
        return None;
    };
    let cost = |(pixel, tap)| PassCost { pixel, tap };
    Some([cost(horizontal), cost(vertical)])
}

pub(crate) struct TrampolineFiltering<T, const N: usize> {
    pub(crate) horizontal_filter: Arc<dyn RowFilter<T, N> + Send + Sync>,
    pub(crate) vertical_filter: Arc<dyn ColumnFilter<T, N> + Send + Sync>,
    pub(crate) source_size: ImageSize,
    pub(crate) target_size: ImageSize,
    /// Rows are filtered into a sliding band that the vertical filter then resolves.
    pub(crate) horizontal_first: bool,
    /// Tiling of the vertical pass, decided on first use.
    pub(crate) vertical_tiling: OnceLock<Option<ColumnTiling>>,
}

impl<T: Clone, const N: usize> TrampolineFiltering<T, N>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    /// Size of the full intermediate image used when the passes are not interleaved.
    pub(crate) fn materialized_scratch_size(&self) -> usize {
        if self.horizontal_first {
            self.target_size.width * self.source_size.height * N
        } else {
            self.source_size.width * self.target_size.height * N
        }
    }

    fn horizontal_first_bands(&self) -> impl Iterator<Item = Range<usize>> {
        let height = self.target_size.height;
        // A vertical downscale reads several band rows per output row.
        // A multiple of four keeps the paired vertical kernels on whole pairs.
        let rows =
            (HORIZONTAL_FIRST_BAND_ROWS * height / height.max(self.source_size.height)).max(4) / 4
                * 4;
        (0..height)
            .step_by(rows)
            .map(move |start| start..(start + rows).min(height))
    }

    /// Source rows read by the vertical filter for the given output rows.
    fn band_source_rows(&self, mut output_rows: Range<usize>) -> Range<usize> {
        let first = self.vertical_filter.source_bounds(output_rows.start);
        output_rows.start += 1;
        output_rows.fold(first.start..first.start + first.size, |rows, output| {
            let bounds = self.vertical_filter.source_bounds(output);
            rows.start.min(bounds.start)..rows.end.max(bounds.start + bounds.size)
        })
    }

    fn horizontal_first_scratch_size(&self) -> usize {
        let band_height = self
            .horizontal_first_bands()
            .map(|rows| self.band_source_rows(rows).len())
            .max()
            .unwrap_or(0);
        band_height * self.target_size.width * N
    }

    /// Filters `rows` rows of `input`, `input_stride` apart, into packed rows of `output`.
    pub(crate) fn filter_rows_horizontally(
        &self,
        input: &[T],
        input_stride: usize,
        output: &mut [T],
        rows: usize,
        bit_depth: u32,
    ) {
        let row_len = self.target_size.width * N;
        let src_row_len = self.source_size.width * N;
        let four_rows = self.horizontal_filter.can_do_4_rows();
        let mut row = 0;
        while row < rows {
            let src_rows = &input[row * input_stride..];
            let filtered = &mut output[row * row_len..];
            if four_rows && row + 4 <= rows {
                self.horizontal_filter.run_on_4_rows(
                    &src_rows[..src_rows.len().min(input_stride * 4)],
                    input_stride,
                    &mut filtered[..row_len * 4],
                    row_len,
                    bit_depth,
                );
                row += 4;
            } else {
                self.horizontal_filter.run_on_row(
                    &src_rows[..src_row_len],
                    &mut filtered[..row_len],
                    bit_depth,
                );
                row += 1;
            }
        }
    }

    /// Source rows staged per step, never more than the source has.
    pub(crate) fn staged_rows(&self) -> usize {
        STAGED_ROWS.min(self.source_size.height).max(1)
    }

    /// Samples of the staging buffer for [`Self::filter_horizontal_first_staged`].
    pub(crate) fn staging_size(&self) -> usize {
        self.staged_rows() * self.source_size.width * N
    }

    /// The interleaved horizontal-first pass over rows that `prepare` writes
    /// into `staged` a few at a time, so a transformed source never exists whole.
    pub(crate) fn filter_horizontal_first_staged(
        &self,
        source: &ImageStore<'_, T, N>,
        destination: &mut ImageStoreMut<T, N>,
        scratch: &mut [T],
        staged: &mut [T],
        prepare: &mut dyn FnMut(Range<usize>, &mut [T]),
    ) {
        let scratch_size = self.horizontal_first_scratch_size();
        if scratch.len() < scratch_size || staged.len() < self.staging_size() {
            unreachable!(
                "Scratch size was smaller than required in trampoline filter, this is an internal configuration error"
            );
        }
        let scratch = &mut scratch[..scratch_size];
        self.filter_horizontal_first(source, destination, scratch, Some((staged, prepare)));
    }

    #[allow(clippy::type_complexity)]
    fn filter_horizontal_first(
        &self,
        source: &ImageStore<'_, T, N>,
        destination: &mut ImageStoreMut<T, N>,
        scratch: &mut [T],
        mut stage: Option<(&mut [T], &mut dyn FnMut(Range<usize>, &mut [T]))>,
    ) {
        let row_len = self.target_size.width * N;
        let src_stride = source.stride();
        let src_row_len = source.width * N;
        let src = source.projected();
        let dst_stride = destination.stride();
        let bit_depth = destination.bit_depth as u32;
        let dst = destination.projected();
        let mut previous: Range<usize> = 0..0;

        for rows in self.horizontal_first_bands() {
            let band = self.band_source_rows(rows.clone());
            let mut next = band.start;
            if previous.contains(&band.start) {
                // Rows shared with the previous band are already filtered.
                next = previous.end.min(band.end);
                if band.start != previous.start {
                    // Kept rows move towards the front by whole rows, so each
                    // one is copied from a row that lies entirely behind it.
                    let shift = band.start - previous.start;
                    for row in 0..next - band.start {
                        let (head, tail) = scratch.split_at_mut((row + shift) * row_len);
                        head[row * row_len..(row + 1) * row_len].clone_from_slice(&tail[..row_len]);
                    }
                }
            }
            while next < band.end {
                let filtered = &mut scratch[(next - band.start) * row_len..];
                let count = match &mut stage {
                    Some((staged, prepare)) => {
                        let count = (band.end - next).min(self.staged_rows());
                        let staged = &mut staged[..count * src_row_len];
                        prepare(next..next + count, staged);
                        self.filter_rows_horizontally(
                            staged,
                            src_row_len,
                            filtered,
                            count,
                            bit_depth,
                        );
                        count
                    }
                    None => {
                        let count = band.end - next;
                        self.filter_rows_horizontally(
                            &src[next * src_stride..],
                            src_stride,
                            filtered,
                            count,
                            bit_depth,
                        );
                        count
                    }
                };
                next += count;
            }

            let column = ColumnSource {
                pixels: &scratch[..band.len() * row_len],
                width: self.target_size.width,
                stride: row_len,
                first_row: band.start,
            };
            #[allow(unused_mut)]
            let mut y = rows.start;
            #[cfg(all(target_arch = "aarch64", feature = "neon"))]
            if dst_stride == row_len {
                // Whole groups of four rows keep every paired kernel on full pairs.
                let batched = rows.len() / 4 * 4;
                self.vertical_filter.run_on_band_rows(
                    &column,
                    &mut dst[y * row_len..(y + batched) * row_len],
                    y,
                    bit_depth,
                );
                y += batched;
            }
            for y in y..rows.end {
                self.vertical_filter.run_on_band_row(
                    &column,
                    &mut dst[y * dst_stride..][..row_len],
                    y,
                    bit_depth,
                );
            }
            previous = band;
        }
    }
}

impl<T: Clone, const N: usize> TrampolineFiltering<T, N>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    /// Tiling of the vertical pass when it runs first over the source width.
    fn vertical_tiling(&self) -> Option<ColumnTiling> {
        *self.vertical_tiling.get_or_init(|| {
            if self.horizontal_first {
                return None;
            }
            ColumnTiling::plan::<T, N>(
                |row| self.vertical_filter.source_bounds(row),
                self.source_size.width,
                self.target_size.height,
            )
        })
    }

    /// Resolves the vertical pass in tiled batches, then filters each batch horizontally.
    // Kept out of line so the common untiled loops compile as they did without it.
    #[inline(never)]
    fn filter_rows_tiled(
        &self,
        tiling: ColumnTiling,
        source: &ColumnSource<'_, T>,
        destination: &mut ImageStoreMut<T, N>,
        scratch: &mut [T],
        rows: Range<usize>,
    ) {
        let dst_stride = destination.stride();
        let dst_row_len = destination.width * N;
        let bit_depth = destination.bit_depth as u32;
        let dst = destination.projected();
        let source_row_len = source.width * N;
        let (filtered, pack) = scratch.split_at_mut(tiling.batch_rows * source_row_len);
        let four_rows = self.horizontal_filter.can_do_4_rows();

        for start in rows.clone().step_by(tiling.batch_rows) {
            let batch = start..(start + tiling.batch_rows).min(rows.end);
            tiling.filter_rows(
                &*self.vertical_filter,
                source,
                filtered,
                source_row_len,
                batch.clone(),
                bit_depth,
                pack,
            );
            let mut y = batch.start;
            while y < batch.end {
                let src_rows = &filtered[(y - batch.start) * source_row_len..];
                let dst_rows = &mut dst[y * dst_stride..];
                if four_rows && y + 4 <= batch.end {
                    let len = dst_rows.len().min(dst_stride * 4);
                    self.horizontal_filter.run_on_4_rows(
                        &src_rows[..source_row_len * 4],
                        source_row_len,
                        &mut dst_rows[..len],
                        dst_stride,
                        bit_depth,
                    );
                    y += 4;
                } else {
                    self.horizontal_filter.run_on_row(
                        &src_rows[..source_row_len],
                        &mut dst_rows[..dst_row_len],
                        bit_depth,
                    );
                    y += 1;
                }
            }
        }
    }

    // Band-relative bounds have their own dispatch so full-image calls use
    // the original column filter entry points.
    pub(crate) fn filter_rows(
        &self,
        source: &ColumnSource<'_, T>,
        destination: &mut ImageStoreMut<T, N>,
        scratch: &mut [T],
        rows: Range<usize>,
    ) {
        let scratch_size = self.vertical_scratch_size();
        if scratch.len() < scratch_size {
            unreachable!(
                "Scratch size was smaller than required in trampoline filter, this is an internal configuration error"
            );
        }
        let scratch = &mut scratch[..scratch_size];
        if let Some(tiling) = self.vertical_tiling() {
            return self.filter_rows_tiled(tiling, source, destination, scratch, rows);
        }

        let dst_stride = destination.stride();
        let dst_width = destination.width;

        let dst_bit_depth = destination.bit_depth as u32;
        let dst = destination.projected();
        let end = (rows.end * dst_stride).min(dst.len());
        let mut dst_target = &mut dst[rows.start * dst_stride..end];
        let mut y_start = rows.start;
        let source_row_len = source.width * N;

        if rows.len() >= 4 && self.horizontal_filter.can_do_4_rows() {
            let batches = rows.len() / 4;
            let dst = dst_target.chunks_mut(dst_stride * 4).take(batches);
            for (y, dst) in dst.enumerate() {
                let real_y = rows.start + y * 4;
                #[cfg(all(target_arch = "aarch64", feature = "neon"))]
                self.vertical_filter
                    .run_on_band_rows(source, scratch, real_y, dst_bit_depth);
                #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
                for (i, scratch_row) in scratch.chunks_exact_mut(source_row_len).enumerate() {
                    self.vertical_filter.run_on_band_row(
                        source,
                        scratch_row,
                        real_y + i,
                        dst_bit_depth,
                    );
                }
                self.horizontal_filter.run_on_4_rows(
                    scratch,
                    source_row_len,
                    dst,
                    dst_stride,
                    dst_bit_depth,
                )
            }
            y_start += batches * 4;
            let processed = (batches * 4 * dst_stride).min(dst_target.len());
            dst_target = &mut dst_target[processed..];
        }

        let scratch_row = &mut scratch[..source_row_len];
        for (y, dst) in dst_target.chunks_mut(dst_stride).enumerate() {
            self.vertical_filter
                .run_on_band_row(source, scratch_row, y_start + y, dst_bit_depth);
            self.horizontal_filter
                .run_on_row(scratch_row, &mut dst[..dst_width * N], dst_bit_depth)
        }
    }

    fn vertical_scratch_size(&self) -> usize {
        if let Some(tiling) = self.vertical_tiling() {
            return tiling.batch_rows * self.source_size.width * N + tiling.scratch_size();
        }
        if self.target_size.height >= 4 {
            self.source_size.width * 4 * N
        } else {
            self.source_size.width * N
        }
    }
}

impl<T: Send + Sync + Clone, const N: usize> TrampolineFilter<T, N> for TrampolineFiltering<T, N>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    fn filter(
        &self,
        source: &ImageStore<'_, T, N>,
        destination: &mut ImageStoreMut<T, N>,
        scratch: &mut [T],
    ) {
        let scratch_size = self.scratch_size();
        if scratch.len() < scratch_size {
            unreachable!(
                "Scratch size was smaller than required in trampoline filter, this is an internal configuration error"
            );
        }
        let scratch = &mut scratch[..scratch_size];
        if self.horizontal_first {
            return self.filter_horizontal_first(source, destination, scratch, None);
        }
        if let Some(tiling) = self.vertical_tiling() {
            let column = ColumnSource {
                pixels: source.projected(),
                width: source.width,
                stride: source.stride(),
                first_row: 0,
            };
            let rows = 0..destination.height;
            return self.filter_rows_tiled(tiling, &column, destination, scratch, rows);
        }

        let dst_stride = destination.stride();
        let dst_width = destination.width;

        let dst_height = destination.height;
        let dst_bit_depth = destination.bit_depth as u32;
        let mut dst_target = destination.projected();

        let mut already_processed_y = 0usize;

        let source_buffer = source.projected();

        if self.horizontal_filter.can_do_4_rows() && self.target_size.height >= 4 {
            let dst = dst_target.chunks_mut(dst_stride * 4).take(dst_height / 4);
            for (y, dst) in dst.enumerate() {
                let real_y = y * 4;
                #[cfg(all(target_arch = "aarch64", feature = "neon"))]
                self.vertical_filter.run_on_4_rows(
                    source_buffer,
                    scratch,
                    source.width,
                    source.stride(),
                    real_y,
                    dst_bit_depth,
                );
                #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
                for (i, scratch_row) in scratch.chunks_mut(source.width * N).enumerate() {
                    self.vertical_filter.run_on_row(
                        source_buffer,
                        scratch_row,
                        source.width,
                        source.stride(),
                        real_y + i,
                        dst_bit_depth,
                    );
                }
                self.horizontal_filter.run_on_4_rows(
                    scratch,
                    source.width * N,
                    dst,
                    dst_stride,
                    dst_bit_depth,
                )
            }
            already_processed_y = (dst_height / 4) * 4;
            let max_length = dst_target.len();
            dst_target = &mut dst_target[(already_processed_y * dst_stride).min(max_length)..];
        }

        let dst = dst_target.chunks_mut(dst_stride);

        for (y, dst) in dst.enumerate() {
            let (scratch_row, _) = scratch.split_at_mut(source.width * N);
            self.vertical_filter.run_on_row(
                source_buffer,
                scratch_row,
                source.width,
                source.stride(),
                y + already_processed_y,
                dst_bit_depth,
            );
            self.horizontal_filter
                .run_on_row(scratch_row, &mut dst[..dst_width * N], dst_bit_depth)
        }
    }

    fn scratch_size(&self) -> usize {
        if self.horizontal_first {
            self.horizontal_first_scratch_size()
        } else {
            self.vertical_scratch_size()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ResamplingFunction, ResamplingPlan, Scaler, ThreadingPolicy};

    fn size(width: usize, height: usize) -> ImageSize {
        ImageSize::new(width, height)
    }

    #[test]
    fn pass_order_follows_the_cheaper_intermediate() {
        // Upscales filter rows first, ordinary downscales keep columns first.
        let hd = size(1920, 1080);
        let uhd = size(3840, 2160);
        assert!(prefers_horizontal_first::<u8, 4>(hd, uhd, 6, 6));
        assert!(prefers_horizontal_first::<u8, 3>(hd, uhd, 6, 6));
        assert!(prefers_horizontal_first::<u8, 1>(hd, uhd, 6, 6));
        assert!(prefers_horizontal_first::<u8, 4>(size(1280, 720), hd, 6, 6));
        assert!(prefers_horizontal_first::<u8, 4>(
            size(640, 480),
            size(1920, 1440),
            2,
            2
        ));
        assert!(!prefers_horizontal_first::<u8, 4>(
            hd,
            size(1280, 720),
            9,
            9
        ));
        // Measured costs put rows first in some of these, the counts used
        // without them columns first.
        let aarch64 = cfg!(target_arch = "aarch64");
        let measured = aarch64 || cfg!(target_arch = "x86_64");
        assert_eq!(
            prefers_horizontal_first::<u8, 4>(size(4928, 3279), size(1232, 820), 24, 24),
            aarch64
        );
        assert_eq!(
            prefers_horizontal_first::<u8, 4>(hd, size(2000, 1125), 6, 6),
            measured
        );
        // Shrinking mostly in width pays off with four channels, not with one.
        let photo = size(4000, 3000);
        let narrow = size(1000, 2000);
        assert!(prefers_horizontal_first::<u8, 4>(photo, narrow, 24, 9));
        assert!(!prefers_horizontal_first::<u8, 1>(photo, narrow, 24, 9));
        // Wider samples only switch when the intermediate image gets smaller.
        // The measured costs let them upscale rows first as well.
        assert_eq!(prefers_horizontal_first::<u16, 4>(hd, uhd, 6, 6), measured);
        assert_eq!(prefers_horizontal_first::<f32, 4>(hd, uhd, 6, 6), aarch64);
        assert!(prefers_horizontal_first::<u16, 4>(photo, narrow, 24, 9));

        // Sixty rows of a 4000 pixel float source fit no second level cache,
        // so a thumbnail narrows its rows first. Ten rows of full HD still fit.
        let thumbnail = size(400, 300);
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
        {
            assert!(prefers_horizontal_first::<f32, 4>(photo, thumbnail, 60, 60));
            assert!(prefers_horizontal_first::<f32, 1>(photo, thumbnail, 60, 60));
        }
        assert!(!prefers_horizontal_first::<u16, 4>(
            photo, thumbnail, 60, 60
        ));
        assert_eq!(
            prefers_horizontal_first::<f32, 4>(hd, size(1280, 720), 10, 10),
            aarch64
        );
        // The width has to shrink for rows first to shorten the columns' window.
        assert!(!prefers_horizontal_first::<f32, 4>(
            photo,
            size(3900, 300),
            6,
            60
        ));
    }

    /// Resamples with row padding on both images and returns the padded output.
    fn run<T: Copy + Default + std::fmt::Debug, const N: usize>(
        plan: &dyn ResamplingPlan<T, N>,
        pixels: &[T],
        source_size: ImageSize,
        target_size: ImageSize,
        source_stride: usize,
        target_stride: usize,
        bit_depth: usize,
        pad: T,
    ) -> Vec<T> {
        let mut source =
            ImageStore::<T, N>::from_slice(pixels, source_size.width, source_size.height).unwrap();
        source.stride = source_stride;
        source.bit_depth = bit_depth;
        let mut out = vec![pad; (target_size.height - 1) * target_stride + target_size.width * N];
        let mut target =
            ImageStoreMut::<T, N>::from_slice(&mut out, target_size.width, target_size.height)
                .unwrap();
        target.stride = target_stride;
        target.bit_depth = bit_depth;
        plan.resample(&source, &mut target).unwrap();
        out
    }

    /// The interleaved horizontal-first path must match the materialized one and
    /// a horizontal-only plan followed by a vertical-only plan.
    fn check<T, const N: usize>(
        make: impl Fn(&Scaler, ImageSize, ImageSize) -> Arc<dyn ResamplingPlan<T, N> + Send + Sync>,
        sample: impl Fn(usize) -> T,
        bit_depth: usize,
        pad: T,
        cases: &[(ImageSize, ImageSize)],
    ) where
        T: Copy + Default + PartialEq + std::fmt::Debug,
    {
        for function in [
            ResamplingFunction::Bilinear,
            ResamplingFunction::CatmullRom,
            ResamplingFunction::Lanczos3,
        ] {
            for &(source_size, target_size) in cases {
                for (source_pad, target_pad) in [(0, 0), (5, 7)] {
                    let case = format!("{function:?} {source_size:?} -> {target_size:?}");
                    let source_stride = source_size.width * N + source_pad;
                    let target_stride = target_size.width * N + target_pad;
                    let pixels: Vec<T> = (0..(source_size.height - 1) * source_stride
                        + source_size.width * N)
                        .map(&sample)
                        .collect();
                    let mut scaler = Scaler::new(function);
                    let single = make(&scaler, source_size, target_size);
                    assert!(
                        single.scratch_size() <= target_size.width * source_size.height * N,
                        "{case}: streaming scratch exceeds the full intermediate"
                    );
                    let streamed = run(
                        single.as_ref(),
                        &pixels,
                        source_size,
                        target_size,
                        source_stride,
                        target_stride,
                        bit_depth,
                        pad,
                    );

                    let middle_size = size(target_size.width, source_size.height);
                    let middle = run(
                        make(&scaler, source_size, middle_size).as_ref(),
                        &pixels,
                        source_size,
                        middle_size,
                        source_stride,
                        middle_size.width * N,
                        bit_depth,
                        pad,
                    );
                    let composed = run(
                        make(&scaler, middle_size, target_size).as_ref(),
                        &middle,
                        middle_size,
                        target_size,
                        middle_size.width * N,
                        target_stride,
                        bit_depth,
                        pad,
                    );
                    assert_eq!(streamed, composed, "{case}: streamed vs composed");

                    if cfg!(all(feature = "threading", not(target_arch = "wasm32"))) {
                        let threaded = make(
                            &scaler.set_threading_policy(ThreadingPolicy::Fixed(2)),
                            source_size,
                            target_size,
                        );
                        assert_eq!(
                            threaded.scratch_size(),
                            target_size.width * source_size.height * N,
                            "{case}: materialized scratch"
                        );
                        let materialized = run(
                            threaded.as_ref(),
                            &pixels,
                            source_size,
                            target_size,
                            source_stride,
                            target_stride,
                            bit_depth,
                            pad,
                        );
                        assert_eq!(streamed, materialized, "{case}: streamed vs materialized");
                    }
                    for row in streamed.chunks(target_stride) {
                        assert!(
                            row[target_size.width * N..].iter().all(|&v| v == pad),
                            "{case}: padding was written"
                        );
                    }
                }
            }
        }
    }

    fn bytes(i: usize) -> u8 {
        (i * 19 + i / 3) as u8
    }

    /// Shrinking mostly in width makes rows-first cheaper for every sample type.
    /// The taller cases span several bands, the last one reading two rows per output row.
    fn downscales() -> Vec<(ImageSize, ImageSize)> {
        vec![
            (size(90, 40), size(11, 37)),
            (size(300, 300), size(20, 280)),
            (size(300, 600), size(20, 290)),
        ]
    }

    /// Heights cross several bands, leave band tails, and stay below four rows.
    fn upscales() -> Vec<(ImageSize, ImageSize)> {
        vec![
            (size(13, 9), size(31, 23)),
            (size(16, 11), size(48, 37)),
            (size(7, 1), size(19, 3)),
            (size(5, 21), size(13, 70)),
            (size(32, 40), size(96, 100)),
            (size(6, 60), size(20, 301)),
        ]
    }

    #[test]
    fn horizontal_first_matches_separate_passes_u8() {
        let cases = [upscales(), downscales()].concat();
        check::<u8, 4>(
            |s, a, b| s.plan_rgba_resampling(a, b, false).unwrap(),
            bytes,
            8,
            0xa5,
            &cases,
        );
        check::<u8, 3>(
            |s, a, b| s.plan_rgb_resampling(a, b).unwrap(),
            bytes,
            8,
            0xa5,
            &cases,
        );
        // With the measured costs one channel filters the last case columns first.
        check::<u8, 1>(
            |s, a, b| s.plan_planar_resampling(a, b).unwrap(),
            bytes,
            8,
            0xa5,
            &cases[..cases.len() - 1],
        );
    }

    #[test]
    fn horizontal_first_matches_separate_passes_u16_and_f32() {
        check::<u16, 4>(
            |s, a, b| s.plan_rgba_resampling16(a, b, false, 10).unwrap(),
            |i| ((i * 37 + i / 5) % 1024) as u16,
            10,
            0x2a5,
            &downscales(),
        );
        check::<f32, 4>(
            |s, a, b| s.plan_rgba_resampling_f32(a, b, false).unwrap(),
            |i| ((i * 37 + i / 5) % 1024) as f32 / 1023.,
            8,
            -3.,
            &downscales(),
        );
    }

    #[test]
    fn horizontal_first_with_premultiplied_alpha_matches_threaded_path() {
        let source_size = size(13, 9);
        let target_size = size(31, 23);
        let pixels: Vec<u8> = (0..source_size.width * source_size.height * 4)
            .map(bytes)
            .collect();
        let mut scaler = Scaler::new(ResamplingFunction::Lanczos3);
        let [single, threaded] = [ThreadingPolicy::Single, ThreadingPolicy::Fixed(2)].map(|p| {
            let plan = scaler
                .set_threading_policy(p)
                .plan_rgba_resampling(source_size, target_size, true)
                .unwrap();
            run(
                plan.as_ref(),
                &pixels,
                source_size,
                target_size,
                source_size.width * 4,
                target_size.width * 4,
                8,
                0,
            )
        });
        assert_eq!(single, threaded);
    }
}
