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
#[cfg(not(target_arch = "wasm32"))]
use std::num::NonZeroUsize;
#[cfg(not(target_arch = "wasm32"))]
use std::thread::available_parallelism;

use crate::ImageSize;

#[allow(unused)]
pub(crate) struct LocalThreadPool {
    _amount: usize,
}

#[allow(unused)]
impl LocalThreadPool {
    pub(crate) fn new(size: usize) -> LocalThreadPool {
        Self { _amount: size }
    }
}

#[cfg(feature = "threading")]
pub(crate) type ScalingPool = novtb::ThreadPool;
#[cfg(not(feature = "threading"))]
pub(crate) type ScalingPool = LocalThreadPool;

#[repr(C)]
#[derive(Debug, Copy, Clone, Ord, PartialOrd, Eq, PartialEq, Default)]
/// Declares thread policy usage
pub enum ThreadingPolicy {
    /// Will use only one current thread
    #[default]
    Single,
    /// Spawn provided threads count, will not work for wasm - fallback to Single
    Fixed(usize),
    /// Computes adaptive thread count between 1...`available parallelism`
    /// for given image bounds, will not work for wasm - fallback to Single
    Adaptive,
}

impl ThreadingPolicy {
    #[cfg(not(target_arch = "wasm32"))]
    /// Returns the number of threads to use for the given image dimensions under the
    /// selected policy variant.
    pub fn thread_count(&self, for_size: ImageSize) -> usize {
        match self {
            ThreadingPolicy::Single => 1,
            ThreadingPolicy::Fixed(thread_count) => (*thread_count).max(1),
            ThreadingPolicy::Adaptive => (for_size.width * for_size.height / (256 * 256))
                .clamp(1, Self::available_parallelism()),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn available_parallelism() -> usize {
        available_parallelism()
            .unwrap_or_else(|_| NonZeroUsize::new(1).unwrap())
            .get()
    }

    #[cfg(target_arch = "wasm32")]
    pub fn thread_count(&self, _: ImageSize) -> usize {
        1
    }
}

impl ThreadingPolicy {
    /// Returns the size that stands for the work of resampling `source` into `target`.
    pub(crate) fn work_size(source: ImageSize, target: ImageSize) -> ImageSize {
        let source_work = ImageSize::new(source.width / 2, source.height / 2);
        if source_work.width * source_work.height > target.width * target.height {
            source_work
        } else {
            target
        }
    }

    pub(crate) fn is_single_worker(&self, _for_size: ImageSize) -> bool {
        #[cfg(feature = "threading")]
        {
            self.thread_count(_for_size) == 1
        }
        #[cfg(not(feature = "threading"))]
        {
            true
        }
    }

    pub(crate) fn get_nova_pool(&self, _for_size: ImageSize) -> ScalingPool {
        #[cfg(feature = "threading")]
        {
            if *self == ThreadingPolicy::Single {
                return ScalingPool::new(1);
            }
            let thread_count = self.thread_count(_for_size);
            ScalingPool::new(thread_count)
        }
        #[cfg(not(feature = "threading"))]
        {
            ScalingPool::new(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_follows_the_larger_image() {
        let photo = ImageSize::new(4000, 3000);
        let thumbnail = ImageSize::new(400, 300);
        let half_photo = ImageSize::new(2000, 1500);
        assert_eq!(ThreadingPolicy::work_size(photo, thumbnail), half_photo);
        assert_eq!(ThreadingPolicy::work_size(thumbnail, photo), photo);
        // A mild downscale is still set by its target, as is a one axis resize.
        let hd = ImageSize::new(1280, 720);
        assert_eq!(
            ThreadingPolicy::work_size(ImageSize::new(1920, 1080), hd),
            hd
        );
        let squeezed = ImageSize::new(4000, 1000);
        assert_eq!(ThreadingPolicy::work_size(photo, squeezed), squeezed);
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn adaptive_counts_threads_for_a_strong_downscale() {
        let photo = ImageSize::new(4000, 3000);
        let thumbnail = ImageSize::new(400, 300);
        let cores = ThreadingPolicy::available_parallelism();
        let work = ThreadingPolicy::work_size(photo, thumbnail);
        assert_eq!(ThreadingPolicy::Adaptive.thread_count(work), cores.min(45));
        assert_eq!(ThreadingPolicy::Adaptive.thread_count(thumbnail), 1);
        // Small images stay on the calling thread in either direction.
        let small = ThreadingPolicy::work_size(ImageSize::new(640, 480), ImageSize::new(64, 64));
        assert_eq!(ThreadingPolicy::Adaptive.thread_count(small), 1);
    }

    #[test]
    #[cfg(feature = "threading")]
    fn adaptive_downscale_matches_single_thread() {
        use crate::{ImageStore, ImageStoreMut, ResamplingFunction, Scaler};
        let (source_size, target_size) = (ImageSize::new(1200, 900), ImageSize::new(120, 90));
        let pixels: Vec<u8> = (0..source_size.width * source_size.height * 4)
            .map(|i| (i.wrapping_mul(2654435761) >> 9) as u8)
            .collect();
        let source =
            ImageStore::<u8, 4>::from_slice(&pixels, source_size.width, source_size.height)
                .unwrap();
        for premultiply in [false, true] {
            let [single, adaptive] =
                [ThreadingPolicy::Single, ThreadingPolicy::Adaptive].map(|policy| {
                    let plan = Scaler::new(ResamplingFunction::Lanczos3)
                        .set_threading_policy(policy)
                        .plan_rgba_resampling(source_size, target_size, premultiply)
                        .unwrap();
                    let mut target =
                        ImageStoreMut::<u8, 4>::alloc(target_size.width, target_size.height);
                    plan.resample(&source, &mut target).unwrap();
                    target.as_bytes().to_vec()
                });
            assert!(
                single == adaptive,
                "premultiply {premultiply}: outputs differ"
            );
        }
    }
}
