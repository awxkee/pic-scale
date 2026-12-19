//! Bare exports for `fuzz.mjs`, which runs the same resize in a simd128 build and
//! in a scalar build of this crate and compares the bytes.
use pic_scale::{
    ImageSize, ImageStore, ImageStoreMut, ResamplingFunction, Scaler, ThreadingPolicy,
    WorkloadStrategy,
};

#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut buffer = Vec::<u8>::with_capacity(len);
    let ptr = buffer.as_mut_ptr();
    std::mem::forget(buffer);
    ptr
}

/// `channels` is 1, 3 or 4, `premultiply` applies to 4 only. Returns 0 on success.
#[unsafe(no_mangle)]
pub extern "C" fn resize(
    src: *const u8,
    src_width: usize,
    src_height: usize,
    dst: *mut u8,
    dst_width: usize,
    dst_height: usize,
    channels: usize,
    premultiply: u32,
    filter: u32,
    prefer_quality: u32,
) -> u32 {
    let src = unsafe { std::slice::from_raw_parts(src, src_width * src_height * channels) };
    let dst = unsafe { std::slice::from_raw_parts_mut(dst, dst_width * dst_height * channels) };
    let function = match filter {
        0 => ResamplingFunction::Bilinear,
        1 => ResamplingFunction::CatmullRom,
        2 => ResamplingFunction::Lanczos3,
        3 => ResamplingFunction::Hermite,
        4 => ResamplingFunction::Box,
        _ => ResamplingFunction::Nearest,
    };
    let scaler = Scaler::new(function)
        .set_threading_policy(ThreadingPolicy::Single)
        .set_workload_strategy(if prefer_quality != 0 {
            WorkloadStrategy::PreferQuality
        } else {
            WorkloadStrategy::PreferSpeed
        });
    let src_size = ImageSize::new(src_width, src_height);
    let dst_size = ImageSize::new(dst_width, dst_height);
    let done = match channels {
        4 => (|| {
            let store = ImageStore::<u8, 4>::borrow(src, src_width, src_height).ok()?;
            let mut target = ImageStoreMut::<u8, 4>::borrow(dst, dst_width, dst_height).ok()?;
            let plan = scaler
                .plan_rgba_resampling(src_size, dst_size, premultiply != 0)
                .ok()?;
            plan.resample(&store, &mut target).ok()
        })(),
        3 => (|| {
            let store = ImageStore::<u8, 3>::borrow(src, src_width, src_height).ok()?;
            let mut target = ImageStoreMut::<u8, 3>::borrow(dst, dst_width, dst_height).ok()?;
            let plan = scaler.plan_rgb_resampling(src_size, dst_size).ok()?;
            plan.resample(&store, &mut target).ok()
        })(),
        _ => (|| {
            let store = ImageStore::<u8, 1>::borrow(src, src_width, src_height).ok()?;
            let mut target = ImageStoreMut::<u8, 1>::borrow(dst, dst_width, dst_height).ok()?;
            let plan = scaler.plan_planar_resampling(src_size, dst_size).ok()?;
            plan.resample(&store, &mut target).ok()
        })(),
    };
    done.is_none() as u32
}
