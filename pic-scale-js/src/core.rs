/*
 * Copyright (c) Radzivon Bartoshyk 5/2026. All rights reserved.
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
use crate::metadata::{
    Metadata, MetadataOptions, Orientation, exif_tiff, extract, inject, reset_exif_orientation,
};
use image::io::{
    DecodedAnimationAttributes, DecodedImageAttributes, DecoderPreparedImage, FormatAttributes,
    SequenceControl,
};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReaderOptions, ImageResult};

use crate::avif_enc::{AvifOptions, DynamicImageAvifExt};
use crate::heif::encode_heic;
use crate::jxl::{decode_jxl, encode_jxl, is_jxl};
use crate::transpose::apply_orientation;
use image::math::Rect;
use pic_scale::{
    ImageSize, ImageStore, ImageStoreMut, PicScaleError, ResamplingFunction, Scaler,
    ThreadingPolicy, WorkloadStrategy,
};
use std::borrow::Cow;
use std::io::Cursor;
use std::num::NonZeroUsize;

#[derive(Debug, thiserror::Error)]
pub enum PicError {
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("pic-scale error: {0:?}")]
    Scale(PicScaleError),
    #[error("unsupported format: {0}")]
    Format(String),
    #[error("HEIC encoder signalled an error: {0}")]
    HeicEncoder(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<PicScaleError> for PicError {
    fn from(e: PicScaleError) -> Self {
        PicError::Scale(e)
    }
}

pub type Result<T> = std::result::Result<T, PicError>;

/// Maps the string filter name (matching JS/Python API) to a ResamplingFunction.
pub fn parse_filter(name: &str) -> Result<ResamplingFunction> {
    match name.to_lowercase().as_str() {
        "nearest" => Ok(ResamplingFunction::Nearest),
        "bilinear" => Ok(ResamplingFunction::Bilinear),
        "bicubic" => Ok(ResamplingFunction::Bicubic),
        "lanczos" | "lanczos3" => Ok(ResamplingFunction::Lanczos3),
        "lanczos2" => Ok(ResamplingFunction::Lanczos2),
        "lanczos4" => Ok(ResamplingFunction::Lanczos4),
        "box" => Ok(ResamplingFunction::Box),
        "hamming" => Ok(ResamplingFunction::Hamming),
        "mitchell" => Ok(ResamplingFunction::MitchellNetravalli),
        "catmull_rom" | "catmullrom" => Ok(ResamplingFunction::CatmullRom),
        "gaussian" => Ok(ResamplingFunction::Gaussian),
        "hann" => Ok(ResamplingFunction::Hann),
        "mks2013" | "magic_kernel_sharp_2013" => Ok(ResamplingFunction::MagicKernelSharp2013),
        "mks2021" | "magic_kernel_sharp_2021" => Ok(ResamplingFunction::MagicKernelSharp2021),
        other => Err(PicError::Format(format!("Unknown filter '{other}'"))),
    }
}

pub struct EncodeOptions {
    pub format: String,
    pub quality: u8, // JPEG quality 1–100; HEIF/AVIF quality 1–100
}

impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions {
            format: "png".into(),
            quality: 85,
        }
    }
}

/// Returns true if the format string targets HEIF or AVIF output,
/// which is handled by libheif rather than the image crate.
pub(crate) fn is_heif_format(fmt: &str) -> bool {
    matches!(fmt.to_lowercase().as_str(), "heic" | "heif")
}

pub(crate) fn is_avif_format(fmt: &str) -> bool {
    matches!(fmt.to_lowercase().as_str(), "avif" | "avifs")
}

pub fn is_jxl_format(fmt: &str) -> bool {
    matches!(fmt.to_lowercase().as_str(), "jxl" | "jpegxl")
}

pub fn parse_format(fmt: &str) -> Result<ImageFormat> {
    match fmt.to_lowercase().as_str() {
        "jpg" | "jpeg" => Ok(ImageFormat::Jpeg),
        "png" => Ok(ImageFormat::Png),
        "webp" => Ok(ImageFormat::WebP),
        "tiff" | "tif" => Ok(ImageFormat::Tiff),
        "bmp" => Ok(ImageFormat::Bmp),
        "ico" => Ok(ImageFormat::Ico),
        "qoi" => Ok(ImageFormat::Qoi),
        "heic" | "heif" | "avif" | "avifs" => Err(PicError::Format(
            "Use encode_heif() for HEIC/HEIF/AVIF output".into(),
        )),
        other => Err(PicError::Format(format!("Unknown format '{other}'"))),
    }
}

/// Detect AVIF by the ISOBMFF `ftyp` box at offset 4–12.
/// AVIF shares the ISOBMFF container with HEIC/HEIF but is a distinct format
/// based on AV1 compression rather than HEVC.
fn is_avif(bytes: &[u8]) -> bool {
    if bytes.len() < 12 {
        return false;
    }
    if &bytes[4..8] != b"ftyp" {
        return false;
    }
    matches!(&bytes[8..12], b"avif" | b"avis")
}

/// Detect HEIC/HEIF by the ISOBMFF `ftyp` box at offset 4–12.
fn is_heic(bytes: &[u8]) -> bool {
    if bytes.len() < 12 {
        return false;
    }
    if &bytes[4..8] != b"ftyp" {
        return false;
    }
    matches!(
        &bytes[8..12],
        b"heic"
            | b"heix"
            | b"hevc"
            | b"hevx"
            | b"mif1"
            | b"msf1"
            | b"miaf"
            | b"MiHE"
            | b"avif"
            | b"avis"
    )
}

/// Forwards to the wrapped decoder, adding what `ImageReader::decode` would do
/// around `prepare_image` and `DynamicImage::from_decoder` does not:
/// - reserves the output buffer against the default [`image::Limits`]
///   (512 MiB), so a small file declaring huge dimensions fails with a limits
///   error instead of allocating the buffer;
/// - records the ICC profile, which some decoders only report between
///   preparing and reading the image.
struct IccCapture<'a, D> {
    inner: D,
    icc: &'a mut Option<Vec<u8>>,
}

impl<D: ImageDecoder> ImageDecoder for IccCapture<'_, D> {
    fn set_limits(&mut self, limits: image::Limits) -> ImageResult<()> {
        self.inner.set_limits(limits)
    }
    fn format_attributes(&self) -> FormatAttributes {
        self.inner.format_attributes()
    }
    fn animation_attributes(&mut self) -> Option<DecodedAnimationAttributes> {
        self.inner.animation_attributes()
    }
    fn prepare_image(&mut self) -> ImageResult<DecoderPreparedImage> {
        let prepared = self.inner.prepare_image()?;
        image::Limits::default().reserve(prepared.total_bytes())?;
        // A missing, unsupported or malformed profile must not fail the decode.
        *self.icc = self.inner.icc_profile().ok().flatten();
        Ok(prepared)
    }
    fn read_image(&mut self, buf: &mut [u8]) -> ImageResult<DecodedImageAttributes> {
        self.inner.read_image(buf)
    }
    fn icc_profile(&mut self) -> ImageResult<Option<Vec<u8>>> {
        self.inner.icc_profile()
    }
    fn exif_metadata(&mut self) -> ImageResult<Option<Vec<u8>>> {
        self.inner.exif_metadata()
    }
    fn xmp_metadata(&mut self) -> ImageResult<Option<Vec<u8>>> {
        self.inner.xmp_metadata()
    }
    fn iptc_metadata(&mut self) -> ImageResult<Option<Vec<u8>>> {
        self.inner.iptc_metadata()
    }
    fn more_images(&self) -> SequenceControl {
        self.inner.more_images()
    }
    fn finish(&mut self) -> ImageResult<()> {
        self.inner.finish()
    }
}

/// Decoded image held in memory. Wraps a `DynamicImage` and exposes
/// decode / resize / encode operations that work on both NAPI and WASM targets.
#[derive(Clone)]
pub struct CoreImage {
    pub inner: DynamicImage,
    pub metadata: Option<Metadata>,
}

unsafe impl Send for CoreImage {}
unsafe impl Sync for CoreImage {}

impl CoreImage {
    /// Decode an image from raw bytes (any supported format).
    ///
    /// On native targets, HEIC/HEIF is handled by `libheif-rs` which registers
    /// itself as a decoder hook into `image`'s `ImageReader` via its `image`
    /// feature. YUV planar data is converted via the `yuv` crate's SIMD paths.
    /// On WASM, HEIC is not supported.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut meta = extract(bytes);

        // HEIC/HEIF: detect by ISOBMFF ftyp box and decode with hpvcd.
        // The image crate has no native HEIC support so we bypass ImageReader.
        if is_heic(bytes) && !is_avif(bytes) {
            // hpvcd applies irot/imir itself.
            meta.orientation = Orientation::Normal;
            use crate::heif::decode_heic;
            let (img, icc) = decode_heic(bytes)?;
            meta.icc = icc.or(meta.icc);
            return Ok(CoreImage {
                inner: img,
                metadata: Some(meta),
            });
        }
        if is_jxl(bytes) {
            let (img, icc) = decode_jxl(bytes)?;
            meta.icc = icc.or(meta.icc);
            return Ok(CoreImage {
                inner: img,
                metadata: Some(meta),
            });
        }

        // Decode through the raw decoder: `ImageReader::decode` would already
        // apply the EXIF orientation, and `auto_oriented` applies it again.
        // `meta.orientation` (read above) keeps it for the `autoOrient` option.
        let reader = ImageReaderOptions::new(Cursor::new(bytes)).with_guessed_format()?;
        let is_tiff = reader.format() == Some(ImageFormat::Tiff);
        let decoder = reader.into_decoder()?;
        let mut decoder_icc = None;
        let img = DynamicImage::from_decoder(IccCapture {
            inner: decoder,
            icc: &mut decoder_icc,
        })?;
        if is_tiff && decoder_icc.is_none() {
            // The pinned `image` TIFF decoder only answers `icc_profile` before
            // its first `prepare_image` (later the tag lookup fails), so read it
            // from a fresh decoder, which parses just the first IFD.
            decoder_icc = image::codecs::tiff::TiffDecoder::new(Cursor::new(bytes))
                .ok()
                .and_then(|mut d| d.icc_profile().ok().flatten());
        }
        // JPEG/PNG/WebP profiles were already read by `extract`; this adds the
        // formats it does not parse (AVIF, TIFF, ...).
        if meta.icc.is_none() {
            meta.icc = decoder_icc;
        }
        Ok(CoreImage {
            inner: img,
            metadata: Some(meta),
        })
    }

    /// Decode an image from a file path (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &str) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    pub fn width(&self) -> u32 {
        self.inner.width()
    }
    pub fn height(&self) -> u32 {
        self.inner.height()
    }
    pub fn channels(&self) -> u8 {
        self.inner.color().channel_count()
    }

    /// Resize to `(dst_w, dst_h)` using the named filter.
    /// `premultiply_alpha` only affects images with an alpha channel.
    pub fn resize(
        &self,
        dst_w: u32,
        dst_h: u32,
        filter: &str,
        premultiply_alpha: bool,
        workers: usize,
    ) -> Result<CoreImage> {
        if dst_w == 0 || dst_h == 0 {
            return Err(PicError::Scale(PicScaleError::Generic(
                "Dst width and height cannot be 0".to_string(),
            )));
        }
        let area_ok = isize::try_from(dst_w)
            .ok()
            .zip(isize::try_from(dst_h).ok())
            .and_then(|(w, h)| w.checked_mul(h))
            .is_some();
        if !area_ok {
            return Err(PicError::Scale(PicScaleError::Generic(
                "Dst width or height overflows isize".to_string(),
            )));
        }
        let func = parse_filter(filter)?;
        let threading = match workers {
            0 => ThreadingPolicy::Adaptive,
            1 => ThreadingPolicy::Single,
            n => ThreadingPolicy::Fixed(n),
        };
        let scaler = Scaler::new(func)
            .set_threading_policy(threading)
            .set_workload_strategy(WorkloadStrategy::PreferSpeed);

        let src_size = ImageSize::new(self.width() as usize, self.height() as usize);
        let dst_size = ImageSize::new(dst_w as usize, dst_h as usize);

        let resized = match &self.inner {
            DynamicImage::ImageLuma8(img) => {
                let store = ImageStore::<u8, 1>::from_slice(
                    img.as_raw(),
                    self.width() as usize,
                    self.height() as usize,
                )?;
                let mut dst = ImageStoreMut::<u8, 1>::alloc(dst_w as usize, dst_h as usize);
                scaler
                    .plan_planar_resampling(src_size, dst_size)?
                    .resample(&store, &mut dst)?;
                DynamicImage::ImageLuma8(
                    image::GrayImage::from_raw(dst_w, dst_h, dst.buffer.borrow().to_vec()).unwrap(),
                )
            }
            DynamicImage::ImageLumaA8(img) => {
                let store = ImageStore::<u8, 2>::from_slice(
                    img.as_raw(),
                    self.width() as usize,
                    self.height() as usize,
                )?;
                let mut dst = ImageStoreMut::<u8, 2>::alloc(dst_w as usize, dst_h as usize);
                scaler
                    .plan_gray_alpha_resampling(src_size, dst_size, premultiply_alpha)?
                    .resample(&store, &mut dst)?;
                DynamicImage::ImageLumaA8(
                    image::GrayAlphaImage::from_raw(dst_w, dst_h, dst.buffer.borrow().to_vec())
                        .unwrap(),
                )
            }
            DynamicImage::ImageRgb8(img) => {
                let store = ImageStore::<u8, 3>::from_slice(
                    img.as_raw(),
                    self.width() as usize,
                    self.height() as usize,
                )?;
                let mut dst = ImageStoreMut::<u8, 3>::alloc(dst_w as usize, dst_h as usize);
                scaler
                    .plan_rgb_resampling(src_size, dst_size)?
                    .resample(&store, &mut dst)?;
                DynamicImage::ImageRgb8(
                    image::RgbImage::from_raw(dst_w, dst_h, dst.buffer.borrow().to_vec()).unwrap(),
                )
            }
            DynamicImage::ImageRgba8(img) => {
                let store = ImageStore::<u8, 4>::from_slice(
                    img.as_raw(),
                    self.width() as usize,
                    self.height() as usize,
                )?;
                let mut dst = ImageStoreMut::<u8, 4>::alloc(dst_w as usize, dst_h as usize);
                scaler
                    .plan_rgba_resampling(src_size, dst_size, premultiply_alpha)?
                    .resample(&store, &mut dst)?;
                DynamicImage::ImageRgba8(
                    image::RgbaImage::from_raw(dst_w, dst_h, dst.buffer.borrow().to_vec()).unwrap(),
                )
            }
            // ── u16 variants ────────────────────────────────────────────────
            DynamicImage::ImageLuma16(img) => {
                let store = ImageStore::<u16, 1>::from_slice(
                    img.as_raw(),
                    self.width() as usize,
                    self.height() as usize,
                )?;
                let mut dst =
                    ImageStoreMut::<u16, 1>::alloc_with_depth(dst_w as usize, dst_h as usize, 16);
                scaler
                    .plan_planar_resampling16(src_size, dst_size, 16)?
                    .resample(&store, &mut dst)?;
                DynamicImage::ImageLuma16(
                    image::ImageBuffer::from_raw(dst_w, dst_h, dst.buffer.borrow().to_vec())
                        .unwrap(),
                )
            }
            DynamicImage::ImageLumaA16(img) => {
                let store = ImageStore::<u16, 2>::from_slice(
                    img.as_raw(),
                    self.width() as usize,
                    self.height() as usize,
                )?;
                let mut dst =
                    ImageStoreMut::<u16, 2>::alloc_with_depth(dst_w as usize, dst_h as usize, 16);
                scaler
                    .plan_gray_alpha_resampling16(src_size, dst_size, premultiply_alpha, 16)?
                    .resample(&store, &mut dst)?;
                DynamicImage::ImageLumaA16(
                    image::ImageBuffer::from_raw(dst_w, dst_h, dst.buffer.borrow().to_vec())
                        .unwrap(),
                )
            }
            DynamicImage::ImageRgb16(img) => {
                let store = ImageStore::<u16, 3>::from_slice(
                    img.as_raw(),
                    self.width() as usize,
                    self.height() as usize,
                )?;
                let mut dst =
                    ImageStoreMut::<u16, 3>::alloc_with_depth(dst_w as usize, dst_h as usize, 16);
                scaler
                    .plan_rgb_resampling16(src_size, dst_size, 16)?
                    .resample(&store, &mut dst)?;
                DynamicImage::ImageRgb16(
                    image::ImageBuffer::from_raw(dst_w, dst_h, dst.buffer.borrow().to_vec())
                        .unwrap(),
                )
            }
            DynamicImage::ImageRgba16(img) => {
                let store = ImageStore::<u16, 4>::from_slice(
                    img.as_raw(),
                    self.width() as usize,
                    self.height() as usize,
                )?;
                let mut dst =
                    ImageStoreMut::<u16, 4>::alloc_with_depth(dst_w as usize, dst_h as usize, 16);
                scaler
                    .plan_rgba_resampling16(src_size, dst_size, premultiply_alpha, 16)?
                    .resample(&store, &mut dst)?;
                DynamicImage::ImageRgba16(
                    image::ImageBuffer::from_raw(dst_w, dst_h, dst.buffer.borrow().to_vec())
                        .unwrap(),
                )
            }
            // ── f32 variants ─────────────────────────────────────────────────
            DynamicImage::ImageRgb32F(img) => {
                let store = ImageStore::<f32, 3>::from_slice(
                    img.as_raw(),
                    self.width() as usize,
                    self.height() as usize,
                )?;
                let mut dst = ImageStoreMut::<f32, 3>::alloc(dst_w as usize, dst_h as usize);
                scaler
                    .plan_rgb_resampling_f32(src_size, dst_size)?
                    .resample(&store, &mut dst)?;
                DynamicImage::ImageRgb32F(
                    image::ImageBuffer::from_raw(dst_w, dst_h, dst.buffer.borrow().to_vec())
                        .unwrap(),
                )
            }
            DynamicImage::ImageRgba32F(img) => {
                let store = ImageStore::<f32, 4>::from_slice(
                    img.as_raw(),
                    self.width() as usize,
                    self.height() as usize,
                )?;
                let mut dst = ImageStoreMut::<f32, 4>::alloc(dst_w as usize, dst_h as usize);
                scaler
                    .plan_rgba_resampling_f32(src_size, dst_size, premultiply_alpha)?
                    .resample(&store, &mut dst)?;
                DynamicImage::ImageRgba32F(
                    image::ImageBuffer::from_raw(dst_w, dst_h, dst.buffer.borrow().to_vec())
                        .unwrap(),
                )
            }
            // fallback: convert to RGBA8 and resize
            other => {
                let rgba = other.to_rgba8();
                let store = ImageStore::<u8, 4>::from_slice(
                    rgba.as_raw(),
                    self.width() as usize,
                    self.height() as usize,
                )?;
                let mut dst = ImageStoreMut::<u8, 4>::alloc(dst_w as usize, dst_h as usize);
                scaler
                    .plan_rgba_resampling(src_size, dst_size, premultiply_alpha)?
                    .resample(&store, &mut dst)?;
                DynamicImage::ImageRgba8(
                    image::RgbaImage::from_raw(dst_w, dst_h, dst.buffer.borrow().to_vec()).unwrap(),
                )
            }
        };

        Ok(CoreImage {
            inner: resized,
            metadata: self.metadata.clone(),
        })
    }

    /// Encode the image to bytes in the given format (no metadata).
    #[allow(unused)]
    pub fn encode(&self, opts: &EncodeOptions) -> Result<Vec<u8>> {
        self.encode_with_metadata(opts, None, &MetadataOptions::strip())
    }

    /// Encode and optionally inject metadata from the source into the output.
    pub fn encode_with_metadata(
        &self,
        opts: &EncodeOptions,
        src_meta: Option<&Metadata>,
        meta_opts: &MetadataOptions,
    ) -> Result<Vec<u8>> {
        let fmt_lower = opts.format.to_lowercase();
        let quality = opts.quality.clamp(1, 100);

        // ICC/EXIF for encoders that embed metadata themselves (HEIF, AVIF, JXL).
        // Those containers take the raw TIFF stream, not the JPEG APP1 payload.
        let icc = src_meta
            .and_then(|m| m.icc.as_deref())
            .filter(|_| meta_opts.icc);
        let exif = src_meta
            .and_then(|m| m.exif.as_deref())
            .filter(|_| meta_opts.exif)
            .map(exif_tiff);

        if is_heif_format(&fmt_lower) {
            return encode_heic(&self.inner, quality, icc, exif);
        }
        if is_avif_format(&fmt_lower) {
            let mut cfg = maroontree::EncodeConfig::new()
                .with_quality(quality)
                .with_threads(
                    std::thread::available_parallelism()
                        .unwrap_or(NonZeroUsize::new(1).unwrap())
                        .get(),
                );
            if let Some(icc) = icc {
                cfg = cfg.with_icc_profile(icc.to_vec());
            }
            if let Some(exif) = exif {
                cfg = cfg.with_exif(exif.to_vec());
            }
            let opts = AvifOptions::new(cfg);
            let encoded = self.inner.encode_av1_avif_with_options(opts).map_err(|x| {
                PicError::Format(format!(
                    "AVIF encoding failed with an error: {:?}",
                    x.to_string()
                ))
            })?;
            return Ok(encoded);
        }
        if is_jxl_format(&fmt_lower) {
            return encode_jxl(&self.inner, quality, icc, exif);
        }

        let fmt = parse_format(&opts.format)?;
        let mut buf = match encode_image_crate(&self.inner, fmt, quality) {
            // Some encoders accept only a subset of pixel types (QOI: RGB8/RGBA8,
            // TIFF: no LA8, ICO: no float). Retry with an 8-bit RGB(A) copy.
            Err(PicError::Image(image::ImageError::Unsupported(_))) => {
                let fallback = if self.inner.color().has_alpha() {
                    DynamicImage::ImageRgba8(self.inner.to_rgba8())
                } else {
                    DynamicImage::ImageRgb8(self.inner.to_rgb8())
                };
                encode_image_crate(&fallback, fmt, quality)?
            }
            r => r?,
        };

        if let Some(meta) = src_meta {
            buf = inject(buf, meta, meta_opts)?;
        }
        Ok(buf)
    }

    /// Returns the image with its EXIF orientation baked into the pixels when
    /// `auto_orient` is set. The returned metadata is marked upright (the
    /// orientation field and the EXIF Orientation tag are reset to 1) so that
    /// neither a later resize nor a viewer rotates the pixels a second time.
    pub fn auto_oriented(&self, auto_orient: bool) -> Cow<'_, CoreImage> {
        let orientation = self
            .metadata
            .as_ref()
            .map(|m| m.orientation)
            .unwrap_or(Orientation::Normal);
        if !auto_orient || orientation.is_normal() {
            return Cow::Borrowed(self);
        }
        let metadata = self.metadata.clone().map(|mut m| {
            m.orientation = Orientation::Normal;
            if let Some(exif) = m.exif.as_mut() {
                reset_exif_orientation(exif);
            }
            m
        });
        Cow::Owned(CoreImage {
            inner: apply_orientation(self.inner.clone(), orientation),
            metadata,
        })
    }

    /// Save to a file path (native only). Injects the metadata selected by `meta_opts`.
    /// Supports all formats including HEIC, HEIF, and AVIF via libheif.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save(&self, path: &str, quality: u8, meta_opts: &MetadataOptions) -> Result<()> {
        let ext = std::path::Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("png");
        let opts = EncodeOptions {
            format: ext.to_string(),
            quality,
        };
        let bytes = self.encode_with_metadata(&opts, self.metadata.as_ref(), meta_opts)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

fn encode_image_crate(img: &DynamicImage, fmt: ImageFormat, quality: u8) -> Result<Vec<u8>> {
    if fmt == ImageFormat::Jpeg {
        return encode_jpeg(img, quality);
    }
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), fmt)?;
    Ok(buf)
}

/// Baseline JPEG via jhm17 with rate-distortion optimized (trellis)
/// quantization and optimized Huffman tables.
///
/// JPEG is 8-bit and has no alpha: grayscale images (with or without alpha)
/// are encoded as one-component luma, everything else as YCbCr. Alpha is
/// dropped and deeper samples are reduced to 8 bits. Metadata is injected
/// afterwards by [`inject`].
fn encode_jpeg(img: &DynamicImage, quality: u8) -> Result<Vec<u8>> {
    use jhm17::{ColorType, Encoder, RdoOptions};

    let too_large = || {
        PicError::Format(format!(
            "JPEG supports at most 65535x65535 pixels, got {}x{}",
            img.width(),
            img.height()
        ))
    };
    let width = u16::try_from(img.width()).map_err(|_| too_large())?;
    let height = u16::try_from(img.height()).map_err(|_| too_large())?;

    let converted: Cow<'_, [u8]>;
    let color_type = match img {
        DynamicImage::ImageLuma8(i) => {
            converted = Cow::Borrowed(i.as_raw());
            ColorType::Luma
        }
        DynamicImage::ImageRgb8(i) => {
            converted = Cow::Borrowed(i.as_raw());
            ColorType::Rgb
        }
        DynamicImage::ImageRgba8(i) => {
            converted = Cow::Borrowed(i.as_raw());
            ColorType::Rgba
        }
        other if !other.color().has_color() => {
            converted = Cow::Owned(other.to_luma8().into_raw());
            ColorType::Luma
        }
        other => {
            converted = Cow::Owned(other.to_rgb8().into_raw());
            ColorType::Rgb
        }
    };

    let mut buf = Vec::new();
    let mut encoder = Encoder::new(&mut buf, quality);
    encoder.set_optimized_huffman_tables(true);
    encoder.set_rdo(Some(RdoOptions::default()));
    encoder
        .encode(&converted, width, height, color_type)
        .map_err(|e| PicError::Format(format!("JPEG encoding failed: {e}")))?;
    Ok(buf)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResizeMode {
    /// Stretch to exact (width, height) — ignores aspect ratio.
    Fill,
    /// Scale uniformly to fit inside the box; pad with `bg_color`.
    Fit,
    /// Scale uniformly to cover the box; crop excess from the centre.
    Cover,
    /// Scale to match target width; height adjusts proportionally.
    FitWidth,
    /// Scale to match target height; width adjusts proportionally.
    FitHeight,
}

impl ResizeMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "fill" => Ok(ResizeMode::Fill),
            "fit" => Ok(ResizeMode::Fit),
            "cover" => Ok(ResizeMode::Cover),
            "fit_width" | "fitwidth" => Ok(ResizeMode::FitWidth),
            "fit_height" | "fitheight" => Ok(ResizeMode::FitHeight),
            other => Err(PicError::Format(format!("Unknown resize mode '{other}'"))),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BgColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

fn compute_geometry(
    src_w: u32,
    src_h: u32,
    box_w: u32,
    box_h: u32,
    mode: ResizeMode,
) -> (u32, u32, u32, u32, u32, u32) {
    match mode {
        ResizeMode::Fill => (0, 0, src_w, src_h, box_w, box_h),
        ResizeMode::FitWidth => {
            let scale = box_w as f64 / src_w as f64;
            let h = (src_h as f64 * scale).round() as u32;
            (0, 0, src_w, src_h, box_w, h.max(1))
        }
        ResizeMode::FitHeight => {
            let scale = box_h as f64 / src_h as f64;
            let w = (src_w as f64 * scale).round() as u32;
            (0, 0, src_w, src_h, w.max(1), box_h)
        }
        ResizeMode::Fit => {
            let scale = (box_w as f64 / src_w as f64).min(box_h as f64 / src_h as f64);
            let w = (src_w as f64 * scale).round() as u32;
            let h = (src_h as f64 * scale).round() as u32;
            (0, 0, src_w, src_h, w.max(1), h.max(1))
        }
        ResizeMode::Cover => {
            let scale = (box_w as f64 / src_w as f64).max(box_h as f64 / src_h as f64);
            let crop_w = ((box_w as f64 / scale).round() as u32).clamp(1, src_w);
            let crop_h = ((box_h as f64 / scale).round() as u32).clamp(1, src_h);
            let crop_x = (src_w.saturating_sub(crop_w)) / 2;
            let crop_y = (src_h.saturating_sub(crop_h)) / 2;
            (crop_x, crop_y, crop_w, crop_h, box_w, box_h)
        }
    }
}

impl CoreImage {
    #[allow(clippy::too_many_arguments)]
    pub fn resize_mode(
        &self,
        box_w: u32,
        box_h: u32,
        filter: &str,
        mode: ResizeMode,
        premultiply_alpha: bool,
        workers: usize,
        bg: BgColor,
    ) -> Result<CoreImage> {
        let needs_w = mode != ResizeMode::FitHeight;
        let needs_h = mode != ResizeMode::FitWidth;
        if (needs_w && box_w == 0) || (needs_h && box_h == 0) {
            return Err(PicError::Scale(PicScaleError::Generic(
                "Dst width and height cannot be 0".to_string(),
            )));
        }
        let src_w = self.width();
        let src_h = self.height();
        if src_w == 0 || src_h == 0 {
            return Err(PicError::Scale(PicScaleError::ZeroImageDimensions));
        }
        let (crop_x, crop_y, crop_w, crop_h, scale_w, scale_h) =
            compute_geometry(src_w, src_h, box_w, box_h, mode);

        let cropped = if crop_x != 0 || crop_y != 0 || crop_w != src_w || crop_h != src_h {
            Cow::Owned(CoreImage {
                inner: self.inner.crop(Rect {
                    x: crop_x,
                    y: crop_y,
                    width: crop_w,
                    height: crop_h,
                }),
                metadata: self.metadata.clone(),
            })
        } else {
            Cow::Borrowed(self)
        };

        let scaled = cropped.resize(scale_w, scale_h, filter, premultiply_alpha, workers)?;

        if mode == ResizeMode::Fit && (scale_w != box_w || scale_h != box_h) {
            let paste_x = (box_w.saturating_sub(scale_w)) / 2;
            let paste_y = (box_h.saturating_sub(scale_h)) / 2;
            return Ok(CoreImage {
                inner: pad_to_box(&scaled.inner, box_w, box_h, paste_x, paste_y, bg),
                metadata: self.metadata.clone(),
            });
        }

        Ok(scaled)
    }
}

/// Places `img` at (`x`, `y`) on a `box_w`×`box_h` canvas filled with `bg`,
/// keeping the pixel type (bit depth and channel layout) of `img`.
/// Grayscale canvases use the Rec.601 luma of `bg`.
fn pad_to_box(
    img: &DynamicImage,
    box_w: u32,
    box_h: u32,
    x: u32,
    y: u32,
    bg: BgColor,
) -> DynamicImage {
    use image::imageops::replace;
    use image::{ImageBuffer, Luma, LumaA, Rgb, Rgba};

    let luma = ((299 * bg.r as u32 + 587 * bg.g as u32 + 114 * bg.b as u32 + 500) / 1000) as u8;
    let w16 = |v: u8| v as u16 * 257;
    let wf = |v: u8| v as f32 / 255.0;

    macro_rules! pad {
        ($src:expr, $px:expr, $variant:ident) => {{
            let mut canvas = ImageBuffer::from_pixel(box_w, box_h, $px);
            replace(&mut canvas, $src, x as i64, y as i64);
            DynamicImage::$variant(canvas)
        }};
    }

    match img {
        DynamicImage::ImageLuma8(i) => pad!(i, Luma([luma]), ImageLuma8),
        DynamicImage::ImageLumaA8(i) => pad!(i, LumaA([luma, bg.a]), ImageLumaA8),
        DynamicImage::ImageRgb8(i) => pad!(i, Rgb([bg.r, bg.g, bg.b]), ImageRgb8),
        DynamicImage::ImageRgba8(i) => pad!(i, Rgba([bg.r, bg.g, bg.b, bg.a]), ImageRgba8),
        DynamicImage::ImageLuma16(i) => pad!(i, Luma([w16(luma)]), ImageLuma16),
        DynamicImage::ImageLumaA16(i) => pad!(i, LumaA([w16(luma), w16(bg.a)]), ImageLumaA16),
        DynamicImage::ImageRgb16(i) => pad!(i, Rgb([w16(bg.r), w16(bg.g), w16(bg.b)]), ImageRgb16),
        DynamicImage::ImageRgba16(i) => pad!(
            i,
            Rgba([w16(bg.r), w16(bg.g), w16(bg.b), w16(bg.a)]),
            ImageRgba16
        ),
        DynamicImage::ImageRgb32F(i) => pad!(i, Rgb([wf(bg.r), wf(bg.g), wf(bg.b)]), ImageRgb32F),
        DynamicImage::ImageRgba32F(i) => pad!(
            i,
            Rgba([wf(bg.r), wf(bg.g), wf(bg.b), wf(bg.a)]),
            ImageRgba32F
        ),
        other => pad!(
            &other.to_rgba8(),
            Rgba([bg.r, bg.g, bg.b, bg.a]),
            ImageRgba8
        ),
    }
}
