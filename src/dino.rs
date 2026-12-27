//! DINOv3 ViT-H+/16 geometry conditioning from the timm GGUF.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{Device, Tensor};
use half::f16;
use image::{Rgb, RgbImage, RgbaImage, imageops};
use mage_inference::gguf::{Gguf, Kind};

use crate::weights::Weights as Model;

const PATCH: usize = 16;
const WIDTH: usize = 1280;
const HEADS: usize = 20;
const DIM: usize = WIDTH / HEADS;
const PREFIX: usize = 5;

fn composite(image: &RgbaImage) -> RgbImage {
    let (w, h) = image.dimensions();
    let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
    let mut count = 0u64;
    for (x, y, p) in image.enumerate_pixels() {
        if p[3] != 0 {
            count += 1;
            left = left.min(x);
            top = top.min(y);
            right = right.max(x + 1);
            bottom = bottom.max(y + 1);
        }
    }
    if count * 1000 < u64::from(w) * u64::from(h) {
        (left, top, right, bottom) = (0, 0, w, h);
    }
    let (width, height) = (right - left, bottom - top);
    let side = width.max(height);
    let mut square = RgbImage::from_pixel(side, side, Rgb([255; 3]));
    for y in 0..height {
        for x in 0..width {
            let p = image.get_pixel(left + x, top + y);
            let a = u16::from(p[3]);
            // The geometry pipeline reverses RGB after compositing on gray.
            let bgr =
                [p[2], p[1], p[0]].map(|c| ((127 * (255 - a) + u16::from(c) * a) / 255) as u8);
            square.put_pixel(x + (side - width) / 2, y + (side - height) / 2, Rgb(bgr));
        }
    }
    square
}

fn preprocess(path: &Path, size: usize) -> Result<Tensor> {
    let square = composite(&image::open(path)?.into_rgba8());
    let base = imageops::resize(&square, 1536, 1536, imageops::FilterType::Triangle);
    let rgb = image::DynamicImage::ImageRgb8(base).into_rgb32f();
    let n = u32::try_from(size)?;
    let rgb = imageops::resize(&rgb, n, n, imageops::FilterType::CatmullRom);
    patches(rgb, size)
}

fn texture_image(image: &RgbaImage, side: u32) -> Result<image::Rgb32FImage> {
    // Albedo uses RGB, an alpha crop and 90% coverage on a black background.
    let (mut left, mut top, mut right, mut bottom) = (image.width(), image.height(), 0, 0);
    for (x, y, pixel) in image.enumerate_pixels() {
        if pixel[3] > 127 {
            left = left.min(x);
            top = top.min(y);
            right = right.max(x + 1);
            bottom = bottom.max(y + 1);
        }
    }
    ensure!(right > left && bottom > top, "empty texture conditioning image");
    let (w, h) = (right - left, bottom - top);
    let scale = 0.9 * side as f32 / w.max(h) as f32;
    let width = (w as f32 * scale).round().max(1.) as u32;
    let height = (h as f32 * scale).round().max(1.) as u32;
    let crop = imageops::crop_imm(image, left, top, w, h).to_image();
    let rgb = image::Rgb32FImage::from_fn(w, h, |x, y| {
        let p = crop.get_pixel(x, y);
        Rgb(std::array::from_fn(|i| f32::from(p[i]) * f32::from(p[3]) / (255. * 255.)))
    });
    let foreground = imageops::resize(&rgb, width, height, imageops::FilterType::CatmullRom);
    let mut canvas = image::Rgb32FImage::new(side, side);
    imageops::replace(&mut canvas, &foreground, ((side-width)/2).into(), ((side-height)/2).into());
    Ok(canvas)
}

fn patches(mut rgb: image::Rgb32FImage, size: usize) -> Result<Tensor> {
    for p in rgb.pixels_mut() {
        for c in 0..3 {
            p[c] = (p[c] - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
        }
    }
    let grid = size / PATCH;
    // Flatten non-overlapping patches in convolution kernel order (C, H, W).
    Ok(
        Tensor::from_vec(rgb.into_raw(), (grid, PATCH, grid, PATCH, 3), &Device::Cpu)?
            .permute((0, 2, 4, 1, 3))?
            .reshape((grid * grid, 3 * PATCH * PATCH))?,
    )
}

// Stream one projection at a time rather than retaining all 32 blocks in F32.
struct Weights<'a>(Gguf, Option<&'a Model>);

impl Weights<'_> {
    fn get(&mut self, name: &str) -> Result<Tensor> {
        let info = self
            .0
            .tensors()
            .get(name)
            .with_context(|| format!("missing DINO tensor {name}"))?;
        let shape: Vec<_> = info.dims.iter().rev().map(|&d| d as usize).collect();
        let kind = info.kind;
        let bytes = self.0.read_tensor(name)?;
        let values: Vec<f32> = match kind {
            Kind::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_le_bytes(b).to_f32())
                .collect(),
            Kind::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            _ => bail!("unsupported DINO dtype {kind:?} for {name}"),
        };
        Ok(Tensor::from_vec(values, shape, &Device::Cpu)?)
    }

    fn project(&mut self, name: &str, x: &Tensor) -> Result<Tensor> {
        let name = format!("{name}.weight");
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = self.1.and_then(|w| w.gpu.as_ref()) {
            use crate::project::{Matrix, project};
            let (rows, width) = x.dims2()?;
            let info = self
                .0
                .tensors()
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            let outputs = *info.dims.last().context("empty DINO shape")? as usize;
            let kind = info.kind;
            let bytes = self.0.read_tensor(&name)?;
            let matrix = match kind {
                Kind::F16 => Matrix::F16(&bytes),
                Kind::F32 => Matrix::F32(&bytes),
                _ => bail!("unsupported DINO dtype {kind:?} for {name}"),
            };
            let y = project(
                gpu,
                &x.flatten_all()?.to_vec1::<f32>()?,
                matrix,
                width,
                outputs,
            )
            .with_context(|| format!("DINO projection {name}"))?;
            return Ok(Tensor::from_vec(y, (rows, outputs), &Device::Cpu)?);
        }
        let w = self.get(&name)?.flatten_from(1)?;
        Ok(x.matmul(&w.t()?)?)
    }

    fn linear(&mut self, name: &str, x: &Tensor) -> Result<Tensor> {
        let y = self.project(name, x)?;
        Ok(y.broadcast_add(&self.get(&format!("{name}.bias"))?)?)
    }

    fn norm(&mut self, name: &str, x: &Tensor) -> Result<Tensor> {
        Ok(crate::ops::norm(x, 1e-6)?
            .broadcast_mul(&self.get(&format!("{name}.weight"))?)?
            .broadcast_add(&self.get(&format!("{name}.bias"))?)?)
    }
}

struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    fn new(grid: usize) -> Result<Self> {
        let tokens = PREFIX + grid * grid;
        let mut cos = vec![1f32; tokens * DIM];
        let mut sin = vec![0f32; tokens * DIM];
        for i in 0..grid * grid {
            for (axis, coord) in [i / grid, i % grid].into_iter().enumerate() {
                let pos = 2. * (coord as f32 + 0.5) / grid as f32 - 1.;
                for j in 0..DIM / 4 {
                    let period = 100f32.powf(j as f32 / (DIM / 4) as f32);
                    let (s, c) = (std::f32::consts::TAU * pos / period).sin_cos();
                    let d = (PREFIX + i) * DIM + axis * DIM / 4 + j;
                    for k in [d, d + DIM / 2] {
                        cos[k] = c;
                        sin[k] = s;
                    }
                }
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (tokens, 1, DIM), &Device::Cpu)?,
            sin: Tensor::from_vec(sin, (tokens, 1, DIM), &Device::Cpu)?,
        })
    }

    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.reshape(((), HEADS, DIM))?;
        let first = x.narrow(2, 0, DIM / 2)?;
        let second = x.narrow(2, DIM / 2, DIM / 2)?;
        let rotated = Tensor::cat(&[second.neg()?, first], 2)?;
        Ok((x.broadcast_mul(&self.cos)? + rotated.broadcast_mul(&self.sin)?)?.flatten_from(1)?)
    }
}

/// Return the concatenated normalized block features, retaining CLS and all four registers.
pub fn encode(weights: &Path, image: &Path, size: usize, model: Option<&Model>) -> Result<Tensor> {
    ensure!(
        size > 0 && size.is_multiple_of(PATCH),
        "DINO size must be a positive multiple of 16"
    );
    encode_patches(weights, preprocess(image, size)?, size, model)
}

pub(crate) fn encode_texture(weights: &Path, image: &Path) -> Result<Tensor> {
    let pixels = texture_image(&image::open(image)?.into_rgba8(), 1024)?;
    encode_patches(weights, patches(pixels, 1024)?, 1024, None)
}

fn encode_patches(weights: &Path, pixels: Tensor, size: usize, model: Option<&Model>) -> Result<Tensor> {
    let mut w = Weights(Gguf::open(weights)?, model);
    let patches = w.linear("patch_embed.proj", &pixels)?;
    let cls = w.get("cls_token")?.squeeze(0)?;
    let registers = w.get("reg_token")?.squeeze(0)?;
    let mut x = Tensor::cat(&[cls, registers, patches], 0)?;
    let rope = Rope::new(size / PATCH)?;
    let mut features = Vec::new();
    for i in 0..32 {
        let b = format!("blocks.{i}");
        let y = w.norm(&format!("{b}.norm1"), &x)?;
        let qkv = w.project(&format!("{b}.attn.qkv"), &y)?;
        let q = rope.apply(&qkv.narrow(1, 0, WIDTH)?)?;
        let k = rope.apply(&qkv.narrow(1, WIDTH, WIDTH)?)?;
        let v = qkv.narrow(1, 2 * WIDTH, WIDTH)?.contiguous()?;
        let y = match w.1 {
            Some(model) => crate::ops::model_attention(model, &q, &k, &v, HEADS)?,
            None => crate::ops::attention(&q, &k, &v, HEADS)?,
        };
        let y = w.linear(&format!("{b}.attn.proj"), &y)?;
        x = x.add(&y.broadcast_mul(&w.get(&format!("{b}.gamma_1"))?)?)?;
        let y = w.norm(&format!("{b}.norm2"), &x)?;
        let gate = w.linear(&format!("{b}.mlp.fc1_g"), &y)?.silu()?;
        let hidden = gate.mul(&w.linear(&format!("{b}.mlp.fc1_x"), &y)?)?;
        let y = w.linear(&format!("{b}.mlp.fc2"), &hidden)?;
        x = x.add(&y.broadcast_mul(&w.get(&format!("{b}.gamma_2"))?)?)?;
        if matches!(i + 1, 4 | 8 | 16 | 32) {
            features.push(w.norm("norm", &x)?);
        }
    }
    Ok(Tensor::cat(&features, 1)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires DINO_GGUF and DINO_IMAGE"]
    fn encode_one_patch() -> Result<()> {
        let weights = std::env::var("DINO_GGUF")?;
        let image = std::env::var("DINO_IMAGE")?;
        let x = encode(Path::new(&weights), Path::new(&image), PATCH, None)?;
        assert_eq!(x.dims(), [PREFIX + 1, 5120]);
        assert!(x.to_vec2::<f32>()?.iter().flatten().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn cutout_is_cropped_reversed_and_padded() {
        let mut image = RgbaImage::new(5, 3);
        image.put_pixel(1, 1, image::Rgba([10, 20, 30, 255]));
        image.put_pixel(3, 1, image::Rgba([50, 60, 70, 255]));
        let square = composite(&image);
        assert_eq!(square.dimensions(), (3, 3));
        assert_eq!(square.get_pixel(0, 1).0, [30, 20, 10]);
        assert_eq!(square.get_pixel(1, 1).0, [127; 3]);
        assert_eq!(square.get_pixel(0, 0).0, [255; 3]);
    }
}
