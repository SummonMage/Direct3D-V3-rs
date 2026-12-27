//! Sparse 1024³ albedo diffusion and embedded GLB atlas export.
mod bake;
mod surface;

use crate::{Weights, dino, dit, mesh::Mesh};
use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};
use std::{collections::BTreeMap, path::Path};
use surface::Surface;

const VOXELS: usize = 512;
const STEPS: usize = 12;

struct Layout {
    patches: Vec<[usize; 3]>,
    // Input surface coordinate order -> packed patch and local XYZ slot.
    slots: Vec<usize>,
}

impl Layout {
    fn new(coords: &[[u32; 3]]) -> Self {
        let mut indices = BTreeMap::new();
        for xyz in coords {
            indices.insert(xyz.map(|c| c as usize / 8), 0);
        }
        for (i, value) in indices.values_mut().enumerate() {
            *value = i;
        }
        let slots = coords.iter().map(|xyz| {
            let index = indices[&xyz.map(|c| c as usize / 8)];
            let [x,y,z] = xyz.map(|c| c as usize % 8);
            index * VOXELS + 64 * x + 8 * y + z
        }).collect();
        Self { patches: indices.into_keys().collect(), slots }
    }

    fn pack(&self, colors: &[[f32;3]], channels: usize) -> Result<Tensor> {
        let rows = self.patches.len();
        let mut data = vec![0f32; rows * VOXELS * channels];
        for (&slot, color) in self.slots.iter().zip(colors) {
            let start = slot * channels;
            data[start..start+3].copy_from_slice(color);
            if channels == 4 {
                data[start+3] = 1.;
            }
        }
        Ok(Tensor::from_vec(data, (rows, VOXELS * channels), &Device::Cpu)?)
    }
}

fn timestep(i: usize) -> f32 {
    // Flow schedule with time_shift=2.
    let t = i as f32 / STEPS as f32;
    t / (2. - t)
}

fn sample(
    layout: &Layout,
    seed: u32,
    mut predict: impl FnMut(&[[f32; 3]], f32) -> Result<Tensor>,
) -> Result<Vec<[f32; 3]>> {
    let mut rng = mage_inference::noise::Noise::new(seed);
    let mut colors = vec![[0.; 3]; layout.slots.len()];
    // Only retain occupied pixels between steps. Draw full patch noise, including
    // empty slots, to preserve the reference generator's indexing.
    for step in 0..STEPS {
        let t = timestep(step);
        let noise = rng.latent(layout.patches.len() * VOXELS * 3);
        for (color, &slot) in colors.iter_mut().zip(&layout.slots) {
            for c in 0..3 {
                color[c] = t * color[c] + (1. - t) * noise[3 * slot + c];
            }
        }
        drop(noise);
        let pred = predict(&colors, t)?;
        ensure!(pred.dims2()? == (layout.patches.len(), VOXELS * 3), "invalid albedo prediction");
        let pixels = pred.flatten_all()?.to_vec1::<f32>()?;
        for (color, &slot) in colors.iter_mut().zip(&layout.slots) {
            for c in 0..3 {
                let x = pixels[3 * slot + c];
                ensure!(x.is_finite(), "nonfinite albedo prediction");
                color[c] = x.clamp(-1., 1.);
            }
        }
    }
    for color in &mut colors {
        *color = color.map(|x| (x + 1.) * 0.5);
    }
    Ok(colors)
}

/// Run single-image, guidance-1 albedo sampling and write a textured GLB.
pub fn texture(
    weights: &Path,
    mesh: &Mesh,
    image: &Path,
    seed: u32,
    output: &Path,
    vulkan: bool,
) -> Result<()> {
    let checkpoint = weights.join("texture_transformers_1024/model.safetensors");
    ensure!(checkpoint.is_file(), "missing {}", checkpoint.display());
    let encoder = weights.join("dino.gguf");
    ensure!(encoder.is_file(), "missing {}", encoder.display());
    let w = Weights::load(&checkpoint, vulkan, 1024)?;
    let width = w.input_width("x_embedder")?;
    let decoder = w.input_width("decoder.input_proj")?;
    ensure!(matches!(width, 1536 | 2048) && matches!(decoder, 3 | 4),
        "expected RGB or RGB+occupancy texture projections, got {width} and {decoder}");
    let surface = Surface::new(mesh, 1024)?;
    let layout = Layout::new(&surface.coords);
    eprintln!("{} surface voxels, {} patches", surface.coords.len(), layout.patches.len());
    let cond = dino::encode_texture(&encoder, image)?;
    let mut step = 0;
    let colors = sample(&layout, seed, |colors, time| {
        step += 1;
        eprintln!("Albedo step {step}/{STEPS}");
        let x = layout.pack(colors, width / VOXELS)?;
        let pixels = if decoder == width / VOXELS {
            x.clone()
        } else {
            layout.pack(colors, decoder)?
        };
        dit::predict_patches(&w, &layout.patches, &x, &pixels, &cond, time)
    })?;
    drop(w);
    drop(cond);
    bake::save(output, mesh, &surface.normalized, |p,n| surface.sample(&colors, p, n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_order_and_occupancy() -> Result<()> {
        let layout = Layout::new(&[[8, 2, 1], [7, 7, 7], [0, 0, 0]]);
        assert_eq!(layout.patches, [[0,0,0], [1,0,0]]);
        assert_eq!(layout.slots, [529, 511, 0]);
        let rgb = [[0.,1.,2.], [3.,4.,5.], [6.,7.,8.]];
        let x = layout.pack(&rgb, 4)?.to_vec2::<f32>()?;
        assert_eq!(&x[0][..8], &[6.,7.,8.,1.,0.,0.,0.,0.]);
        assert_eq!(&x[1][68..72], &[0.,1.,2.,1.]);
        Ok(())
    }

    #[test]
    fn flow_gathers_only_surface_rgb() -> Result<()> {
        let layout = Layout::new(&[[1, 0, 0], [0, 0, 0]]);
        let mut calls = 0;
        let colors = sample(&layout, 10, |_, t| {
            assert_eq!(t, timestep(calls));
            calls += 1;
            layout.pack(&[[3., -3., 0.], [0., 1., -1.]], 3)
        })?;
        assert_eq!(calls, 12);
        assert_eq!(colors, [[1., 0., 0.5], [0.5, 1., 0.]]);
        Ok(())
    }
}
