mod decoder;
mod dino;
mod dit;
pub mod io;
pub mod mesh;
mod ops;
#[cfg(feature = "vulkan")]
mod project;
#[cfg(feature = "vulkan")]
mod resident;
pub mod texture;
mod weights;
use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};
use std::path::Path;
use weights::Weights;

pub struct Options {
    pub resolution: usize,
    pub steps: usize,
    pub guidance: f32,
    pub seed: u32,
    pub max_tokens: usize,
    pub vulkan: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            resolution: 512,
            steps: 15,
            guidance: 4.,
            seed: 2026,
            max_tokens: 180_000,
            vulkan: false,
        }
    }
}

fn sample(
    w: &Weights,
    coords: &[[usize; 3]],
    cond: &Tensor,
    opt: &Options,
    mut progress: impl FnMut(usize, usize) -> Result<()>,
) -> Result<Vec<f32>> {
    #[cfg(feature = "vulkan")]
    if let Some(gpu) = &w.gpu
        && resident::fits(gpu, coords.len())
    {
        return resident::sample(w, gpu, coords, cond, opt, &mut progress);
    }
    sample_host(w, coords, cond, opt, &mut progress)
}

fn sample_host(
    w: &Weights,
    coords: &[[usize; 3]],
    cond: &Tensor,
    opt: &Options,
    progress: &mut impl FnMut(usize, usize) -> Result<()>,
) -> Result<Vec<f32>> {
    let mut rng = mage_inference::noise::Noise::new(opt.seed);
    let shape = (coords.len(), 512);
    let mut noise = || Tensor::from_vec(rng.latent(coords.len() * 512), shape, &Device::Cpu);
    let mut state = noise()?;
    let null = cond.zeros_like()?;
    for i in 0..opt.steps {
        let t = i as f32 / opt.steps as f32;
        let mut clean = dit::predict(w, coords, &state, cond, t)?;
        if opt.guidance > 1. && t > 0.1 && t < 0.9 {
            let base = dit::predict(w, coords, &state, &null, t)?;
            clean = (&base + ((clean - &base)? * opt.guidance as f64)?)?;
        }
        state = clean.clamp(-1f32, 1f32)?;
        if i + 1 < opt.steps {
            let next = (i + 1) as f64 / opt.steps as f64;
            state = ((state * next)? + (noise()? * (1. - next))?)?;
        }
        progress(i + 1, opt.steps)?;
    }
    Ok(state.flatten_all()?.to_vec1()?)
}

/// Refine one mesh with one resolution-specific geometry checkpoint.
pub fn refine(
    coarse: &mesh::Mesh,
    image: &Path,
    encoder: &Path,
    geometry: &Path,
    opt: &Options,
    mut progress: impl FnMut(usize, usize),
) -> Result<mesh::Mesh> {
    refine_checked(coarse, image, encoder, geometry, opt, |step, total| {
        progress(step, total);
        Ok(())
    })
}

/// Return an error from the step callback to stop before the next step or extraction.
pub fn refine_checked(
    coarse: &mesh::Mesh,
    image: &Path,
    encoder: &Path,
    geometry: &Path,
    opt: &Options,
    progress: impl FnMut(usize, usize) -> Result<()>,
) -> Result<mesh::Mesh> {
    ensure!(
        matches!(opt.resolution, 512 | 1024 | 1536),
        "expected 512, 1024 or 1536"
    );
    ensure!(
        opt.steps > 0 && opt.guidance.is_finite() && opt.guidance >= 0.,
        "invalid sampling settings"
    );
    let grid = mesh::patch_grid(coarse, opt.resolution, opt.max_tokens)?;
    let coords = &grid.coords;
    ensure!(!coords.is_empty(), "no surface patches");
    let w = Weights::load(geometry, opt.vulkan, opt.resolution)?;
    let cond = dino::encode(encoder, image, opt.resolution, Some(&w))?;
    let sdf = sample(&w, coords, &cond, opt, progress)?;
    drop(w);
    let mut mesh = mesh::extract(
        coords,
        &sdf,
        opt.resolution,
        if opt.resolution == 512 { 0.1 } else { 0. },
    )?;
    grid.restore(&mut mesh);
    Ok(mesh)
}

#[test]
#[ignore = "requires DIRECT3D_WEIGHTS and DIRECT3D_IMAGE"]
fn checkpoint_smoke() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var("DIRECT3D_WEIGHTS")?);
    let image = std::env::var("DIRECT3D_IMAGE")?;
    let opt = Options {
        steps: 1,
        vulkan: cfg!(feature = "vulkan"),
        ..Options::default()
    };
    let w = Weights::load(&root.join("shape.safetensors"), opt.vulkan, 512)?;
    let cond = dino::encode(&root.join("dino.gguf"), Path::new(&image), 512, Some(&w))?;
    ensure!(cond.dims2()? == (1029, 5120));
    let coords = [[15, 16, 16], [16, 16, 16], [32, 32, 32]];
    let sdf = sample(&w, &coords, &cond, &opt, |_, _| Ok(()))?;
    #[cfg(feature = "vulkan")]
    {
        let guided = Options { steps: 2, ..opt };
        let expected = sample_host(&w, &coords, &cond, &guided, &mut |_, _| Ok(()))?;
        let actual = sample(&w, &coords, &cond, &guided, |_, _| Ok(()))?;
        ensure!(actual.len() == expected.len());
        let error = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .collect::<Vec<_>>();
        eprintln!(
            "Resident SDF max error: {}",
            error.iter().copied().fold(0., f32::max)
        );
        ensure!(error.iter().all(|&e| e < 0.002));
    }
    ensure!(
        sdf.len() == 1536
            && sdf.iter().all(|s| s.is_finite())
            && sdf.windows(2).any(|a| a[0] != a[1])
    );
    eprintln!("SDF: {:?}", &sdf[..8]);
    Ok(())
}
