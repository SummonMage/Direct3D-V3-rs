//! One graph per refinement. The checkpoint, image K/V and sampler state live
//! on the device until extraction. Only fresh noise and timesteps cross in.
mod attention;
mod decoder;
mod dit;

use super::{Options, Weights};
use anyhow::{Result, ensure};
use candle_core::Tensor;
use mage_inference::candle09::dispatch::Vulkan;
use safetensors::Dtype;
use std::collections::HashMap;
use mage_inference::candle09::dispatch::{Buffer,Graph as Commands};

// Decoder modulation is the largest binding (6 vec4s for each of 512 pixels).
// Each decoder dispatch uses four workgroups per token.
pub(super) fn fits(gpu: &Vulkan, rows: usize) -> bool {
    let limits = gpu.limits();
    let bytes = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size as u64);
    rows <= limits.max_compute_workgroups_per_dimension as usize / 4
        && rows <= (bytes / (12288 * 4)) as usize
}

struct Graph<'a> {
    w: &'a Weights,
    gpu: &'a Vulkan,
    commands: Commands<'a>,
    cache: HashMap<String, Buffer>,
}

impl<'a> Graph<'a> {
    fn new(w: &'a Weights, gpu: &'a Vulkan) -> Self {
        Self {w, gpu, commands: Commands::new(gpu), cache: HashMap::new()}
    }

    fn weight(&mut self, name: &str) -> Result<Buffer> {
        if let Some(buf) = self.cache.get(name) {
            return Ok(buf.clone());
        }
        let buf = self.commands.upload(self.w.data(name, Dtype::F32)?.0)?;
        self.cache.insert(name.into(), buf.clone());
        Ok(buf)
    }

    fn linear(&mut self, p: &str, x: &Buffer) -> Result<Buffer> {
        let name = format!("{p}.weight.q8");
        let (data, shape) = self.w.data(&name, Dtype::I8)?;
        let &[n, width] = shape else {
            anyhow::bail!("invalid matrix {name}")
        };
        ensure!(
            width > 0 && width % 32 == 0 && n > 0 && x.size().is_multiple_of(width as u64 * 4),
            "shape mismatch for {p}"
        );
        let rows = x.size() as usize / (width * 4);
        if !self.cache.contains_key(&name) {
            self.cache.insert(name.clone(), self.commands.upload(data)?);
        }
        let q = self.cache[&name].clone();
        let scales = self.weight(&format!("{p}.weight.s"))?;
        let bias_name = format!("{p}.bias");
        let bias = if self.w.has(&bias_name) {
            self.weight(&bias_name)?
        } else {
            self.commands.alloc(n)?
        };
        ensure!(
            scales.size() == (n * width / 8) as u64 && bias.size() == (n * 4) as u64,
            "invalid scales or bias for {p}"
        );
        let dims = self.commands.upload(bytemuck::cast_slice(&[
            (width / 32) as u32,
            rows as u32,
            n as u32,
            1,
        ]))?;
        let y = self.commands.alloc(rows * n)?;
        self.commands.run(
            crate::project::SHADER,
            "project",
            &[x, &q, &scales, &y, &dims, &bias],
            [n.div_ceil(32) as u32, rows.div_ceil(32) as u32, 1],
        )?;
        Ok(y)
    }
}

const UPDATE: &str = r#"
@group(0) @binding(0) var<storage,read> clean: array<f32>;
@group(0) @binding(1) var<storage,read> base: array<f32>;
@group(0) @binding(2) var<storage,read> noise: array<f32>;
@group(0) @binding(3) var<storage,read> params: vec2f;
@group(0) @binding(4) var<storage,read_write> state: array<f32>;
@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x;
    let prediction = base[i] + (clean[i]-base[i])*params.x;
    state[i] = clamp(prediction,-1.,1.)*params.y + noise[i]*(1.-params.y);
}
"#;

pub(super) fn sample(
    w: &Weights,
    gpu: &Vulkan,
    coords: &[[usize; 3]],
    cond: &Tensor,
    opt: &Options,
    progress: &mut impl FnMut(usize, usize) -> Result<()>,
) -> Result<Vec<f32>> {
    ensure!(cond.dims2()?.1 == 5120 && !coords.is_empty());
    let mut graph = Graph::new(w, gpu);
    let cond = graph.commands.upload(bytemuck::cast_slice(&cond.flatten_all()?.to_vec1::<f32>()?))?;
    // Null conditioning has identical K/V rows, so softmax always returns
    // the same value vector. Project and retain just one row.
    let null = graph.commands.alloc(5120)?;
    let len = coords.len() * 512;
    let mut rng = mage_inference::noise::Noise::new(opt.seed);
    let mut state = graph.commands.upload(bytemuck::cast_slice(&rng.latent(len)))?;
    for i in 0..opt.steps {
        let t = i as f32 / opt.steps as f32;
        let s = graph.transformer(coords, &state, &cond, t, false)?;
        let clean = graph.decode(coords, &state, &s)?;
        let base = if opt.guidance > 1. && t > 0.1 && t < 0.9 {
            graph.commands.flush();
            let s = graph.transformer(coords, &state, &null, t, true)?;
            graph.decode(coords, &state, &s)?
        } else {
            clean.clone()
        };
        let noise = if i + 1 == opt.steps {
            state
        } else {
            graph.commands.upload(bytemuck::cast_slice(&rng.latent(len)))?
        };
        let params = graph.commands.upload(bytemuck::cast_slice(&[
            opt.guidance,
            (i + 1) as f32 / opt.steps as f32,
        ]))?;
        state = graph.commands.alloc(len)?;
        graph.commands.run(
            UPDATE,
            "update",
            &[&clean, &base, &noise, &params, &state],
            [(len / 256) as u32, 1, 1],
        )?;
        graph.commands.flush();
        // Bound outstanding work and preserve cancellation at completed steps.
        gpu.wait()?;
        progress(i + 1, opt.steps)?;
    }
    Ok(graph.commands.read(&state)?)
}
