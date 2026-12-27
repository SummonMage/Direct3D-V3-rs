//! One graph per refinement. The checkpoint, image K/V and sampler state live
//! on the device until extraction. Only fresh noise and timesteps cross in.
mod attention;
mod decoder;
mod dit;

use super::{Options, Weights};
use anyhow::{Result, ensure};
use candle_core::Tensor;
use mage_inference::gpu::Vulkan;
use safetensors::Dtype;
use std::collections::HashMap;
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

// Decoder modulation is the largest binding (6 vec4s for each of 512 pixels).
// Each decoder dispatch uses four workgroups per token.
pub(super) fn fits(gpu: &Vulkan, rows: usize) -> bool {
    let limits = gpu.device().limits();
    let bytes = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size as u64);
    rows <= limits.max_compute_workgroups_per_dimension as usize / 4
        && rows <= (bytes / (12288 * 4)) as usize
}

struct Graph<'a> {
    w: &'a Weights,
    gpu: &'a Vulkan,
    cache: HashMap<String, Buffer>,
    pipelines: HashMap<(&'static str, &'static str), wgpu::ComputePipeline>,
    commands: wgpu::CommandEncoder,
}

impl<'a> Graph<'a> {
    fn new(w: &'a Weights, gpu: &'a Vulkan) -> Self {
        Self {
            w,
            gpu,
            cache: HashMap::new(),
            pipelines: HashMap::new(),
            commands: gpu.device().create_command_encoder(&Default::default()),
        }
    }

    fn upload(&self, data: &[u8]) -> Buffer {
        self.gpu
            .device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: data,
                usage: Usage::STORAGE,
            })
    }

    fn alloc(&self, elements: usize) -> Buffer {
        self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: elements as u64 * 4,
            usage: Usage::STORAGE | Usage::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn flush(&mut self) {
        let next = self
            .gpu
            .device()
            .create_command_encoder(&Default::default());
        self.gpu
            .queue()
            .submit([std::mem::replace(&mut self.commands, next).finish()]);
    }

    fn read(&mut self, buf: &Buffer) -> Result<Vec<f32>> {
        let device = self.gpu.device();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buf.size(),
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        self.commands
            .copy_buffer_to_buffer(buf, 0, &staging, 0, Some(buf.size()));
        self.flush();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |status| {
                let _ = tx.send(status);
            });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        let result = bytemuck::cast_slice(&staging.slice(..).get_mapped_range()?).to_vec();
        staging.unmap();
        Ok(result)
    }

    fn run(
        &mut self,
        shader: &'static str,
        entry: &'static str,
        buffers: &[&Buffer],
        groups: [u32; 3],
    ) -> Result<()> {
        let device = self.gpu.device();
        let key = (shader, entry);
        if let std::collections::hash_map::Entry::Vacant(slot) = self.pipelines.entry(key) {
            let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(shader.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(error) = pollster::block_on(validation.pop()) {
                anyhow::bail!("{entry}: {error}");
            }
            slot.insert(pipeline);
        }
        let pipe = &self.pipelines[&key];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = self.commands.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        Ok(())
    }

    fn weight(&mut self, name: &str) -> Result<Buffer> {
        if let Some(buf) = self.cache.get(name) {
            return Ok(buf.clone());
        }
        let buf = self.upload(self.w.data(name, Dtype::F32)?.0);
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
            self.cache.insert(name.clone(), self.upload(data));
        }
        let q = self.cache[&name].clone();
        let scales = self.weight(&format!("{p}.weight.s"))?;
        let bias_name = format!("{p}.bias");
        let bias = if self.w.has(&bias_name) {
            self.weight(&bias_name)?
        } else {
            self.alloc(n)
        };
        ensure!(
            scales.size() == (n * width / 8) as u64 && bias.size() == (n * 4) as u64,
            "invalid scales or bias for {p}"
        );
        let dims = self.upload(bytemuck::cast_slice(&[
            (width / 32) as u32,
            rows as u32,
            n as u32,
            1,
        ]));
        let y = self.alloc(rows * n);
        self.run(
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
    let cond = graph.upload(bytemuck::cast_slice(&cond.flatten_all()?.to_vec1::<f32>()?));
    // Null conditioning has identical K/V rows, so softmax always returns
    // the same value vector. Project and retain just one row.
    let null = graph.alloc(5120);
    let len = coords.len() * 512;
    let mut rng = mage_inference::noise::Noise::new(opt.seed);
    let mut state = graph.upload(bytemuck::cast_slice(&rng.latent(len)));
    for i in 0..opt.steps {
        let t = i as f32 / opt.steps as f32;
        let s = graph.transformer(coords, &state, &cond, t, false)?;
        let clean = graph.decode(coords, &state, &s)?;
        let base = if opt.guidance > 1. && t > 0.1 && t < 0.9 {
            graph.flush();
            let s = graph.transformer(coords, &state, &null, t, true)?;
            graph.decode(coords, &state, &s)?
        } else {
            clean.clone()
        };
        let noise = if i + 1 == opt.steps {
            state
        } else {
            graph.upload(bytemuck::cast_slice(&rng.latent(len)))
        };
        let params = graph.upload(bytemuck::cast_slice(&[
            opt.guidance,
            (i + 1) as f32 / opt.steps as f32,
        ]));
        state = graph.alloc(len);
        graph.run(
            UPDATE,
            "update",
            &[&clean, &base, &noise, &params, &state],
            [(len / 256) as u32, 1, 1],
        )?;
        graph.flush();
        // Bound outstanding work and preserve cancellation at completed steps.
        gpu.device().poll(wgpu::PollType::wait_indefinitely())?;
        progress(i + 1, opt.steps)?;
    }
    graph.read(&state)
}
