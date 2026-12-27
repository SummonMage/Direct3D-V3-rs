//! One invocation per pixel. Only the 1- or 4-channel endpoints are transferred.
use crate::Weights;
use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};
use mage_inference::candle09::dispatch::{Buffer, Graph, Vulkan};

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> p: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

fn read4(i: u32) -> vec4f {
    let k = i * 4u;
    return vec4f(x[k], x[k+1u], x[k+2u], x[k+3u]);
}

fn write4(i: u32, v: vec4f) {
    for (var j = 0u; j < 4u; j++) { y[4u*i+j] = v[j]; }
}

@compute @workgroup_size(128)
fn expand(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < arrayLength(&x)) { write4(id.x, x[id.x] * p[0] + p[1]); }
}

@compute @workgroup_size(128)
fn reduce(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < arrayLength(&y)) { y[id.x] = dot(read4(id.x), p[0]) + p[1].x; }
}

// Abramowitz & Stegun 7.1.26 for erf(v/sqrt(2)), using the small tail directly.
fn gelu(v: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.23164189 * abs(v));
    let poly = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t
                 - 0.284496736)*t + 0.254829592)*t;
    let tail = 0.5 * poly * exp(-0.5*v*v);
    return v * select(tail, 1.0-tail, v >= 0.0);
}

@compute @workgroup_size(128)
fn mlp(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&x) / 4u) { return; }
    let a = read4(id.x);
    // Row-major fc1 weights, fc1 bias, fc2 weights, fc2 bias.
    var out = p[36];
    for (var g = 0u; g < 4u; g++) {
        var h: vec4f;
        for (var j = 0u; j < 4u; j++) {
            h[j] = gelu(dot(a, p[4u*g+j]) + p[16u+g][j]);
        }
        for (var j = 0u; j < 4u; j++) {
            out[j] += dot(h, p[20u+4u*j+g]);
        }
    }
    write4(id.x, out);
}
"#;

pub(super) struct Projection<'a> {
    gpu: &'a Vulkan,
    entry: &'static str,
    params: Buffer,
    width: usize,
    outputs: usize,
}

pub(super) fn prepare<'a>(
    w: &'a Weights,
    first: &str,
    second: Option<&str>,
) -> Result<Option<Projection<'a>>> {
    let Some(gpu) = &w.gpu else { return Ok(None) };
    let mut layers = Vec::new();
    for name in [Some(first), second].into_iter().flatten() {
        let weight = format!("{name}.weight");
        if w.has(&format!("{weight}.q8")) {
            return Ok(None);
        }
        let weight = w.get(&weight)?;
        let bias = format!("{name}.bias");
        let bias = if w.has(&bias) {
            w.get(&bias)?
        } else {
            Tensor::zeros(weight.dim(0)?, weight.dtype(), &Device::Cpu)?
        };
        layers.push((weight, bias));
    }
    Projection::new(gpu, &layers)
}

impl<'a> Projection<'a> {
    fn new(gpu: &'a Vulkan, layers: &[(Tensor, Tensor)]) -> Result<Option<Self>> {
        let mut shapes = Vec::new();
        let mut data = Vec::new();
        for (weight, bias) in layers {
            let shape = weight.dims2()?;
            ensure!(bias.dims1()? == shape.0, "invalid pixel projection bias");
            shapes.push(shape);
            data.extend(weight.flatten_all()?.to_vec1::<f32>()?);
            data.extend(bias.to_vec1::<f32>()?);
        }
        let (entry, width, outputs) = match shapes.as_slice() {
            [(4, 1)] => ("expand", 1, 4),
            [(1, 4)] => ("reduce", 4, 1),
            [(16, 4), (4, 16)] => ("mlp", 4, 4),
            _ => return Ok(None),
        };
        data.resize(data.len().next_multiple_of(4), 0.);
        let params = Graph::new(gpu).upload(bytemuck::cast_slice(&data))?;
        Ok(Some(Self {
            gpu,
            entry,
            params,
            width,
            outputs,
        }))
    }

    pub(super) fn run(&self, x: &Tensor) -> Result<Tensor> {
        let (rows, width) = x.dims2()?;
        // At most 8 MiB per buffer and 4096 workgroups per decoder chunk.
        ensure!(width == self.width && (1..=super::CHUNK * super::PIXELS).contains(&rows));
        let mut graph = Graph::new(self.gpu);
        let input = graph.upload(bytemuck::cast_slice(&x.flatten_all()?.to_vec1::<f32>()?))?;
        let output = graph.alloc(rows * self.outputs)?;
        let buffers = [&input, &self.params, &output];
        let groups = [rows.div_ceil(128) as u32, 1, 1];
        graph.run(SHADER, self.entry, &buffers, groups)?;
        let values = graph.read(&output)?;
        Ok(Tensor::from_vec(
            values,
            (rows, self.outputs),
            &Device::Cpu,
        )?)
    }
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn pixel_projections_match_candle() -> Result<()> {
    let gpu = Vulkan::open()?;
    eprintln!("Vulkan: {}", gpu.info().name);
    let values = |n| {
        Tensor::from_vec(
            (0..n).map(|i| (i as f32 * 1.37).sin()).collect::<Vec<_>>(),
            n,
            &Device::Cpu,
        )
    };
    for dims in [&[1, 4][..], &[4, 16, 4], &[4, 1]] {
        let rows = 1025;
        let x = values(rows * dims[0])?.reshape((rows, dims[0]))?;
        let mut expected = x.clone();
        let mut layers = Vec::new();
        for (i, pair) in dims.windows(2).enumerate() {
            let (k, n) = (pair[0], pair[1]);
            let weight = values(k * n)?.reshape((n, k))?;
            let bias = values(n)?.affine(1., 0.25)?;
            if i > 0 {
                expected = expected.gelu_erf()?;
            }
            expected = expected.matmul(&weight.t()?)?.broadcast_add(&bias)?;
            layers.push((weight, bias));
        }
        let actual = Projection::new(&gpu, &layers)?.unwrap().run(&x)?;
        assert_eq!(actual.dims(), expected.dims());
        let error = actual
            .sub(&expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        eprintln!("{dims:?}: max absolute error {error}");
        assert!(error < 1e-5);
    }
    Ok(())
}
