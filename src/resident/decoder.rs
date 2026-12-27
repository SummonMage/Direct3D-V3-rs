//! One invocation per pixel, with all 512 pixels of every token resident.
use super::*;

const PIXEL: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> p: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> modulation: array<vec4f>;
@group(0) @binding(4) var<storage, read> delta: array<vec4f>;

fn pixel(i: u32) -> vec4f {
    let k = i * 4u;
    return vec4f(x[k], x[k+1u], x[k+2u], x[k+3u]);
}

fn store_pixel(i: u32, v: vec4f) {
    for (var j = 0u; j < 4u; j++) { y[4u*i+j] = v[j]; }
}

fn norm(v: vec4f) -> vec4f {
    let c = v - vec4f(dot(v, vec4f(0.25)));
    return c * inverseSqrt(dot(c, c) * 0.25 + 1e-6);
}

@compute @workgroup_size(128)
fn expand_pixel(@builtin(global_invocation_id) id: vec3u) {
    store_pixel(id.x, x[id.x] * p[0] + p[1]);
}

@compute @workgroup_size(128)
fn final_pixel(@builtin(global_invocation_id) id: vec3u) {
    y[id.x] = clamp(dot(norm(pixel(id.x)), p[0]) + p[1].x, -1.0, 1.0);
}

// Each pixel has two consecutive (shift, scale, gate) triples.
fn modulate(v: vec4f, k: u32, layer: u32) -> vec4f {
    let h = norm(v) * p[2u*layer] + p[2u*layer+1u];
    return h * (vec4f(1.0) + modulation[k+1u]) + modulation[k];
}

@compute @workgroup_size(128)
fn compact_pixel(@builtin(global_invocation_id) id: vec3u) {
    store_pixel(id.x, modulate(pixel(id.x), 6u*id.x, 0u));
}

// Same erf approximation as the standalone pixel projection.
fn gelu(v: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.23164189 * abs(v));
    let poly = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t
                 - 0.284496736)*t + 0.254829592)*t;
    let tail = 0.5 * poly * exp(-0.5*v*v);
    return v * select(tail, 1.0-tail, v >= 0.0);
}

@compute @workgroup_size(128)
fn residual_pixel(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let k = 6u*i;
    let residual = pixel(i) + modulation[k+2u] * delta[i];
    let a = modulate(residual, k+3u, 1u);
    // After the two norms: fc1 weights/bias, fc2 weights/bias.
    var out = p[40];
    for (var g = 0u; g < 4u; g++) {
        var h: vec4f;
        for (var j = 0u; j < 4u; j++) {
            h[j] = gelu(dot(a, p[4u+4u*g+j]) + p[20u+g][j]);
        }
        for (var j = 0u; j < 4u; j++) {
            out[j] += dot(h, p[24u+4u*j+g]);
        }
    }
    store_pixel(i, residual + modulation[k+5u] * out);
}
"#;

impl Graph<'_> {
    // Pack the small F32 layers together to keep the fused kernel at five bindings.
    fn pixel_params(&mut self, prefix: &str, layers: &[(&str, usize, usize)]) -> Result<Buffer> {
        let key = format!("{prefix}.pixel_params");
        if let Some(params) = self.cache.get(&key) {
            return Ok(params.clone());
        }
        let mut data = Vec::new();
        for &(suffix, weights, outputs) in layers {
            let name = format!("{prefix}{suffix}");
            let w = self.w.get(&format!("{name}.weight"))?;
            ensure!(w.elem_count() == weights, "invalid {name} weight");
            data.extend(w.flatten_all()?.to_vec1::<f32>()?);
            let bias = format!("{name}.bias");
            if self.w.has(&bias) {
                let b = self.w.get(&bias)?;
                ensure!(b.dims1()? == outputs, "invalid {bias}");
                data.extend(b.to_vec1::<f32>()?);
            } else {
                data.resize(data.len() + outputs, 0.);
            }
        }
        data.resize(data.len().next_multiple_of(4), 0.);
        let params = self.commands.upload(bytemuck::cast_slice(&data))?;
        self.cache.insert(key, params.clone());
        Ok(params)
    }

    pub(super) fn decode(
        &mut self,
        coords: &[[usize; 3]],
        x: &Buffer,
        s: &Buffer,
    ) -> Result<Buffer> {
        let n = coords.len();
        ensure!(fits(self.gpu, n), "decoder exceeds device limits");
        if n == 0 {
            return Ok(x.clone());
        }
        let count = n * 512;
        ensure!(x.size() == (count * 4) as u64, "invalid decoder patches");
        ensure!(s.size() == (n * 1536 * 4) as u64, "invalid conditioning");
        let groups = [(count / 128) as u32, 1, 1];
        let s = self.activation(s, false)?;
        let input = self.pixel_params("decoder.input_proj", &[("", 4, 4)])?;
        let mut pixels = self.commands.alloc(count * 4)?;
        self.commands.run(PIXEL, "expand_pixel", &[x, &input, &pixels], groups)?;
        let mut scratch = self.commands.alloc(count * 4)?;
        for block in 0..2 {
            let prefix = format!("decoder.res_blocks.{block}");
            let params = self.pixel_params(
                &prefix,
                &[
                    (".norm1", 4, 4),
                    (".norm2", 4, 4),
                    (".mlp.fc1", 64, 16),
                    (".mlp.fc2", 64, 4),
                ],
            )?;
            let m = self.linear(&format!("{prefix}.adaLN_modulation.1"), &s)?;
            self.commands.run(
                PIXEL,
                "compact_pixel",
                &[&pixels, &params, &scratch, &m],
                groups,
            )?;
            let compact = self.linear(&format!("{prefix}.compact_proj"), &scratch)?;
            let attended = self.self_attention(&format!("{prefix}.attn1"), &compact, coords)?;
            let delta = self.linear(&format!("{prefix}.compact_unproj"), &attended)?;
            self.commands.run(
                PIXEL,
                "residual_pixel",
                &[&pixels, &params, &scratch, &m, &delta],
                groups,
            )?;
            std::mem::swap(&mut pixels, &mut scratch);
        }
        let output = self.pixel_params("decoder.final_layer.linear", &[("", 4, 1)])?;
        let sdf = self.commands.alloc(count)?;
        self.commands.run(PIXEL, "final_pixel", &[&pixels, &output, &sdf], groups)?;
        Ok(sdf)
    }
}
