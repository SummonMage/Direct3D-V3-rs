use super::*;

const WIDTH: usize = 1536;
const DEPTH: usize = 22;

const ACTIVATION: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn silu(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y * 65535u * 256u;
    if (i < arrayLength(&x)) { y[i] = x[i] / (1.0 + exp(-x[i])); }
}

@compute @workgroup_size(256)
fn gelu(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y * 65535u * 256u;
    if (i >= arrayLength(&x)) { return; }
    // Same erf approximation as decoder_gpu.
    let v = x[i];
    let t = 1.0 / (1.0 + 0.23164189 * abs(v));
    let poly = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t
                 - 0.284496736)*t + 0.254829592)*t;
    let tail = 0.5 * poly * exp(-0.5*v*v);
    y[i] = v * select(tail, 1.0-tail, v >= 0.0);
}
"#;

// Each row has 384 vec4s. One workgroup computes both reductions for a row.
const NORM: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> weight: array<vec4f>;
@group(0) @binding(2) var<storage, read> bias: array<vec4f>;
@group(0) @binding(3) var<storage, read> ada: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4f>;
var<workgroup> partials: array<f32, 128>;

fn mean(lane: u32, v: vec4f) -> f32 {
    partials[lane] = dot(v, vec4f(1.0));
    workgroupBarrier();
    for (var step = 64u; step > 0u; step >>= 1u) {
        if (lane < step) { partials[lane] += partials[lane + step]; }
        workgroupBarrier();
    }
    let result = partials[0] / 1536.0;
    workgroupBarrier();
    return result;
}

fn normalize_row(row: u32, lane: u32, shift: u32) {
    let base = row * 384u + lane;
    var a = x[base];
    var b = x[base + 128u];
    var c = x[base + 256u];
    let m = mean(lane, a + b + c);
    a -= m;
    b -= m;
    c -= m;
    let inv = inverseSqrt(mean(lane, a*a + b*b + c*c) + 1e-6);
    let centered = array<vec4f, 3>(a, b, c);
    for (var k = 0u; k < 3u; k++) {
        let j = lane + 128u*k;
        var h = centered[k] * inv * weight[j] + bias[j];
        if (shift < 6u) {
            let offset = shift * 384u + j;
            h = h * (1.0 + ada[offset + 384u]) + ada[offset];
        }
        y[row * 384u + j] = h;
    }
}

@compute @workgroup_size(128)
fn plain(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) i: u32) {
    normalize_row(g.x, i, 6u);
}
@compute @workgroup_size(128)
fn attention(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) i: u32) {
    normalize_row(g.x, i, 0u);
}
@compute @workgroup_size(128)
fn mlp(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) i: u32) {
    normalize_row(g.x, i, 3u);
}
"#;

const COMBINE: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> h: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4f>;
@group(0) @binding(3) var<storage, read> ada: array<vec4f>;

@compute @workgroup_size(128)
fn join(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y * 384u + id.x;
    let j = id.y * 768u + id.x;
    y[j] = x[i];
    y[j + 384u] = h[i];
}
@compute @workgroup_size(128)
fn attention(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y * 384u + id.x;
    y[i] = x[i] + h[i] * ada[2u * 384u + id.x];
}
@compute @workgroup_size(128)
fn cross(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y * 384u + id.x;
    y[i] = x[i] + h[i];
}
@compute @workgroup_size(128)
fn mlp(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y * 384u + id.x;
    y[i] = x[i] + h[i] * ada[5u * 384u + id.x];
}
"#;

impl Graph<'_> {
    pub(super) fn activation(&mut self, x: &Buffer, gelu: bool) -> Result<Buffer> {
        let n = x.size() as usize / 4;
        let groups = n.div_ceil(256) as u32;
        let y = self.commands.alloc(n)?;
        self.commands.run(
            ACTIVATION,
            if gelu { "gelu" } else { "silu" },
            &[x, &y],
            [groups.min(65535), groups.div_ceil(65535), 1],
        )?;
        Ok(y)
    }

    fn dit_norm(
        &mut self,
        p: &str,
        x: &Buffer,
        ada: &Buffer,
        entry: &'static str,
    ) -> Result<Buffer> {
        let weight = self.weight(&format!("{p}.weight"))?;
        let bias = self.weight(&format!("{p}.bias"))?;
        let n = x.size() as usize / 4;
        let y = self.commands.alloc(n)?;
        self.commands.run(
            NORM,
            entry,
            &[x, &weight, &bias, ada, &y],
            [(n / WIDTH) as u32, 1, 1],
        )?;
        Ok(y)
    }

    pub(super) fn transformer(
        &mut self,
        coords: &[[usize; 3]],
        x: &Buffer,
        cond: &Buffer,
        time: f32,
        null: bool,
    ) -> Result<Buffer> {
        let rows = coords.len();
        ensure!(
            rows > 0 && x.size() as usize == rows * 512 * 4,
            "expected one 8³ patch per coordinate"
        );
        let t = crate::dit::timestep(time)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let t = self.commands.upload(bytemuck::cast_slice(&t))?;
        let t = self.linear("t_embedder.mlp.0", &t)?;
        let t = self.activation(&t, true)?;
        let t = self.linear("t_embedder.mlp.2", &t)?;
        let t = self.activation(&t, false)?;
        let mut s = self.linear("x_embedder", x)?;
        let groups = [3, rows as u32, 1];
        let mut skips = Vec::new();
        for i in 0..DEPTH {
            let p = format!("blocks.{i}");
            let ada = self.linear(&format!("{p}.adaLN_modulation.1"), &t)?;
            if i > DEPTH / 2 {
                let skip = skips.pop().expect("paired encoder block");
                let joined = self.commands.alloc(rows * WIDTH * 2)?;
                self.commands.run(COMBINE, "join", &[&skip, &s, &joined], groups)?;
                s = self.linear(&format!("{p}.skip_linear"), &joined)?;
                s = self.dit_norm(&format!("{p}.skip_norm"), &s, &ada, "plain")?;
            }

            let h = self.dit_norm(&format!("{p}.norm1"), &s, &ada, "attention")?;
            let h = self.self_attention(&format!("{p}.attn1"), &h, coords)?;
            let a = self.commands.alloc(rows * WIDTH)?;
            self.commands.run(COMBINE, "attention", &[&s, &h, &a, &ada], groups)?;

            let h = self.dit_norm(&format!("{p}.norm2"), &a, &ada, "plain")?;
            let h = self.cross_attention(&format!("{p}.attn2"), &h, cond, rows, null)?;
            let b = self.commands.alloc(rows * WIDTH)?;
            self.commands.run(COMBINE, "cross", &[&a, &h, &b], groups)?;

            let h = self.dit_norm(&format!("{p}.norm3"), &b, &ada, "mlp")?;
            let h = self.linear(&format!("{p}.mlp.fc1"), &h)?;
            let h = self.activation(&h, true)?;
            let h = self.linear(&format!("{p}.mlp.fc2"), &h)?;
            s = self.commands.alloc(rows * WIDTH)?;
            self.commands.run(COMBINE, "mlp", &[&b, &h, &s, &ada], groups)?;
            if i > 0 && i < DEPTH / 2 {
                skips.push(s.clone());
            }
            self.commands.flush();
            // Reclaim temporary activations before the queue grows to an
            // entire guided step. No tensor mapping or host copies.
            if rows > 4096 || i % 4 == 3 {
                self.gpu.wait()?;
            }
        }
        Ok(s)
    }
}
