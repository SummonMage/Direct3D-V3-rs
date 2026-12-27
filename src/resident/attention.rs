use super::*;
use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

impl Graph<'_> {
    pub(super) fn self_attention(
        &mut self,
        p: &str,
        x: &Buffer,
        coords: &[[usize; 3]],
    ) -> Result<Buffer> {
        let rows = coords.len();
        let window = self.w.window;
        ensure!(rows > 0 && window > 0, "empty attention window");
        let q = self.linear(&format!("{p}.to_q"), x)?;
        let d = q.size() as usize / (rows * 16 * 4);
        ensure!(
            (8..=128).contains(&d) && d % 4 == 0,
            "invalid head size {d}"
        );

        let mut hash = DefaultHasher::new();
        (window, coords).hash(&mut hash);
        let key = format!("windows:{}", hash.finish());
        let phase_key = format!("{key}:phase:{d}");
        if !self.cache.contains_key(&phase_key) {
            let mut phase = Vec::with_capacity(rows * d);
            for xyz in coords {
                for &c in xyz {
                    for i in 0..d / 6 {
                        let freq = 10000f32.powf(-(i as f32) / (d / 6) as f32);
                        let (sin, cos) = (freq * c as f32).sin_cos();
                        phase.extend([cos, sin]);
                    }
                }
                for _ in 0..(d % 6) / 2 {
                    phase.extend([1., 0.]);
                }
            }
            let buf = self.commands.upload(bytemuck::cast_slice(&phase))?;
            self.cache.insert(phase_key.clone(), buf);
        }
        // One descriptor per eight queries in a window. Both shifted and
        // unshifted windows share one gather list; output scatters directly.
        let ids_key = format!("{key}:ids");
        if !self.cache.contains_key(&key) {
            let mut ids = Vec::with_capacity(2 * rows);
            let mut tiles = Vec::new();
            for (half, shift) in [0, window / 2].into_iter().enumerate() {
                let mut groups = BTreeMap::<_, Vec<u32>>::new();
                for (i, xyz) in coords.iter().enumerate() {
                    groups
                        .entry(xyz.map(|c| (c + shift) / window))
                        .or_default()
                        .push(i as u32);
                }
                for group in groups.into_values() {
                    for start in (0..group.len()).step_by(8) {
                        tiles.extend([
                            ids.len() as u32,
                            group.len() as u32,
                            start as u32,
                            half as u32 * 8,
                        ]);
                    }
                    ids.extend(group);
                }
            }
            let indices = self.commands.upload(bytemuck::cast_slice(&ids))?;
            let descriptors = self.commands.upload(bytemuck::cast_slice(&tiles))?;
            self.cache.insert(ids_key.clone(), indices);
            self.cache.insert(key.clone(), descriptors);
        }
        let phase = self.cache[&phase_key].clone();
        let tiles = self.cache[&key].clone();
        let ids = self.cache[&ids_key].clone();
        let k = self.linear(&format!("{p}.to_k"), x)?;
        let v = self.linear(&format!("{p}.to_v"), x)?;
        self.normalize_heads(p, "q", &q, Some(&phase))?;
        self.normalize_heads(p, "k", &k, Some(&phase))?;
        let out = self.commands.alloc(rows * 16 * d)?;
        self.commands.run(
            ATTEND,
            "attend",
            &[&q, &k, &v, &tiles, &ids, &out],
            [(tiles.size() / 16) as u32, 8, 1],
        )?;
        self.linear(&format!("{p}.out_proj"), &out)
    }

    pub(super) fn cross_attention(
        &mut self,
        p: &str,
        x: &Buffer,
        cond: &Buffer,
        rows: usize,
        null: bool,
    ) -> Result<Buffer> {
        let q = self.linear(&format!("{p}.to_q"), x)?;
        ensure!(
            rows > 0 && q.size() == rows as u64 * 1536 * 4,
            "invalid query"
        );
        self.normalize_heads(p, "q", &q, None)?;
        let kk = format!("{p}:k:{null}");
        let vk = format!("{p}:v:{null}");
        if !self.cache.contains_key(&kk) {
            let k = self.linear(&format!("{p}.to_k"), cond)?;
            let v = self.linear(&format!("{p}.to_v"), cond)?;
            self.normalize_heads(p, "k", &k, None)?;
            self.cache.insert(kk.clone(), k);
            self.cache.insert(vk.clone(), v);
        }
        let k = self.cache[&kk].clone();
        let v = self.cache[&vk].clone();
        let out = self.commands.alloc(rows * 1536)?;
        // A single zero descriptor selects dense attention, with no gather.
        let dense = self.commands.upload(&[0; 16])?;
        self.commands.run(
            ATTEND,
            "attend",
            &[&q, &k, &v, &dense, &dense, &out],
            [rows.div_ceil(8) as u32, 16, 1],
        )?;
        self.linear(&format!("{p}.out_proj"), &out)
    }

    fn normalize_heads(
        &mut self,
        p: &str,
        name: &str,
        x: &Buffer,
        phase: Option<&Buffer>,
    ) -> Result<()> {
        let gain = self.weight(&format!("{p}.{name}_norm.weight"))?;
        let rows = x.size() / (16 * gain.size());
        ensure!(rows > 0 && rows <= 65535, "invalid attention rows {rows}");
        let dummy = self.commands.upload(&[0; 8])?;
        self.commands.run(
            NORMALIZE,
            "normalize_heads",
            &[x, &gain, phase.unwrap_or(&dummy)],
            [rows as u32, 16, 1],
        )?;
        Ok(())
    }
}

const NORMALIZE: &str = r#"
@group(0) @binding(0) var<storage,read_write> x: array<vec2f>;
@group(0) @binding(1) var<storage,read> gain: array<vec2f>;
@group(0) @binding(2) var<storage,read> phase: array<vec2f>;
var<workgroup> squares: array<f32,64>;

@compute @workgroup_size(64)
fn normalize_heads(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) i: u32) {
    let n = arrayLength(&gain);
    let idx = (g.x * 16u + g.y) * n + i;
    var a = vec2f(0.);
    if i < n {
        a = x[idx];
        if arrayLength(&phase) > 1u {
            let cs = phase[g.x * n + i];
            a = a * cs.x + vec2f(-a.y, a.x) * cs.y;
        }
    }
    squares[i] = dot(a, a);
    workgroupBarrier();
    for (var step = 32u; step > 0u; step >>= 1u) {
        if i < step { squares[i] += squares[i + step]; }
        workgroupBarrier();
    }
    if i < n {
        x[idx] = a * inverseSqrt(squares[0] / f32(n * 2u) + 1e-6) * gain[i];
    }
}
"#;

// Online softmax over 16 keys at a time. Eight queries share the K tile,
// then lanes switch from scoring keys to accumulating four-channel vectors.
const ATTEND: &str = r#"
@group(0) @binding(0) var<storage,read> q: array<vec4f>;
@group(0) @binding(1) var<storage,read> k: array<vec4f>;
@group(0) @binding(2) var<storage,read> v: array<vec4f>;
@group(0) @binding(3) var<storage,read> tiles: array<vec4u>;
@group(0) @binding(4) var<storage,read> ids: array<u32>;
@group(0) @binding(5) var<storage,read_write> out: array<vec4f>;
var<workgroup> queries: array<vec4f,256>;
var<workgroup> keys: array<vec4f,512>;
var<workgroup> scores: array<f32,128>;
var<workgroup> bases: array<u32,16>;
var<workgroup> state: array<vec3f,8>;
var<workgroup> descriptor: vec4u;

@compute @workgroup_size(16,8)
fn attend(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) l: vec3u) {
    let lane = l.x;
    let row = l.y;
    let tid = row * 16u + lane;
    if tid == 0u { descriptor = tiles[min(g.x, arrayLength(&tiles)-1u)]; }
    let t = workgroupUniformLoad(&descriptor);
    let dense = t.y == 0u;
    let rows = select(arrayLength(&ids)/2u, arrayLength(&q)/384u, dense);
    let d = arrayLength(&q) / (rows * 16u);
    let n = select(t.y, arrayLength(&k)/384u, dense);
    let first = select(t.z, g.x * 8u, dense);
    let active_rows = select(n, rows, dense);
    let head = t.w + g.y;
    var token = min(first + row, active_rows-1u);
    if !dense { token = ids[t.x + token]; }
    let base = (token * 16u + head) * d;
    for (var c = lane; c < d; c += 16u) {
        queries[row * 32u + c] = q[base + c];
    }
    var a = vec4f(0.);
    var b = vec4f(0.);
    for (var start = 0u; start < n; start += 16u) {
        let count = min(16u, n-start);
        if row == 0u && lane < count {
            var id = start + lane;
            if !dense { id = ids[t.x + id]; }
            bases[lane] = (id * 16u + head) * d;
        }
        workgroupBarrier();
        for (var i = tid; i < count*d; i += 128u) {
            keys[i] = k[bases[i/d] + i%d];
        }
        workgroupBarrier();
        if lane < count {
            var s = 0.;
            for (var c = 0u; c < d; c++) {
                s += dot(queries[row*32u+c], keys[lane*d+c]);
            }
            scores[tid] = s * inverseSqrt(f32(d*4u));
        }
        workgroupBarrier();
        if lane == 0u {
            var m = scores[tid];
            for (var j = 1u; j < count; j++) { m = max(m, scores[tid+j]); }
            var old = 0.;
            if start > 0u {
                m = max(m, state[row].x);
                old = state[row].y * exp(state[row].x - m);
            }
            var norm = old;
            for (var j = 0u; j < count; j++) {
                let weight = exp(scores[tid+j] - m);
                scores[tid+j] = weight;
                norm += weight;
            }
            state[row] = vec3f(m, norm, old/norm);
        }
        workgroupBarrier();
        a *= state[row].z;
        b *= state[row].z;
        for (var j = 0u; j < count; j++) {
            let w = scores[row*16u+j] / state[row].y;
            let i = bases[j] + lane;
            if lane < d { a += w * v[i]; }
            if lane+16u < d { b += w * v[i+16u]; }
        }
        workgroupBarrier();
    }
    if first + row < active_rows {
        if lane < d { out[base + lane] = a; }
        if lane+16u < d { out[base + lane+16u] = b; }
    }
}
"#;
