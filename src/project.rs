//! W8G32 and packed floating-point projections. Each group computes 32×32 outputs.
use anyhow::{Result, ensure};
use mage_inference::candle09::dispatch::{Graph, Vulkan};

pub(crate) const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> q: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> shape: vec4u; // groups, rows, outputs, bytes per weight
@group(0) @binding(5) var<storage, read> bias: array<f32>;

var<workgroup> a: array<vec4f, 256>;
var<workgroup> b: array<vec4f, 256>;

@compute @workgroup_size(8, 8)
fn project(@builtin(workgroup_id) tile: vec3u, @builtin(local_invocation_id) t: vec3u) {
    let row = tile.y * 32 + t.y * 4;
    let col = tile.x * 32 + t.x * 4;
    var sums: array<vec4f, 4>;
    for (var g = 0u; g < shape.x; g++) {
        // Eight lanes read a contiguous group. Tail lanes must still hit both barriers.
        for (var i = 0u; i < 4; i++) {
            let r = t.y * 4 + i;
            let dst = r * 8 + t.x;
            if (row + i < shape.y) {
                a[dst] = x[((row + i) * shape.x + g) * 8 + t.x];
            }
            let channel = tile.x * 32 + r;
            if (channel < shape.z) {
                let group = channel * shape.x + g;
                let at = (group * 8 + t.x) * shape.w;
                if (shape.w == 2u) {
                    b[dst] = vec4f(unpack2x16float(q[at]), unpack2x16float(q[at+1]));
                } else if (shape.w == 4u) {
                    b[dst] = bitcast<vec4f>(vec4u(q[at], q[at+1], q[at+2], q[at+3]));
                } else {
                    b[dst] = vec4f(unpack4xI8(q[at])) * scales[group];
                }
            }
        }
        workgroupBarrier();
        for (var k = 0u; k < 8; k++) {
            let j = t.x * 32 + k;
            let b0 = b[j];
            let b1 = b[j + 8];
            let b2 = b[j + 16];
            let b3 = b[j + 24];
            for (var i = 0u; i < 4; i++) {
                let v = a[t.y * 32 + i * 8 + k];
                sums[i] += vec4f(dot(v, b0), dot(v, b1), dot(v, b2), dot(v, b3));
            }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4; i++) {
        for (var j = 0u; j < 4; j++) {
            if (row + i < shape.y && col + j < shape.z) {
                y[(row + i) * shape.z + col + j] = sums[i][j] + bias[col + j];
            }
        }
    }
}
"#;

pub enum Matrix<'a> {
    Int8(&'a [u8], &'a [f32]),
    F16(&'a [u8]),
    F32(&'a [u8]),
}

pub fn project(
    gpu: &Vulkan,
    x: &[f32],
    matrix: Matrix<'_>,
    width: usize,
    outputs: usize,
) -> Result<Vec<f32>> {
    let (q, scales, stride) = match matrix {
        Matrix::Int8(q, scales) => {
            ensure!(scales.len() == q.len() / 32, "invalid W8G32 scales");
            (q, scales, 1)
        }
        Matrix::F16(q) => (q, &[][..], 2),
        Matrix::F32(q) => (q, &[][..], 4),
    };
    ensure!(
        width > 0 && width.is_multiple_of(32),
        "invalid projection width"
    );
    ensure!(x.len().is_multiple_of(width), "incomplete activation row");
    ensure!(
        outputs
            .checked_mul(width)
            .and_then(|n| n.checked_mul(stride))
            == Some(q.len()),
        "invalid projection weights"
    );
    let rows = x.len() / width;
    if rows == 0 || outputs == 0 {
        return Ok(Vec::new());
    }

    let limits = gpu.limits();
    // Cap individual allocations even on devices with multi-GiB bindings.
    let bytes = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
        .min(128 << 20) as usize;
    let extent = limits.max_compute_workgroups_per_dimension as usize * 32;
    let cols = outputs.min(extent).min(bytes / width / stride);
    let batch = rows.min(extent).min(bytes / 4 / width.max(cols));
    ensure!(batch > 0 && cols > 0, "W8G32 row exceeds Vulkan limits");
    let mut y = Vec::new();
    let len = rows
        .checked_mul(outputs)
        .ok_or_else(|| anyhow::anyhow!("projection too large"))?;
    y.try_reserve_exact(len)?;
    y.resize(len, 0.0);
    let mut graph = Graph::new(gpu);
    for start in (0..outputs).step_by(cols) {
        let n = cols.min(outputs - start);
        let first = start * width;
        let end = first + n * width;
        let weights = graph.upload(&q[first * stride..end * stride])?;
        let factors = if stride == 1 {
            &scales[first / 32..end / 32]
        } else {
            &[1.0][..] // Unused binding for floating-point weights.
        };
        let factors = graph.upload(bytemuck::cast_slice(factors))?;
        let zero = graph.upload(&vec![0; n * 4])?;
        for (chunk, values) in x.chunks(batch * width).enumerate() {
            let m = values.len() / width;
            let input = graph.upload(bytemuck::cast_slice(values))?;
            let result = graph.alloc(m * n)?;
            let dims = [(width / 32) as u32, m as u32, n as u32, stride as u32];
            let shape = graph.upload(bytemuck::cast_slice(&dims))?;
            let buffers = [&input, &weights, &factors, &result, &shape, &zero];
            let groups = [n.div_ceil(32) as u32, m.div_ceil(32) as u32, 1];
            graph.run(SHADER, "project", &buffers, groups)?;
            let values = graph.read(&result)?;
            let dst = &mut y[chunk * batch * outputs..];
            for (row, src) in dst.chunks_exact_mut(outputs).zip(values.chunks_exact(n)) {
                row[start..start + n].copy_from_slice(src);
            }
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a hardware Vulkan adapter"]
    fn matches_cpu() -> Result<()> {
        let gpu = Vulkan::open()?;
        let (rows, width, outputs) = (35, 96, 37);
        let x: Vec<_> = (0..rows * width)
            .map(|i| (i % 19) as f32 / 9. - 1.)
            .collect();
        let q: Vec<_> = (0..outputs * width).map(|i| (i * 73) as u8).collect();
        let scales: Vec<_> = (0..q.len() / 32)
            .map(|i| (i % 11 + 1) as f32 / 500.)
            .collect();
        let y = project(&gpu, &x, Matrix::Int8(&q, &scales), width, outputs)?;
        let floats: Vec<f32> = q.iter().map(|&v| v as i8 as f32 / 128.).collect();
        let halves: Vec<u8> = floats
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        for matrix in [
            Matrix::F16(&halves),
            Matrix::F32(bytemuck::cast_slice(&floats)),
        ] {
            let result = project(&gpu, &x, matrix, width, outputs)?;
            for (i, &actual) in result.iter().enumerate() {
                let expected: f32 = (0..width)
                    .map(|k| x[i / outputs * width + k] * floats[i % outputs * width + k])
                    .sum();
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "{i}: {actual} != {expected}"
                );
            }
        }
        assert_eq!(y.len(), rows * outputs);
        for (i, &actual) in y.iter().enumerate() {
            let expected: f32 = (0..width)
                .map(|k| {
                    let j = i % outputs * width + k;
                    x[i / outputs * width + k] * (q[j] as i8 as f32) * scales[j / 32]
                })
                .sum();
            assert!(
                (actual - expected).abs() < 1e-4,
                "{i}: {actual} != {expected}"
            );
        }
        Ok(())
    }
}
