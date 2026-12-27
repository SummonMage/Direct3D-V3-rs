//! W8G32 and packed floating-point projections. Each group computes 32×32 outputs.
use anyhow::{Result, ensure};
use mage_inference::gpu::Vulkan;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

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

fn pipeline(device: &wgpu::Device) -> Result<wgpu::ComputePipeline> {
    // Reuse the compiled shader across layers, but never across devices.
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(wgpu::Device, wgpu::ComputePipeline)>> =
            const { std::cell::RefCell::new(None) };
    }
    CACHE.with_borrow_mut(|cache| {
        if let Some((_, pipe)) = cache.as_ref().filter(|(owner, _)| owner == device) {
            return Ok(pipe.clone());
        }
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("W8G32"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("W8G32"),
            layout: None,
            module: &shader,
            entry_point: Some("project"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(err) = pollster::block_on(validation.pop()) {
            anyhow::bail!("{err}");
        }
        *cache = Some((device.clone(), pipe.clone()));
        Ok(pipe)
    })
}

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

    let device = gpu.device();
    let limits = device.limits();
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
    let pipe = pipeline(device)?;
    let layout = pipe.get_bind_group_layout(0);
    let upload = |label, contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        })
    };
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let allocate = |label, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (batch * cols * 4) as u64,
            usage,
            mapped_at_creation: false,
        })
    };
    let result = allocate("projection", Usage::STORAGE | Usage::COPY_SRC);
    let staging = allocate("readback", Usage::MAP_READ | Usage::COPY_DST);
    for start in (0..outputs).step_by(cols) {
        let n = cols.min(outputs - start);
        let first = start * width;
        let end = first + n * width;
        let weights = upload("weights", &q[first * stride..end * stride], Usage::STORAGE);
        let factors = if stride == 1 {
            &scales[first / 32..end / 32]
        } else {
            &[1.0][..] // Unused binding for floating-point weights.
        };
        let factors = upload("scales", bytemuck::cast_slice(factors), Usage::STORAGE);
        let zero = upload("bias", &vec![0; n * 4], Usage::STORAGE);
        for (chunk, values) in x.chunks(batch * width).enumerate() {
            let m = values.len() / width;
            let size = (m * n * 4) as u64;
            let input = upload("input", bytemuck::cast_slice(values), Usage::STORAGE);
            let dims = [(width / 32) as u32, m as u32, n as u32, stride as u32];
            let shape = upload("shape", bytemuck::cast_slice(&dims), Usage::STORAGE);
            let buffers = [&input, &weights, &factors, &result, &shape, &zero];
            let entries: [_; 6] = std::array::from_fn(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffers[i].as_entire_binding(),
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("W8G32"),
                layout: &layout,
                entries: &entries,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(n.div_ceil(32) as u32, m.div_ceil(32) as u32, 1);
            }
            encoder.copy_buffer_to_buffer(&result, 0, &staging, 0, Some(size));
            let index = gpu.queue().submit([encoder.finish()]);
            let slice = staging.slice(..size);
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            slice.map_async(wgpu::MapMode::Read, move |status| {
                let _ = tx.send(status);
            });
            device.poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })?;
            rx.recv()??;
            {
                let view = slice.get_mapped_range()?;
                let dst = &mut y[chunk * batch * outputs..];
                for (row, src) in dst
                    .chunks_exact_mut(outputs)
                    .zip(bytemuck::cast_slice(&view).chunks_exact(n))
                {
                    row[start..start + n].copy_from_slice(src);
                }
            }
            staging.unmap();
        }
    }
    let invalid = pollster::block_on(validation.pop());
    let exhausted = pollster::block_on(oom.pop());
    if let Some(err) = invalid.or(exhausted) {
        anyhow::bail!("{err}");
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a hardware Vulkan adapter"]
    fn matches_cpu() -> Result<()> {
        let gpu = Vulkan::open(None, false)?;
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
