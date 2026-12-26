//! Pixel attention decoder for 8³ SDF and albedo patches.
use crate::{Weights, ops};
use anyhow::{Result, ensure};
use candle_core::Tensor;

const PIXELS: usize = 512;
const CHUNK: usize = 1024;
const EPS: f64 = 1e-6;

// Each pixel has six vectors: 4 hidden values for geometry, 8 for texture.
fn field(modulation: &Tensor, index: usize) -> Result<Tensor> {
    let hidden = modulation.dim(1)? / 6;
    Ok(modulation.narrow(1, index * hidden, hidden)?)
}

fn modulate(
    w: &Weights,
    prefix: &str,
    x: &Tensor,
    modulation: &Tensor,
    offset: usize,
) -> Result<Tensor> {
    let normalized = ops::norm(x, EPS)?
        .broadcast_mul(&w.get(&format!("{prefix}.weight"))?)?
        .broadcast_add(&w.get(&format!("{prefix}.bias"))?)?;
    let shift = field(modulation, offset)?;
    let scale = field(modulation, offset + 1)?;
    Ok((normalized.mul(&scale.affine(1., 1.)?)? + shift)?)
}

pub fn decode(w: &Weights, coords: &[[usize; 3]], x: &Tensor, s: &Tensor) -> Result<Tensor> {
    let n = coords.len();
    let channels = x.dim(1)? / PIXELS;
    ensure!(x.dims2()? == (n, PIXELS * channels) && matches!(channels, 1 | 3 | 4),
            "expected one 8³ patch per coordinate");
    ensure!(
        s.dims2()? == (n, 1536),
        "expected 1536 conditioning channels"
    );
    if n == 0 {
        return Ok(x.clone());
    }
    let s = s.silu()?;
    let mut chunks = Vec::new();
    for start in (0..n).step_by(CHUNK) {
        let len = CHUNK.min(n - start);
        let pixels = x.narrow(0, start, len)?.reshape((len * PIXELS, channels))?;
        chunks.push(ops::linear(w, "decoder.input_proj", &pixels)?);
    }

    let hidden = chunks[0].dim(1)?;
    for block in 0..2 {
        let prefix = format!("decoder.res_blocks.{block}");
        let linear =
            |name: &str, input: &Tensor| ops::linear(w, &format!("{prefix}.{name}"), input);
        // Recompute modulation in the second pass rather than storing up to 24576
        // floats per token while attention runs on the compact representation.
        let modulation = |start: usize, len: usize| -> Result<Tensor> {
            Ok(linear("adaLN_modulation.1", &s.narrow(0, start, len)?)?
                .reshape((len * PIXELS, 6 * hidden))?)
        };
        let mut compact = Vec::with_capacity(chunks.len());
        for (i, pixels) in chunks.iter().enumerate() {
            let len = pixels.dim(0)? / PIXELS;
            let m = modulation(i * CHUNK, len)?;
            let y = modulate(w, &format!("{prefix}.norm1"), pixels, &m, 0)?;
            compact.push(linear(
                "compact_proj",
                &y.reshape((len, PIXELS * hidden))?,
            )?);
        }
        let compact = Tensor::cat(&compact, 0)?;
        let attended = ops::self_attention(w, &format!("{prefix}.attn1"), &compact, coords)?;
        for (i, pixels) in chunks.iter_mut().enumerate() {
            let len = pixels.dim(0)? / PIXELS;
            let start = i * CHUNK;
            let m = modulation(start, len)?;
            let delta = linear("compact_unproj", &attended.narrow(0, start, len)?)?
                .reshape((len * PIXELS, hidden))?;
            let residual = pixels.add(&field(&m, 2)?.mul(&delta)?)?;
            let y = modulate(w, &format!("{prefix}.norm2"), &residual, &m, 3)?;
            let hidden = linear("mlp.fc1", &y)?.gelu_erf()?;
            *pixels = residual.add(&field(&m, 5)?.mul(&linear("mlp.fc2", &hidden)?)?)?;
        }
    }

    for pixels in &mut chunks {
        *pixels = ops::linear(w, "decoder.final_layer.linear", &ops::norm(pixels, EPS)?)?;
    }
    Ok(Tensor::cat(&chunks, 0)?
        .reshape((n, PIXELS * if channels == 1 { 1 } else { 3 }))?
        .clamp(-1f32, 1f32)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn gates_are_interleaved_per_pixel() -> Result<()> {
        let m = Tensor::arange(0f32, 48f32, &Device::Cpu)?.reshape((2, 24))?;
        let residual = field(&m, 2)?.mul(&field(&m, 5)?)?;
        assert_eq!(
            residual.to_vec2::<f32>()?,
            vec![
                vec![8. * 20., 9. * 21., 10. * 22., 11. * 23.],
                vec![32. * 44., 33. * 45., 34. * 46., 35. * 47.]
            ]
        );
        Ok(())
    }
}
