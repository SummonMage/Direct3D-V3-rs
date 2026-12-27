//! Single-sample geometry transformer for the 22-block Direct3D-V3 1.1 checkpoint.
use crate::Weights;
use crate::ops::{linear, model_attention, norm, self_attention};
use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};

const WIDTH: usize = 1536;
const HEADS: usize = 16;
const DEPTH: usize = 22;

pub(crate) fn timestep(time: f32) -> Result<Tensor> {
    let half = WIDTH / 2;
    let mut values = vec![0f32; WIDTH];
    for i in 0..half {
        let frequency = (-10000f32.ln() * i as f32 / half as f32).exp();
        let (sin, cos) = (time * 1000. * frequency).sin_cos();
        values[i] = sin;
        values[half + i] = cos;
    }
    Ok(Tensor::from_vec(values, (1, WIDTH), &Device::Cpu)?)
}

fn layer_norm(w: &Weights, prefix: &str, x: &Tensor) -> Result<Tensor> {
    Ok(norm(x, 1e-6)?
        .broadcast_mul(&w.get(&format!("{prefix}.weight"))?)?
        .broadcast_add(&w.get(&format!("{prefix}.bias"))?)?)
}

fn head_rms(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let shape = x.dims2()?;
    let heads = x.reshape((shape.0 * HEADS, shape.1 / HEADS))?;
    let rms = (heads.sqr()?.mean_keepdim(1)? + 1e-6)?.sqrt()?;
    Ok(heads
        .broadcast_div(&rms)?
        .broadcast_mul(weight)?
        .reshape(shape)?)
}

fn cross_attention(w: &Weights, prefix: &str, x: &Tensor, cond: &Tensor) -> Result<Tensor> {
    let q = linear(w, &format!("{prefix}.to_q"), x)?;
    let k = linear(w, &format!("{prefix}.to_k"), cond)?;
    let v = linear(w, &format!("{prefix}.to_v"), cond)?;
    let q = head_rms(&q, &w.get(&format!("{prefix}.q_norm.weight"))?)?;
    let k = head_rms(&k, &w.get(&format!("{prefix}.k_norm.weight"))?)?;
    let out = model_attention(w, &q, &k, &v, HEADS)?;
    linear(w, &format!("{prefix}.out_proj"), &out)
}

fn modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
    Ok(x.broadcast_mul(&(scale + 1.)?)?.broadcast_add(shift)?)
}

pub fn predict(
    w: &Weights,
    coords: &[[usize; 3]],
    x: &Tensor,
    cond: &Tensor,
    time: f32,
) -> Result<Tensor> {
    predict_patches(w, coords, x, x, cond, time)
}

pub fn predict_patches(
    w: &Weights,
    coords: &[[usize; 3]],
    x: &Tensor,
    pixels: &Tensor,
    cond: &Tensor,
    time: f32,
) -> Result<Tensor> {
    let (count, width) = x.dims2()?;
    ensure!(
        count == coords.len() && matches!(width, 512 | 1536 | 2048),
        "expected one 8³ patch per coordinate"
    );
    ensure!(
        cond.dims2()?.1 == 5120,
        "expected 5120 image features per token"
    );

    let t = linear(w, "t_embedder.mlp.0", &timestep(time)?)?.gelu_erf()?;
    // Every block applies the same SiLU before its own modulation projection.
    let t = linear(w, "t_embedder.mlp.2", &t)?.silu()?;
    let mut s = linear(w, "x_embedder", x)?;
    let mut skips = Vec::new();
    for i in 0..DEPTH {
        let p = format!("blocks.{i}");
        if i > DEPTH / 2 {
            let skip = skips.pop().expect("paired encoder block");
            let joined = Tensor::cat(&[&skip, &s], 1)?;
            s = linear(w, &format!("{p}.skip_linear"), &joined)?;
            s = layer_norm(w, &format!("{p}.skip_norm"), &s)?;
        }

        let ada = linear(w, &format!("{p}.adaLN_modulation.1"), &t)?.chunk(6, 1)?;
        let h = layer_norm(w, &format!("{p}.norm1"), &s)?;
        let h = modulate(&h, &ada[0], &ada[1])?;
        let h = self_attention(w, &format!("{p}.attn1"), &h, coords)?;
        s = (&s + h.broadcast_mul(&ada[2])?)?;

        let h = layer_norm(w, &format!("{p}.norm2"), &s)?;
        s = (&s + cross_attention(w, &format!("{p}.attn2"), &h, cond)?)?;

        let h = layer_norm(w, &format!("{p}.norm3"), &s)?;
        let h = modulate(&h, &ada[3], &ada[4])?;
        let h = linear(w, &format!("{p}.mlp.fc1"), &h)?.gelu_erf()?;
        let h = linear(w, &format!("{p}.mlp.fc2"), &h)?;
        s = (&s + h.broadcast_mul(&ada[5])?)?;

        // Block 12 consumes block 10, down through block 21 consuming block 1.
        if i > 0 && i < DEPTH / 2 {
            skips.push(s.clone());
        }
    }
    crate::decoder::decode(w, coords, pixels, &s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestep_uses_separate_sine_and_cosine_halves() -> Result<()> {
        let t = timestep(0.1)?.flatten_all()?.to_vec1::<f32>()?;
        // At a quarter of the width the frequency is 1/100.
        assert!((t[WIDTH / 4] - 1f32.sin()).abs() < 1e-6);
        assert!((t[3 * WIDTH / 4] - 1f32.cos()).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn rms_is_per_head_and_does_not_center() -> Result<()> {
        let x = Tensor::arange(1f32, 17f32, &Device::Cpu)?.reshape((1, HEADS))?;
        let weight = Tensor::new(&[2f32], &Device::Cpu)?;
        let out = head_rms(&x, &weight)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(out.iter().all(|v| (v - 2.).abs() < 2e-6));
        Ok(())
    }
}
