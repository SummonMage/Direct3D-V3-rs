use crate::Weights;
use anyhow::{Result, ensure};
use candle_core::{D, Device, Tensor};
use std::collections::BTreeMap;

pub fn norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let centered = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
    Ok(centered.broadcast_div(&(centered.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?)?)
}

pub fn linear(w: &Weights, prefix: &str, x: &Tensor) -> Result<Tensor> {
    let mut shape = x.dims().to_vec();
    let width = shape.pop().unwrap();
    let mut y = w.project(&format!("{prefix}.weight"), &x.reshape(((), width))?)?;
    let bias = format!("{prefix}.bias");
    if w.has(&bias) {
        y = y.broadcast_add(&w.get(&bias)?)?;
    }
    shape.push(y.dim(1)?);
    Ok(y.reshape(shape)?)
}

pub fn model_attention(
    _w: &Weights,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    if let Some(gpu) = &_w.gpu {
        let (rows, width) = q.dims2()?;
        let keys = k.dim(0)?;
        let channels = width / heads;
        let size = width * rows.max(keys) * 4;
        if rows.max(keys) <= 65535
            && size <= gpu.device().limits().max_storage_buffer_binding_size as usize
        {
            let pack = |a: &Tensor| {
                a.reshape(((), heads, channels))?
                    .transpose(0, 1)?
                    .contiguous()?
                    .flatten_all()?
                    .to_vec1::<f32>()
            };
            let shape = mage_inference::attention::AttentionShape {
                heads,
                query_tokens: rows,
                key_tokens: keys,
                channels,
            };
            let y = gpu.attention(shape, &pack(q)?, &pack(k)?, &pack(v)?)?;
            return Ok(Tensor::from_vec(y, (heads, rows, channels), &Device::Cpu)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape((rows, width))?);
        }
    }
    attention(q, k, v, heads)
}

// Bound the temporary score tensor even for large sparse windows.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Result<Tensor> {
    let (rows, width) = q.dims2()?;
    let keys = k.dim(0)?;
    ensure!(
        heads > 0
            && width % heads == 0
            && rows > 0
            && keys > 0
            && k.dims2()? == (keys, width)
            && v.dims() == k.dims(),
        "invalid attention shape"
    );
    let d = width / heads;
    let split = |x: &Tensor| x.reshape(((), heads, d))?.transpose(0, 1)?.contiguous();
    let (q, k, v) = (split(q)?, split(k)?.transpose(1, 2)?, split(v)?);
    let chunk = (4_194_304 / (heads * keys)).clamp(1, 512);
    let mut result = vec![];
    for i in (0..rows).step_by(chunk) {
        let scores = (q
            .narrow(1, i, chunk.min(rows - i))?
            .contiguous()?
            .matmul(&k)?
            / (d as f64).sqrt())?;
        let exp = scores.broadcast_sub(&scores.max_keepdim(2)?)?.exp()?;
        let p = exp.broadcast_div(&exp.sum_keepdim(2)?)?;
        result.push(
            p.matmul(&v)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape(((), width))?,
        );
    }
    Ok(Tensor::cat(&result, 0)?)
}

// The final one or two complex channels are unrotated when head_dim/2
// is not divisible by three. RMS gains apply AFTER rotation.
fn rotary(x: &Tensor, coords: &[[usize; 3]], gain: &Tensor) -> Result<Tensor> {
    let (rows, width) = x.dims2()?;
    let gain = gain.to_vec1::<f32>()?;
    let d = gain.len();
    ensure!(
        rows == coords.len() && width == 16 * d && d >= 6,
        "invalid rotary shape"
    );
    let mut data = x.flatten_all()?.to_vec1::<f32>()?;
    let freq: Vec<_> = (0..d / 6)
        .map(|i| 10000f32.powf(-(i as f32) / (d / 6) as f32))
        .collect();
    let mut phases = vec![];
    for (row, xyz) in data.chunks_exact_mut(width).zip(coords) {
        phases.clear();
        for &c in xyz {
            phases.extend(freq.iter().map(|f| (*f * c as f32).sin_cos()));
        }
        for head in row.chunks_exact_mut(d) {
            for (pair, &(s, c)) in head.as_chunks_mut::<2>().0.iter_mut().zip(&phases) {
                (pair[0], pair[1]) = (pair[0] * c - pair[1] * s, pair[0] * s + pair[1] * c);
            }
            let rms = (head.iter().map(|x| x * x).sum::<f32>() / d as f32 + 1e-6).sqrt();
            for (x, g) in head.iter_mut().zip(&gain) {
                *x = *x / rms * g;
            }
        }
    }
    Ok(Tensor::from_vec(data, (rows, width), &Device::Cpu)?)
}

pub fn self_attention(
    w: &Weights,
    prefix: &str,
    x: &Tensor,
    coords: &[[usize; 3]],
) -> Result<Tensor> {
    let (rows, width) = x.dims2()?;
    let proj = |name: &str| linear(w, &format!("{prefix}.to_{name}"), x);
    let q = rotary(
        &proj("q")?,
        coords,
        &w.get(&format!("{prefix}.q_norm.weight"))?,
    )?;
    let k = rotary(
        &proj("k")?,
        coords,
        &w.get(&format!("{prefix}.k_norm.weight"))?,
    )?;
    let v = proj("v")?;
    let mut halves = vec![];
    for (half, shift) in [0, w.window / 2].into_iter().enumerate() {
        let mut groups = BTreeMap::<_, Vec<u32>>::new();
        for (i, xyz) in coords.iter().enumerate() {
            groups
                .entry(xyz.map(|c| (c + shift) / w.window))
                .or_default()
                .push(i as u32);
        }
        let mut inverse = vec![0u32; rows];
        let mut next = 0;
        let mut pieces = vec![];
        for ids in groups.into_values() {
            for &i in &ids {
                inverse[i as usize] = next;
                next += 1;
            }
            let n = ids.len();
            let ids = Tensor::from_vec(ids, n, &Device::Cpu)?;
            let select = |a: &Tensor| {
                a.contiguous()?
                    .index_select(&ids, 0)?
                    .narrow(1, half * width / 2, width / 2)?
                    .contiguous()
            };
            pieces.push(model_attention(
                w,
                &select(&q)?,
                &select(&k)?,
                &select(&v)?,
                8,
            )?);
        }
        halves.push(
            Tensor::cat(&pieces, 0)?
                .index_select(&Tensor::from_vec(inverse, rows, &Device::Cpu)?, 0)?,
        );
    }
    linear(w, &format!("{prefix}.out_proj"), &Tensor::cat(&halves, 1)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uniform_attention_preserves_head_order() -> Result<()> {
        let q = Tensor::new(&[[0f32; 4]], &Device::Cpu)?;
        let v = Tensor::new(&[[1f32, 2., 3., 4.], [3., 4., 5., 6.]], &Device::Cpu)?;
        assert_eq!(
            attention(&q, &v, &v, 2)?.to_vec2::<f32>()?[0],
            [2., 3., 4., 5.]
        );
        Ok(())
    }
}
