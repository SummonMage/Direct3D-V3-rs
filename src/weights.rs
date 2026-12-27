use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};
use safetensors::{Dtype, SafeTensors, tensor::Metadata};
use std::path::Path;

pub struct Weights {
    pub window: usize,
    bytes: Vec<u8>,
    offset: usize,
    metadata: Metadata,
    #[cfg(feature = "vulkan")]
    pub gpu: Option<std::sync::Arc<mage_inference::candle09::dispatch::Vulkan>>,
}

impl Weights {
    pub fn load(path: &Path, vulkan: bool, resolution: usize) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
        let (size, metadata) = SafeTensors::read_metadata(&bytes)?;
        ensure!(
            metadata.info("blocks.0.attn1.to_q.weight.q8").is_some(),
            "expected Direct3D V3 1.1 W8G32 weights"
        );
        #[cfg(not(feature = "vulkan"))]
        ensure!(!vulkan, "rebuild with --features vulkan");
        Ok(Self {
            window: resolution / 16,
            bytes,
            offset: size + 8,
            metadata,
            #[cfg(feature = "vulkan")]
            gpu: vulkan
                .then(mage_inference::candle09::dispatch::Vulkan::shared)
                .transpose()?,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.metadata.info(name).is_some()
    }

    pub fn input_width(&self, name: &str) -> Result<usize> {
        let info = self.metadata.info(&format!("{name}.weight.q8"))
            .or_else(|| self.metadata.info(&format!("{name}.weight")))
            .with_context(|| format!("missing projection {name}"))?;
        ensure!(info.shape.len() == 2, "invalid projection {name}");
        Ok(info.shape[1])
    }

    pub(crate) fn data(&self, name: &str, ty: Dtype) -> Result<(&[u8], &[usize])> {
        let info = self
            .metadata
            .info(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(info.dtype == ty, "wrong dtype for {name}");
        let (a, b) = info.data_offsets;
        Ok((&self.bytes[self.offset + a..self.offset + b], &info.shape))
    }

    pub fn get(&self, name: &str) -> Result<Tensor> {
        let (bytes, shape) = self.data(name, Dtype::F32)?;
        Ok(Tensor::from_raw_buffer(
            bytes,
            candle_core::DType::F32,
            shape,
            &Device::Cpu,
        )?)
    }

    pub fn project(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let qname = format!("{name}.q8");
        if !self.has(&qname) {
            return Ok(x.contiguous()?.matmul(&self.get(name)?.t()?)?);
        }
        let (q, shape) = self.data(&qname, Dtype::I8)?;
        let (rows, width) = x.dims2()?;
        ensure!(
            shape.len() == 2 && shape[1] == width && width % 32 == 0,
            "invalid projection {name}"
        );
        let out = shape[0];
        let s = self.get(&format!("{name}.s"))?;
        ensure!(s.dims2()? == (out, width / 32), "invalid scales for {name}");
        let scales = s.flatten_all()?.to_vec1::<f32>()?;
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &self.gpu {
            let values = crate::project::project(
                gpu,
                &x.flatten_all()?.to_vec1::<f32>()?,
                crate::project::Matrix::Int8(q, &scales),
                width,
                out,
            )?;
            return Ok(Tensor::from_vec(values, (rows, out), &Device::Cpu)?);
        }
        let mut values = Vec::with_capacity(q.len());
        for (group, scale) in q.as_chunks::<32>().0.iter().zip(scales) {
            values.extend(group.iter().map(|&v| v as i8 as f32 * scale));
        }
        let w = Tensor::from_vec(values, (out, width), &Device::Cpu)?;
        Ok(x.contiguous()?.matmul(&w.t()?)?.reshape((rows, out))?)
    }
}
