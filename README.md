# Direct3D-V3-rs

Experimental Rust geometry refiner based on
[Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3/tree/46b4cbec178852a113a34737835bcc3d2969d6b2).
It needs **both** a coarse triangle mesh and an aligned image. It does not generate the
initial mesh, remove backgrounds, transfer materials or generate textures.

Keep `MAGE-Inference-rs` beside this checkout. The `direct3d_v3::refine` library entry
point and CLI share the same implementation. MAGE provides GGUF reading, seeded noise,
Vulkan device management and attention. A WGSL kernel consumes signed INT8 weights
with one float scale per 32 weights. Image encoding, sparse indexing, some tensor
operations and mesh extraction run on CPU. This is not a GPU-resident pipeline.

## Checkpoints

Download separately, subject to the respective licenses:

- [DINOv3 ViT-H+ GGUF](https://huggingface.co/ilintar/direct3d-v3-gguf/blob/0098c0afd52522f233791882be67ba3f76dbeade/dinov3_vithplus.gguf)
  as `dino.gguf`. See the [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).
- [Direct3D-V3 1.1 INT8](https://huggingface.co/visualbruno/Direct3D-V3-1.1-int8/tree/c0a2b66f8e7427480542ecc03d4248e32fd5755a/shape_transformers_512)
  `shape_transformers_512/model.safetensors` as `shape.safetensors`.
  The geometry loader expects W8G32, not FP16, GGUF or arbitrary INT8 files.

## Run

```sh
cargo build --release --locked --features vulkan
target/release/direct3d-v3 dino.gguf shape.safetensors cutout.png coarse.glb refined.glb \
  --vulkan --resolution 512 --steps 15 --guidance 4 --seed 2026
```

Use an RGBA cutout; an RGB image is treated as opaque. Input is OBJ or uncompressed
GLB. Output is a new, normalized geometry-only GLB, not an in-place update. For CPU,
omit both `--features vulkan` and `--vulkan`.

`--max-tokens` limits occupied patches by scaling down the mesh inside the voxel
grid. This reduces detail and changes output scale; it is not lossless chunking.
Start with `--max-tokens 1024` for a resource-limited trial. The default cap is not a
memory guarantee. Larger stages (`--resolution 1024` or `1536`) need their own matching
shape checkpoints and are unverified. Run one stage per invocation. No checkpoint
metadata check distinguishes the three resolutions.

## Validation

```sh
cargo test --release --locked
export DIRECT3D_WEIGHTS="$PWD" DIRECT3D_IMAGE="$PWD/cutout.png"
export DINO_GGUF="$DIRECT3D_WEIGHTS/dino.gguf" DINO_IMAGE="$DIRECT3D_IMAGE"
cargo test --release --locked --features vulkan -- --include-ignored
```

The checkpoint test encodes the full 512 image and runs one denoising step on three
patches. It checks numerical sanity, not geometry quality. Seeded noise differs from
PyTorch. Voxelization and boundary repair are native approximations of the CUDA
implementation. Output parity and peak memory at full resolution are not established.
