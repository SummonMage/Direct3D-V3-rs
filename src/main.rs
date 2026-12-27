use anyhow::{Result, ensure};
use clap::Parser;
use direct3d_v3::{Options, io, refine};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Refine a coarse OBJ or GLB using Direct3D-V3 1.1 INT8")]
struct Args {
    /// DINOv3 ViT-H+ GGUF
    encoder: PathBuf,
    /// W8G32 shape_transformers checkpoint matching --resolution
    geometry: PathBuf,
    /// Aligned foreground image (RGBA recommended)
    image: PathBuf,
    coarse: PathBuf,
    /// New geometry-only GLB
    output: PathBuf,
    #[arg(long, default_value_t = 512)]
    resolution: usize,
    #[arg(long, default_value_t = 15)]
    steps: usize,
    #[arg(long, default_value_t = 4.)]
    guidance: f32,
    #[arg(long, default_value_t = 2026)]
    seed: u32,
    #[arg(long, default_value_t = 180_000)]
    max_tokens: usize,
    /// Run INT8 projections on MAGE Vulkan
    #[arg(long)]
    vulkan: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    ensure!(!args.output.try_exists()?, "output already exists");
    ensure!(
        args.output
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("glb")),
        "expected a .glb output"
    );
    let options = Options {
        resolution: args.resolution,
        steps: args.steps,
        guidance: args.guidance,
        seed: args.seed,
        max_tokens: args.max_tokens,
        vulkan: args.vulkan || (session.gib() > 0 && session.backend() == "vulkan"),
    };
    let coarse = io::load(&args.coarse)?;
    let result = refine(
        &coarse,
        &args.image,
        &args.encoder,
        &args.geometry,
        &options,
        |step, total| eprintln!("step {step}/{total}"),
    )?;
    io::save(&args.output, &result)?;
    eprintln!(
        "{} triangles: {}",
        result.faces.len(),
        args.output.display()
    );
    Ok(())
}
