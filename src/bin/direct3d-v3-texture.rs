use anyhow::{Result, ensure};
use clap::Parser;
use direct3d_v3::{io, texture};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Bake Direct3D-V3 1.1 INT8 albedo into an existing mesh")]
struct Args {
    /// Directory containing dino.gguf and texture_transformers_1024/model.safetensors
    #[arg(long)]
    weights: PathBuf,
    #[arg(long)]
    mesh: PathBuf,
    /// Aligned foreground image (RGBA recommended)
    #[arg(long)]
    image: PathBuf,
    #[arg(long, default_value_t = 2026)]
    seed: u32,
    #[arg(long)]
    output: PathBuf,
    #[cfg(feature = "vulkan")]
    #[arg(long)]
    vulkan: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.output
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("glb")),
        "expected a .glb output"
    );
    let _session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    #[cfg(feature = "vulkan")]
    let vulkan = match _session.backend() {
        "auto" => args.vulkan,
        "vulkan" => true,
        _ => false,
    };
    #[cfg(not(feature = "vulkan"))]
    let vulkan = false;
    texture::texture(
        &args.weights,
        &io::load(&args.mesh)?,
        &args.image,
        args.seed,
        &args.output,
        vulkan,
    )
}
