use clap::Parser;
use direct3d_v3::{Options, io, refine};
use mage_inference::runtime::Session;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    weights: PathBuf,
    #[arg(long)]
    image: PathBuf,
    #[arg(long)]
    mesh: PathBuf,
    #[arg(long)]
    seed: u32,
    #[arg(long)]
    resolution: usize,
    #[arg(long)]
    out: PathBuf,
}

fn main() -> anyhow::Result<()> {
    let session = Session::enter().map_err(anyhow::Error::msg)?;
    let args = Args::parse();
    let options = Options {
        seed: args.seed,
        resolution: args.resolution,
        vulkan: session.gib() > 0,
        ..Options::default()
    };
    let mesh = refine(
        &io::load(&args.mesh)?,
        &args.image,
        &args.weights.join("dino.gguf"),
        &args.weights.join("shape.safetensors"),
        &options,
        |step, total| eprintln!("Direct3D-V3 · refinement {step}/{total}"),
    )?;
    io::save(&args.out, &mesh)?;
    println!("{}", mesh.faces.len());
    Ok(())
}
