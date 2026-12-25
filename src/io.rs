//! Geometry-only mesh import and binary glTF export.
use crate::mesh::Mesh;
use anyhow::{Context, Result, bail, ensure};
use gltf::mesh::Mode;
use serde_json::json;
use std::{fs::File, path::Path};

pub fn load(path: &Path) -> Result<Mesh> {
    let mut mesh = Mesh {
        vertices: Vec::new(),
        faces: Vec::new(),
    };
    match path.extension().and_then(|s| s.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("obj") => {
            let options = tobj::LoadOptions {
                triangulate: true,
                ignore_points: true,
                ignore_lines: true,
                ..Default::default()
            };
            for model in tobj::load_obj(path, &options)?.0 {
                let base = mesh.vertices.len();
                mesh.vertices
                    .extend_from_slice(model.mesh.positions.as_chunks::<3>().0);
                append_faces(&mut mesh, base, &model.mesh.indices, Mode::Triangles, false)?;
            }
        }
        Some(ext) if ext.eq_ignore_ascii_case("glb") => {
            let file = gltf::Gltf::open(path)?;
            let bin = file.blob.as_deref().context("missing GLB binary chunk")?;
            let scene = file
                .default_scene()
                .or_else(|| file.scenes().next())
                .context("missing GLB scene")?;
            for root in scene.nodes() {
                visit(root, None, bin, &mut mesh)?;
            }
        }
        _ => bail!("expected a .glb or .obj file: {}", path.display()),
    }
    ensure!(!mesh.faces.is_empty(), "no triangles in {}", path.display());
    Ok(mesh)
}

type Matrix = [[f32; 4]; 4];

// glTF matrices are column-major.
fn transform(m: &Matrix, v: [f32; 4]) -> [f32; 4] {
    std::array::from_fn(|row| (0..4).map(|col| m[col][row] * v[col]).sum())
}

fn visit(node: gltf::Node<'_>, parent: Option<Matrix>, bin: &[u8], out: &mut Mesh) -> Result<()> {
    let local = node.transform().matrix();
    let world = match parent {
        Some(m) => local.map(|column| transform(&m, column)),
        None => local,
    };
    if let Some(mesh) = node.mesh() {
        let [a, b, c, _] = world;
        let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        for prim in mesh.primitives() {
            use Mode::{TriangleFan, TriangleStrip, Triangles};
            if !matches!(prim.mode(), Triangles | TriangleStrip | TriangleFan) {
                continue;
            }
            let reader = prim.reader(|buffer| match buffer.source() {
                gltf::buffer::Source::Bin => Some(bin),
                _ => None,
            });
            let base = out.vertices.len();
            let positions = reader.read_positions().context("missing GLB positions")?;
            for [x, y, z] in positions {
                let [x, y, z, _] = transform(&world, [x, y, z, 1.0]);
                out.vertices.push([x, y, z]);
            }
            let indices: Vec<u32> = if prim.indices().is_some() {
                reader
                    .read_indices()
                    .context("missing GLB indices")?
                    .into_u32()
                    .collect()
            } else {
                (0..u32::try_from(out.vertices.len() - base)?).collect()
            };
            append_faces(out, base, &indices, prim.mode(), det < 0.0)?;
        }
    }
    for child in node.children() {
        visit(child, Some(world), bin, out)?;
    }
    Ok(())
}

fn append_faces(mesh: &mut Mesh, base: usize, ids: &[u32], mode: Mode, flip: bool) -> Result<()> {
    let end = u32::try_from(mesh.vertices.len())?;
    let base = base as u32;
    ensure!(ids.iter().all(|&i| i < end - base), "invalid vertex index");
    let step = if mode == Mode::Triangles {
        ensure!(ids.len() % 3 == 0, "incomplete triangle");
        3
    } else {
        1
    };
    for i in (2..ids.len()).step_by(step) {
        let first = if mode == Mode::TriangleFan { 0 } else { i - 2 };
        let mut face = [ids[first], ids[i - 1], ids[i]];
        if flip ^ (mode == Mode::TriangleStrip && i % 2 == 1) {
            face.swap(1, 2);
        }
        mesh.faces.push(face.map(|id| base + id));
    }
    Ok(())
}

pub fn save(path: &Path, mesh: &Mesh) -> Result<()> {
    ensure!(!mesh.faces.is_empty(), "cannot export an empty mesh");
    let positions = mesh.vertices.len() * 12;
    let indices = mesh.faces.len() * 12;
    let mut bin = Vec::with_capacity(positions + indices);
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for p in &mesh.vertices {
        for axis in 0..3 {
            ensure!(p[axis].is_finite(), "non-finite position");
            min[axis] = min[axis].min(p[axis]);
            max[axis] = max[axis].max(p[axis]);
            bin.extend_from_slice(&p[axis].to_le_bytes());
        }
    }
    for &i in mesh.faces.iter().flatten() {
        ensure!((i as usize) < mesh.vertices.len(), "invalid vertex index");
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let json = serde_json::to_vec(&json!({
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteLength": positions, "target": 34962},
            {"buffer": 0, "byteOffset": positions, "byteLength": indices, "target": 34963}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": mesh.vertices.len(),
             "type": "VEC3", "min": min, "max": max},
            {"bufferView": 1, "componentType": 5125, "count": mesh.faces.len() * 3,
             "type": "SCALAR"}
        ]
    }))?;
    let length = u32::try_from(28 + json.len().next_multiple_of(4) + bin.len())?;
    let glb = gltf::binary::Glb {
        header: gltf::binary::Header {
            magic: *b"glTF",
            version: 2,
            length,
        },
        json: json.into(),
        bin: Some(bin.into()),
    };
    glb.to_writer(File::create(path)?)?;
    Ok(())
}

#[test]
fn glb_roundtrip() -> Result<()> {
    let path = std::env::temp_dir().join(format!("direct3d-{}.glb", std::process::id()));
    let mesh = Mesh {
        vertices: vec![[-1.0, 0.5, 2.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        faces: vec![[2, 0, 1]],
    };
    save(&path, &mesh)?;
    let loaded = load(&path);
    std::fs::remove_file(path)?;
    let loaded = loaded?;
    assert_eq!(loaded.vertices, mesh.vertices);
    assert_eq!(loaded.faces, mesh.faces);
    Ok(())
}
