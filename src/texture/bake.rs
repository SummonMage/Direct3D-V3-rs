//! Bake the inferred surface field into independent, padded triangle charts.
use crate::mesh::Mesh;
use anyhow::{Result, ensure};
use image::{ImageEncoder, Rgb, RgbImage, codecs::png::PngEncoder};
use serde_json::json;
use std::{array::from_fn, fs::File, path::Path};

type Point = [f32; 3];

const MAX_SIDE: u32 = 4096;
// Two interior texels on each axis plus one gutter texel on either side.
const PAGE_FACES: usize = (MAX_SIDE as usize / 4).pow(2);

fn area_normal([a, b, c]: [Point; 3]) -> Point {
    let [x, y, z] = from_fn(|i| b[i] - a[i]);
    let [u, v, w] = from_fn(|i| c[i] - a[i]);
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

fn unit(p: Point) -> Option<Point> {
    let len = p[0].hypot(p[1]).hypot(p[2]);
    (len > 0.0 && len.is_finite()).then(|| p.map(|x| x / len))
}

fn interpolate([a, b, c]: [Point; 3], u: f32, v: f32) -> Point {
    from_fn(|i| a[i] * (1.0 - u - v) + b[i] * u + c[i] * v)
}

struct Atlas {
    side: u32,
    tile: u32,
    columns: u32,
}

impl Atlas {
    fn new(count: usize) -> Self {
        let columns = (count as f64).sqrt().ceil() as u32;
        let side = if columns <= 256 { 2048 } else { MAX_SIDE };
        Self {
            side,
            tile: side / columns,
            columns,
        }
    }

    fn paint(
        &self,
        image: &mut RgbImage,
        index: u32,
        query: impl Fn(f32, f32) -> Result<Point>,
    ) -> Result<[[f32; 2]; 3]> {
        let x0 = index % self.columns * self.tile;
        let y0 = index / self.columns * self.tile;
        let pad = (self.tile / 8).clamp(1, 4);
        let span = self.tile - 2 * pad - 1;
        for y in 0..=span {
            for x in 0..=span - y {
                let rgb = query(x as f32 / span as f32, y as f32 / span as f32)?;
                ensure!(rgb.iter().all(|c| c.is_finite()), "non-finite texture RGB");
                let color = Rgb(rgb.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8));
                image.put_pixel(x0 + pad + x, y0 + pad + y, color);
            }
        }
        // Extend the nearest sampled edge across the gutter and unused half
        // of the tile. Never query the field outside the surface triangle.
        for y in 0..self.tile {
            for x in 0..self.tile {
                let mut u = x.saturating_sub(pad).min(span);
                let mut v = y.saturating_sub(pad).min(span);
                if u + v > span {
                    u -= (u + v - span) / 2;
                    v = span - u;
                } else if x == u + pad && y == v + pad {
                    continue;
                }
                let color = *image.get_pixel(x0 + pad + u, y0 + pad + v);
                image.put_pixel(x0 + x, y0 + y, color);
            }
        }
        // glTF's texture origin is the upper left; UVs address texel centers.
        let uv = |i| (i as f32 + 0.5) / self.side as f32;
        let (x, y) = (x0 + pad, y0 + pad);
        Ok([[uv(x), uv(y)], [uv(x + span), uv(y)], [uv(x), uv(y + span)]])
    }
}

pub(super) fn save(
    path: &Path,
    mesh: &Mesh,
    normalized: &[Point],
    sample: impl Fn(Point, Point) -> Result<Point>,
) -> Result<()> {
    let glb = build(mesh, normalized, sample)?;
    glb.to_writer(File::create(path)?)?;
    Ok(())
}

fn build(
    mesh: &Mesh,
    normalized: &[Point],
    sample: impl Fn(Point, Point) -> Result<Point>,
) -> Result<gltf::binary::Glb<'static>> {
    ensure!(
        normalized.len() == mesh.vertices.len(),
        "expected one normalized position per mesh vertex"
    );
    ensure!(
        normalized
            .iter()
            .chain(&mesh.vertices)
            .flatten()
            .all(|x| x.is_finite()),
        "non-finite mesh position"
    );
    // Smooth across chart boundaries using area-weighted vertex normals.
    let mut normals = vec![[0.0; 3]; normalized.len()];
    let mut faces = Vec::with_capacity(mesh.faces.len());
    for &face in &mesh.faces {
        ensure!(
            face.iter().all(|&i| (i as usize) < normalized.len()),
            "invalid mesh vertex index"
        );
        let n = area_normal(face.map(|i| normalized[i as usize]));
        let Some(flat) = unit(n) else {
            continue; // Marching cubes can produce zero-area triangles.
        };
        faces.push((face, flat));
        for i in face {
            let p = &mut normals[i as usize];
            *p = from_fn(|j| p[j] + n[j]);
        }
    }
    ensure!(!faces.is_empty(), "no non-degenerate triangles to bake");
    for n in &mut normals {
        if let Some(direction) = unit(*n) {
            *n = direction;
        }
    }

    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut primitives = Vec::new();
    let mut materials = Vec::new();
    let mut textures = Vec::new();
    let mut images = Vec::new();
    // Split before the chart size would collapse. No two faces share UVs
    // on the same page, even for multi-million-triangle extractions.
    for (page, chunk) in faces.chunks(PAGE_FACES).enumerate() {
        let atlas = Atlas::new(chunk.len());
        let mut image = RgbImage::new(atlas.side, atlas.side);
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let start = bin.len();
        for (index, &(face, flat)) in chunk.iter().enumerate() {
            let ids = face.map(|i| i as usize);
            let points = ids.map(|i| normalized[i]);
            // Roundoff on the hypotenuse must not push boundary samples
            // outside the normalized volume accepted by the surface field.
            let [a, b, c] = points;
            let low: Point = from_fn(|i| a[i].min(b[i]).min(c[i]));
            let high: Point = from_fn(|i| a[i].max(b[i]).max(c[i]));
            let directions = ids.map(|i| {
                if normals[i] == [0.0; 3] {
                    flat
                } else {
                    normals[i]
                }
            });
            let uv = atlas.paint(&mut image, index as u32, |u, v| {
                let n = unit(interpolate(directions, u, v)).unwrap_or(flat);
                let p = interpolate(points, u, v);
                sample(from_fn(|i| p[i].clamp(low[i], high[i])), n)
            })?;
            for corner in 0..3 {
                let p = mesh.vertices[ids[corner]];
                for axis in 0..3 {
                    min[axis] = min[axis].min(p[axis]);
                    max[axis] = max[axis].max(p[axis]);
                }
                for value in p.into_iter().chain(directions[corner]).chain(uv[corner]) {
                    bin.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        let view = views.len();
        let attr = accessors.len();
        let count = chunk.len() * 3;
        views.push(json!({
            "buffer": 0, "byteOffset": start, "byteLength": bin.len() - start,
            "byteStride": 32, "target": 34962
        }));
        accessors.push(json!({
            "bufferView": view, "componentType": 5126, "count": count,
            "type": "VEC3", "min": min, "max": max
        }));
        accessors.push(json!({
            "bufferView": view, "byteOffset": 12, "componentType": 5126,
            "count": count, "type": "VEC3"
        }));
        accessors.push(json!({
            "bufferView": view, "byteOffset": 24, "componentType": 5126,
            "count": count, "type": "VEC2"
        }));
        // UV seams require distinct corners, so draw triangles directly.
        primitives.push(json!({"attributes": {"POSITION": attr, "NORMAL": attr + 1,
                              "TEXCOORD_0": attr + 2}, "material": page}));
        let offset = bin.len();
        PngEncoder::new(&mut bin).write_image(
            image.as_raw(),
            atlas.side,
            atlas.side,
            image::ExtendedColorType::Rgb8,
        )?;
        images.push(json!({"bufferView": views.len(), "mimeType": "image/png"}));
        views.push(json!({"buffer": 0, "byteOffset": offset, "byteLength": bin.len() - offset}));
        bin.resize(bin.len().next_multiple_of(4), 0);
        textures.push(json!({"sampler": 0, "source": page}));
        materials.push(json!({"pbrMetallicRoughness": {
            "baseColorTexture": {"index": page}, "metallicFactor": 0.0, "roughnessFactor": 1.0
        }}));
    }
    // Bilinear filtering without mipmaps avoids blending unrelated charts.
    let json = serde_json::to_vec(&json!({
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": primitives}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": views, "accessors": accessors,
        "samplers": [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}],
        "images": images, "textures": textures, "materials": materials
    }))?;
    let length = u32::try_from(28 + json.len().next_multiple_of(4) + bin.len())?;
    Ok(gltf::binary::Glb {
        header: gltf::binary::Header {
            magic: *b"glTF",
            version: 2,
            length,
        },
        json: json.into(),
        bin: Some(bin.into()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> (Mesh, [Point; 4]) {
        let points = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        let mesh = Mesh {
            vertices: points.map(|p| p.map(|c| c * 5.0 + 10.0)).to_vec(),
            faces: vec![[0, 1, 2], [0, 2, 3]],
        };
        (mesh, points)
    }

    #[test]
    fn glb_contains_sampled_png_and_separate_uv_charts() -> Result<()> {
        let (mesh, points) = square();
        let glb = build(&mesh, &points, |[x, y, _], n| {
            ensure!((n[2] - 1.).abs() < 1e-5);
            ensure!((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y));
            Ok([x, y, 0.25])
        })?;
        let parsed = gltf::Gltf::from_slice(&glb.to_vec()?)?;
        let bin = parsed.blob.as_deref().unwrap();
        let primitive = parsed.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|_| Some(bin));
        let positions: Vec<_> = reader.read_positions().unwrap().collect();
        assert_eq!(positions.len(), 6);
        assert_eq!(positions[1], mesh.vertices[1]);
        assert_eq!(reader.read_normals().unwrap().count(), 6);
        let uv: Vec<_> = reader.read_tex_coords(0).unwrap().into_f32().collect();
        assert_ne!(uv[0], uv[3]);
        let texture = primitive
            .material()
            .pbr_metallic_roughness()
            .base_color_texture()
            .unwrap()
            .texture();
        let gltf::image::Source::View { view, mime_type } = texture.source().source() else {
            panic!("texture must be embedded");
        };
        assert_eq!(mime_type, "image/png");
        let png = &bin[view.offset()..view.offset() + view.length()];
        let image = image::load_from_memory(png)?.into_rgb8();
        assert_eq!(image.dimensions(), (2048, 2048));
        let pixel = |[u, v]: [f32; 2]| image.get_pixel((u * 2048.) as u32, (v * 2048.) as u32).0;
        assert_eq!(pixel(uv[1]), [255, 0, 64]);
        assert_eq!(pixel(uv[5]), [0, 255, 64]);
        let center = from_fn(|i| (uv[0][i] + uv[1][i] + uv[2][i]) / 3.);
        assert_eq!(pixel(center), [170, 85, 64]);
        assert_eq!(image.get_pixel(0, 0).0, pixel(uv[0]));
        Ok(())
    }

    #[test]
    fn sampling_errors_abort_the_bake() {
        let (mesh, points) = square();
        let err = build(&mesh, &points, |_, _| anyhow::bail!("query failed")).unwrap_err();
        assert_eq!(err.to_string(), "query failed");
    }

    #[test]
    fn largest_page_retains_distinct_corners_and_gutters() {
        let atlas = Atlas::new(PAGE_FACES);
        assert_eq!(atlas.side, MAX_SIDE);
        assert!(atlas.tile >= 4);
        assert!(atlas.columns * atlas.tile <= atlas.side);
        assert!(atlas.columns.pow(2) as usize >= PAGE_FACES);
    }
}
