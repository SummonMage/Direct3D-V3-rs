//! CPU port of Direct3D-V3's `surface_cover.cu` and `texture/surface.py`.
use crate::mesh::Mesh;
use anyhow::{Result, ensure};
use std::array::from_fn;

type Point = [f32; 3];
type Cell = [u32; 3];

fn sub(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] - b[i])
}

fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross([x, y, z]: Point, [u, v, w]: Point) -> Point {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

fn normalize(mesh: &Mesh) -> Result<Vec<Point>> {
    ensure!(!mesh.faces.is_empty(), "Mesh has no triangles");
    ensure!(mesh.faces.len() < 1 << 31, "Too many triangles");
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    // Trimesh takes bounds over referenced vertices only, in double precision.
    for &idx in mesh.faces.iter().flatten() {
        let p = mesh
            .vertices
            .get(idx as usize)
            .ok_or_else(|| anyhow::anyhow!("Invalid texture mesh vertex index {idx}"))?;
        for i in 0..3 {
            lo[i] = lo[i].min(p[i] as f64);
            hi[i] = hi[i].max(p[i] as f64);
        }
    }
    let extent = (0..3).map(|i| hi[i] - lo[i]).fold(0., f64::max);
    ensure!(
        extent.is_finite() && extent > 0. && mesh.vertices.iter().flatten().all(|v| v.is_finite()),
        "Invalid mesh bounds"
    );
    let center: [_; 3] = from_fn(|i| (lo[i] + hi[i]) * 0.5);
    let scale = 0.99999 / extent;
    Ok(mesh
        .vertices
        .iter()
        .map(|p| from_fn(|i| ((p[i] as f64 - center[i]) * scale) as f32 + 0.5))
        .collect())
}

type Polygon = [[f64; 3]; 12];

// Clip a convex polygon against a closed half-space, retaining its depth.
fn clip(src: &[[f64; 3]], dst: &mut Polygon, axis: usize, bound: f64, lower: bool) -> usize {
    let Some(mut a) = src.last().copied() else {
        return 0;
    };
    let mut n = 0;
    for &b in src {
        let da = a[axis] - bound;
        let db = b[axis] - bound;
        let inside = |d: f64| if lower { d >= 0. } else { d <= 0. };
        if inside(da) != inside(db) {
            let t = da / (da - db);
            dst[n] = from_fn(|i| t.mul_add(b[i] - a[i], a[i]));
            n += 1;
        }
        if inside(db) {
            dst[n] = b;
            n += 1;
        }
        a = b;
    }
    n
}

// Project along the dominant normal axis. Clipping once per column reuses
// exactly the first two clip operations of the CUDA kernel for all its rows.
fn cover(tri: [Point; 3], id: u32, r: u32, pairs: &mut Vec<u64>) -> Result<()> {
    let e = sub(tri[1], tri[0]).map(f64::from);
    let g = sub(tri[2], tri[0]).map(f64::from);
    let n: [_; 3] = from_fn(|i| {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        (e[j] * g[k] - e[k] * g[j]).abs()
    });
    let z = (1..3).fold(0, |z, i| if n[i] > n[z] { i } else { z });
    if n[z] == 0. {
        return Ok(());
    }
    let (x, y) = ((z + 1) % 3, (z + 2) % 3);
    let tri = tri.map(|v| [x, y, z].map(|i| v[i] as f64 * r as f64));
    let cell = |v: f64| (v.floor() as u32).min(r - 1);
    let span = |p: &[[f64; 3]], axis: usize| {
        let (mut lo, mut hi) = (p[0][axis], p[0][axis]);
        for v in &p[1..] {
            lo = lo.min(v[axis]);
            hi = hi.max(v[axis]);
        }
        (cell(lo), cell(hi))
    };
    let (x0, x1) = span(&tri, 0);
    let (y0, y1) = span(&tri, 1);
    let limit = 10_000_000 * (r as usize / 256).pow(2);
    let mut column = [[0.; 3]; 12];
    let mut a = [[0.; 3]; 12];
    let mut b = [[0.; 3]; 12];
    for ix in x0..=x1 {
        let m = clip(&tri, &mut a, 0, ix as f64, true);
        let m = clip(&a[..m], &mut column, 0, (ix + 1) as f64, false);
        if m == 0 {
            continue;
        }
        let (first, last) = span(&column[..m], 1);
        // A column touching a row's upper boundary also covers that row.
        for iy in y0.max(first.saturating_sub(1))..=y1.min(last) {
            let k = clip(&column[..m], &mut a, 1, iy as f64, true);
            let k = clip(&a[..k], &mut b, 1, (iy + 1) as f64, false);
            if k == 0 {
                continue;
            }
            let (start, end) = span(&b[..k], 2);
            for iz in start..=end {
                ensure!(pairs.len() < limit, "Surface candidate budget exceeded");
                let mut p = [0; 3];
                p[x] = ix;
                p[y] = iy;
                p[z] = iz;
                let key = (p[0] * r + p[1]) * r + p[2];
                pairs.push((key as u64) << 32 | id as u64);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Owner {
    point: Point, // voxel units
    normal: Point,
}

fn closest(tri: [Point; 3], center: Point, r: f32) -> Owner {
    let [a, b, c] = tri;
    let (e, g, v) = (sub(b, a), sub(c, a), sub(center, a));
    let n = cross(e, g);
    let norm = dot(n, n).sqrt().max(1e-30);
    let den = dot(n, n).max(1e-30);
    let u = dot(cross(v, g), n) / den;
    let w = dot(cross(e, v), n) / den;
    let mut bary = [1. - u - w, u, w];
    if bary.iter().any(|&x| x < 0.) {
        let mut best = f32::INFINITY;
        for i in 0..3 {
            let j = (i + 1) % 3;
            let edge = sub(tri[j], tri[i]);
            let d = sub(center, tri[i]);
            let t = (dot(d, edge) / dot(edge, edge).max(1e-30)).clamp(0., 1.);
            let offset = sub(d, edge.map(|x| x * t));
            let dist = dot(offset, offset);
            if dist < best {
                best = dist;
                bary = [0.; 3];
                bary[i] = 1. - t;
                bary[j] = t;
            }
        }
    }
    Owner {
        point: from_fn(|i| (a[i] * bary[0] + b[i] * bary[1] + c[i] * bary[2]) * r),
        normal: n.map(|x| x / norm),
    }
}

// Candidates are in ascending face order. Strict comparisons retain the
// lowest face ID in ties, including nearly coincident opposing sheets.
fn select(candidates: &[Owner], center: Point) -> Owner {
    let mut anchor = candidates[0].normal;
    let mut nearest = f32::INFINITY;
    for owner in candidates {
        let d = sub(owner.point, center);
        let d2 = dot(d, d);
        if d2 < nearest {
            nearest = d2;
            anchor = owner.normal;
        }
    }
    if candidates.iter().any(|o| dot(o.normal, anchor) < -0.995) {
        anchor = candidates
            .iter()
            .find(|o| dot(o.normal, anchor).abs() > 0.995)
            .unwrap()
            .normal;
    }
    let mut chosen = candidates[0];
    let mut best = f32::NEG_INFINITY;
    for &owner in candidates {
        let d = sub(owner.point, center);
        let depth = dot(d, anchor);
        let lateral = (dot(d, d) - depth * depth).max(0.).sqrt();
        let score = depth - 2. * lateral;
        if score > best {
            best = score;
            chosen = owner;
        }
    }
    chosen
}

pub(super) struct Surface {
    pub normalized: Vec<Point>,
    pub coords: Vec<Cell>,
    resolution: u32,
    owners: Vec<Owner>,
    directory: Vec<u32>,
    blocks: Vec<[u32; 512]>,
}

impl Surface {
    pub fn new(mesh: &Mesh, resolution: u32) -> Result<Self> {
        let r = resolution;
        ensure!(
            matches!(r, 256 | 512 | 1024 | 1536),
            "Unsupported texture resolution {r}"
        );
        let normalized = normalize(mesh)?;
        let triangle = |face: Cell| face.map(|i| normalized[i as usize]);
        let mut pairs = Vec::new();
        for (id, &face) in mesh.faces.iter().enumerate() {
            cover(triangle(face), id as u32, r, &mut pairs)?;
        }
        ensure!(!pairs.is_empty(), "Mesh produced no active texture voxels");
        pairs.sort_unstable();
        let mut coords = Vec::new();
        let mut owners = Vec::new();
        let mut candidates = Vec::new();
        for group in pairs.chunk_by(|a, b| a >> 32 == b >> 32) {
            let key = (group[0] >> 32) as u32;
            let cell = [key / (r * r), key / r % r, key % r];
            let center = cell.map(|x| x as f32 + 0.5);
            let point = center.map(|v| v / r as f32);
            candidates.clear();
            for &pair in group {
                let face = mesh.faces[pair as u32 as usize];
                candidates.push(closest(triangle(face), point, r as f32));
            }
            coords.push(cell);
            owners.push(select(&candidates, center));
        }
        drop(pairs);
        let mut surface = Self {
            normalized,
            coords,
            resolution,
            owners,
            directory: vec![u32::MAX; (r as usize / 8).pow(3)],
            blocks: Vec::new(),
        };
        for (id, &cell) in surface.coords.iter().enumerate() {
            let (block, slot) = surface.split(cell);
            let index = &mut surface.directory[block];
            if *index == u32::MAX {
                *index = surface.blocks.len() as u32;
                surface.blocks.push([u32::MAX; 512]);
            }
            surface.blocks[*index as usize][slot] = id as u32;
        }
        Ok(surface)
    }

    fn split(&self, [x, y, z]: Cell) -> (usize, usize) {
        let w = self.resolution / 8;
        let block = (x / 8 * w + y / 8) * w + z / 8;
        let slot = x % 8 * 64 + y % 8 * 8 + z % 8;
        (block as usize, slot as usize)
    }

    fn lookup(&self, cell: Cell) -> Option<usize> {
        let (block, slot) = self.split(cell);
        let id = self.blocks.get(self.directory[block] as usize)?[slot];
        (id != u32::MAX).then_some(id as usize)
    }

    pub fn sample(&self, colors: &[Point], point: Point, normal: Point) -> Result<Point> {
        ensure!(
            colors.len() == self.coords.len(),
            "Invalid voxel color count"
        );
        ensure!(
            point.iter().all(|x| (0.0..=1.0).contains(x)) && normal.iter().all(|x| x.is_finite()),
            "Invalid texture sample"
        );
        let r = self.resolution as i32;
        let grid = point.map(|x| x * r as f32 - 0.5);
        let p = grid.map(|x| x + 0.5);
        let base = grid.map(|x| x.floor() as i32);
        let frac: Point = from_fn(|i| grid[i] - base[i] as f32);
        let mut hits = [(0, 0.); 8];
        let mut count = 0;
        let mut support = 0.;
        let mut fallback = [0.; 3];
        let mut total = 0.;
        for corner in 0..8 {
            let bits = [corner >> 2, (corner >> 1) & 1, corner & 1];
            let cell: [_; 3] = from_fn(|i| base[i] + bits[i]);
            let Some(id) = self.lookup(cell.map(|x| x.clamp(0, r - 1) as u32)) else {
                continue;
            };
            let weight: f32 = (0..3)
                .map(|i| if bits[i] == 1 { frac[i] } else { 1. - frac[i] })
                .product();
            // The last-resort masked trilinear filter clamps out-of-grid
            // corners. The primary tangent stencil rejects them instead.
            total += weight;
            for (sum, c) in fallback.iter_mut().zip(colors[id]) {
                *sum += weight * c;
            }
            if !cell.iter().all(|x| (0..r).contains(x)) {
                continue;
            }
            let other = self.owners[id];
            let delta = sub(other.point, p);
            let height = dot(delta, normal);
            let align = dot(other.normal, normal);
            if align > 0.35 && height.abs() < 0.45 {
                support += weight;
                let gap = (height + dot(delta, other.normal)).abs() * 0.5;
                let error = (gap - 0.0625).max(0.) + (0.8 - align).max(0.) * 0.5;
                hits[count] = (id, weight / (1. + (error * 16.).powi(2)).powi(2));
                count += 1;
            }
        }
        if support > 1e-8 {
            return Ok(blend(colors, &hits[..count]));
        }
        if let Some(rgb) = self.recover(colors, p, normal) {
            return Ok(rgb);
        }
        ensure!(total > 1e-8, "No texture surface support at {point:?}");
        Ok(fallback.map(|v| v / total))
    }

    fn recover(&self, colors: &[Point], p: Point, normal: Point) -> Option<Point> {
        let mut hits = [(0, 0.); 125];
        let mut count = 0;
        let mut min = f32::INFINITY;
        let [x, y, z] = p.map(|v| v.floor() as i32);
        let range = |i: i32| (i - 2).max(0)..=(i + 2).min(self.resolution as i32 - 1);
        for i in range(x) {
            for j in range(y) {
                for k in range(z) {
                    let Some(id) = self.lookup([i, j, k].map(|v| v as u32)) else {
                        continue;
                    };
                    let other = self.owners[id];
                    let delta = sub(other.point, p);
                    let align = dot(other.normal, normal);
                    let height = dot(delta, normal);
                    let d2 = dot(delta, delta);
                    if d2 <= 8. && align > 0. && height.abs() < 0.45 {
                        let cost = d2
                            + 4. * (height * height + dot(delta, other.normal).powi(2))
                            + 2. * (1. - align);
                        hits[count] = (id, cost);
                        count += 1;
                        min = min.min(cost);
                    }
                }
            }
        }
        for (_, cost) in &mut hits[..count] {
            *cost = ((min - *cost) * 2.).exp();
        }
        (count > 0).then(|| blend(colors, &hits[..count]))
    }
}

fn blend(colors: &[Point], hits: &[(usize, f32)]) -> Point {
    let total = hits.iter().map(|h| h.1).sum::<f32>().max(1e-20);
    let mut rgb = [0.; 3];
    for &(id, weight) in hits {
        for (sum, c) in rgb.iter_mut().zip(colors[id]) {
            *sum += c * (weight / total);
        }
    }
    rgb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipped_triangle_emits_actual_depth_span() {
        let tri = [[1.25, 2.25, 3.75], [2.25, 2.25, 4.25], [1.25, 3.25, 3.75]];
        let mut pairs = vec![];
        cover(tri.map(|p| p.map(|x| x / 256.)), 7, 256, &mut pairs).unwrap();
        let cells: Vec<_> = pairs.iter().map(|key| key >> 32).collect();
        assert_eq!(cells, [0x010203, 0x010204, 0x010303, 0x020204]);
    }

    #[test]
    fn tangent_interpolation_recovery_and_masked_fallback() {
        let mesh = Mesh {
            vertices: vec![[0.; 3], [1., 0., 0.], [0., 1., 0.]],
            faces: vec![[0, 1, 2], [2, 1, 0]],
        };
        let surface = Surface::new(&mesh, 256).unwrap();
        assert!(surface.coords.windows(2).all(|w| w[0] < w[1]));
        assert!(surface.coords.iter().all(|c| c[2] == 128));
        let up = [0., 0., 1.];
        let down = [0., 0., -1.];
        let id = surface.lookup([63, 63, 128]).unwrap();
        assert_eq!(surface.owners[id].normal, up);
        let mut colors = vec![[0.; 3]; surface.coords.len()];
        colors[id] = [1.; 3];
        for n in [up, down] {
            let rgb = surface.sample(&colors, [0.25, 0.25, 0.5], n).unwrap();
            assert_eq!(rgb, [0.25; 3]);
        }
        colors.fill([1.; 3]);
        // Just beyond the diagonal: all eight corners miss the surface.
        let point = [129.5 / 256., 129.5 / 256., 0.5];
        assert!(surface.sample(&colors, point, up).unwrap()[0] > 0.999);
        assert!(surface.sample(&colors, point, [1., 0., 0.]).is_err());
        assert!(surface.sample(&colors, [0.9; 3], up).is_err());
    }
}
