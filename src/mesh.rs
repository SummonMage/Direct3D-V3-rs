use anyhow::{Result, ensure};
use std::array::from_fn;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
}

type Point = [f32; 3];

fn sub(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] - b[i])
}

fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross([x, y, z]: Point, [u, v, w]: Point) -> Point {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

fn bounds(points: &[Point]) -> (Point, Point) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in points {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    (lo, hi)
}

/// Normalize a coarse mesh, then return occupied 8³ patches in xyz order.
pub fn patches(mesh: &Mesh, resolution: usize, limit: usize) -> Result<Vec<[usize; 3]>> {
    Ok(patch_grid(mesh, resolution, limit)?.coords)
}

pub(crate) struct PatchGrid {
    pub coords: Vec<[usize; 3]>,
    origin: Point,
    span: f32,
}

impl PatchGrid {
    pub fn restore(&self, mesh: &mut Mesh) {
        for v in &mut mesh.vertices {
            *v = from_fn(|i| self.origin[i] + v[i] * self.span);
        }
    }
}

pub(crate) fn patch_grid(mesh: &Mesh, resolution: usize, limit: usize) -> Result<PatchGrid> {
    ensure!(
        resolution >= 8 && resolution % 8 == 0,
        "Expected a multiple of 8"
    );
    ensure!(
        !mesh.faces.is_empty(),
        "The coarse mesh must contain triangles"
    );
    ensure!(
        mesh.vertices.iter().flatten().all(|x| x.is_finite())
            && mesh
                .faces
                .iter()
                .flatten()
                .all(|&i| (i as usize) < mesh.vertices.len()),
        "Invalid coarse mesh vertices or face indices"
    );
    let (lo, hi) = bounds(&mesh.vertices);
    let extent = sub(hi, lo).into_iter().fold(0., f32::max);
    ensure!(
        extent > 0. && extent.is_finite(),
        "Invalid coarse mesh extent"
    );
    let origin: Point = from_fn(|i| lo[i] + (hi[i] - lo[i]) * 0.5);
    let centered: Vec<Point> = mesh
        .vertices
        .iter()
        .map(|v| from_fn(|i| (v[i] - origin[i]) * (1.9 / extent)))
        .collect();
    let size = (resolution - 1) as f32;
    let mut scale = 1.0;
    let mut occupied = HashSet::new();
    loop {
        occupied.clear();
        let points: Vec<_> = centered
            .iter()
            .map(|p| p.map(|v| (v * scale * 0.5 + 0.5) * size))
            .collect();
        'faces: for face in &mesh.faces {
            let tri = face.map(|i| points[i as usize]);
            let (min, max) = bounds(&tri);
            // A patch receives voxels from one step below it on every axis
            // after positive dilation. Their union is exactly a 9³ box.
            let start = min.map(|v| (v.ceil() as usize).saturating_sub(1) / 8);
            let end = max.map(|v| ((v + 1.) as usize / 8).min(resolution / 8 - 1));
            let [a, b, c] = tri;
            let edges = [sub(b, a), sub(c, b), sub(a, c)];
            let normal = cross(edges[0], edges[1]);
            // Bounds already test the three box axes. Test the triangle
            // normal and the nine edge × box-axis directions as well.
            let axes = from_fn::<_, 10, _>(|i| {
                if i == 9 {
                    return normal;
                }
                let mut unit = [0.; 3];
                unit[i / 3] = 1.;
                cross(edges[i % 3], unit)
            });
            for x in start[0]..=end[0] {
                for y in start[1]..=end[1] {
                    for z in start[2]..=end[2] {
                        let key = [x, y, z];
                        if occupied.contains(&key) {
                            continue;
                        }
                        let center = key.map(|v| (8 * v) as f32 + 3.5);
                        let local = tri.map(|v| sub(v, center));
                        if axes.iter().all(|&axis| {
                            let r = 4.5 * axis.map(f32::abs).iter().sum::<f32>();
                            let [a, b, c] = local.map(|v| dot(axis, v));
                            a.min(b).min(c) <= r && a.max(b).max(c) >= -r
                        }) {
                            occupied.insert(key);
                            if occupied.len() > limit && scale >= 1. / size {
                                break 'faces;
                            }
                        }
                    }
                }
            }
        }
        ensure!(!occupied.is_empty(), "No occupied patches");
        if occupied.len() <= limit {
            let mut coords: Vec<_> = occupied.into_iter().collect();
            coords.sort_unstable();
            return Ok(PatchGrid {
                coords,
                origin,
                span: extent / (0.95 * scale),
            });
        }
        ensure!(
            scale >= 1. / size,
            "Mesh needs at least {} tokens",
            occupied.len()
        );
        scale *= 0.99;
    }
}

const EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

// Classic marching cubes (CASESCLASSIC), one hex edge index per face corner.
#[rustfmt::skip]
const CASES: [&str; 256] = [
    "", "083", "019", "183981", "12a", "08312a", "92a029", "2832a8a98",
    "3b2", "0b28b0", "19023b", "1b219b98b", "3a1ba3", "0a108a8ba", "3903b9ba9", "98aa8b",
    "478", "430734", "019847", "419471731", "12a847", "34730412a", "92a902847", "2a9297273794",
    "8473b2", "b47b24204", "90184723b", "47b94b9b2921", "3a13ba784", "1ba14b1047b4", "47890b9bab03", "47b4b99ba",
    "954", "954083", "054150", "854835315", "12a954", "30812a495", "52a542402", "2a5325354348",
    "95423b", "0b208b495", "05401523b", "21525828b485", "a3ba13954", "4950818a18ba", "54050b5bab03", "54858aa8b",
    "978579", "930953573", "078017157", "153357", "978957a12", "a12950530573", "802825857a52", "2a5253357",
    "7957893b2", "95797292027b", "23b018178157", "b21b17715", "958857a13a3b", "5705097b010aba0", "ba0b03a50807570", "ba57b5",
    "a65", "0835a6", "9015a6", "1831985a6", "165261", "165126308", "965906026", "598582526328",
    "23ba65", "b08b20a65", "01923b5a6", "5a61929b298b", "63b653513", "08b0b50515b6", "3b6036065059", "65969bb98",
    "5a6478", "43047365a", "1905a6847", "a65197173794", "612651478", "125526304347", "847905065026", "739794329596269",
    "3b2784a65", "5a647242027b", "01947823b5a6", "9219b294b7b45a6", "8473b53515b6", "51b5b610b7b404b", "059065036b63847", "65969b4797b9",
    "a4964a", "4a649a083", "a01a60640", "83181686461a", "149124264", "308129249264", "024426", "832824426",
    "a49a64b23", "08228b49a4a6", "3b201606461a", "64161a48121b8b1", "964936913b63", "8b1810b61914641", "3b6360064", "648b68",
    "7a678a89a", "0730a709a67a", "a671a7178180", "a67a71173", "126168189867", "269291679093739", "780706602", "732672",
    "23ba68a89867", "20727b09767a9a7", "1801781a767a23b", "b21b17a61671", "896867916b63136", "091b67", "7807063b0b60", "7b6",
    "76b", "308b76", "019b76", "819831b76", "a126b7", "12a3086b7", "2902a96b7", "6b72a3a83a98",
    "723627", "708760620", "276237019", "162186198876", "a76a17137", "a7617a187108", "03707a0a96a7", "76a7a88a9",
    "684b86", "36b306046", "86b846901", "946963931b36", "6846b82a1", "12a30b06b046", "4b846b0292a9", "a93a32943b36463",
    "823842462", "042462", "190234246438", "194142246", "8138618466a1", "a10a06604", "4634386a3039a93", "a946a4",
    "49576b", "083495b76", "50154076b", "b76834354315", "954a1276b", "6b712a083495", "76b54a42a402", "348354325a52b76",
    "723762549", "954086062687", "362376150540", "628687218485158", "954a16176137", "16a176107870954", "40a4a503a6a737a", "76a7a854a48a",
    "6956b9b89", "36b063056095", "0b805b01556b", "6b3635531", "12a95b9b8b56", "0b306b09656912a", "b85b56805a52025", "6b36352a3a53",
    "589528562382", "956960062", "158180568382628", "156216", "13616a386569896", "a10a06950560", "03856a", "a56",
    "b5a75b", "b5ab75830", "5b75ab190", "a75ab7981831", "b12b71751", "08312717572b", "9759279022b7", "75272b592328982",
    "25a235375", "820852875a25", "9015a35373a2", "982921872a25752", "135375", "087071175", "903935537", "987597",
    "5845a8ab8", "5045b05abb30", "01984a8aba45", "ab4a45b34941314", "2512852b8458", "04b0b345b2b151b", "0250592b5458b85", "9452b3",
    "25a352345384", "5a2524420", "3a235a385458019", "5a2524192942", "845853351", "045105", "845853905035", "945",
    "4b749b9ab", "0834979b79ab", "1ab1b414074b", "3143481a474bab4", "4b79b492b912", "9749b791b2b1083", "b74b42240", "b74b42834324",
    "29a279237749", "9a7974a27870207", "37a3a274a1a040a", "1a2874", "491417713", "491417081871", "403743", "487",
    "9a8ab8", "30939bb9a", "01a0a88ab", "31ab3a", "12b1b99b8", "30939b1292b9", "02b80b", "32b",
    "23828aa89", "9a2092", "23828a0181a8", "1a2", "138918", "091", "038", "",
];

const CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [0, 0, 1],
    [0, 1, 1],
    [0, 1, 0],
    [1, 0, 0],
    [1, 0, 1],
    [1, 1, 1],
    [1, 1, 0],
];

/// March complete cells of a patch-major SDF (z varies fastest).
pub fn extract(
    coords: &[[usize; 3]],
    sdf: &[f32],
    resolution: usize,
    threshold: f32,
) -> Result<Mesh> {
    ensure!(
        resolution >= 3 && resolution.checked_pow(3).is_some(),
        "Invalid resolution"
    );
    ensure!(
        !coords.is_empty() && coords.len().checked_mul(512) == Some(sdf.len()),
        "Expected 512 samples per patch"
    );
    ensure!(
        threshold.is_finite() && sdf.iter().all(|v| v.is_finite()),
        "Non-finite SDF or threshold"
    );
    let patches: HashMap<_, _> = coords
        .iter()
        .copied()
        .zip(sdf.as_chunks::<512>().0)
        .collect();
    ensure!(patches.len() == coords.len(), "Duplicate SDF patches");
    let mut mesh = Mesh::default();
    let mut indices = HashMap::new();
    let size = resolution - 1;
    for &patch in coords {
        if patch.iter().any(|&v| v > (size - 1) / 8) {
            continue;
        }
        let base = patch.map(|v| v * 8);
        // Stage the one-sample positive halo once, avoiding a sparse lookup
        // for every corner of every cell. Missing samples remain NaN.
        let mut tile = [f32::NAN; 729];
        for offset in CORNERS {
            let key = from_fn(|i| patch[i] + offset[i]);
            let Some(data) = patches.get(&key) else {
                continue;
            };
            let [xs, ys, zs] = from_fn(|i| {
                let start = 8 * offset[i];
                start..(start + 8).min(9).min(size - base[i])
            });
            for x in xs {
                for y in ys.clone() {
                    for z in zs.clone() {
                        tile[81 * x + 9 * y + z] =
                            data[64 * (x % 8) + 8 * (y % 8) + z % 8] - threshold;
                    }
                }
            }
        }
        for i in 0..512 {
            let local = [i / 64, i / 8 % 8, i % 8];
            let origin = local[0] * 81 + local[1] * 9 + local[2];
            let values = [0, 1, 10, 9, 81, 82, 91, 90].map(|delta| tile[origin + delta]);
            if values.iter().any(|v| v.is_nan()) {
                continue;
            }
            let mut case = 0;
            for (bit, &value) in values.iter().enumerate() {
                case |= ((value < 0.) as usize) << bit;
            }
            for row in CASES[case].as_bytes().as_chunks::<3>().0 {
                let mut face = [0; 3];
                for (index, &code) in face.iter_mut().zip(row) {
                    let [a, b] = EDGES[(code as char).to_digit(16).unwrap() as usize];
                    let axis = (0..3).find(|&j| CORNERS[a][j] != CORNERS[b][j]).unwrap();
                    let (a, b) = if a < b { (a, b) } else { (b, a) };
                    let p: [usize; 3] =
                        from_fn(|j| base[j] + local[j] + CORNERS[a][j].min(CORNERS[b][j]));
                    let key = (p[0] * resolution + p[1]) * resolution + p[2];
                    *index = *indices.entry((key, axis)).or_insert_with(|| {
                        let t = (values[a] / (values[a] - values[b])).clamp(0., 1.);
                        let mut v = p.map(|x| x as f32);
                        v[axis] += if CORNERS[a][axis] == 0 { t } else { 1. - t };
                        let id = mesh.vertices.len() as u32;
                        mesh.vertices.push(v.map(|x| x / size as f32 - 0.5));
                        id
                    });
                }
                mesh.faces.push(face);
            }
        }
    }
    ensure!(
        !mesh.faces.is_empty(),
        "No surface crosses the requested marching cubes threshold"
    );
    drop(indices);
    fill_holes(&mut mesh);
    Ok(mesh)
}

fn pair(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

fn fill_holes(mesh: &mut Mesh) {
    let mut edges = HashMap::new();
    let mut counts = vec![0; mesh.faces.len()];
    for pass in 0..2 {
        edges.clear();
        counts.fill(0);
        for side in 0..3 {
            for (i, f) in mesh.faces.iter().enumerate() {
                let (a, b) = (f[side], f[(side + 1) % 3]);
                edges.entry(pair(a, b)).or_insert((0, i, b, a)).0 += 1;
            }
        }
        for &(n, i, _, _) in edges.values() {
            if n == 1 {
                counts[i] += 1;
            } else if n > 2 {
                counts[i] += 4;
            }
        }
        if pass == 1 || !counts.iter().any(|&n| n == 2 || n > 3) {
            break;
        }
        let mut iter = counts.iter();
        mesh.faces
            .retain(|_| matches!(iter.next(), Some(0 | 1 | 3)));
    }
    let mut next = HashMap::new();
    for &(n, i, a, b) in edges.values() {
        if n == 1 && counts[i] < 3 {
            next.entry(a).and_modify(|v| *v = None).or_insert(Some(b));
        }
    }
    for start in 0..mesh.vertices.len() as u32 {
        let mut ring = Vec::new();
        let mut v = start;
        while let Some(Some(w)) = next.remove(&v) {
            ring.push(v);
            v = w;
            if v == start {
                break;
            }
        }
        if v != start || ring.len() < 3 {
            continue;
        }
        let point = |i: u32| mesh.vertices[i as usize];
        let short = |a, b| {
            let diff = sub(point(a), point(b));
            dot(diff, diff) <= 0.30 * 0.30
        };
        let mut normal = [0.; 3];
        for i in 0..ring.len() {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            let n = cross(point(a), point(b));
            normal = from_fn(|j| normal[j] + n[j]);
        }
        let before = mesh.faces.len();
        while ring.len() >= 3 {
            let mut best = f32::INFINITY;
            let mut ear = None;
            for i in 0..ring.len() {
                let a = ring[(i + ring.len() - 1) % ring.len()];
                let b = ring[i];
                let c = ring[(i + 1) % ring.len()];
                if !short(a, b) || !short(b, c) || !short(a, c) {
                    continue;
                }
                let u = sub(point(b), point(a));
                let v = sub(point(c), point(b));
                let mut score = dot(u, v) / ((dot(u, u) * dot(v, v)).sqrt() + 1e-16);
                if dot(cross(u, v), normal) < 0. {
                    score = 2. - score;
                }
                if edges.contains_key(&pair(a, c)) {
                    score += 10.;
                }
                if score < best {
                    best = score;
                    ear = Some((i, [a, b, c]));
                }
            }
            let Some((i, face)) = ear else {
                mesh.faces.truncate(before);
                break;
            };
            mesh.faces.push(face);
            ring.remove(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restore_inverts_normalization_and_preview_scaling() {
        let source = Mesh {
            vertices: vec![[3., 1., 2.], [7., 1., 2.], [3., 5., 2.]],
            faces: vec![[0, 1, 2]],
        };
        for limit in [8, 64] {
            let grid = patch_grid(&source, 32, limit).unwrap();
            let mut decoded = Mesh {
                vertices: vec![[0.; 3], [2. / grid.span, -2. / grid.span, 0.]],
                faces: vec![],
            };
            grid.restore(&mut decoded);
            assert_eq!(decoded.vertices, [[5., 3., 2.], [7., 1., 2.]]);
        }
    }

    #[test]
    fn normalized_triangle_dilates_into_both_z_patches() {
        let tri = Mesh {
            vertices: vec![[1., 1., 3.], [3., 1., 3.], [1., 3., 3.]],
            faces: vec![[0, 1, 2]],
        };
        assert_eq!(patches(&tri, 16, 8).unwrap(), CORNERS_SORTED);
        assert_eq!(
            patches(&tri, 32, 8).unwrap(),
            CORNERS_SORTED.map(|p| p.map(|x| x + 1))
        );
        assert!(patches(&tri, 16, 7).is_err());
    }

    const CORNERS_SORTED: [[usize; 3]; 8] = [
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 1],
        [1, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 1],
    ];

    #[test]
    fn crossing_at_patch_corner_reuses_edges() {
        let mut sdf = [2.; 4096];
        sdf[511] = -2.;
        let mesh = extract(&CORNERS_SORTED, &sdf, 16, -1.).unwrap();
        assert_eq!(mesh.faces.len(), 8);
        assert_eq!(mesh.vertices.len(), 6);
        for v in mesh.vertices {
            let delta = v.map(|x| (x + 0.5) * 15. - 7.);
            assert!((dot(delta, delta) - 0.0625).abs() < 1e-5);
        }
    }

    #[test]
    fn rejects_missing_neighbors_and_invalid_sdf() {
        let mut sdf = [1.; 512];
        sdf[511] = -1.;
        assert!(extract(&[[0; 3]], &sdf, 8, 0.).is_err());
        assert!(extract(&[[0; 3]], &sdf[..511], 16, 0.).is_err());
        assert!(extract(&[[0; 3]; 2], &[0.; 1024], 16, 0.).is_err());
    }

    #[test]
    fn fills_short_boundary_in_reverse_order() {
        let mut mesh = Mesh {
            vertices: vec![[0.; 3], [0.1, 0., 0.], [0., 0.1, 0.], [0., 0., 0.1]],
            faces: vec![[0, 1, 3], [1, 2, 3], [2, 0, 3]],
        };
        fill_holes(&mut mesh);
        assert_eq!(mesh.faces.len(), 4);
        assert!([[0, 2, 1], [2, 1, 0], [1, 0, 2]].contains(&mesh.faces[3]));
    }
}
