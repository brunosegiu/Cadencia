use std::collections::{HashMap, HashSet};

use glam::Vec3;

use crate::assets::{MeshSection, SceneVertex, SkinWeightVertex};

pub const LOD_TRIANGLE_THRESHOLD: usize = 4_000;
pub const NUM_LOD_LEVELS: usize = 3;
pub const LOD1_RATIO: f32 = 0.40;
pub const LOD1_MAX_TRIS: usize = 12_000;
pub const LOD2_RATIO: f32 = 0.16;
pub const LOD2_MAX_TRIS: usize = 3_200;
pub const MIN_SECTION_DECIMATE_TRIS: usize = 32;

pub const DYNAMIC_LOD_DISTANCES: [f32; 2] = [24.0, 55.0];
pub const STATIC_TIER_LOD_DISTANCES: [[f32; 2]; 4] = [
    [28.0, 68.0],
    [32.0, 80.0],
    [42.0, 105.0],
    [65.0, 155.0],
];

const MAX_COLLAPSE_PASSES: usize = 24;

#[inline]
pub fn aabb_distance_to_point(center: Vec3, half: Vec3, pt: Vec3) -> f32 {
    let clamped = pt.clamp(center - half, center + half);
    pt.distance(clamped)
}

#[inline]
pub fn select_lod_for_distance(dist_m: f32, lod_distances: [f32; 2]) -> usize {
    if lod_distances[0] <= 0.0 {
        0
    } else if lod_distances[1] > 0.0 && dist_m >= lod_distances[1] {
        2
    } else if dist_m >= lod_distances[0] {
        1
    } else {
        0
    }
}

#[inline]
fn quantize_pos(p: [f32; 3], inv_step: f32) -> [i32; 3] {
    [
        (p[0] * inv_step).round() as i32,
        (p[1] * inv_step).round() as i32,
        (p[2] * inv_step).round() as i32,
    ]
}

#[derive(Clone, Copy, Default)]
struct SymQuadric {
    a00: f64,
    a01: f64,
    a02: f64,
    a03: f64,
    a11: f64,
    a12: f64,
    a13: f64,
    a22: f64,
    a23: f64,
    a33: f64,
    weight: f64,
}

impl SymQuadric {
    #[inline]
    fn add_plane(&mut self, n: Vec3, d: f64, area_weight: f64, track_weight: f64) {
        let nx = n.x as f64;
        let ny = n.y as f64;
        let nz = n.z as f64;
        self.a00 += area_weight * nx * nx;
        self.a01 += area_weight * nx * ny;
        self.a02 += area_weight * nx * nz;
        self.a03 += area_weight * nx * d;
        self.a11 += area_weight * ny * ny;
        self.a12 += area_weight * ny * nz;
        self.a13 += area_weight * ny * d;
        self.a22 += area_weight * nz * nz;
        self.a23 += area_weight * nz * d;
        self.a33 += area_weight * d * d;
        self.weight += track_weight;
    }

    #[inline]
    fn add_assign(&mut self, other: &Self) {
        self.a00 += other.a00;
        self.a01 += other.a01;
        self.a02 += other.a02;
        self.a03 += other.a03;
        self.a11 += other.a11;
        self.a12 += other.a12;
        self.a13 += other.a13;
        self.a22 += other.a22;
        self.a23 += other.a23;
        self.a33 += other.a33;
        self.weight += other.weight;
    }

    #[inline]
    fn eval_combined(&self, other: &Self, p: Vec3) -> f64 {
        let x = p.x as f64;
        let y = p.y as f64;
        let z = p.z as f64;
        let a00 = self.a00 + other.a00;
        let a01 = self.a01 + other.a01;
        let a02 = self.a02 + other.a02;
        let a03 = self.a03 + other.a03;
        let a11 = self.a11 + other.a11;
        let a12 = self.a12 + other.a12;
        let a13 = self.a13 + other.a13;
        let a22 = self.a22 + other.a22;
        let a23 = self.a23 + other.a23;
        let a33 = self.a33 + other.a33;
        let w = (self.weight + other.weight).max(1e-12);
        let err = a00 * x * x
            + 2.0 * a01 * x * y
            + 2.0 * a02 * x * z
            + 2.0 * a03 * x
            + a11 * y * y
            + 2.0 * a12 * y * z
            + 2.0 * a13 * y
            + a22 * z * z
            + 2.0 * a23 * z
            + a33;
        (err / w).max(0.0)
    }
}

#[inline]
fn decode_snorm_normal(n: [i8; 4]) -> Vec3 {
    Vec3::new(n[0] as f32 / 127.0, n[1] as f32 / 127.0, n[2] as f32 / 127.0).normalize_or_zero()
}

pub fn build_model_lods(
    sections: &[MeshSection],
    bounding_radius: f32,
    bounds_center: Vec3,
) -> Vec<Vec<MeshSection>> {
    let total_tris: usize = sections.iter().map(|s| s.indices.len() / 3).sum();
    if total_tris < LOD_TRIANGLE_THRESHOLD {
        return Vec::new();
    }

    let q_step = (bounding_radius * 1e-4).max(1e-5);
    let inv_step = 1.0 / q_step;

    // Identify quantized positions shared by >= 2 distinct MeshSections so cross-material seams never crack open.
    let mut pos_section_seen: HashMap<[i32; 3], u32> = HashMap::new();
    let mut seam_positions: HashSet<[i32; 3]> = HashSet::new();
    for (sec_idx, sec) in sections.iter().enumerate() {
        let sec_tag = (sec_idx as u32) + 1;
        for v in &sec.vertices {
            let q = quantize_pos(v.pos, inv_step);
            match pos_section_seen.get_mut(&q) {
                None => {
                    pos_section_seen.insert(q, sec_tag);
                }
                Some(prev) if *prev != sec_tag => {
                    seam_positions.insert(q);
                }
                Some(_) => {}
            }
        }
    }

    let lod1_ratio = LOD1_RATIO.min((LOD1_MAX_TRIS as f32) / (total_tris as f32));
    let lod2_ratio = LOD2_RATIO.min((LOD2_MAX_TRIS as f32) / (total_tris as f32));
    let err1_sq = ((0.06 * bounding_radius).max(0.015) as f64).powi(2);
    let err2_sq = ((0.18 * bounding_radius).max(0.04) as f64).powi(2);

    let mut lod1_sections = Vec::with_capacity(sections.len());
    for sec in sections {
        let orig_tris = sec.indices.len() / 3;
        if orig_tris < MIN_SECTION_DECIMATE_TRIS {
            lod1_sections.push(sec.clone());
        } else {
            let target = (((orig_tris as f32) * lod1_ratio).round() as usize)
                .max(12.min(orig_tris))
                .min(orig_tris);
            lod1_sections.push(simplify_section(
                sec,
                target,
                err1_sq,
                inv_step,
                bounds_center,
                &seam_positions,
            ));
        }
    }

    let mut lod2_sections = Vec::with_capacity(sections.len());
    for (sec_idx, orig_sec) in sections.iter().enumerate() {
        let orig_tris = orig_sec.indices.len() / 3;
        if orig_tris < MIN_SECTION_DECIMATE_TRIS {
            lod2_sections.push(lod1_sections[sec_idx].clone());
        } else {
            let target = (((orig_tris as f32) * lod2_ratio).round() as usize)
                .max(12.min(orig_tris))
                .min(lod1_sections[sec_idx].indices.len() / 3);
            lod2_sections.push(simplify_section(
                &lod1_sections[sec_idx],
                target,
                err2_sq,
                inv_step,
                bounds_center,
                &seam_positions,
            ));
        }
    }

    vec![lod1_sections, lod2_sections]
}

#[derive(Clone, Copy)]
struct EdgeTriRec {
    u: u32,
    v: u32,
    normal: Vec3,
    area: f32,
}

fn simplify_section(
    sec: &MeshSection,
    target_tris: usize,
    max_err_sq: f64,
    inv_step: f32,
    bounds_center: Vec3,
    seam_positions: &HashSet<[i32; 3]>,
) -> MeshSection {
    let orig_tris = sec.indices.len() / 3;
    if orig_tris <= target_tris || sec.vertices.is_empty() || sec.indices.len() < 3 {
        return sec.clone();
    }

    // 1. Weld coincident vertex positions into position clusters while keeping original vertex attributes.
    let num_verts = sec.vertices.len();
    let mut vert_to_pos = vec![0u32; num_verts];
    let mut pos_map: HashMap<[i32; 3], u32> = HashMap::with_capacity(num_verts);
    let mut pos_coords: Vec<Vec3> = Vec::with_capacity(num_verts);
    let mut pos_locked: Vec<bool> = Vec::with_capacity(num_verts);
    let mut pos_verts_head: Vec<i32> = Vec::with_capacity(num_verts);
    let mut vert_next_in_pos = vec![-1i32; num_verts];

    for (vi, v) in sec.vertices.iter().enumerate() {
        let q = quantize_pos(v.pos, inv_step);
        let pid = if let Some(&existing) = pos_map.get(&q) {
            existing
        } else {
            let id = pos_coords.len() as u32;
            pos_map.insert(q, id);
            pos_coords.push(Vec3::from_array(v.pos));
            pos_locked.push(seam_positions.contains(&q));
            pos_verts_head.push(-1);
            id
        };
        vert_to_pos[vi] = pid;
        let pid_usize = pid as usize;
        vert_next_in_pos[vi] = pos_verts_head[pid_usize];
        pos_verts_head[pid_usize] = vi as i32;
    }

    let num_pos = pos_coords.len();
    let mut quadrics = vec![SymQuadric::default(); num_pos];

    // 2. Accumulate face plane quadrics + collect edges for boundary/crease penalties.
    let mut indices = sec.indices.clone();
    let mut edges: Vec<EdgeTriRec> = Vec::with_capacity(orig_tris * 3);
    for tri in indices.chunks_exact(3) {
        let p0 = vert_to_pos[tri[0] as usize];
        let p1 = vert_to_pos[tri[1] as usize];
        let p2 = vert_to_pos[tri[2] as usize];
        if p0 == p1 || p1 == p2 || p2 == p0 {
            continue;
        }
        let v0 = pos_coords[p0 as usize];
        let v1 = pos_coords[p1 as usize];
        let v2 = pos_coords[p2 as usize];
        let cross = (v1 - v0).cross(v2 - v0);
        let dbl_area = cross.length();
        if dbl_area <= 1e-10 {
            continue;
        }
        let area = 0.5 * dbl_area;
        let n = cross / dbl_area;
        let d = -(n.dot(v0) as f64);
        let aw = area as f64;
        quadrics[p0 as usize].add_plane(n, d, aw, aw);
        quadrics[p1 as usize].add_plane(n, d, aw, aw);
        quadrics[p2 as usize].add_plane(n, d, aw, aw);

        for (a, b) in [(p0, p1), (p1, p2), (p2, p0)] {
            let (u, v) = if a < b { (a, b) } else { (b, a) };
            edges.push(EdgeTriRec { u, v, normal: n, area });
        }
    }

    // Add boundary & crease plane penalties using a single sorted pass over undirected edges.
    edges.sort_unstable_by_key(|e| ((e.u as u64) << 32) | (e.v as u64));
    let mut ei = 0usize;
    while ei < edges.len() {
        let key_u = edges[ei].u;
        let key_v = edges[ei].v;
        let mut ej = ei + 1;
        while ej < edges.len() && edges[ej].u == key_u && edges[ej].v == key_v {
            ej += 1;
        }
        let count = ej - ei;
        if count == 1 || (count == 2 && edges[ei].normal.dot(edges[ei + 1].normal) < 0.5) {
            let p_u = pos_coords[key_u as usize];
            let p_v = pos_coords[key_v as usize];
            let edge_vec = p_v - p_u;
            let tri_n = edges[ei].normal;
            let penalty_n = edge_vec.cross(tri_n).normalize_or_zero();
            if penalty_n.length_squared() > 0.5 {
                let d = -(penalty_n.dot(p_u) as f64);
                let factor = if count == 1 { 6.0 } else { 3.0 };
                let pw = (edges[ei].area as f64) * factor;
                quadrics[key_u as usize].add_plane(penalty_n, d, pw, 0.0);
                quadrics[key_v as usize].add_plane(penalty_n, d, pw, 0.0);
            }
        }
        ei = ej;
    }

    let vert_normals: Vec<Vec3> = sec
        .vertices
        .iter()
        .map(|v| decode_snorm_normal(v.normal_mat))
        .collect();

    // Reusable scratch buffers across linear collapse passes.
    let mut pos_tri_counts = vec![0u32; num_pos];
    let mut pos_tri_offsets = vec![0u32; num_pos + 1];
    let mut pos_tri_cursor = vec![0u32; num_pos];
    let mut pos_tris: Vec<u32> = Vec::new();
    let mut best_cost = vec![f64::MAX; num_pos];
    let mut best_target = vec![u32::MAX; num_pos];
    let mut candidates: Vec<(f64, u32, u32)> = Vec::with_capacity(num_pos);
    let mut pass_touched = vec![false; num_pos];
    let mut pos_remap = vec![u32::MAX; num_pos];
    let mut vert_remap = vec![u32::MAX; num_verts];
    let mut vert_alive = vec![true; num_verts];

    let mut surviving_tris = indices.len() / 3;
    for _pass in 0..MAX_COLLAPSE_PASSES {
        if surviving_tris <= target_tris {
            break;
        }
        let tri_count = indices.len() / 3;
        if tri_count == 0 {
            break;
        }

        // Build flat CSR adjacency: position -> triangle indices.
        pos_tri_counts.fill(0);
        for t in 0..tri_count {
            let base = t * 3;
            let p0 = vert_to_pos[indices[base] as usize] as usize;
            let p1 = vert_to_pos[indices[base + 1] as usize] as usize;
            let p2 = vert_to_pos[indices[base + 2] as usize] as usize;
            pos_tri_counts[p0] += 1;
            pos_tri_counts[p1] += 1;
            pos_tri_counts[p2] += 1;
        }
        pos_tri_offsets[0] = 0;
        for i in 0..num_pos {
            pos_tri_offsets[i + 1] = pos_tri_offsets[i] + pos_tri_counts[i];
        }
        pos_tri_cursor.copy_from_slice(&pos_tri_offsets[..num_pos]);
        pos_tris.resize(pos_tri_offsets[num_pos] as usize, 0);
        for t in 0..tri_count {
            let base = t * 3;
            let t_u32 = t as u32;
            for k in 0..3 {
                let p = vert_to_pos[indices[base + k] as usize] as usize;
                let dst = pos_tri_cursor[p] as usize;
                pos_tris[dst] = t_u32;
                pos_tri_cursor[p] += 1;
            }
        }

        // Sweep triangles to find lowest-error outgoing half-edge for each unlocked position.
        best_cost.fill(f64::MAX);
        best_target.fill(u32::MAX);
        for t in 0..tri_count {
            let base = t * 3;
            let p0 = vert_to_pos[indices[base] as usize];
            let p1 = vert_to_pos[indices[base + 1] as usize];
            let p2 = vert_to_pos[indices[base + 2] as usize];
            if p0 == p1 || p1 == p2 || p2 == p0 {
                continue;
            }
            for (a, b) in [(p0, p1), (p1, p0), (p1, p2), (p2, p1), (p2, p0), (p0, p2)] {
                let a_idx = a as usize;
                if pos_locked[a_idx] {
                    continue;
                }
                let b_idx = b as usize;
                let raw = quadrics[a_idx].eval_combined(&quadrics[b_idx], pos_coords[b_idx]);
                let da_sq = pos_coords[a_idx].distance_squared(bounds_center);
                let db_sq = pos_coords[b_idx].distance_squared(bounds_center);
                let cost = if db_sq >= da_sq {
                    raw
                } else {
                    raw * 1.0001 + 1e-11
                };
                if cost < best_cost[a_idx] {
                    best_cost[a_idx] = cost;
                    best_target[a_idx] = b;
                }
            }
        }

        candidates.clear();
        for p in 0..num_pos {
            let tgt = best_target[p];
            if tgt != u32::MAX && best_cost[p] <= max_err_sq {
                candidates.push((best_cost[p], p as u32, tgt));
            }
        }
        if candidates.is_empty() {
            break;
        }
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        pass_touched.fill(false);
        pos_remap.fill(u32::MAX);
        let max_remove_this_pass = ((surviving_tris - target_tris)
            .min((surviving_tris * 45) / 100))
        .max(1);
        let mut est_removed = 0usize;
        let mut committed = 0usize;

        for &(_cost, pa, pb) in &candidates {
            if est_removed >= max_remove_this_pass {
                break;
            }
            let pa_idx = pa as usize;
            let pb_idx = pb as usize;
            if pass_touched[pa_idx] || pass_touched[pb_idx] {
                continue;
            }

            // Verify no incident non-degenerate triangle flips or folds when pa moves to pb.
            let t_start = pos_tri_offsets[pa_idx] as usize;
            let t_end = pos_tri_offsets[pa_idx + 1] as usize;
            let mut valid = true;
            let mut shared_tris = 0usize;
            for &t_u32 in &pos_tris[t_start..t_end] {
                let base = (t_u32 as usize) * 3;
                let tp0 = vert_to_pos[indices[base] as usize];
                let tp1 = vert_to_pos[indices[base + 1] as usize];
                let tp2 = vert_to_pos[indices[base + 2] as usize];
                if tp0 == pb || tp1 == pb || tp2 == pb {
                    shared_tris += 1;
                    continue;
                }
                let old_cross = (pos_coords[tp1 as usize] - pos_coords[tp0 as usize])
                    .cross(pos_coords[tp2 as usize] - pos_coords[tp0 as usize]);
                let old_len_sq = old_cross.length_squared();
                if old_len_sq <= 1e-12 {
                    continue;
                }
                let np0 = if tp0 == pa { pb } else { tp0 };
                let np1 = if tp1 == pa { pb } else { tp1 };
                let np2 = if tp2 == pa { pb } else { tp2 };
                let new_cross = (pos_coords[np1 as usize] - pos_coords[np0 as usize])
                    .cross(pos_coords[np2 as usize] - pos_coords[np0 as usize]);
                let new_len_sq = new_cross.length_squared();
                if new_len_sq <= 1e-12 {
                    valid = false;
                    break;
                }
                let old_n = old_cross / old_len_sq.sqrt();
                let new_n = new_cross / new_len_sq.sqrt();
                if old_n.dot(new_n) <= 0.15 {
                    valid = false;
                    break;
                }
            }
            if !valid {
                continue;
            }

            // Commit half-edge collapse pa -> pb and lock pa's 1-ring for strict single-vertex motion per triangle.
            pass_touched[pa_idx] = true;
            pass_touched[pb_idx] = true;
            for &t_u32 in &pos_tris[t_start..t_end] {
                let base = (t_u32 as usize) * 3;
                pass_touched[vert_to_pos[indices[base] as usize] as usize] = true;
                pass_touched[vert_to_pos[indices[base + 1] as usize] as usize] = true;
                pass_touched[vert_to_pos[indices[base + 2] as usize] as usize] = true;
            }
            pos_remap[pa_idx] = pb;
            let qa = quadrics[pa_idx];
            quadrics[pb_idx].add_assign(&qa);
            est_removed += shared_tris.max(1);
            committed += 1;
        }

        if committed == 0 {
            break;
        }

        // Remap original vertex indices whose position collapsed pa -> pb to the best-matching surviving vertex at pb.
        vert_remap.fill(u32::MAX);
        for vi in 0..num_verts {
            if !vert_alive[vi] {
                continue;
            }
            let pa_idx = vert_to_pos[vi] as usize;
            let pb = pos_remap[pa_idx];
            if pb == u32::MAX {
                continue;
            }
            let n_src = vert_normals[vi];
            let mut best_vi = u32::MAX;
            let mut best_dot = -2.0_f32;
            let mut cur = pos_verts_head[pb as usize];
            while cur >= 0 {
                let cand = cur as usize;
                if vert_alive[cand] {
                    let dot = n_src.dot(vert_normals[cand]);
                    if dot > best_dot {
                        best_dot = dot;
                        best_vi = cand as u32;
                    }
                }
                cur = vert_next_in_pos[cand];
            }
            if best_vi != u32::MAX {
                vert_remap[vi] = best_vi;
                vert_alive[vi] = false;
            }
        }

        let mut write_idx = 0usize;
        for t in 0..tri_count {
            let base = t * 3;
            let mut i0 = indices[base];
            let mut i1 = indices[base + 1];
            let mut i2 = indices[base + 2];
            if vert_remap[i0 as usize] != u32::MAX {
                i0 = vert_remap[i0 as usize];
            }
            if vert_remap[i1 as usize] != u32::MAX {
                i1 = vert_remap[i1 as usize];
            }
            if vert_remap[i2 as usize] != u32::MAX {
                i2 = vert_remap[i2 as usize];
            }
            let p0 = vert_to_pos[i0 as usize];
            let p1 = vert_to_pos[i1 as usize];
            let p2 = vert_to_pos[i2 as usize];
            if i0 == i1 || i1 == i2 || i2 == i0 || p0 == p1 || p1 == p2 || p2 == p0 {
                continue;
            }
            indices[write_idx] = i0;
            indices[write_idx + 1] = i1;
            indices[write_idx + 2] = i2;
            write_idx += 3;
        }
        indices.truncate(write_idx);
        surviving_tris = write_idx / 3;
    }

    // Compact vertices + skin_weights together to only referenced vertices.
    let mut dense_remap = vec![u32::MAX; num_verts];
    let mut new_verts: Vec<SceneVertex> = Vec::new();
    let has_skin_weights = sec.skin_weights.len() == num_verts;
    let mut new_skin_weights: Vec<SkinWeightVertex> = Vec::new();
    let mut new_indices = Vec::with_capacity(indices.len());

    let mut sec_min = Vec3::splat(f32::MAX);
    let mut sec_max = Vec3::splat(f32::MIN);
    for &idx in &indices {
        let old = idx as usize;
        let mapped = if dense_remap[old] != u32::MAX {
            dense_remap[old]
        } else {
            let nid = new_verts.len() as u32;
            let v = sec.vertices[old];
            let p = Vec3::from_array(v.pos);
            sec_min = sec_min.min(p);
            sec_max = sec_max.max(p);
            new_verts.push(v);
            if has_skin_weights {
                new_skin_weights.push(sec.skin_weights[old]);
            }
            dense_remap[old] = nid;
            nid
        };
        new_indices.push(mapped);
    }

    if new_verts.is_empty() || new_indices.len() < 3 {
        return sec.clone();
    }

    let (new_center, new_half) = if sec_min.x <= sec_max.x {
        (
            0.5 * (sec_min + sec_max),
            (0.5 * (sec_max - sec_min)).max(Vec3::splat(0.01)),
        )
    } else {
        (sec.bounds_center, sec.bounds_half_extents)
    };

    MeshSection {
        vertices: new_verts,
        skin_weights: new_skin_weights,
        indices: new_indices,
        role: sec.role,
        base_color: sec.base_color,
        bounds_center: new_center,
        bounds_half_extents: new_half,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::{AssetBank, MaterialRole, ModelId};

    fn make_grid_section(cols: usize, rows: usize, role: MaterialRole, z_offset: f32) -> MeshSection {
        let mut vertices = Vec::with_capacity((cols + 1) * (rows + 1));
        let mut skin_weights = Vec::with_capacity((cols + 1) * (rows + 1));
        let mut indices = Vec::with_capacity(cols * rows * 6);
        for r in 0..=rows {
            for c in 0..=cols {
                let x = (c as f32 / cols as f32) - 0.5;
                let z = (r as f32 / rows as f32) - 0.5 + z_offset;
                let y = 0.08 * (x * 4.0).sin() * (z * 3.0).cos();
                vertices.push(SceneVertex::new([x, y, z], [0.0, 1.0, 0.0], [x, z], [1.0; 4], 4));
                skin_weights.push(SkinWeightVertex {
                    joints: [(r % 4) as u8, 0, 0, 0],
                    weights: [255, 0, 0, 0],
                });
            }
        }
        let stride = (cols + 1) as u32;
        for r in 0..rows as u32 {
            for c in 0..cols as u32 {
                let i0 = r * stride + c;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        MeshSection {
            vertices,
            skin_weights,
            indices,
            role,
            base_color: [1.0; 4],
            bounds_center: Vec3::new(0.0, 0.0, z_offset),
            bounds_half_extents: Vec3::new(0.5, 0.1, 0.5),
        }
    }

    #[test]
    fn low_tri_mesh_skips_lod_generation() {
        let sec = make_grid_section(10, 10, MaterialRole::Default, 0.0); // 200 tris < 4000
        let lods = build_model_lods(&[sec], 0.75, Vec3::ZERO);
        assert!(lods.is_empty(), "expected no extra LODs below 4,000 triangles");
    }

    #[test]
    fn high_tri_mesh_reduces_cleanly_preserving_seams_and_skin_weights() {
        // Two sections sharing a horizontal seam at z = 0.5 (4,800 tris total >= 4,000)
        let sec_a = make_grid_section(40, 30, MaterialRole::JerseyPrimary, 0.0);
        let sec_b = make_grid_section(40, 30, MaterialRole::Shorts, 1.0);
        let orig_tris = (sec_a.indices.len() + sec_b.indices.len()) / 3;
        assert_eq!(orig_tris, 4800);

        let lods = build_model_lods(&[sec_a, sec_b], 1.5, Vec3::new(0.0, 0.0, 0.5));
        assert_eq!(lods.len(), 2);

        let lod1_tris: usize = lods[0].iter().map(|s| s.indices.len() / 3).sum();
        let lod2_tris: usize = lods[1].iter().map(|s| s.indices.len() / 3).sum();
        assert!(
            lod1_tris < orig_tris && lod2_tris < lod1_tris,
            "expected strict reduction: orig={orig_tris}, lod1={lod1_tris}, lod2={lod2_tris}"
        );

        for lod_secs in &lods {
            assert_eq!(lod_secs.len(), 2);
            assert_eq!(lod_secs[0].role, MaterialRole::JerseyPrimary);
            assert_eq!(lod_secs[1].role, MaterialRole::Shorts);
            for s in lod_secs {
                assert_eq!(s.skin_weights.len(), s.vertices.len());
                assert!(!s.indices.is_empty());
            }
        }

        // Cross-section seam positions at z = 0.5 must remain present in both sections at LOD 1 & LOD 2
        let seam_count_a: usize = lods[1][0]
            .vertices
            .iter()
            .filter(|v| (v.pos[2] - 0.5).abs() < 1e-4)
            .count();
        let seam_count_b: usize = lods[1][1]
            .vertices
            .iter()
            .filter(|v| (v.pos[2] - 0.5).abs() < 1e-4)
            .count();
        assert!(seam_count_a >= 10 && seam_count_b >= 10);
    }

    #[test]
    fn distance_and_aabb_lod_selection_matches_spec() {
        let center = Vec3::new(10.0, 0.0, 0.0);
        let half = Vec3::new(5.0, 2.0, 5.0);
        // Point inside AABB has 0 distance -> LOD 0
        assert_eq!(aabb_distance_to_point(center, half, Vec3::new(12.0, 1.0, 0.0)), 0.0);
        // Point 10m outside X face -> distance 10m
        assert!((aabb_distance_to_point(center, half, Vec3::new(25.0, 0.0, 0.0)) - 10.0).abs() < 1e-4);

        assert_eq!(select_lod_for_distance(100.0, [0.0, 0.0]), 0);
        assert_eq!(select_lod_for_distance(10.0, DYNAMIC_LOD_DISTANCES), 0);
        assert_eq!(select_lod_for_distance(24.0, DYNAMIC_LOD_DISTANCES), 1);
        assert_eq!(select_lod_for_distance(54.9, DYNAMIC_LOD_DISTANCES), 1);
        assert_eq!(select_lod_for_distance(55.0, DYNAMIC_LOD_DISTANCES), 2);
    }

    #[test]
    fn embedded_assets_apply_lods_only_above_4000_tris() {
        let bank = AssetBank::load_embedded();

        // Low-poly (< 4,000 tris) must have lod_count() == 1
        for id in [
            ModelId::BikeFrame,
            ModelId::BikeWheel,
            ModelId::BikeCrank,
            ModelId::RamblaBuilding(13),
            ModelId::TreeEucalyptus(2),
            ModelId::Horse(0),
            ModelId::PromenadeBench,
            ModelId::FencePost,
        ] {
            let m = bank.get(id);
            assert!(m.triangle_count() < LOD_TRIANGLE_THRESHOLD);
            assert_eq!(m.lod_count(), 1, "expected 1 LOD for low-tri {id:?}");
        }

        // High-poly (>= 4,000 tris) must have 3 LODs with monotonic triangle reduction
        for id in [
            ModelId::RiderTorso,
            ModelId::ChircaBush(0),
            ModelId::CeiboBush(0),
            ModelId::PampasCortadera(0),
        ] {
            let m = bank.get(id);
            assert!(m.triangle_count() >= LOD_TRIANGLE_THRESHOLD);
            assert_eq!(m.lod_count(), 3, "expected 3 LODs for high-tri {id:?}");
            let t0: usize = m.lod_sections(0).iter().map(|s| s.indices.len() / 3).sum();
            let t1: usize = m.lod_sections(1).iter().map(|s| s.indices.len() / 3).sum();
            let t2: usize = m.lod_sections(2).iter().map(|s| s.indices.len() / 3).sum();
            println!("{id:?}: LOD0={t0}, LOD1={t1}, LOD2={t2}");
            assert!(
                t1 < t0 && t2 < t1,
                "expected t2 < t1 < t0 for {id:?}: t0={t0}, t1={t1}, t2={t2}"
            );
            assert!(
                t1 * 10 <= t0 * 5,
                "{id:?} lod1 did not reduce by >= 50%: t0={t0}, t1={t1}"
            );
            assert!(
                t2 * 10 <= t0 * 2,
                "{id:?} lod2 did not reduce by >= 80%: t0={t0}, t2={t2}"
            );
        }

        // Check every loaded model satisfies invariant uniformly
        for (&id, m) in &bank.models {
            if m.triangle_count() < LOD_TRIANGLE_THRESHOLD {
                assert_eq!(m.lod_count(), 1, "{id:?} has < 4000 tris but lod_count != 1");
            } else {
                assert_eq!(m.lod_count(), 3, "{id:?} has >= 4000 tris but lod_count != 3");
                let sec0 = m.lod_sections(0);
                for lod in 1..=2 {
                    let secl = m.lod_sections(lod);
                    assert_eq!(secl.len(), sec0.len(), "{id:?} lod{lod} section count mismatch");
                    for (s0, sl) in sec0.iter().zip(secl.iter()) {
                        assert_eq!(s0.role, sl.role);
                        assert_eq!(sl.skin_weights.len(), sl.vertices.len());
                    }
                }
            }
        }
    }
}
