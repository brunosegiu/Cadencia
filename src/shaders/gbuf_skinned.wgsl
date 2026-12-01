// Dedicated G-Buffer Domain Shader: Dynamic Cyclists, Bicycles & Compute-Skinned Quadruped Animals
// Supports crisp analytical Ligne Claire maillot patterns driven by torso UVs and ObjectData aux colors.

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(1) @binding(0) var<storage, read> objects: array<ObjectData>;

struct SkinnedVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) view_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) view_depth: f32,
    @location(4) @interpolate(flat) vertex_obj_info: vec3<f32>,
    @location(5) @interpolate(flat) aux_color1: vec4<f32>,
    @location(6) @interpolate(flat) aux_color2: vec4<f32>,
};

@vertex
fn vs_gbuf_skinned(in: VertexInput) -> SkinnedVertOut {
    let obj = objects[in.object_idx];
    let wp = obj.model * vec4<f32>(in.pos, 1.0);
    let wn = normalize((obj.normal_mat * vec4<f32>(normalize(in.normal_mat.xyz), 0.0)).xyz);
    let vn = normalize((frame.view_mat * vec4<f32>(wn, 0.0)).xyz);
    let vp = frame.view_mat * wp;

    var out: SkinnedVertOut;
    out.clip_pos = frame.view_proj * wp;
    out.view_normal = vn;
    out.uv = in.uv;
    out.color = vec4<f32>(in.color.rgb * obj.tint.rgb, 1.0);
    out.view_depth = -vp.z;
    out.vertex_obj_info = vec3<f32>(obj.obj_info.x, obj.obj_info.y, obj.obj_info.z);
    out.aux_color1 = obj.aux_color1;
    out.aux_color2 = obj.aux_color2;
    return out;
}

fn aa_step_w(edge: f32, x: f32, fw: f32) -> f32 {
    let w = max(fw, 0.0025);
    return smoothstep(edge - w, edge + w, x);
}

fn aa_band_w(x: f32, lo: f32, hi: f32, fw: f32) -> f32 {
    return aa_step_w(lo, x, fw) * (1.0 - aa_step_w(hi, x, fw));
}

fn eval_maillot_pattern(
    uv: vec2<f32>,
    fw_uv: vec2<f32>,
    pattern_id: u32,
    primary: vec3<f32>,
    secondary: vec3<f32>,
    accent: vec3<f32>,
) -> vec3<f32> {
    // glTF exports UV.y with top-left origin (v_gltf = 1.0 - v_blender); flip so v=0 is waist/hem and v=1 is collar
    let u = uv.x;
    let v = 1.0 - uv.y;
    let fwu = fw_uv.x;
    let fwv = fw_uv.y;
    var col = primary;

    if (pattern_id == 1u) {
        // Breton Stripes: crisp horizontal bands with clean shoulder yoke & accent trim
        let freq = 34.5575; // ~5.5 horizontal cycles over v in [0, 1]
        let wave = sin((v - 0.06) * freq);
        let w = max(fwv * freq, 0.04);
        let stripe_m = smoothstep(-w, w, wave) * aa_band_w(v, 0.060, 0.785, fwv);
        col = mix(col, secondary, stripe_m);
        let trim_m = max(aa_band_w(v, 0.785, 0.825, fwv), 1.0 - aa_step_w(0.055, v, fwv));
        col = mix(col, accent, trim_m);
    } else if (pattern_id == 2u) {
        // Champion Sash: bold diagonal sash across chest & back with twin accent borders + crisp collar rim
        let diag = (u - 0.5) * 0.82 - (v - 0.50);
        let fw_d = length(vec2<f32>(0.82 * fwu, fwv));
        let ad = abs(diag);
        let sash_m = 1.0 - aa_step_w(0.115, ad, fw_d);
        let border_m = aa_band_w(ad, 0.115, 0.150, fw_d);
        let collar_m = aa_step_w(0.935, v, fwv);
        col = mix(col, secondary, sash_m);
        col = mix(col, accent, max(border_m, collar_m));
    } else if (pattern_id == 3u) {
        // Alpine Chevron: crisp V-chevron pointing downward across chest & back
        let cx = abs(u - 0.5);
        let chev = v - 0.42 - cx * 0.58;
        let fw_c = length(vec2<f32>(0.58 * fwu, fwv));
        let main_m = aa_band_w(chev, -0.105, 0.085, fw_c);
        let trim_hi = aa_band_w(chev, 0.105, 0.145, fw_c);
        let trim_lo = aa_band_w(chev, -0.155, -0.118, fw_c);
        col = mix(col, secondary, main_m);
        col = mix(col, accent, max(trim_hi, trim_lo));
    } else if (pattern_id == 4u) {
        // Polka Dots: classic King-of-the-Mountains staggered dot lattice + sleek collar/hem trim
        let p = vec2<f32>(u * 6.5, v * 6.5);
        let fw_p = max(length(fw_uv * 6.5), 0.015);
        let da = length(fract(p) - vec2<f32>(0.5, 0.5));
        let db = length(fract(p + vec2<f32>(0.5, 0.5)) - vec2<f32>(0.5, 0.5));
        let d = min(da, db);
        let torso_u = aa_band_w(u, 0.03, 0.97, fwu);
        let dot_m = (1.0 - smoothstep(0.21 - fw_p, 0.21 + fw_p, d))
            * aa_band_w(v, 0.055, 0.935, fwv)
            * torso_u;
        col = mix(col, secondary, dot_m);
        let trim_m = max(aa_step_w(0.935, v, fwv), 1.0 - aa_step_w(0.055, v, fwv));
        col = mix(col, accent, trim_m);
    } else if (pattern_id == 5u) {
        // Vertical Race: bold center racing stripe flanked by twin accent pinstripes + crisp collar rim
        let cx = abs(u - 0.5);
        let center_m = 1.0 - aa_step_w(0.105, cx, fwu);
        let pin_m = aa_band_w(cx, 0.125, 0.162, fwu);
        let collar_m = aa_step_w(0.935, v, fwv);
        col = mix(col, secondary, center_m);
        col = mix(col, accent, max(pin_m, collar_m));
    }

    return col;
}

@fragment
fn fs_gbuf_skinned(in: SkinnedVertOut) -> GBufferOut {
    // Compute derivatives unconditionally in uniform control flow for WGSL compliance
    let fw_uv = fwidth(in.uv);
    var albedo = in.color.rgb;
    let pattern_id = u32(round(in.aux_color1.a));
    if (pattern_id > 0u) {
        albedo = eval_maillot_pattern(
            in.uv,
            fw_uv,
            pattern_id,
            in.color.rgb,
            in.aux_color1.rgb,
            in.aux_color2.rgb,
        );
    }
    return pack_gbuffer(
        albedo,
        in.view_normal,
        in.view_depth,
        in.vertex_obj_info.y,
        in.vertex_obj_info.z,
        in.vertex_obj_info.x
    );
}
