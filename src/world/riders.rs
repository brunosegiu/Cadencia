use std::collections::HashMap;

use glam::{Mat4, Quat, Vec3};

use crate::assets::{ModelId, SkeletonInfo};
use crate::customization::{
    rgba_to_rgb_u8, BikeFrameStyle, BodyType, HeadgearStyle, JerseyDesign, WheelStyle,
    HAIR_SWATCHES, SHORTS_SWATCHES, SKIN_SWATCHES,
};
use crate::world::terrain::{road_surface_point_y, road_surface_y_at_xz, terrain_offset_y};
use crate::world::{BiomeId, RouteSpline};

pub const MAX_CYCLIST_BONES: usize = 16;

/// Bike-local (glTF: +X right, +Y up, -Z forward) origin of the `bike_computer.glb` out-front
/// mount: the stem faceplate just ahead of the handlebar clamp on `bike_frame.glb`.
pub const BIKE_COMPUTER_MOUNT: Vec3 = Vec3::new(0.0, 0.865, -0.365);

/// Corners of the head unit's display face in `bike_computer.glb` model space, ordered
/// top-left, top-right, bottom-right, bottom-left as seen by the rider (top = far edge).
/// Used to project the egui power / heart-rate readout onto the 3D screen.
pub const BIKE_COMPUTER_SCREEN_CORNERS: [Vec3; 4] = [
    Vec3::new(-0.020, 0.0413, -0.1117),
    Vec3::new(0.020, 0.0413, -0.1117),
    Vec3::new(0.020, 0.0282, -0.0593),
    Vec3::new(-0.020, 0.0282, -0.0593),
];

#[derive(Debug, Clone)]
pub struct RiderProfile {
    pub name: &'static str,
    pub level: u32,
    pub w_per_kg: f32,
    pub jersey_primary: [f32; 4],
    pub jersey_secondary: [f32; 4],
    pub jersey_accent: [f32; 4],
    pub helmet_color: [f32; 4],
    pub helmet_accent: [f32; 4],
    pub frame_color: [f32; 4],
    pub has_backpack: bool,
    pub avatar_skin: [u8; 3],
    pub avatar_hair: [u8; 3],
    pub avatar_shirt: [u8; 3],
    pub is_player: bool,
    pub body_type: BodyType,
    pub body_build: f32,
    pub frame_style: BikeFrameStyle,
    pub wheel_style: WheelStyle,
    pub jersey_design: JerseyDesign,
    pub headgear_style: HeadgearStyle,
    pub shorts_color: [f32; 4],
    pub skin_color: [f32; 4],
    pub hair_color: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct AiRider {
    pub profile: RiderProfile,
    pub distance_m: f32,
    pub lateral_m: f32,
    pub base_lateral_m: f32,
    pub speed_mps: f32,
    /// `+1.0` = riding in the same direction as the player (right side of road);
    /// `-1.0` = riding in the opposite direction / oncoming (left side of road).
    pub direction: f32,
    /// `0` for solo cyclists; `1..=N` for members of a cohesive cycling group.
    pub group_id: u32,
    /// Longitudinal offset within a cycling group (`0.0` for solo riders or group leader).
    pub group_offset_m: f32,
    pub crank_angle_rad: f32,
    pub wheel_angle_rad: f32,
    pub lean_angle_rad: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RiderPoseMode {
    Pedaling,
    MenuStopped,
    GearPreview(f32),
}

#[derive(Debug, Clone)]
pub struct RiderPartDraw {
    pub model: ModelId,
    pub transform: Mat4,
    pub jersey_primary: [f32; 4],
    pub jersey_secondary: [f32; 4],
    pub jersey_accent: [f32; 4],
    pub jersey_design: JerseyDesign,
    pub helmet_color: [f32; 4],
    pub helmet_accent: [f32; 4],
    pub frame_color: [f32; 4],
    pub shorts_color: Option<[f32; 4]>,
    pub skin_color: Option<[f32; 4]>,
    pub hair_color: Option<[f32; 4]>,
    pub shoe_main_color: Option<[f32; 4]>,
    pub shoe_accent_color: Option<[f32; 4]>,
    pub hide_helmet: bool,
    pub object_id: u32,
    pub skin_pose_r: [f32; 4],
    pub skin_pose_l: [f32; 4],
    pub bone_matrices: Option<[Mat4; MAX_CYCLIST_BONES]>,
}

pub fn default_player_profile() -> RiderProfile {
    let skin = SKIN_SWATCHES[1].rgba;
    let hair = HAIR_SWATCHES[2].rgba;
    RiderProfile {
        name: "S. Miller",
        level: 12,
        w_per_kg: 2.8,
        jersey_primary: [0.310, 0.530, 0.730, 1.0],   // muted steel blue (turnaround sheet)
        jersey_secondary: [0.770, 0.310, 0.290, 1.0], // dusty crimson red panels & yoke
        jersey_accent: [0.910, 0.750, 0.310, 1.0],    // warm ochre yellow outer-sleeve patch & chest badge
        helmet_color: [0.430, 0.460, 0.500, 1.0],     // matte slate-grey aero road shell
        helmet_accent: [0.780, 0.310, 0.290, 1.0],    // dusty crimson aero rib stripes
        frame_color: [0.463, 0.525, 0.588, 1.0],      // classic slate-blue road frame
        has_backpack: false,
        avatar_skin: rgba_to_rgb_u8(skin),
        avatar_hair: rgba_to_rgb_u8(hair),
        avatar_shirt: [79, 135, 186],
        is_player: true,
        body_type: BodyType::Male,
        body_build: 0.0,
        frame_style: BikeFrameStyle::ClassicRoad,
        wheel_style: WheelStyle::ClassicSpoked,
        jersey_design: JerseyDesign::ClassicPanel,
        headgear_style: HeadgearStyle::AeroHelmet,
        shorts_color: SHORTS_SWATCHES[0].rgba,
        skin_color: skin,
        hair_color: hair,
    }
}

pub fn spawn_ai_peloton(start_dist_m: f32, route_len_m: f32) -> Vec<AiRider> {
    // Mix of solo cyclists and cohesive cycling groups (some riding the player's direction on the right side
    // of the road, some riding the opposite direction on the left side of the road), spaced around the loop
    // so the player meets ~2 solo cyclists or cycling groups per minute!
    // Tuple: (name, dist_offset_m, base_lateral_m, w_per_kg, direction, group_id, group_offset_m,
    //         jersey_primary, jersey_secondary, helmet_color, frame_color, skin, hair, shirt)
    #[allow(clippy::type_complexity)]
    let specs: &[(
        &str,
        f32,
        f32,
        f32,
        f32,
        u32,
        f32,
        [f32; 4],
        [f32; 4],
        [f32; 4],
        [f32; 4],
        [u8; 3],
        [u8; 3],
        [u8; 3],
    )] = &[
        // 1. Opening Solo Cyclist ahead in the right lane (same direction, +14m ahead)
        (
            "H. Dupont",
            14.5,
            1.42,
            2.45,
            1.0,
            0,
            0.0,
            [0.34, 0.68, 0.65, 1.0],
            [0.26, 0.54, 0.54, 1.0],
            [0.95, 0.95, 0.93, 1.0],
            [0.38, 0.56, 0.62, 1.0],
            [224, 178, 152],
            [110, 74, 56],
            [92, 164, 155],
        ),
        // 2. Opening Oncoming Solo Cyclist in the left lane (opposite direction, +29m ahead riding toward player!)
        (
            "O. Hansen",
            29.0,
            -1.25,
            2.65,
            -1.0,
            0,
            0.0,
            [0.10, 0.24, 0.22, 1.0],
            [0.24, 0.58, 0.48, 1.0],
            [0.18, 0.20, 0.23, 1.0],
            [0.26, 0.32, 0.38, 1.0],
            [218, 174, 146],
            [198, 118, 72],
            [58, 118, 108],
        ),
        // 3. Oncoming Cycling Group #1 (3-rider paceline/echelon in the left lane, ~360m ahead -> met after ~26s)
        (
            "A. Lsmith",
            360.0,
            -1.08,
            2.70,
            -1.0,
            1,
            0.0,
            [0.22, 0.28, 0.54, 1.0],
            [0.76, 0.24, 0.28, 1.0],
            [0.22, 0.24, 0.28, 1.0],
            [0.45, 0.35, 0.32, 1.0],
            [164, 122, 98],
            [48, 40, 38],
            [56, 72, 138],
        ),
        (
            "M.Silva",
            362.5,
            -1.72,
            2.70,
            -1.0,
            1,
            2.5,
            [0.22, 0.28, 0.54, 1.0],
            [0.86, 0.74, 0.24, 1.0],
            [0.92, 0.90, 0.86, 1.0],
            [0.32, 0.38, 0.46, 1.0],
            [212, 168, 140],
            [148, 116, 84],
            [56, 72, 138],
        ),
        (
            "C. Rossi",
            365.0,
            -1.22,
            2.70,
            -1.0,
            1,
            5.0,
            [0.25, 0.32, 0.58, 1.0],
            [0.76, 0.24, 0.28, 1.0],
            [0.22, 0.24, 0.28, 1.0],
            [0.40, 0.42, 0.45, 1.0],
            [220, 174, 148],
            [64, 48, 40],
            [62, 80, 148],
        ),
        // 4. Same-Direction Solo Climber/Cruiser in the right lane (+75m ahead, slower 2.05 W/kg so player catches them in ~50s)
        (
            "M. Dupont",
            75.0,
            1.52,
            2.05,
            1.0,
            0,
            0.0,
            [0.34, 0.44, 0.62, 1.0],
            [0.54, 0.66, 0.80, 1.0],
            [0.26, 0.28, 0.32, 1.0],
            [0.28, 0.36, 0.48, 1.0],
            [222, 178, 154],
            [78, 54, 46],
            [88, 112, 158],
        ),
        // 5. Oncoming Solo Sprinter in the left lane (~760m ahead -> met after ~55s)
        (
            "L. Moreau",
            760.0,
            -1.28,
            2.85,
            -1.0,
            0,
            0.0,
            [0.16, 0.46, 0.34, 1.0],
            [0.88, 0.72, 0.26, 1.0],
            [0.84, 0.84, 0.82, 1.0],
            [0.52, 0.36, 0.28, 1.0],
            [208, 160, 132],
            [58, 44, 40],
            [42, 118, 86],
        ),
        // 6. Same-Direction Cycling Group #2 (3-rider group on the right side, +160m ahead at 2.15 W/kg)
        (
            "E. Vance",
            160.0,
            0.95,
            2.15,
            1.0,
            2,
            0.0,
            [0.78, 0.32, 0.24, 1.0],
            [0.94, 0.82, 0.32, 1.0],
            [0.92, 0.92, 0.90, 1.0],
            [0.30, 0.32, 0.35, 1.0],
            [226, 180, 150],
            [92, 64, 48],
            [198, 82, 62],
        ),
        (
            "K. Lind",
            157.6,
            1.58,
            2.15,
            1.0,
            2,
            -2.4,
            [0.78, 0.32, 0.24, 1.0],
            [0.94, 0.82, 0.32, 1.0],
            [0.24, 0.26, 0.30, 1.0],
            [0.36, 0.38, 0.42, 1.0],
            [230, 188, 160],
            [210, 168, 96],
            [198, 82, 62],
        ),
        (
            "P. Gomez",
            155.2,
            1.18,
            2.15,
            1.0,
            2,
            -4.8,
            [0.78, 0.32, 0.24, 1.0],
            [0.22, 0.26, 0.34, 1.0],
            [0.92, 0.92, 0.90, 1.0],
            [0.28, 0.30, 0.34, 1.0],
            [196, 152, 122],
            [44, 36, 32],
            [198, 82, 62],
        ),
        // 7. Oncoming Cycling Group #3 (4-rider 2x2 peloton in the left lane, ~1180m ahead -> met after ~85s)
        (
            "R. Weber",
            1180.0,
            -1.05,
            2.60,
            -1.0,
            3,
            0.0,
            [0.36, 0.52, 0.32, 1.0],
            [0.62, 0.72, 0.44, 1.0],
            [0.85, 0.83, 0.78, 1.0],
            [0.32, 0.40, 0.36, 1.0],
            [212, 168, 140],
            [148, 116, 84],
            [116, 134, 92],
        ),
        (
            "T. Novak",
            1180.4,
            -1.72,
            2.60,
            -1.0,
            3,
            0.4,
            [0.36, 0.52, 0.32, 1.0],
            [0.62, 0.72, 0.44, 1.0],
            [0.24, 0.28, 0.26, 1.0],
            [0.34, 0.42, 0.38, 1.0],
            [218, 174, 148],
            [72, 56, 44],
            [116, 134, 92],
        ),
        (
            "D. Costa",
            1183.0,
            -1.10,
            2.60,
            -1.0,
            3,
            3.0,
            [0.36, 0.52, 0.32, 1.0],
            [0.88, 0.78, 0.32, 1.0],
            [0.85, 0.83, 0.78, 1.0],
            [0.30, 0.38, 0.34, 1.0],
            [188, 144, 116],
            [38, 32, 28],
            [116, 134, 92],
        ),
        (
            "J. Borel",
            1183.4,
            -1.76,
            2.60,
            -1.0,
            3,
            3.4,
            [0.36, 0.52, 0.32, 1.0],
            [0.62, 0.72, 0.44, 1.0],
            [0.24, 0.28, 0.26, 1.0],
            [0.32, 0.40, 0.36, 1.0],
            [224, 180, 152],
            [120, 86, 60],
            [116, 134, 92],
        ),
    ];
    specs
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let body_type = if i % 2 == 0 {
                BodyType::Male
            } else {
                BodyType::Female
            };
            let frame_style = BikeFrameStyle::ALL[i % BikeFrameStyle::ALL.len()];
            let wheel_style = WheelStyle::ALL[i % WheelStyle::ALL.len()];
            let jersey_design = JerseyDesign::ALL[i % JerseyDesign::ALL.len()];
            let headgear_style = match i % 4 {
                0 => HeadgearStyle::AeroHelmet,
                1 => HeadgearStyle::ClassicHelmet,
                2 => HeadgearStyle::CyclingCap,
                _ => HeadgearStyle::AeroHelmet,
            };
            let skin_color = [
                s.11[0] as f32 / 255.0,
                s.11[1] as f32 / 255.0,
                s.11[2] as f32 / 255.0,
                1.0,
            ];
            let hair_color = [
                s.12[0] as f32 / 255.0,
                s.12[1] as f32 / 255.0,
                s.12[2] as f32 / 255.0,
                1.0,
            ];
            let shorts_color = SHORTS_SWATCHES[i % 2].rgba;
            AiRider {
                profile: RiderProfile {
                    name: s.0,
                    level: 10 + (i as u32 % 9),
                    w_per_kg: s.3,
                    jersey_primary: s.7,
                    jersey_secondary: s.8,
                    jersey_accent: s.8,
                    helmet_color: s.9,
                    helmet_accent: s.8,
                    frame_color: s.10,
                    has_backpack: false,
                    avatar_skin: s.11,
                    avatar_hair: s.12,
                    avatar_shirt: s.13,
                    is_player: false,
                    body_type,
                    body_build: 0.0,
                    frame_style,
                    wheel_style,
                    jersey_design,
                    headgear_style,
                    shorts_color,
                    skin_color,
                    hair_color,
                },
                distance_m: (start_dist_m + s.1).rem_euclid(route_len_m),
                lateral_m: s.2,
                base_lateral_m: s.2,
                speed_mps: (24.0 / 3.6) * (s.3 / 2.55),
                direction: s.4,
                group_id: s.5,
                group_offset_m: s.6,
                crank_angle_rad: -1.1 + (i as f32) * 1.45,
                wheel_angle_rad: (i as f32) * 0.7,
                lean_angle_rad: 0.0,
            }
        })
        .collect()
}

pub fn step_ai_peloton(
    dt: f32,
    spline: &RouteSpline,
    player_dist_m: f32,
    player_lat_m: f32,
    riders: &mut [AiRider],
) {
    let dt = dt.clamp(0.0, 0.1);
    let total = spline.total_length_m;

    // First compute leader distance & speed for each cycling group (group_id > 0) so groups stay tightly together
    let mut group_leaders: [(f32, f32, bool); 8] = [(0.0, 0.0, false); 8];

    for (idx, r) in riders.iter_mut().enumerate() {
        let dir = if r.direction >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        let s = spline.sample(r.distance_m);
        // Signed grade along the rider's actual travel direction (uphill for oncoming riders is -s.grade_pct!)
        let signed_grade = s.grade_pct * dir;
        let grade_factor = (1.0 - signed_grade * 0.045).clamp(0.45, 1.55);
        let target_v = (24.2 / 3.6) * (r.profile.w_per_kg / 2.55) * grade_factor;
        r.speed_mps += (target_v - r.speed_mps) * (dt * 1.8).min(1.0);
        let ds = r.speed_mps * dt;

        if r.group_id > 0 && (r.group_id as usize) < group_leaders.len() {
            let gid = r.group_id as usize;
            if !group_leaders[gid].2 {
                r.distance_m = (r.distance_m + dir * ds).rem_euclid(total);
                group_leaders[gid] = (r.distance_m, r.speed_mps, true);
            } else {
                // Group follower stays locked in formation relative to the group leader
                let (lead_d, lead_v, _) = group_leaders[gid];
                r.speed_mps = lead_v;
                r.distance_m = (lead_d + r.group_offset_m).rem_euclid(total);
            }
        } else {
            r.distance_m = (r.distance_m + dir * ds).rem_euclid(total);
        }

        // Smooth lateral passing avoidance when a same-direction rider passes near the player on the right side
        let mut target_lat = r.base_lateral_m;
        if dir > 0.0 {
            let mut d_rel = (r.distance_m - player_dist_m).rem_euclid(total);
            if d_rel > 0.5 * total {
                d_rel -= total;
            }
            if d_rel.abs() < 7.5 && (r.base_lateral_m - player_lat_m).abs() < 0.55 {
                // Shift slightly left (toward inner right lane, still > 0.35m on the right side) while overtaking/being overtaken
                target_lat = (player_lat_m - 0.62).max(0.35);
            }
        }
        r.lateral_m += (target_lat - r.lateral_m) * (dt * 3.5).min(1.0);

        r.wheel_angle_rad = (r.wheel_angle_rad + ds / 0.34).rem_euclid(std::f32::consts::TAU);
        let cad_rpm = (82.0 + ((idx % 5) as f32 * 2.5) - signed_grade * 1.2).clamp(55.0, 112.0);
        r.crank_angle_rad =
            (r.crank_angle_rad + (cad_rpm / 60.0) * std::f32::consts::TAU * dt).rem_euclid(std::f32::consts::TAU);
        let signed_curv = s.curvature * dir;
        let target_lean = (r.speed_mps * r.speed_mps * signed_curv / 9.81)
            .atan()
            .clamp(-0.30, 0.30)
            * 0.65;
        r.lean_angle_rad += (target_lean - r.lean_angle_rad) * (dt * 5.0).min(1.0);
    }
}

/// Packs a 2-bit-per-bone body-build thickness tier mask (for up to 16 cyclist bones)
/// dynamically from `cyclist_skeleton` so the GPU skinning shader knows which bones expand
/// with `body_build` and which stay fixed at 0mm (hands on brake hoods, feet on pedals, head for helmets):
/// - Tier 0 (`0b00`, fixed 0mm): `Head`, `Hand_R`, `Hand_L`, `Foot_R`, `Foot_L`
/// - Tier 1 (`0b01`, subtle):    `Neck`, `Forearm_R`, `Forearm_L`, `Calf_R`, `Calf_L`
/// - Tier 2 (`0b10`, medium):    `UpperArm_R`, `UpperArm_L`, `Thigh_R`, `Thigh_L`
/// - Tier 3 (`0b11`, full):      `Pelvis`, `Spine`
pub fn pack_cyclist_bone_tier_mask(cyclist_skeleton: Option<&SkeletonInfo>) -> u32 {
    let tier_for_name = |name: &str| -> u32 {
        match name {
            "Pelvis" | "Spine" => 3,
            "UpperArm_R" | "UpperArm_L" | "Thigh_R" | "Thigh_L" => 2,
            "Neck" | "Forearm_R" | "Forearm_L" | "Calf_R" | "Calf_L" => 1,
            _ => 0, // Head, Hand_R, Hand_L, Foot_R, Foot_L
        }
    };
    let mut mask = 0u32;
    if let Some(skel) = cyclist_skeleton {
        for (idx, name) in skel.bone_names.iter().enumerate().take(MAX_CYCLIST_BONES) {
            let tier = tier_for_name(name) & 0b11;
            mask |= tier << (idx * 2);
        }
    } else {
        let fallback_names: [&str; MAX_CYCLIST_BONES] = [
            "Pelvis",
            "Spine",
            "Neck",
            "Head",
            "UpperArm_L",
            "Forearm_L",
            "Hand_L",
            "UpperArm_R",
            "Forearm_R",
            "Hand_R",
            "Thigh_L",
            "Calf_L",
            "Foot_L",
            "Thigh_R",
            "Calf_R",
            "Foot_R",
        ];
        for (idx, name) in fallback_names.iter().enumerate() {
            let tier = tier_for_name(name) & 0b11;
            mask |= tier << (idx * 2);
        }
    }
    mask
}

const REAR_WHEEL_Z: f32 = 0.475;
const FRONT_WHEEL_Z: f32 = -0.465;
const WHEELBASE_M: f32 = REAR_WHEEL_Z - FRONT_WHEEL_Z;
const WHEEL_HUB_Y: f32 = 0.333;
/// Small vertical clearance (1.2 mm) above the exact road triangle so tire treads never
/// clip on curves, crown creases, or hills while remaining sub-pixel flush on the road.
const WHEEL_GROUND_MARGIN_M: f32 = 0.0012;

/// Returns `(outer_radius_m, tread_shoulder_half_width_m)` matching the exact Blender `.glb`
/// vertex bounds of each wheel model.
fn wheel_tire_geometry(style: WheelStyle) -> (f32, f32) {
    match style {
        WheelStyle::ClassicSpoked => (0.33947, 0.0046),
        WheelStyle::DeepAero => (0.33950, 0.0033),
        WheelStyle::TriSpoke => (0.33950, 0.0033),
        WheelStyle::GravelKnobby => (0.33957, 0.0050),
    }
}

/// Builds posed 3D draw parts for one cyclist (frame, 2 spinning wheels, spinning crank, torso, head/headgear, optional backpack, 2-bone IK thighs & calves).
/// Note on glTF Y-up coordinate mapping from Blender (+Y forward, +Z up, +X right):
/// In glTF / wgpu space: forward = -Z, up = +Y, right = +X!
/// So a Blender point `(x, y, z)` becomes `(x, z, -y)` in local rider space.
#[allow(clippy::too_many_arguments)]
pub fn build_rider_draw_parts(
    biome: BiomeId,
    spline: &RouteSpline,
    distance_m: f32,
    lateral_m: f32,
    direction: f32,
    wheel_angle_rad: f32,
    crank_angle_rad: f32,
    lean_angle_rad: f32,
    time_s: f32,
    pose_mode: RiderPoseMode,
    profile: &RiderProfile,
    base_object_id: u32,
    cyclist_skeleton: Option<&SkeletonInfo>,
    out: &mut Vec<RiderPartDraw>,
) {
    let s = spline.sample(distance_m);

    // Rider basis: local +X = right, local +Y = up, local -Z = forward tangent
    let z_back = (-s.tangent).normalize_or_zero();
    let x_right = s.up.cross(z_back).normalize_or_zero();
    let y_up = z_back.cross(x_right).normalize_or_zero();

    let dir_yaw = if direction < 0.0 {
        std::f32::consts::PI
    } else {
        0.0_f32
    };
    let (yaw_rot, eff_lean_rad, eff_wheel_rad, eff_crank_rad) = match pose_mode {
        RiderPoseMode::Pedaling => (dir_yaw, lean_angle_rad, wheel_angle_rad, crank_angle_rad),
        RiderPoseMode::MenuStopped => (
            // Rotate rider ~138 deg so front wheel points toward bottom-right and right drivetrain side faces the camera
            -2.40_f32,
            -0.085_f32,
            0.0_f32,
            // Negative crank angle puts the right pedal at the top-forward position (knee bent high)
            // while the left leg extends straight down to touch the pavement!
            -1.08_f32,
        ),
        RiderPoseMode::GearPreview(preview_yaw_offset) => (
            -2.40_f32 + preview_yaw_offset,
            -0.085_f32,
            0.0_f32,
            -1.08_f32,
        ),
    };

    // Unpitched yawed orientation aligned to the road spline frame.
    let unpitched = Mat4::from_cols(
        x_right.extend(0.0),
        y_up.extend(0.0),
        z_back.extend(0.0),
        glam::Vec4::W,
    ) * Mat4::from_rotation_y(yaw_rot);
    let uy = unpitched.y_axis.truncate();
    let uz = unpitched.z_axis.truncate();

    // Evaluate the exact road triangle mesh Y directly beneath both tire contact points
    // (accounting for road crown, ring-chord interpolation, and yaw rotation across the crown).
    let center_base = s.pos + s.right * lateral_m;
    let rear_pos_est = center_base + uz * REAR_WHEEL_Z;
    let front_pos_est = center_base + uz * FRONT_WHEEL_Z;
    let d_rear = distance_m - REAR_WHEEL_Z * yaw_rot.cos();
    let lat_rear = lateral_m + REAR_WHEEL_Z * yaw_rot.sin();
    let d_front = distance_m - FRONT_WHEEL_Z * yaw_rot.cos();
    let lat_front = lateral_m + FRONT_WHEEL_Z * yaw_rot.sin();

    let y_rear = road_surface_y_at_xz(biome, spline, d_rear, rear_pos_est.x, rear_pos_est.z)
        .unwrap_or_else(|| road_surface_point_y(biome, spline, d_rear, lat_rear));
    let y_front = road_surface_y_at_xz(biome, spline, d_front, front_pos_est.x, front_pos_est.z)
        .unwrap_or_else(|| road_surface_point_y(biome, spline, d_front, lat_front));

    // Exact pitch adjustment so the line connecting local (0, 0, REAR_WHEEL_Z) and
    // (0, 0, FRONT_WHEEL_Z) matches (y_front - y_rear) over WHEELBASE_M.
    let slope_target = (y_front - y_rear) / WHEELBASE_M;
    let r_yz = uy.y.hypot(uz.y).max(1e-5);
    let pitch_delta = (slope_target / r_yz).clamp(-0.95, 0.95).asin() + uz.y.atan2(uy.y);

    let rot_basis = unpitched
        * Mat4::from_rotation_x(pitch_delta)
        * Mat4::from_rotation_z(-eff_lean_rad);

    // Exact wheel tire bottom clearance above the sloped road line connecting rear and front
    // contact points. For any point `p`, `(p - P_rear).dot(v_sagittal)` is its exact vertical
    // height `p.y - y_road_sagittal(p.xz)` above the sloped road plane along the bike's heading,
    // because `v_sagittal.dot(bz) == 0` and `v_sagittal.y == 1.0`.
    let (wheel_r_out, wheel_shoulder_w) = wheel_tire_geometry(profile.wheel_style);
    let bz = rot_basis.z_axis.truncate();
    let bz_horiz = Vec3::new(bz.x, 0.0, bz.z);
    let bz_horiz_len = bz_horiz.length().max(1e-5);
    let v_sagittal = Vec3::Y - (bz_horiz / bz_horiz_len) * (bz.y / bz_horiz_len);
    let v_len_sq = v_sagittal.length_squared();
    let axle_proj = rot_basis.x_axis.truncate().dot(v_sagittal);
    let wheel_reach_along_v = wheel_r_out * (v_len_sq - axle_proj * axle_proj).max(0.0).sqrt()
        + wheel_shoulder_w * axle_proj.abs();
    let hub_along_v = rot_basis.y_axis.truncate().dot(v_sagittal) * WHEEL_HUB_Y;
    let ground_y_at_origin = y_rear - bz.y * REAR_WHEEL_Z;
    let tire_lift_y = wheel_reach_along_v - hub_along_v + WHEEL_GROUND_MARGIN_M;
    let world_pos = Vec3::new(center_base.x, ground_y_at_origin + tire_lift_y, center_base.z);

    let basis = Mat4::from_translation(world_pos) * rot_basis;

    let push_rigged = |out: &mut Vec<RiderPartDraw>,
                       model: ModelId,
                       local: Mat4,
                       id_off: u32,
                       hide_helmet: bool,
                       skin_pose_r: [f32; 4],
                       skin_pose_l: [f32; 4],
                       bone_matrices: Option<[Mat4; MAX_CYCLIST_BONES]>| {
        out.push(RiderPartDraw {
            model,
            transform: basis * local,
            jersey_primary: profile.jersey_primary,
            jersey_secondary: profile.jersey_secondary,
            jersey_accent: profile.jersey_accent,
            jersey_design: profile.jersey_design,
            helmet_color: profile.helmet_color,
            helmet_accent: profile.helmet_accent,
            frame_color: profile.frame_color,
            shorts_color: Some(profile.shorts_color),
            skin_color: Some(profile.skin_color),
            hair_color: Some(profile.hair_color),
            shoe_main_color: None,
            shoe_accent_color: None,
            hide_helmet,
            object_id: base_object_id + id_off,
            skin_pose_r,
            skin_pose_l,
            bone_matrices,
        });
    };
    let push_skinned = |out: &mut Vec<RiderPartDraw>,
                        model: ModelId,
                        local: Mat4,
                        id_off: u32,
                        skin_pose_r: [f32; 4],
                        skin_pose_l: [f32; 4]| {
        push_rigged(out, model, local, id_off, false, skin_pose_r, skin_pose_l, None);
    };
    let push = |out: &mut Vec<RiderPartDraw>, model: ModelId, local: Mat4, id_off: u32| {
        push_skinned(out, model, local, id_off, [0.0; 4], [0.0; 4]);
    };

    // Frame & Crank share object_id base
    let frame_model = match profile.frame_style {
        BikeFrameStyle::ClassicRoad => ModelId::BikeFrame,
        BikeFrameStyle::AeroCarbon => ModelId::BikeFrameAero,
        BikeFrameStyle::GravelAdventure => ModelId::BikeFrameGravel,
        BikeFrameStyle::VintageSteel => ModelId::BikeFrameVintage,
    };
    push(out, frame_model, Mat4::IDENTITY, 0);

    // Wheels share distinct id +1 (slight pneumatic tire contact-patch compression at y=0.333 anchors tire shadow flush!)
    let wheel_model = match profile.wheel_style {
        WheelStyle::ClassicSpoked => ModelId::BikeWheel,
        WheelStyle::DeepAero => ModelId::BikeWheelAero,
        WheelStyle::TriSpoke => ModelId::BikeWheelTriSpoke,
        WheelStyle::GravelKnobby => ModelId::BikeWheelGravel,
    };
    let wheel_rot = Mat4::from_rotation_x(-eff_wheel_rad);
    push(
        out,
        wheel_model,
        Mat4::from_translation(Vec3::new(0.0, WHEEL_HUB_Y, REAR_WHEEL_Z)) * wheel_rot,
        1,
    );
    push(
        out,
        wheel_model,
        Mat4::from_translation(Vec3::new(0.0, WHEEL_HUB_Y, FRONT_WHEEL_Z)) * wheel_rot,
        1,
    );

    // Bottom bracket: Blender (0, -0.070, 0.275) -> wgpu (0, 0.275, 0.070)
    let crank_rot = Mat4::from_rotation_x(-eff_crank_rad);
    push(out, ModelId::BikeCrank, Mat4::from_translation(Vec3::new(0.0, 0.275, 0.070)) * crank_rot, 0);

    // GPS head unit on the out-front stem mount (shares the frame's object_id so no ink line splits them)
    push(out, ModelId::BikeComputer, Mat4::from_translation(BIKE_COMPUTER_MOUNT), 0);
    // Down-tube bottle + cage (modelled in bike space, so no extra offset)
    push(out, ModelId::BikeBottleCage, Mat4::IDENTITY, 0);

    // Solve 2-bone analytical leg IK for RiderArmature skinning (l1 = 0.430 thigh, l2 = 0.405 knee-to-low-cut-ankle)
    let hip_y = match pose_mode {
        RiderPoseMode::Pedaling => 0.965_f32,
        RiderPoseMode::MenuStopped | RiderPoseMode::GearPreview(_) => 0.885_f32,
    };
    let hip_center = Vec3::new(0.0, hip_y, 0.235);
    let l1 = 0.430_f32;
    let l2 = 0.405_f32;
    let solve_ik_target = |hip: Vec3, ankle: Vec3, foot_ang: f32| -> [f32; 3] {
        let d_vec = ankle - hip;
        let d = d_vec.length().clamp(0.12, l1 + l2 - 0.002);
        let base_ang = (-d_vec.z).atan2(-d_vec.y);
        let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
        let thigh_ang = base_ang + cos_a.acos();
        let knee = hip + Vec3::new(0.0, -l1 * thigh_ang.cos(), -l1 * thigh_ang.sin());
        let calf_vec = ankle - knee;
        let calf_ang = (-calf_vec.z).atan2(-calf_vec.y);
        [thigh_ang, calf_ang, foot_ang]
    };
    let solve_leg_angles = |side: f32, theta_off: f32| -> [f32; 3] {
        let th = eff_crank_rad + theta_off;
        let hip = Vec3::new(side * 0.105, hip_y, 0.235);
        let pedal = Vec3::new(
            side * 0.118,
            0.275 - 0.165 * th.sin(),
            0.070 - 0.165 * th.cos(),
        );
        // Biomechanical cycling ankling:
        // Remember in skinning.wgsl rot_x_vec, positive foot_ang pitches the TOE UP (dorsiflexion) and
        // negative foot_ang pitches the TOE DOWN (plantarflexion). The interior shin-to-foot angle is
        // (90 deg + calf_ang - foot_ang). When the leg is UP (top of stroke), calf_ang is strongly negative
        // (~-45..-55 deg), so foot_ang MUST stay negative (toes dipped down) and strictly bounded by
        // `foot_ang <= calf_ang + 0.38` so the interior ankle angle never collapses narrower than ~68 degrees!
        let base_foot_ang = -0.16 + 0.10 * th.sin() - 0.06 * th.cos();
        let ankle_for_pitch = |f_ang: f32| -> Vec3 {
            let (sf, cf) = f_ang.sin_cos();
            let ball_from_ankle = Vec3::new(
                0.0,
                -0.073 * cf - (-0.085) * sf,
                -0.073 * sf + (-0.085) * cf,
            );
            pedal + Vec3::new(0.0, 0.018, 0.0) - ball_from_ankle
        };
        // 2-pass fixed-point solve so foot_ang respects anatomical shin-to-foot dorsiflexion limit
        let pass1 = solve_ik_target(hip, ankle_for_pitch(base_foot_ang), base_foot_ang);
        let calf_ang_est = pass1[1];
        let clamped_foot_ang = base_foot_ang
            .min(calf_ang_est + 0.36) // keeps shin-to-foot interior angle >= 69 deg even at top-dead-center!
            .max(calf_ang_est - 0.65)
            .clamp(-0.56, 0.05);
        solve_ik_target(hip, ankle_for_pitch(clamped_foot_ang), clamped_foot_ang)
    };
    let ang_r = solve_leg_angles(1.0, 0.0);
    let ang_l = match pose_mode {
        RiderPoseMode::Pedaling => solve_leg_angles(-1.0, std::f32::consts::PI),
        RiderPoseMode::MenuStopped | RiderPoseMode::GearPreview(_) => {
            // Left leg extended straight down past the bottom bracket with shoe planted flat on the ground!
            // Raised slightly (+5 mm over upright sole offset) to compensate for the leftwards lean (-0.085 rad)
            // so the outer sole edge rests flush on the road without clipping.
            let hip_l = Vec3::new(-0.105, hip_y, 0.235);
            let ground_ankle_l = Vec3::new(-0.105, 0.078, 0.205);
            solve_ik_target(hip_l, ground_ankle_l, 0.0)
        }
    };

    // Continuous pedaling + idle breathing/sway animation phase for torso, shoulders, elbows, and neck/head!
    let rider_seed = (base_object_id as f32) * 0.37;
    let anim_phase = match pose_mode {
        RiderPoseMode::Pedaling => eff_crank_rad + time_s * 1.8 + rider_seed,
        RiderPoseMode::MenuStopped | RiderPoseMode::GearPreview(_) => time_s * 1.15 + rider_seed,
    };
    let motion_scale = match pose_mode {
        RiderPoseMode::Pedaling => 1.0_f32,
        RiderPoseMode::MenuStopped => 0.45_f32,
        RiderPoseMode::GearPreview(_) => 0.20_f32,
    };

    // Compute 16-bone hierarchical skeletal skinning matrices for the SINGLE unified rigged cyclist mesh
    // (head, chin, hair, helmet, neck, torso, bridged arms, sculpted wrists, hands, pelvis, legs, socks & shoes!)
    let head_yaw   = (0.055 * (time_s * 0.85 + rider_seed).sin() + 0.024 * anim_phase.cos() - eff_lean_rad * 0.30) * motion_scale;
    let head_pitch = (0.030 * (anim_phase * 2.0).cos() + 0.018 * (time_s * 1.5 + rider_seed).sin()) * motion_scale;
    let head_roll  = (-0.034 * anim_phase.sin() + 0.014 * (time_s * 1.2 + rider_seed).cos()) * motion_scale;
    let spine_sway = 0.022 * anim_phase.sin() * motion_scale;
    let spine_breath = 0.012 * (anim_phase * 2.0).sin() * motion_scale;

    let pivot_rot = |pivot: Vec3, rot: Mat4| -> Mat4 {
        Mat4::from_translation(pivot) * rot * Mat4::from_translation(-pivot)
    };

    let mut bone_mats = [Mat4::IDENTITY; MAX_CYCLIST_BONES];
    let get_bind = |name: &str, fallback: Vec3| -> (Option<usize>, Vec3) {
        if let Some(skel) = cyclist_skeleton {
            if let Some(i) = skel.bone_index(name) {
                let p = skel.bind_positions.get(i).copied().unwrap_or(fallback);
                return (Some(i), p);
            }
        }
        (None, fallback)
    };
    let set_bone = |mats: &mut [Mat4; MAX_CYCLIST_BONES], idx: Option<usize>, m: Mat4| {
        if let Some(i) = idx {
            if i < MAX_CYCLIST_BONES {
                mats[i] = m;
            }
        }
    };

    let (i_pelvis, _)      = get_bind("Pelvis",     Vec3::ZERO);
    let (i_spine, p_spine) = get_bind("Spine",      Vec3::new(0.0, 0.105, -0.030));
    let (i_neck,  p_neck)  = get_bind("Neck",       Vec3::new(0.0, 0.428, -0.228));
    let (i_head,  p_head)  = get_bind("Head",       Vec3::new(0.0, 0.514, -0.252));
    let (i_th_r,  p_th_r)  = get_bind("Thigh_R",    Vec3::new( 0.102,  0.000,  0.000));
    let (i_ca_r,  p_ca_r)  = get_bind("Calf_R",     Vec3::new( 0.102, -0.2673, -0.3368));
    let (i_fo_r,  p_fo_r)  = get_bind("Foot_R",     Vec3::new( 0.124, -0.6477, -0.1979));
    let (i_th_l,  p_th_l)  = get_bind("Thigh_L",    Vec3::new(-0.102,  0.000,  0.000));
    let (i_ca_l,  p_ca_l)  = get_bind("Calf_L",     Vec3::new(-0.102, -0.2673, -0.3368));
    let (i_fo_l,  p_fo_l)  = get_bind("Foot_L",     Vec3::new(-0.124, -0.6477, -0.1979));
    let (i_ua_r,  p_ua_r)  = get_bind("UpperArm_R", Vec3::new( 0.172,  0.335, -0.195));
    let (i_fa_r,  _p_fa_r) = get_bind("Forearm_R",  Vec3::new( 0.172,  0.052, -0.356));
    let (i_ha_r,  _)       = get_bind("Hand_R",     Vec3::new( 0.198, -0.062, -0.574));
    let (i_ua_l,  p_ua_l)  = get_bind("UpperArm_L", Vec3::new(-0.172,  0.335, -0.195));
    let (i_fa_l,  _p_fa_l) = get_bind("Forearm_L",  Vec3::new(-0.172,  0.052, -0.356));
    let (i_ha_l,  _)       = get_bind("Hand_L",     Vec3::new(-0.198, -0.062, -0.574));

    let m_pelvis = Mat4::IDENTITY;
    let m_spine = pivot_rot(
        p_spine,
        Mat4::from_euler(glam::EulerRot::YXZ, 0.0, spine_breath, -spine_sway),
    );
    let m_neck = m_spine
        * pivot_rot(
            p_neck,
            Mat4::from_euler(
                glam::EulerRot::YXZ,
                head_yaw * 0.42,
                head_pitch * 0.45,
                head_roll * 0.40,
            ),
        );
    let m_head = m_neck
        * pivot_rot(
            p_head,
            Mat4::from_euler(
                glam::EulerRot::YXZ,
                head_yaw * 0.58,
                head_pitch * 0.55,
                head_roll * 0.60,
            ),
        );

    // Legs: exact delta rotations from the seated Blender rest pose (REST_TH = 0.90, REST_CA = -0.35, REST_FO = 0.0)
    let d_th_r = ang_r[0] - 0.90;
    let d_ca_r = ang_r[1] - (-0.35);
    let d_fo_r = ang_r[2];
    let m_th_r = pivot_rot(p_th_r, Mat4::from_rotation_x(d_th_r));
    let m_ca_r = m_th_r * pivot_rot(p_ca_r, Mat4::from_rotation_x(d_ca_r - d_th_r));
    let m_fo_r = m_ca_r * pivot_rot(p_fo_r, Mat4::from_rotation_x(d_fo_r - d_ca_r));

    let d_th_l = ang_l[0] - 0.90;
    let d_ca_l = ang_l[1] - (-0.35);
    let d_fo_l = ang_l[2];
    let m_th_l = pivot_rot(p_th_l, Mat4::from_rotation_x(d_th_l));
    let m_ca_l = m_th_l * pivot_rot(p_ca_l, Mat4::from_rotation_x(d_ca_l - d_th_l));
    let m_fo_l = m_ca_l * pivot_rot(p_fo_l, Mat4::from_rotation_x(d_fo_l - d_ca_l));

    // Arms & Hands: shoulders follow half-spine sway, elbows pump subtly, hands stay 100% locked onto brake hoods!
    let m_ua_r = pivot_rot(
        p_ua_r,
        Mat4::from_euler(glam::EulerRot::YXZ, 0.0, spine_breath * 0.45, -spine_sway * 0.45),
    );
    let m_ua_l = pivot_rot(
        p_ua_l,
        Mat4::from_euler(glam::EulerRot::YXZ, 0.0, spine_breath * 0.45, -spine_sway * 0.45),
    );
    let m_fa_r = Mat4::from_translation(Vec3::new(
        0.005 * anim_phase.sin() * motion_scale,
        -0.004 * anim_phase.cos() * motion_scale,
        0.0,
    ));
    let m_fa_l = Mat4::from_translation(Vec3::new(
        0.005 * anim_phase.sin() * motion_scale,
        0.004 * anim_phase.cos() * motion_scale,
        0.0,
    ));

    set_bone(&mut bone_mats, i_pelvis, m_pelvis);
    set_bone(&mut bone_mats, i_spine, m_spine);
    set_bone(&mut bone_mats, i_neck, m_neck);
    set_bone(&mut bone_mats, i_head, m_head);
    set_bone(&mut bone_mats, i_th_r, m_th_r);
    set_bone(&mut bone_mats, i_ca_r, m_ca_r);
    set_bone(&mut bone_mats, i_fo_r, m_fo_r);
    set_bone(&mut bone_mats, i_th_l, m_th_l);
    set_bone(&mut bone_mats, i_ca_l, m_ca_l);
    set_bone(&mut bone_mats, i_fo_l, m_fo_l);
    set_bone(&mut bone_mats, i_ua_r, m_ua_r);
    set_bone(&mut bone_mats, i_fa_r, m_fa_r);
    set_bone(&mut bone_mats, i_ha_r, Mat4::IDENTITY);
    set_bone(&mut bone_mats, i_ua_l, m_ua_l);
    set_bone(&mut bone_mats, i_fa_l, m_fa_l);
    set_bone(&mut bone_mats, i_ha_l, Mat4::IDENTITY);

    // SINGLE unified rigged cyclist body mesh (mode = 8.0 = true 4-bone glTF skeletal skinning + body build!)
    let body_model = match profile.body_type {
        BodyType::Female => ModelId::RiderBodyFemale,
        BodyType::Male => ModelId::RiderBodyMale,
    };
    let tier_mask = pack_cyclist_bone_tier_mask(cyclist_skeleton);
    let body_build = profile.body_build.clamp(-1.0, 1.0);
    push_rigged(
        out,
        body_model,
        Mat4::from_translation(hip_center),
        2,
        true,
        [body_build, f32::from_bits(tier_mask), 0.0, 8.0],
        [ang_l[0], ang_l[1], ang_l[2], anim_phase],
        Some(bone_mats),
    );

    // Selected headwear mounted rigidly onto the animated head bone (distinct id +3 for crisp Ligne Claire outline)
    let headgear_model = match profile.headgear_style {
        HeadgearStyle::AeroHelmet => Some(ModelId::HeadgearAeroHelmet),
        HeadgearStyle::ClassicHelmet => Some(ModelId::HeadgearClassicHelmet),
        HeadgearStyle::CyclingCap => Some(ModelId::HeadgearCyclingCap),
        HeadgearStyle::TimeTrialHelmet => Some(ModelId::HeadgearTtHelmet),
        HeadgearStyle::None => None,
    };
    if let Some(hg_model) = headgear_model {
        push(out, hg_model, Mat4::from_translation(hip_center) * m_head, 3);
    }

    if profile.has_backpack {
        // Backpack follows upper-body sway & breathing heave via skin_pose_r.w = 2.0
        push_skinned(
            out,
            ModelId::RiderBackpack,
            Mat4::from_translation(hip_center),
            4,
            [0.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 0.0, anim_phase],
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimalSpecies {
    Horse,
    Cow,
    Sheep,
    Mulita,
    RamblaWalker,
    RamblaSitter,
}

impl AnimalSpecies {
    pub fn model_id(self, variant: u8) -> ModelId {
        let v = variant % 4;
        match self {
            AnimalSpecies::Horse => ModelId::Horse(v),
            AnimalSpecies::Cow => ModelId::Cow(v),
            AnimalSpecies::Sheep => ModelId::Sheep(v),
            AnimalSpecies::Mulita => ModelId::Mulita(v),
            AnimalSpecies::RamblaWalker | AnimalSpecies::RamblaSitter => {
                ModelId::RamblaPedestrian(v)
            }
        }
    }

    pub fn skin_mode(self) -> f32 {
        match self {
            AnimalSpecies::Horse => 3.0,
            AnimalSpecies::Cow => 4.0,
            AnimalSpecies::Sheep => 5.0,
            AnimalSpecies::Mulita => 6.0,
            AnimalSpecies::RamblaWalker | AnimalSpecies::RamblaSitter => 8.0,
        }
    }

    pub fn walk_speed_mps(self) -> f32 {
        match self {
            AnimalSpecies::Horse => 1.42,
            AnimalSpecies::Cow => 0.84,
            AnimalSpecies::Sheep => 0.78,
            AnimalSpecies::Mulita => 0.56,
            AnimalSpecies::RamblaWalker => 1.26,
            AnimalSpecies::RamblaSitter => 0.0,
        }
    }

    pub fn stride_length_m(self) -> f32 {
        match self {
            AnimalSpecies::Horse => 1.55,
            AnimalSpecies::Cow => 1.22,
            AnimalSpecies::Sheep => 0.78,
            AnimalSpecies::Mulita => 0.32,
            AnimalSpecies::RamblaWalker => 1.32,
            AnimalSpecies::RamblaSitter => 1.0,
        }
    }

    pub fn eat_pitch_max_rad(self) -> f32 {
        match self {
            AnimalSpecies::Horse => 1.24,
            AnimalSpecies::Cow => 1.04,
            AnimalSpecies::Sheep => 1.04,
            AnimalSpecies::Mulita => 0.36,
            AnimalSpecies::RamblaWalker | AnimalSpecies::RamblaSitter => 0.12,
        }
    }

    pub fn leg_swing_amp_rad(self) -> f32 {
        match self {
            AnimalSpecies::Horse => 0.48,
            AnimalSpecies::Cow => 0.38,
            AnimalSpecies::Sheep => 0.45,
            AnimalSpecies::Mulita => 0.52,
            AnimalSpecies::RamblaWalker => 0.38,
            AnimalSpecies::RamblaSitter => 0.0,
        }
    }

    pub fn wander_radius_m(self) -> f32 {
        match self {
            AnimalSpecies::Horse => 9.5,
            AnimalSpecies::Cow => 7.5,
            AnimalSpecies::Sheep => 6.5,
            AnimalSpecies::Mulita => 4.2,
            AnimalSpecies::RamblaWalker | AnimalSpecies::RamblaSitter => 240.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimalBehavior {
    Walking,
    EatingGrass,
    Idle,
}

#[derive(Debug, Clone)]
pub struct DynamicAnimal {
    pub species: AnimalSpecies,
    pub variant: u8,
    pub home_dist_m: f32,
    pub home_lat_m: f32,
    pub dist_m: f32,
    pub lat_m: f32,
    pub rel_yaw: f32,
    pub target_rel_yaw: f32,
    pub scale: f32,
    pub behavior: AnimalBehavior,
    pub state_timer_s: f32,
    pub walk_phase: f32,
    pub walk_weight: f32,
    pub eat_weight: f32,
    pub anim_time: f32,
    pub phase_seed: f32,
}

fn animal_hash(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn wrap_angle_pi(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

pub fn spawn_biome_animals(biome: BiomeId, spline: &RouteSpline) -> Vec<DynamicAnimal> {
    if biome != BiomeId::RollingRuralGravel && biome != BiomeId::CoastalPromenade {
        return Vec::new();
    }

    let total = spline.total_length_m;
    let hero_d = spline.hero_start_dist_m;
    let road_hw = biome.road_half_width();
    let mut animals = Vec::with_capacity(140);

    let mut push_animal = |species: AnimalSpecies,
                           variant: u8,
                           dist_m: f32,
                           lat_m: f32,
                           rel_yaw: f32,
                           scale: f32,
                           behavior: AnimalBehavior,
                           seed_idx: u32| {
        let d = dist_m.rem_euclid(total);
        let h0 = animal_hash(seed_idx * 97 + 13);
        let h1 = animal_hash(seed_idx * 151 + 29);
        let (walk_weight, eat_weight) = match behavior {
            AnimalBehavior::Walking => (1.0, 0.0),
            AnimalBehavior::EatingGrass => (0.0, 1.0),
            AnimalBehavior::Idle => (0.0, 0.0),
        };
        animals.push(DynamicAnimal {
            species,
            variant: variant % 8,
            home_dist_m: d,
            home_lat_m: lat_m,
            dist_m: d,
            lat_m,
            rel_yaw: wrap_angle_pi(rel_yaw),
            target_rel_yaw: wrap_angle_pi(rel_yaw),
            scale,
            behavior,
            state_timer_s: 2.8 + h0 * 5.2,
            walk_phase: h1 * std::f32::consts::TAU,
            walk_weight,
            eat_weight,
            anim_time: h0 * 12.0,
            phase_seed: h1 * 19.0,
        });
    };

    if biome == BiomeId::CoastalPromenade {
        // 1. Curated foreground/midground Rambla pedestrians (some walking & drinking mate with termo + bombilla!)
        let pi = std::f32::consts::PI;
        let hero_walkers: &[(f32, f32, u8, f32, f32, AnimalBehavior)] = &[
            // Foreground mate-drinker strolling along the right tiled promenade
            (11.5, road_hw + 2.85, 1, 1.00, 0.0, AnimalBehavior::Walking),
            // Pair of walkers strolling together (one drinking mate, one in casual coastal attire) coming toward camera
            (22.0, road_hw + 3.65, 3, 0.99, pi, AnimalBehavior::Walking),
            (22.6, road_hw + 4.35, 0, 1.01, pi, AnimalBehavior::Walking),
            // Walker near the seawall admiring the ocean & sipping mate
            (31.0, road_hw + 5.20, 1, 1.00, 0.0, AnimalBehavior::Walking),
            // Jogger/walker in sun cap further along the promenade
            (44.5, road_hw + 2.65, 2, 1.00, 0.0, AnimalBehavior::Walking),
            (58.0, road_hw + 4.10, 3, 0.98, pi, AnimalBehavior::Walking),
            // Pedestrians walking on the left building sidewalk under the trees
            (19.0, -(road_hw + 3.40), 0, 1.00, pi, AnimalBehavior::Walking),
            (37.5, -(road_hw + 3.15), 1, 1.00, 0.0, AnimalBehavior::Walking),
        ];
        for (i, &(d_off, lat_m, var, sc, yaw, beh)) in hero_walkers.iter().enumerate() {
            push_animal(
                AnimalSpecies::RamblaWalker,
                var,
                hero_d + d_off,
                lat_m,
                yaw,
                sc,
                beh,
                5000 + i as u32,
            );
        }

        // 2. Continuous Rambla promenade pedestrians around the 1.6 km coastal loop (solo walkers & pairs, ~50% drinking mate)
        let mut ped_d = 75.0_f32;
        let mut p_idx = 0_u32;
        while ped_d < total - 35.0 {
            let rel_hero = (ped_d - hero_d).rem_euclid(total);
            if !(0.0..68.0).contains(&rel_hero) {
                let ps = p_idx.wrapping_mul(137).wrapping_add(31);
                let r0 = animal_hash(ps);
                let r1 = animal_hash(ps + 17);
                let dir_yaw = if r0 > 0.48 { 0.0_f32 } else { pi };
                let on_right_promenade = p_idx % 5 != 4;
                let base_lat = if on_right_promenade {
                    road_hw + 2.25 + r1 * 3.15
                } else {
                    -(road_hw + 2.60 + r1 * 1.45)
                };
                let var = (p_idx % 8) as u8;
                push_animal(
                    AnimalSpecies::RamblaWalker,
                    var,
                    ped_d,
                    base_lat,
                    dir_yaw,
                    0.97 + animal_hash(ps + 29) * 0.07,
                    AnimalBehavior::Walking,
                    6000 + p_idx * 2,
                );
                // Every 3rd encounter is a pair of friends walking side-by-side (one with mate!)
                if on_right_promenade && p_idx % 3 == 0 {
                    let pair_lat = (base_lat + 0.72).min(road_hw + 5.55);
                    push_animal(
                        AnimalSpecies::RamblaWalker,
                        ((p_idx + 1) % 8) as u8,
                        ped_d + 0.45,
                        pair_lat,
                        dir_yaw,
                        0.98 + animal_hash(ps + 43) * 0.06,
                        AnimalBehavior::Walking,
                        6001 + p_idx * 2,
                    );
                }
            }
            ped_d += 24.0 + animal_hash(p_idx * 89 + 11) * 18.0;
            p_idx += 1;
        }

        // 3. Bench-seated Rambla humans along the street-edge benches facing the sea (+s.right)
        let mut b_d = 0.0_f32;
        let mut b_idx = 0_u32;
        while b_d < total {
            if b_idx % 2 == 0 {
                let bench_slot = b_idx / 2;
                if bench_slot % 4 != 3 {
                    let off_t1 = if bench_slot % 2 == 0 { -0.36_f32 } else { 0.15_f32 };
                    let var1 = ((bench_slot * 3 + 1) % 8) as u8;
                    let beh1 = if var1 % 2 == 1 {
                        AnimalBehavior::EatingGrass
                    } else {
                        AnimalBehavior::Idle
                    };
                    push_animal(
                        AnimalSpecies::RamblaSitter,
                        var1,
                        (b_d + off_t1).rem_euclid(total),
                        road_hw + 0.98,
                        std::f32::consts::FRAC_PI_2,
                        1.00,
                        beh1,
                        7000 + bench_slot * 2,
                    );
                    if bench_slot % 2 == 0 {
                        let var2 = ((var1 + 1) % 8) as u8;
                        let beh2 = if var2 % 2 == 1 {
                            AnimalBehavior::EatingGrass
                        } else {
                            AnimalBehavior::Idle
                        };
                        push_animal(
                            AnimalSpecies::RamblaSitter,
                            var2,
                            (b_d + 0.38).rem_euclid(total),
                            road_hw + 0.98,
                            std::f32::consts::FRAC_PI_2,
                            0.98,
                            beh2,
                            7001 + bench_slot * 2,
                        );
                    }
                }
            }
            b_d += 9.5;
            b_idx += 1;
        }

        return animals;
    }

    // 1. Curated Hero Vista Animals at hero_start_dist_m:
    // Small, realistic Campo groups (a pair of 2 horses in the mid-meadow, a small mixed group of 2 cows + 1 horse
    // on the distant pasture slope, 1 horse in the estancia paddock, and 1 mulita near the foreground grass).
    let hero_specs: &[(f32, f32, AnimalSpecies, u8, f32, f32, AnimalBehavior)] = &[
        // 1 foreground Mulita foraging by the left grass patch
        (8.4, -(road_hw + 1.05), AnimalSpecies::Mulita, 0, 1.22, 0.45, AnimalBehavior::Walking),
        // Pair of 2 horses in the open left meadow
        (34.5, -(road_hw + 5.6), AnimalSpecies::Horse, 0, 1.08, 1.25, AnimalBehavior::EatingGrass),
        (38.0, -(road_hw + 4.2), AnimalSpecies::Horse, 1, 1.06, 0.45, AnimalBehavior::Walking),
        // 1 horse grazing in the right estancia eucalyptus paddock
        (27.5, road_hw + 8.2, AnimalSpecies::Horse, 3, 1.08, -1.20, AnimalBehavior::EatingGrass),
        // Small mixed group of 2 cows and 1 horse on the distant left pasture hillside
        (56.0, -(road_hw + 11.8), AnimalSpecies::Cow, 0, 1.10, 1.10, AnimalBehavior::EatingGrass),
        (59.5, -(road_hw + 14.2), AnimalSpecies::Cow, 1, 1.08, 1.55, AnimalBehavior::Idle),
        (62.0, -(road_hw + 10.6), AnimalSpecies::Horse, 2, 1.06, 0.55, AnimalBehavior::EatingGrass),
    ];

    for (idx, &(d_off, lat_m, species, variant, sc, rel_yaw, behavior)) in
        hero_specs.iter().enumerate()
    {
        push_animal(
            species,
            variant,
            hero_d + d_off,
            lat_m,
            rel_yaw,
            sc,
            behavior,
            idx as u32 + 1,
        );
    }

    // 2. Rare, small natural groups across the rest of the 1.6 km Campo loop (every 155..245 m):
    // - Group 0: Pair of 2 horses
    // - Group 1: Mixed group of cows and horses (2 cows + 1 horse)
    // - Group 2: Small flock of 3 sheep
    // - Group 3: Pair of 2 cows + 1 nearby foraging mulita
    let mut herd_d = 175.0_f32;
    let mut h_idx = 0_u32;
    while herd_d < total - 95.0 {
        let rel_hero = (herd_d - hero_d).rem_euclid(total);
        if !(0.0..115.0).contains(&rel_hero) && rel_hero < total - 75.0 {
            let hs = h_idx.wrapping_mul(173).wrapping_add(19);
            let r0 = animal_hash(hs);
            let side = if h_idx % 2 == 0 { -1.0_f32 } else { 1.0_f32 };
            let base_lat = side * (road_hw + 7.0 + r0 * 22.0);
            let group_kind = h_idx % 4;

            let group_members: &[(AnimalSpecies, f32, f32)] = match group_kind {
                0 => &[
                    // Pair of 2 horses
                    (AnimalSpecies::Horse, -1.8, -1.4),
                    (AnimalSpecies::Horse, 2.1, 1.6),
                ],
                1 => &[
                    // Mixed group of 2 cows and 1 horse
                    (AnimalSpecies::Cow, -2.5, -1.8),
                    (AnimalSpecies::Cow, 1.4, 2.2),
                    (AnimalSpecies::Horse, 3.6, -1.2),
                ],
                2 => &[
                    // Small group of 3 sheep
                    (AnimalSpecies::Sheep, -1.6, -1.2),
                    (AnimalSpecies::Sheep, 0.8, 1.5),
                    (AnimalSpecies::Sheep, 2.2, -0.6),
                ],
                _ => &[
                    // Pair of 2 cows + 1 mulita near the roadside grass
                    (AnimalSpecies::Cow, -1.9, 0.8),
                    (AnimalSpecies::Cow, 2.4, -1.5),
                    (AnimalSpecies::Mulita, 0.0, -5.0 * side),
                ],
            };

            for (m_i, &(species, off_d, off_lat)) in group_members.iter().enumerate() {
                let ms = hs + (m_i as u32) * 29;
                let md = (herd_d + off_d + (animal_hash(ms + 1) - 0.5) * 2.5).rem_euclid(total);
                let raw_lat = base_lat + off_lat + (animal_hash(ms + 2) - 0.5) * 2.0;
                let min_l = if species == AnimalSpecies::Mulita {
                    road_hw + 1.15
                } else {
                    road_hw + 3.2
                };
                let safe_lat = if side < 0.0 {
                    raw_lat.min(-min_l)
                } else {
                    raw_lat.max(min_l)
                };
                let v = ((m_i as u32 + h_idx) % 4) as u8;
                let sc = 0.98 + animal_hash(ms + 3) * 0.14;
                let yaw = (animal_hash(ms + 4) - 0.5) * std::f32::consts::TAU;
                let beh = match (h_idx + m_i as u32) % 3 {
                    0 => AnimalBehavior::EatingGrass,
                    1 => AnimalBehavior::Walking,
                    _ => AnimalBehavior::Idle,
                };
                push_animal(species, v, md, safe_lat, yaw, sc, beh, 2000 + ms);
            }
        }
        let r_step = animal_hash(h_idx * 97 + 41);
        herd_d += 155.0 + r_step * 85.0;
        h_idx += 1;
    }

    animals
}

pub fn step_animals(
    dt: f32,
    spline: &RouteSpline,
    biome: BiomeId,
    animals: &mut [DynamicAnimal],
) {
    if animals.is_empty() {
        return;
    }
    let dt = dt.clamp(0.0, 0.12);
    let total = spline.total_length_m;
    let road_hw = biome.road_half_width();
    let min_safe_lat = road_hw + 1.05;

    for (idx, a) in animals.iter_mut().enumerate() {
        a.anim_time += dt;
        a.state_timer_s -= dt;

        if a.state_timer_s <= 0.0 {
            let seed = ((a.anim_time * 37.0) as u32)
                .wrapping_add((idx as u32).wrapping_mul(2654435761));
            let r_state = animal_hash(seed);
            let r_dur = animal_hash(seed.wrapping_add(17));
            let r_turn = animal_hash(seed.wrapping_add(53));

            if a.species == AnimalSpecies::RamblaSitter {
                // Seated Rambla humans alternate between sipping mate and admiring the ocean / chatting
                a.behavior = if (a.variant % 2 == 1) && r_state < 0.65 {
                    AnimalBehavior::EatingGrass
                } else {
                    AnimalBehavior::Idle
                };
                a.state_timer_s = 3.5 + r_dur * 5.5;
                a.target_rel_yaw = std::f32::consts::FRAC_PI_2;
            } else if a.species == AnimalSpecies::RamblaWalker {
                // Rambla pedestrians walk along the promenade (85% of the time) and occasionally pause to sip mate / look at the sea
                a.behavior = if r_state < 0.85 {
                    AnimalBehavior::Walking
                } else {
                    AnimalBehavior::EatingGrass
                };
                a.state_timer_s = 5.0 + r_dur * 7.5;
                // Keep heading parallel to the promenade lane (either ~0.0 forward or ~PI oncoming)
                let base_dir = if a.rel_yaw.cos() >= 0.0 {
                    0.0_f32
                } else {
                    std::f32::consts::PI
                };
                a.target_rel_yaw = wrap_angle_pi(base_dir + (r_turn - 0.5) * 0.08);
            } else {
                a.behavior = match a.behavior {
                    AnimalBehavior::Walking => {
                        if r_state < 0.62 {
                            AnimalBehavior::EatingGrass
                        } else {
                            AnimalBehavior::Idle
                        }
                    }
                    AnimalBehavior::EatingGrass => {
                        if r_state < 0.52 {
                            AnimalBehavior::Walking
                        } else {
                            AnimalBehavior::Idle
                        }
                    }
                    AnimalBehavior::Idle => {
                        if r_state < 0.55 {
                            AnimalBehavior::EatingGrass
                        } else {
                            AnimalBehavior::Walking
                        }
                    }
                };
                a.state_timer_s = match a.behavior {
                    AnimalBehavior::Walking => 3.6 + r_dur * 4.8,
                    AnimalBehavior::EatingGrass => 4.2 + r_dur * 5.8,
                    AnimalBehavior::Idle => 2.6 + r_dur * 3.8,
                };

                // Compute displacement from home anchor so animals stay within their pasture/paddock
                let mut d_diff = (a.home_dist_m - a.dist_m).rem_euclid(total);
                if d_diff > 0.5 * total {
                    d_diff -= total;
                }
                let lat_diff = a.home_lat_m - a.lat_m;
                let wander_dist = (d_diff * d_diff + lat_diff * lat_diff).sqrt();
                if wander_dist > a.species.wander_radius_m() * 0.65 {
                    let to_home_yaw = lat_diff.atan2(d_diff);
                    a.target_rel_yaw = wrap_angle_pi(to_home_yaw + (r_turn - 0.5) * 0.85);
                } else if a.behavior == AnimalBehavior::Walking {
                    a.target_rel_yaw = wrap_angle_pi(a.rel_yaw + (r_turn - 0.5) * 1.9);
                } else {
                    a.target_rel_yaw = wrap_angle_pi(a.rel_yaw + (r_turn - 0.5) * 0.55);
                }
            }
        }

        // Smoothly blend animation weights between Walking, EatingGrass, and Idle
        let target_walk = if a.behavior == AnimalBehavior::Walking {
            1.0_f32
        } else {
            0.0_f32
        };
        let target_eat = if a.behavior == AnimalBehavior::EatingGrass {
            1.0_f32
        } else {
            0.0_f32
        };
        a.walk_weight += (target_walk - a.walk_weight) * (dt * 3.2).min(1.0);
        a.eat_weight += (target_eat - a.eat_weight) * (dt * 2.8).min(1.0);

        // Smoothly steer heading toward target_rel_yaw
        let yaw_err = wrap_angle_pi(a.target_rel_yaw - a.rel_yaw);
        let turn_rate = if a.walk_weight > 0.2 { 2.2 } else { 1.1 };
        a.rel_yaw = wrap_angle_pi(a.rel_yaw + yaw_err * (dt * turn_rate).min(1.0));

        // Advance world position & leg walk cycle phase when walking
        if a.species == AnimalSpecies::RamblaSitter {
            a.walk_weight = 0.0;
            a.rel_yaw = std::f32::consts::FRAC_PI_2;
        } else if a.walk_weight > 0.015 {
            let speed = a.species.walk_speed_mps() * a.walk_weight;
            let ds = speed * dt;
            let v_dist = ds * a.rel_yaw.cos();
            let v_lat = ds * a.rel_yaw.sin();

            a.dist_m = (a.dist_m + v_dist).rem_euclid(total);
            let next_lat = a.lat_m + v_lat;
            let home_side = if a.home_lat_m >= 0.0 { 1.0_f32 } else { -1.0_f32 };

            // Keep animal/walker on its side of the road and within safe lateral lane bounds
            if a.species == AnimalSpecies::RamblaWalker {
                if home_side > 0.0 {
                    // Right Rambla promenade walkway: stay clear of street-edge benches (road_hw + 0.98) and seawall (road_hw + 6.5)
                    a.lat_m = next_lat.clamp(road_hw + 2.05, road_hw + 5.65);
                } else {
                    // Left sidewalk walkway: stay between street curb and building facades
                    a.lat_m = next_lat.clamp(-(road_hw + 4.45), -(road_hw + 2.25));
                }
            } else if home_side > 0.0 {
                if next_lat < min_safe_lat {
                    a.lat_m = min_safe_lat;
                    a.target_rel_yaw = wrap_angle_pi(std::f32::consts::FRAC_PI_4);
                } else if next_lat > road_hw + 76.0 {
                    a.lat_m = road_hw + 76.0;
                    a.target_rel_yaw = wrap_angle_pi(-std::f32::consts::FRAC_PI_4);
                } else {
                    a.lat_m = next_lat;
                }
            } else if next_lat > -min_safe_lat {
                a.lat_m = -min_safe_lat;
                a.target_rel_yaw = wrap_angle_pi(-std::f32::consts::FRAC_PI_4);
            } else if next_lat < -(road_hw + 76.0) {
                a.lat_m = -(road_hw + 76.0);
                a.target_rel_yaw = wrap_angle_pi(std::f32::consts::FRAC_PI_4);
            } else {
                a.lat_m = next_lat;
            }

            let stride = a.species.stride_length_m().max(0.2);
            a.walk_phase =
                (a.walk_phase + (ds / stride) * std::f32::consts::TAU).rem_euclid(std::f32::consts::TAU);
        }
    }
}

pub struct HumanPoseResult {
    pub bone_mats: [Mat4; MAX_CYCLIST_BONES],
    pub hip_y: f32,
    pub hand_r_local: Vec3,
    pub forearm_l_local: Vec3,
    pub head_local_mouth: Vec3,
}

#[derive(Clone, Copy)]
struct RamblaHumanPalette {
    shirt_primary: [f32; 4],
    shirt_secondary: [f32; 4],
    shirt_accent: [f32; 4],
    shorts: [f32; 4],
    skin: [f32; 4],
    hair: [f32; 4],
    shoe_main: [f32; 4],
    shoe_accent: [f32; 4],
}

fn rambla_human_palette(variant: u8) -> RamblaHumanPalette {
    let palettes: [RamblaHumanPalette; 8] = [
        // 0: Cream linen shirt + classic navy shorts + chestnut hair
        RamblaHumanPalette {
            shirt_primary: [0.92, 0.87, 0.77, 1.0],
            shirt_secondary: [0.22, 0.36, 0.52, 1.0],
            shirt_accent: [0.80, 0.39, 0.28, 1.0],
            shorts: [0.16, 0.22, 0.32, 1.0],
            skin: [0.88, 0.69, 0.54, 1.0],
            hair: [0.28, 0.16, 0.09, 1.0],
            shoe_main: [0.88, 0.86, 0.82, 1.0],
            shoe_accent: [0.22, 0.36, 0.52, 1.0],
        },
        // 1: Terracotta polo + khaki shorts + dark brown hair (mate drinker)
        RamblaHumanPalette {
            shirt_primary: [0.79, 0.36, 0.26, 1.0],
            shirt_secondary: [0.93, 0.86, 0.74, 1.0],
            shirt_accent: [0.91, 0.74, 0.33, 1.0],
            shorts: [0.64, 0.57, 0.44, 1.0],
            skin: [0.83, 0.63, 0.48, 1.0],
            hair: [0.16, 0.11, 0.08, 1.0],
            shoe_main: [0.26, 0.23, 0.21, 1.0],
            shoe_accent: [0.85, 0.82, 0.76, 1.0],
        },
        // 2: Sky-blue coastal tee + charcoal shorts + golden-brown hair
        RamblaHumanPalette {
            shirt_primary: [0.34, 0.60, 0.80, 1.0],
            shirt_secondary: [0.94, 0.92, 0.86, 1.0],
            shirt_accent: [0.22, 0.38, 0.55, 1.0],
            shorts: [0.22, 0.24, 0.27, 1.0],
            skin: [0.91, 0.74, 0.60, 1.0],
            hair: [0.58, 0.42, 0.22, 1.0],
            shoe_main: [0.91, 0.89, 0.85, 1.0],
            shoe_accent: [0.34, 0.60, 0.80, 1.0],
        },
        // 3: Olive green shirt + sand shorts + black hair (mate drinker)
        RamblaHumanPalette {
            shirt_primary: [0.38, 0.49, 0.33, 1.0],
            shirt_secondary: [0.76, 0.72, 0.58, 1.0],
            shirt_accent: [0.85, 0.55, 0.25, 1.0],
            shorts: [0.72, 0.65, 0.51, 1.0],
            skin: [0.76, 0.56, 0.41, 1.0],
            hair: [0.11, 0.09, 0.09, 1.0],
            shoe_main: [0.34, 0.26, 0.20, 1.0],
            shoe_accent: [0.86, 0.82, 0.75, 1.0],
        },
        // 4: Warm ochre sweater + slate denim shorts + silver-grey hair
        RamblaHumanPalette {
            shirt_primary: [0.87, 0.68, 0.28, 1.0],
            shirt_secondary: [0.35, 0.39, 0.44, 1.0],
            shirt_accent: [0.93, 0.89, 0.80, 1.0],
            shorts: [0.24, 0.31, 0.40, 1.0],
            skin: [0.87, 0.69, 0.56, 1.0],
            hair: [0.66, 0.67, 0.69, 1.0],
            shoe_main: [0.30, 0.32, 0.36, 1.0],
            shoe_accent: [0.87, 0.68, 0.28, 1.0],
        },
        // 5: Marine navy + white collar + olive-tan skin + auburn hair (mate drinker)
        RamblaHumanPalette {
            shirt_primary: [0.20, 0.32, 0.49, 1.0],
            shirt_secondary: [0.91, 0.89, 0.84, 1.0],
            shirt_accent: [0.82, 0.34, 0.31, 1.0],
            shorts: [0.58, 0.53, 0.44, 1.0],
            skin: [0.80, 0.60, 0.45, 1.0],
            hair: [0.42, 0.20, 0.11, 1.0],
            shoe_main: [0.86, 0.85, 0.81, 1.0],
            shoe_accent: [0.82, 0.34, 0.31, 1.0],
        },
        // 6: Sunset coral shirt + stone shorts + dark brown hair
        RamblaHumanPalette {
            shirt_primary: [0.85, 0.45, 0.38, 1.0],
            shirt_secondary: [0.94, 0.87, 0.78, 1.0],
            shirt_accent: [0.30, 0.47, 0.60, 1.0],
            shorts: [0.50, 0.48, 0.44, 1.0],
            skin: [0.89, 0.71, 0.57, 1.0],
            hair: [0.22, 0.14, 0.10, 1.0],
            shoe_main: [0.90, 0.88, 0.85, 1.0],
            shoe_accent: [0.85, 0.45, 0.38, 1.0],
        },
        // 7: Slate-teal casual jacket + charcoal shorts + chestnut hair (mate drinker)
        RamblaHumanPalette {
            shirt_primary: [0.28, 0.48, 0.51, 1.0],
            shirt_secondary: [0.84, 0.81, 0.73, 1.0],
            shirt_accent: [0.89, 0.69, 0.30, 1.0],
            shorts: [0.20, 0.22, 0.25, 1.0],
            skin: [0.71, 0.51, 0.37, 1.0],
            hair: [0.15, 0.10, 0.08, 1.0],
            shoe_main: [0.24, 0.25, 0.28, 1.0],
            shoe_accent: [0.84, 0.81, 0.73, 1.0],
        },
    ];
    palettes[(variant as usize) % palettes.len()]
}

#[allow(clippy::too_many_arguments)]
pub fn compute_quadruped_bones(
    species: AnimalSpecies,
    walk_phase: f32,
    walk_weight: f32,
    eat_weight: f32,
    anim_time: f32,
    idle_head_yaw: f32,
    skeleton: &SkeletonInfo,
) -> [Mat4; MAX_CYCLIST_BONES] {
    let pivot_rot = |pivot: Vec3, rot: Mat4| -> Mat4 {
        Mat4::from_translation(pivot) * rot * Mat4::from_translation(-pivot)
    };
    let get_bind = |name: &str, fallback: Vec3| -> (Option<usize>, Vec3) {
        if let Some(i) = skeleton.bone_index(name) {
            let p = skeleton.bind_positions.get(i).copied().unwrap_or(fallback);
            return (Some(i), p);
        }
        (None, fallback)
    };
    let mut bone_mats = [Mat4::IDENTITY; MAX_CYCLIST_BONES];
    let set_bone = |mats: &mut [Mat4; MAX_CYCLIST_BONES], idx: Option<usize>, m: Mat4| {
        if let Some(i) = idx {
            if i < MAX_CYCLIST_BONES {
                mats[i] = m;
            }
        }
    };

    let (i_pelvis, p_pelvis) = get_bind("Pelvis", Vec3::new(0.0, 0.90, -0.35));
    let (i_chest, p_chest) = get_bind("Chest", Vec3::new(0.0, 0.95, 0.35));
    let (i_neck, p_neck) = get_bind("Neck", Vec3::new(0.0, 1.05, 0.50));
    let (i_head, p_head) = get_bind("Head", Vec3::new(0.0, 1.38, 0.72));
    let (i_tail, p_tail) = get_bind("Tail", Vec3::new(0.0, 1.02, -0.60));
    let (i_fl_u, p_fl_u) = get_bind("FrontLeg_L_Upper", Vec3::new(0.16, 0.85, 0.38));
    let (i_fl_l, p_fl_l) = get_bind("FrontLeg_L_Lower", Vec3::new(0.16, 0.42, 0.38));
    let (i_fr_u, p_fr_u) = get_bind("FrontLeg_R_Upper", Vec3::new(-0.16, 0.85, 0.38));
    let (i_fr_l, p_fr_l) = get_bind("FrontLeg_R_Lower", Vec3::new(-0.16, 0.42, 0.38));
    let (i_bl_u, p_bl_u) = get_bind("BackLeg_L_Upper", Vec3::new(0.16, 0.85, -0.40));
    let (i_bl_l, p_bl_l) = get_bind("BackLeg_L_Lower", Vec3::new(0.16, 0.42, -0.40));
    let (i_br_u, p_br_u) = get_bind("BackLeg_R_Upper", Vec3::new(-0.16, 0.85, -0.40));
    let (i_br_l, p_br_l) = get_bind("BackLeg_R_Lower", Vec3::new(-0.16, 0.42, -0.40));

    let ww = walk_weight.clamp(0.0, 1.0);
    let ew = eat_weight.clamp(0.0, 1.0);
    let body_h = p_pelvis.y.clamp(0.10, 1.35);

    // 1. Pelvis: subtle walking stride bob, lateral sway, and breathing
    let breath = (anim_time * 2.15).sin();
    let stride_bob = 0.020 * walk_phase.sin().abs() * ww * body_h;
    let stride_sway = 0.012 * walk_phase.cos() * ww * body_h;
    let breath_y = 0.005 * breath * body_h;
    let pelvis_roll = 0.024 * walk_phase.sin() * ww;
    let m_pelvis = Mat4::from_translation(Vec3::new(stride_sway, stride_bob + breath_y, 0.0))
        * pivot_rot(p_pelvis, Mat4::from_rotation_z(pelvis_roll));

    // 2. Chest: counter-sway during walk + subtle forward dip during grazing (while hooves stay planted)
    let chest_eat_pitch = match species {
        AnimalSpecies::Mulita => 0.04 * ew,
        AnimalSpecies::Horse => 0.10 * ew,
        _ => 0.09 * ew,
    };
    let chest_walk_yaw = 0.032 * walk_phase.sin() * ww;
    let chest_walk_roll = -0.020 * walk_phase.sin() * ww;
    let m_chest = m_pelvis
        * pivot_rot(
            p_chest,
            Mat4::from_euler(
                glam::EulerRot::YXZ,
                chest_walk_yaw,
                chest_eat_pitch,
                chest_walk_roll,
            ),
        );

    // 3. Neck & Head: grazing downward pitch toward grass (+R_x pitches +Z forward downward toward -Y),
    //    rhythmic chewing nod, side-to-side grass sweep & idle look-around
    let (neck_eat_pitch, head_eat_pitch) = match species {
        AnimalSpecies::Horse => (1.36, 0.08),
        AnimalSpecies::Cow => (1.06, 0.06),
        AnimalSpecies::Sheep => (1.08, 0.06),
        AnimalSpecies::Mulita => (0.28, 0.12),
        _ => (0.50, 0.0),
    };
    let chew_nod = (0.085 * (anim_time * 5.8).sin() + 0.042 * (anim_time * 9.4).cos()) * ew;
    let walk_nod = 0.055 * (walk_phase * 2.0).sin() * ww * (1.0 - 0.7 * ew);
    let idle_nod = 0.032 * (anim_time * 1.45).sin() * (1.0 - ew) * (1.0 - ww);
    let graze_sweep_yaw =
        (0.16 * (anim_time * 1.25).sin() + 0.05 * (anim_time * 3.1).cos()) * ew;
    let total_head_yaw = idle_head_yaw * (1.0 - 0.65 * ew) + graze_sweep_yaw;

    let neck_pitch = neck_eat_pitch * ew + walk_nod * 0.65 + idle_nod * 0.55;
    let head_pitch = head_eat_pitch * ew + chew_nod + walk_nod * 0.35 + idle_nod * 0.45;
    let m_neck = m_chest
        * pivot_rot(
            p_neck,
            Mat4::from_euler(glam::EulerRot::YXZ, total_head_yaw * 0.55, neck_pitch, 0.0),
        );
    let m_head = m_neck
        * pivot_rot(
            p_head,
            Mat4::from_euler(glam::EulerRot::YXZ, total_head_yaw * 0.45, head_pitch, 0.0),
        );

    // 4. Tail: fly-swatting lateral swish + gentle walking lift (+R_x lifts -Z tail upward)
    let tail_scale = if species == AnimalSpecies::Mulita { 0.35 } else { 1.0 };
    let tail_yaw = ((0.28 * (anim_time * 3.4).sin() + 0.14 * (anim_time * 5.6).cos())
        * (0.65 + 0.35 * ew))
        * tail_scale;
    let tail_lift = (0.16 * ww + 0.06 * (0.5 + 0.5 * (anim_time * 2.1).sin())) * tail_scale;
    let m_tail = m_pelvis
        * pivot_rot(
            p_tail,
            Mat4::from_euler(glam::EulerRot::YXZ, tail_yaw, tail_lift, 0.0),
        );

    // 5. Natural 4-beat lateral walk cycle: FR (0), BL (pi/2), FL (pi), BR (3*pi/2)
    //    +R_x swings -Y leg backward (-Z) and flexes lower leg backward during forward swing (cos < 0).
    let leg_amp = species.leg_swing_amp_rad();
    let leg_xforms = |parent: Mat4, p_upper: Vec3, p_lower: Vec3, phase_off: f32, parent_pitch: f32| -> (Mat4, Mat4) {
        let p_leg = walk_phase + phase_off;
        let idle_shift = (anim_time * 0.75 + phase_off).sin() * 0.025 * (1.0 - ww);
        let upper_ang = p_leg.sin() * leg_amp * ww + idle_shift - parent_pitch;
        let swing_lift = (-p_leg.cos()).max(0.0) * ww;
        let lower_bend = swing_lift * leg_amp * 0.88;
        let m_u = parent * pivot_rot(p_upper, Mat4::from_rotation_x(upper_ang));
        let m_l = m_u * pivot_rot(p_lower, Mat4::from_rotation_x(lower_bend));
        (m_u, m_l)
    };

    let (m_fr_u, m_fr_l) = leg_xforms(m_chest, p_fr_u, p_fr_l, 0.0, chest_eat_pitch);
    let (m_bl_u, m_bl_l) = leg_xforms(m_pelvis, p_bl_u, p_bl_l, std::f32::consts::FRAC_PI_2, 0.0);
    let (m_fl_u, m_fl_l) = leg_xforms(m_chest, p_fl_u, p_fl_l, std::f32::consts::PI, chest_eat_pitch);
    let (m_br_u, m_br_l) = leg_xforms(
        m_pelvis,
        p_br_u,
        p_br_l,
        3.0 * std::f32::consts::FRAC_PI_2,
        0.0,
    );

    set_bone(&mut bone_mats, i_pelvis, m_pelvis);
    set_bone(&mut bone_mats, i_chest, m_chest);
    set_bone(&mut bone_mats, i_neck, m_neck);
    set_bone(&mut bone_mats, i_head, m_head);
    set_bone(&mut bone_mats, i_tail, m_tail);
    set_bone(&mut bone_mats, i_fl_u, m_fl_u);
    set_bone(&mut bone_mats, i_fl_l, m_fl_l);
    set_bone(&mut bone_mats, i_fr_u, m_fr_u);
    set_bone(&mut bone_mats, i_fr_l, m_fr_l);
    set_bone(&mut bone_mats, i_bl_u, m_bl_u);
    set_bone(&mut bone_mats, i_bl_l, m_bl_l);
    set_bone(&mut bone_mats, i_br_u, m_br_u);
    set_bone(&mut bone_mats, i_br_l, m_br_l);

    bone_mats
}

#[allow(clippy::too_many_arguments)]
pub fn compute_rambla_human_bones(
    seated: bool,
    has_mate: bool,
    walk_phase: f32,
    walk_weight: f32,
    sip_weight: f32,
    anim_time: f32,
    head_yaw_extra: f32,
    pedestrian_skeleton: Option<&SkeletonInfo>,
) -> HumanPoseResult {
    let pivot_rot = |pivot: Vec3, rot: Mat4| -> Mat4 {
        Mat4::from_translation(pivot) * rot * Mat4::from_translation(-pivot)
    };
    let get_bind = |name: &str, default_idx: usize, fallback: Vec3| -> (Option<usize>, Vec3) {
        if let Some(skel) = pedestrian_skeleton {
            if let Some(i) = skel.bone_index(name) {
                let p = skel.bind_positions.get(i).copied().unwrap_or(fallback);
                return (Some(i), p);
            }
        }
        (Some(default_idx), fallback)
    };
    let mut bone_mats = [Mat4::IDENTITY; MAX_CYCLIST_BONES];
    let set_bone = |mats: &mut [Mat4; MAX_CYCLIST_BONES], idx: Option<usize>, m: Mat4| {
        if let Some(i) = idx {
            if i < MAX_CYCLIST_BONES {
                mats[i] = m;
            }
        }
    };

    // Canonical upright standing bind positions (ground/soles flush at Y = 0, facing -Z forward, +X right)
    let (i_pelvis, _p_pelvis) = get_bind("Pelvis", 0, Vec3::new(0.0, 0.92, 0.0));
    let (i_spine, p_spine) = get_bind("Spine", 1, Vec3::new(0.0, 1.04, 0.0));
    let (i_neck, p_neck) = get_bind("Neck", 2, Vec3::new(0.0, 1.44, 0.0));
    let (i_head, p_head) = get_bind("Head", 3, Vec3::new(0.0, 1.53, 0.0));
    let (i_ua_l, p_ua_l) = get_bind("UpperArm_L", 4, Vec3::new(-0.19, 1.40, 0.0));
    let (i_fa_l, p_fa_l) = get_bind("Forearm_L", 5, Vec3::new(-0.24, 1.12, 0.0));
    let (i_ha_l, p_ha_l) = get_bind("Hand_L", 6, Vec3::new(-0.26, 0.87, -0.02));
    let (i_ua_r, p_ua_r) = get_bind("UpperArm_R", 7, Vec3::new(0.19, 1.40, 0.0));
    let (i_fa_r, p_fa_r) = get_bind("Forearm_R", 8, Vec3::new(0.24, 1.12, 0.0));
    let (i_ha_r, p_ha_r) = get_bind("Hand_R", 9, Vec3::new(0.26, 0.87, -0.02));
    let (i_th_l, p_th_l) = get_bind("Thigh_L", 10, Vec3::new(-0.10, 0.90, 0.0));
    let (i_ca_l, p_ca_l) = get_bind("Calf_L", 11, Vec3::new(-0.10, 0.48, 0.0));
    let (i_fo_l, p_fo_l) = get_bind("Foot_L", 12, Vec3::new(-0.10, 0.08, 0.0));
    let (i_th_r, p_th_r) = get_bind("Thigh_R", 13, Vec3::new(0.10, 0.90, 0.0));
    let (i_ca_r, p_ca_r) = get_bind("Calf_R", 14, Vec3::new(0.10, 0.48, 0.0));
    let (i_fo_r, p_fo_r) = get_bind("Foot_R", 15, Vec3::new(0.10, 0.08, 0.0));

    let sip = if has_mate { sip_weight.clamp(0.0, 1.0) } else { 0.0 };
    let breath = 0.010 * (anim_time * 2.1).sin();

    // Upright spine, neck & head motion (negative R_x pitches +Y spine/head gently forward toward -Z)
    let (spine_pitch, spine_yaw, spine_roll, neck_pitch, head_pitch, head_yaw) = if seated {
        (
            0.04 + breath,
            0.03 * (anim_time * 0.7).sin(),
            0.0,
            -0.03,
            -0.04 - 0.14 * sip,
            head_yaw_extra * 0.65,
        )
    } else {
        let ww = walk_weight.clamp(0.0, 1.0);
        (
            -0.02 + breath - 0.02 * ww,
            -0.055 * walk_phase.sin() * ww,
            0.020 * walk_phase.cos() * ww,
            -0.02,
            -0.03 - 0.16 * sip,
            head_yaw_extra * 0.55,
        )
    };

    let m_pelvis = Mat4::IDENTITY;
    let m_spine = pivot_rot(
        p_spine,
        Mat4::from_euler(glam::EulerRot::YXZ, spine_yaw, spine_pitch, spine_roll),
    );
    let m_neck = m_spine
        * pivot_rot(
            p_neck,
            Mat4::from_euler(glam::EulerRot::YXZ, head_yaw * 0.4, neck_pitch, 0.0),
        );
    let m_head = m_neck
        * pivot_rot(
            p_head,
            Mat4::from_euler(glam::EulerRot::YXZ, head_yaw * 0.6, head_pitch, 0.0),
        );

    // Derive rest-pose leg angles directly from the skeleton bind positions (near 0.0 for upright standing)
    let leg_rest_pitch = |top: Vec3, bot: Vec3| -> f32 {
        let v = (bot - top).normalize_or_zero();
        (-v.z).atan2(-v.y)
    };
    let rest_th_r = leg_rest_pitch(p_th_r, p_ca_r);
    let rest_ca_r = leg_rest_pitch(p_ca_r, p_fo_r);
    let rest_th_l = leg_rest_pitch(p_th_l, p_ca_l);
    let rest_ca_l = leg_rest_pitch(p_ca_l, p_fo_l);

    // Legs: +R_x swings -Y leg forward (-Z); -R_x bends knee backward so shin drops / lifts cleanly
    let (th_r, ca_r, fo_r, th_l, ca_l, fo_l) = if seated {
        (1.48, -0.06, 0.0, 1.50, 0.02, 0.0)
    } else {
        let ww = walk_weight.clamp(0.0, 1.0);
        let leg_angles = |phase: f32| -> (f32, f32, f32) {
            let th = 0.36 * phase.sin() * ww;
            // Forward swing has cos(phase) > 0: bend knee backward (ca < th) so shoe clears tiles
            let swing_lift = phase.cos().max(0.0) * ww;
            let ca = th - 0.56 * swing_lift - 0.05 * ww;
            let fo = 0.10 * phase.cos() * ww;
            (th, ca, fo)
        };
        let (tr, cr, fr) = leg_angles(walk_phase);
        let (tl, cl, fl) = leg_angles(walk_phase + std::f32::consts::PI);
        (tr, cr, fr, tl, cl, fl)
    };

    let d_th_r = th_r - rest_th_r;
    let d_ca_r = ca_r - rest_ca_r;
    let m_th_r = pivot_rot(p_th_r, Mat4::from_rotation_x(d_th_r));
    let m_ca_r = m_th_r * pivot_rot(p_ca_r, Mat4::from_rotation_x(d_ca_r - d_th_r));
    let m_fo_r = m_ca_r * pivot_rot(p_fo_r, Mat4::from_rotation_x(fo_r - d_ca_r));

    let d_th_l = th_l - rest_th_l;
    let d_ca_l = ca_l - rest_ca_l;
    let m_th_l = pivot_rot(p_th_l, Mat4::from_rotation_x(d_th_l));
    let m_ca_l = m_th_l * pivot_rot(p_ca_l, Mat4::from_rotation_x(d_ca_l - d_th_l));
    let m_fo_l = m_ca_l * pivot_rot(p_fo_l, Mat4::from_rotation_x(fo_l - d_ca_l));

    // Vertical root offset relative to ground-origin (Y = 0 soles): keep the LOWEST posed ankle exactly at
    // its bind height so the stance shoe sole stays flush with the tiled promenade while walking, and so
    // seated shoe soles plant flush on the sidewalk with the pelvis lowered cleanly onto the Rambla bench.
    let foot_drop_r = p_fo_r.y - m_fo_r.transform_point3(p_fo_r).y;
    let foot_drop_l = p_fo_l.y - m_fo_l.transform_point3(p_fo_l).y;
    let hip_y = foot_drop_r.max(foot_drop_l);

    // Derive rest-pose arm angles from the skeleton bind positions so male/female silhouettes pose uniformly
    let arm_rest = |sh: Vec3, el: Vec3, ha: Vec3| -> (f32, f32, f32) {
        let v_ua = (el - sh).normalize_or_zero();
        let v_fa = (ha - el).normalize_or_zero();
        let ua_pitch = (-v_ua.z).atan2(-v_ua.y);
        let ua_roll = v_ua.x.atan2(-v_ua.y);
        let fa_pitch = (-v_fa.z).atan2(-v_fa.y);
        (ua_pitch, ua_roll, fa_pitch - ua_pitch)
    };
    let (rest_ua_r_pitch, rest_ua_r_roll, rest_el_r) = arm_rest(p_ua_r, p_fa_r, p_ha_r);
    let (rest_ua_l_pitch, rest_ua_l_roll, rest_el_l) = arm_rest(p_ua_l, p_fa_l, p_ha_l);

    let (ua_r_pitch, ua_r_roll, fa_r_bend, fa_r_yaw, ua_l_pitch, ua_l_roll, fa_l_bend, fa_l_yaw) =
        if has_mate {
            // Left arm cradles the termo snugly against left ribs; right arm lifts the mate toward the mouth on sip!
            (
                0.22 + 0.72 * sip,
                -0.10 - 0.12 * sip,
                1.42 + 0.48 * sip,
                0.38 + 0.24 * sip,
                0.12,
                0.10,
                1.40,
                -0.28,
            )
        } else if seated {
            // Relaxed arms resting forward on thighs
            (0.38, -0.06, 0.96, 0.22, 0.38, 0.06, 0.96, -0.22)
        } else {
            // Counter-phase natural walking arm swing
            let ww = walk_weight.clamp(0.0, 1.0);
            let sw_r = -0.34 * walk_phase.sin() * ww;
            let sw_l = 0.34 * walk_phase.sin() * ww;
            let eb_r = 0.22 + 0.16 * sw_r.max(0.0);
            let eb_l = 0.22 + 0.16 * sw_l.max(0.0);
            (sw_r, 0.05, eb_r, 0.06, sw_l, -0.05, eb_l, -0.06)
        };

    let m_ua_r = m_spine
        * pivot_rot(
            p_ua_r,
            Mat4::from_euler(
                glam::EulerRot::YXZ,
                0.0,
                ua_r_pitch - rest_ua_r_pitch - spine_pitch,
                ua_r_roll - rest_ua_r_roll,
            ),
        );
    let m_fa_r = m_ua_r
        * pivot_rot(
            p_fa_r,
            Mat4::from_euler(glam::EulerRot::YXZ, fa_r_yaw, fa_r_bend - rest_el_r, 0.0),
        );
    let m_ha_r = m_fa_r;

    let m_ua_l = m_spine
        * pivot_rot(
            p_ua_l,
            Mat4::from_euler(
                glam::EulerRot::YXZ,
                0.0,
                ua_l_pitch - rest_ua_l_pitch - spine_pitch,
                ua_l_roll - rest_ua_l_roll,
            ),
        );
    let m_fa_l = m_ua_l
        * pivot_rot(
            p_fa_l,
            Mat4::from_euler(glam::EulerRot::YXZ, fa_l_yaw, fa_l_bend - rest_el_l, 0.0),
        );
    let m_ha_l = m_fa_l;

    set_bone(&mut bone_mats, i_pelvis, m_pelvis);
    set_bone(&mut bone_mats, i_spine, m_spine);
    set_bone(&mut bone_mats, i_neck, m_neck);
    set_bone(&mut bone_mats, i_head, m_head);
    set_bone(&mut bone_mats, i_th_r, m_th_r);
    set_bone(&mut bone_mats, i_ca_r, m_ca_r);
    set_bone(&mut bone_mats, i_fo_r, m_fo_r);
    set_bone(&mut bone_mats, i_th_l, m_th_l);
    set_bone(&mut bone_mats, i_ca_l, m_ca_l);
    set_bone(&mut bone_mats, i_fo_l, m_fo_l);
    set_bone(&mut bone_mats, i_ua_r, m_ua_r);
    set_bone(&mut bone_mats, i_fa_r, m_fa_r);
    set_bone(&mut bone_mats, i_ha_r, m_ha_r);
    set_bone(&mut bone_mats, i_ua_l, m_ua_l);
    set_bone(&mut bone_mats, i_fa_l, m_fa_l);
    set_bone(&mut bone_mats, i_ha_l, m_ha_l);

    let hand_r_local = m_ha_r.transform_point3(p_ha_r + Vec3::new(-0.015, -0.025, -0.030));
    let forearm_l_local = m_fa_l.transform_point3(p_fa_l.lerp(p_ha_l, 0.45));
    let head_local_mouth = m_head.transform_point3(p_head + Vec3::new(0.0, 0.0535, -0.110));

    HumanPoseResult {
        bone_mats,
        hip_y,
        hand_r_local,
        forearm_l_local,
        head_local_mouth,
    }
}

pub fn build_animal_draw_parts(
    biome: BiomeId,
    spline: &RouteSpline,
    animals: &[DynamicAnimal],
    cam_pos: Vec3,
    model_skeletons: &HashMap<ModelId, SkeletonInfo>,
    out: &mut Vec<RiderPartDraw>,
) {
    if animals.is_empty() {
        return;
    }
    let road_hw = biome.road_half_width();
    let total = spline.total_length_m;
    let max_dist_sq = 185.0_f32 * 185.0_f32;
    let max_human_dist_sq = 115.0_f32 * 115.0_f32;

    for (idx, a) in animals.iter().enumerate() {
        let is_rambla_human = matches!(
            a.species,
            AnimalSpecies::RamblaWalker | AnimalSpecies::RamblaSitter
        );
        let s_c = spline.sample(a.dist_m);
        let y_c = terrain_offset_y(biome, a.lat_m, a.dist_m, road_hw);
        let pos_c = if a.species == AnimalSpecies::RamblaSitter {
            s_c.pos + s_c.right * (a.lat_m - 0.02) + Vec3::Y * 0.18
        } else {
            s_c.pos + s_c.right * a.lat_m + Vec3::Y * (y_c - if is_rambla_human { 0.005 } else { 0.025 })
        };
        let dist_sq = pos_c.distance_squared(cam_pos);
        if dist_sq > if is_rambla_human { max_human_dist_sq } else { max_dist_sq } {
            continue;
        }

        let t = a.anim_time + a.phase_seed;
        let idle_head_yaw = 0.24 * (t * 0.85).sin() + 0.11 * (t * 1.9).cos();
        let model_id = a.species.model_id(a.variant);

        if is_rambla_human {
            let seated = a.species == AnimalSpecies::RamblaSitter;
            let has_mate = (a.variant % 2 == 1) || (idx == 0 && !seated);
            let sip_pulse = if has_mate {
                let periodic = (0.5 + 0.5 * (t * 0.55).sin()).powf(4.0) * 0.85;
                a.eat_weight.max(periodic)
            } else {
                0.0
            };
            let pose = compute_rambla_human_bones(
                seated,
                has_mate,
                a.walk_phase,
                a.walk_weight,
                sip_pulse,
                t,
                idle_head_yaw,
                model_skeletons.get(&model_id),
            );
            let fwd_3d = (s_c.tangent * a.rel_yaw.cos() + s_c.right * a.rel_yaw.sin()).normalize_or_zero();
            let z_back = -fwd_3d;
            let x_right = Vec3::Y.cross(z_back).normalize_or_zero();
            let y_up = z_back.cross(x_right).normalize_or_zero();
            let root_pos = pos_c + y_up * (pose.hip_y * a.scale);
            let transform = Mat4::from_cols(
                x_right.extend(0.0),
                y_up.extend(0.0),
                z_back.extend(0.0),
                root_pos.extend(1.0),
            ) * Mat4::from_scale(Vec3::splat(a.scale));

            let pal = rambla_human_palette(a.variant);
            let obj_id = 80 + ((idx as u32) % 96);
            out.push(RiderPartDraw {
                model: model_id,
                transform,
                jersey_primary: pal.shirt_primary,
                jersey_secondary: pal.shirt_secondary,
                jersey_accent: pal.shirt_accent,
                jersey_design: JerseyDesign::ClassicPanel,
                helmet_color: [1.0; 4],
                helmet_accent: [1.0; 4],
                frame_color: [1.0; 4],
                shorts_color: Some(pal.shorts),
                skin_color: Some(pal.skin),
                hair_color: Some(pal.hair),
                shoe_main_color: Some(pal.shoe_main),
                shoe_accent_color: Some(pal.shoe_accent),
                hide_helmet: false,
                object_id: obj_id,
                skin_pose_r: [0.0, 0.0, 0.0, 8.0],
                skin_pose_l: [0.0; 4],
                bone_matrices: Some(pose.bone_mats),
            });

            if has_mate {
                let upright_basis = Mat4::from_cols(
                    x_right.extend(0.0),
                    y_up.extend(0.0),
                    z_back.extend(0.0),
                    Vec3::ZERO.extend(1.0),
                );
                let mate_world = transform.transform_point3(pose.hand_r_local);
                let mate_xform = Mat4::from_translation(mate_world)
                    * upright_basis
                    * Mat4::from_rotation_x(0.16 * sip_pulse)
                    * Mat4::from_scale(Vec3::splat(a.scale));
                out.push(RiderPartDraw {
                    model: ModelId::RamblaMate,
                    transform: mate_xform,
                    jersey_primary: [1.0; 4],
                    jersey_secondary: [1.0; 4],
                    jersey_accent: [1.0; 4],
                    jersey_design: JerseyDesign::ClassicPanel,
                    helmet_color: [1.0; 4],
                    helmet_accent: [1.0; 4],
                    frame_color: [1.0; 4],
                    shorts_color: None,
                    skin_color: None,
                    hair_color: None,
                    shoe_main_color: None,
                    shoe_accent_color: None,
                    hide_helmet: false,
                    object_id: obj_id,
                    skin_pose_r: [0.0; 4],
                    skin_pose_l: [0.0; 4],
                    bone_matrices: None,
                });

                let termo_world = transform.transform_point3(pose.forearm_l_local)
                    + x_right * (-0.025 * a.scale)
                    + y_up * (0.020 * a.scale);
                let termo_xform = Mat4::from_translation(termo_world)
                    * upright_basis
                    * Mat4::from_rotation_x(0.18)
                    * Mat4::from_scale(Vec3::splat(a.scale));
                out.push(RiderPartDraw {
                    model: ModelId::RamblaTermo,
                    transform: termo_xform,
                    jersey_primary: [1.0; 4],
                    jersey_secondary: [1.0; 4],
                    jersey_accent: [1.0; 4],
                    jersey_design: JerseyDesign::ClassicPanel,
                    helmet_color: [1.0; 4],
                    helmet_accent: [1.0; 4],
                    frame_color: [1.0; 4],
                    shorts_color: None,
                    skin_color: None,
                    hair_color: None,
                    shoe_main_color: None,
                    shoe_accent_color: None,
                    hide_helmet: false,
                    object_id: obj_id,
                    skin_pose_r: [0.0; 4],
                    skin_pose_l: [0.0; 4],
                    bone_matrices: None,
                });
            }
            continue;
        }

        // Sample terrain 0.55m ahead along the animal's heading so hooves align with hillside slope
        let step_ahead = 0.55_f32;
        let d_ahead = (a.dist_m + step_ahead * a.rel_yaw.cos()).rem_euclid(total);
        let lat_ahead = a.lat_m + step_ahead * a.rel_yaw.sin();
        let s_f = spline.sample(d_ahead);
        let y_f = terrain_offset_y(biome, lat_ahead, d_ahead, road_hw);
        let pos_f = s_f.pos + s_f.right * lat_ahead + Vec3::Y * (y_f - 0.025);

        let fwd_3d = (pos_f - pos_c).normalize_or_zero();
        let right_3d = Vec3::Y.cross(fwd_3d).normalize_or_zero();
        let up_3d = fwd_3d.cross(right_3d).normalize_or_zero();

        let transform = Mat4::from_cols(
            right_3d.extend(0.0),
            up_3d.extend(0.0),
            fwd_3d.extend(0.0),
            pos_c.extend(1.0),
        ) * Mat4::from_scale(Vec3::splat(a.scale));

        let (skin_pose_r, skin_pose_l, bone_matrices) =
            if let Some(skel) = model_skeletons.get(&model_id) {
                let quad_bones = compute_quadruped_bones(
                    a.species,
                    a.walk_phase,
                    a.walk_weight,
                    a.eat_weight,
                    t,
                    idle_head_yaw,
                    skel,
                );
                ([0.0, 0.0, 0.0, 8.0], [0.0; 4], Some(quad_bones))
            } else {
                (
                    [
                        a.walk_phase,
                        a.walk_weight,
                        a.eat_weight,
                        a.species.skin_mode(),
                    ],
                    [
                        t,
                        idle_head_yaw,
                        a.species.eat_pitch_max_rad(),
                        a.species.leg_swing_amp_rad(),
                    ],
                    None,
                )
            };

        out.push(RiderPartDraw {
            model: model_id,
            transform,
            jersey_primary: [1.0; 4],
            jersey_secondary: [1.0; 4],
            jersey_accent: [1.0; 4],
            jersey_design: JerseyDesign::ClassicPanel,
            helmet_color: [1.0; 4],
            helmet_accent: [1.0; 4],
            frame_color: [1.0; 4],
            shorts_color: None,
            skin_color: None,
            hair_color: None,
            shoe_main_color: None,
            shoe_accent_color: None,
            hide_helmet: false,
            object_id: 80 + ((idx as u32) % 96),
            skin_pose_r,
            skin_pose_l,
            bone_matrices,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_rider_skinned_meshes_are_single_manifold_and_rigged() {
        use std::collections::HashSet;

        const QUADRUPED_BONES: [&str; 13] = [
            "Pelvis",
            "Chest",
            "Neck",
            "Head",
            "Tail",
            "FrontLeg_L_Upper",
            "FrontLeg_L_Lower",
            "FrontLeg_R_Upper",
            "FrontLeg_R_Lower",
            "BackLeg_L_Upper",
            "BackLeg_L_Lower",
            "BackLeg_R_Upper",
            "BackLeg_R_Lower",
        ];
        const PEDESTRIAN_BONES: [&str; 16] = [
            "Pelvis",
            "Spine",
            "Neck",
            "Head",
            "UpperArm_L",
            "Forearm_L",
            "Hand_L",
            "UpperArm_R",
            "Forearm_R",
            "Hand_R",
            "Thigh_L",
            "Calf_L",
            "Foot_L",
            "Thigh_R",
            "Calf_R",
            "Foot_R",
        ];

        fn find_root(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        fn union_nodes(parent: &mut [usize], a: usize, b: usize) {
            let ra = find_root(parent, a);
            let rb = find_root(parent, b);
            if ra != rb {
                parent[ra] = rb;
            }
        }

        let assets = crate::assets::AssetBank::load_embedded();
        let mut checks: Vec<(ModelId, &[&str])> = Vec::with_capacity(20);
        for v in 0..4u8 {
            checks.push((ModelId::Horse(v), &QUADRUPED_BONES));
            checks.push((ModelId::Cow(v), &QUADRUPED_BONES));
            checks.push((ModelId::Sheep(v), &QUADRUPED_BONES));
            checks.push((ModelId::Mulita(v), &QUADRUPED_BONES));
            checks.push((ModelId::RamblaPedestrian(v), &PEDESTRIAN_BONES));
        }

        for (model_id, expected_bones) in checks {
            let model = assets
                .models
                .get(&model_id)
                .unwrap_or_else(|| panic!("missing embedded model {model_id:?}"));
            let skel = model
                .skeleton
                .as_ref()
                .unwrap_or_else(|| panic!("{model_id:?} must have a glTF skeleton"));
            assert_eq!(
                skel.bone_names.len(),
                expected_bones.len(),
                "{model_id:?} expected {} bones, got {} ({:?})",
                expected_bones.len(),
                skel.bone_names.len(),
                skel.bone_names
            );
            for &bname in expected_bones {
                assert!(
                    skel.bone_index(bname).is_some(),
                    "{model_id:?} missing canonical bone '{bname}'"
                );
            }

            // Merge vertices across all MeshSections by quantized position (1e-4 m) and check
            // connected components via union-find + verify zero unweighted vertices
            let mut pos_to_id: HashMap<(i64, i64, i64), usize> = HashMap::new();
            let mut parent: Vec<usize> = Vec::new();
            let mut unweighted_verts = 0usize;
            let mut used_joints: HashSet<u8> = HashSet::new();
            let bone_count = skel.bone_names.len() as u8;

            for sec in &model.sections {
                assert_eq!(
                    sec.vertices.len(),
                    sec.skin_weights.len(),
                    "{model_id:?} skin_weights length mismatch"
                );
                let mut local_ids = Vec::with_capacity(sec.vertices.len());
                for (v, sw) in sec.vertices.iter().zip(sec.skin_weights.iter()) {
                    let key = (
                        (v.pos[0] * 10_000.0).round() as i64,
                        (v.pos[1] * 10_000.0).round() as i64,
                        (v.pos[2] * 10_000.0).round() as i64,
                    );
                    let id = *pos_to_id.entry(key).or_insert_with(|| {
                        let next = parent.len();
                        parent.push(next);
                        next
                    });
                    local_ids.push(id);

                    let w_sum: u32 = sw.weights.iter().map(|&w| w as u32).sum();
                    if w_sum == 0 {
                        unweighted_verts += 1;
                    }
                    for (&j, &w) in sw.joints.iter().zip(sw.weights.iter()) {
                        if w > 0 {
                            assert!(
                                j < bone_count,
                                "{model_id:?} has out-of-range joint index {j} >= {bone_count}"
                            );
                            used_joints.insert(j);
                        }
                    }
                }
                for tri in sec.indices.chunks_exact(3) {
                    let a = local_ids[tri[0] as usize];
                    let b = local_ids[tri[1] as usize];
                    let c = local_ids[tri[2] as usize];
                    union_nodes(&mut parent, a, b);
                    union_nodes(&mut parent, b, c);
                }
            }

            assert!(
                !parent.is_empty(),
                "{model_id:?} must contain non-empty geometry"
            );
            let mut roots = HashSet::new();
            for i in 0..parent.len() {
                roots.insert(find_root(&mut parent, i));
            }
            assert_eq!(
                roots.len(),
                1,
                "{model_id:?} must be 1 single connected mesh, found {} components",
                roots.len()
            );
            assert_eq!(
                unweighted_verts, 0,
                "{model_id:?} has {unweighted_verts} unweighted vertices"
            );
            assert_eq!(
                used_joints.len(),
                expected_bones.len(),
                "{model_id:?} expected all {} bones weighted, only {} referenced",
                expected_bones.len(),
                used_joints.len()
            );
        }
    }

    #[test]
    fn rambla_human_rig_poses_stand_sit_and_sip_cleanly() {
        let assets = crate::assets::AssetBank::load_embedded();
        for variant in 0..4u8 {
            let model = assets.get(ModelId::RamblaPedestrian(variant));
            let skel = model.skeleton.as_ref().expect("pedestrian skeleton");
            let i_fo_r = skel.bone_index("Foot_R").expect("Foot_R");
            let i_th_r = skel.bone_index("Thigh_R").expect("Thigh_R");
            let i_ca_r = skel.bone_index("Calf_R").expect("Calf_R");
            let i_pelvis = skel.bone_index("Pelvis").expect("Pelvis");
            let foot_r_bind = skel.bind_positions[i_fo_r];
            let knee_r_bind = skel.bind_positions[i_ca_r];
            let pelvis_bind = skel.bind_positions[i_pelvis];

            // 1. Standing pose plants feet flush at rest height (ankle at ~0.078 -> sole at 0.00)
            let stand = compute_rambla_human_bones(false, false, 0.0, 0.0, 0.0, 0.0, 0.0, Some(skel));
            let foot_r_world_y = stand.hip_y + stand.bone_mats[i_fo_r].transform_point3(foot_r_bind).y;
            assert!(
                (foot_r_world_y - foot_r_bind.y).abs() < 0.015,
                "variant {variant} standing ankle height should plant shoe sole on ground, got y={foot_r_world_y}"
            );

            // 2. Sipping brings right hand close to mouth compared to relaxed mate carry
            let carry = compute_rambla_human_bones(false, true, 0.0, 0.0, 0.0, 0.0, 0.0, Some(skel));
            let sip = compute_rambla_human_bones(false, true, 0.0, 0.0, 1.0, 0.0, 0.0, Some(skel));
            let carry_dist = carry.hand_r_local.distance(carry.head_local_mouth);
            let sip_dist = sip.hand_r_local.distance(sip.head_local_mouth);
            assert!(
                sip_dist < carry_dist && sip_dist < 0.25,
                "variant {variant} sipping must bring mate near mouth (carry={carry_dist:.3}, sip={sip_dist:.3})"
            );

            // 3. Seated pose places feet cleanly on sidewalk, pelvis on bench (~0.46..0.55m), and knees forward
            let sit = compute_rambla_human_bones(true, true, 0.0, 0.0, 0.5, 1.0, 0.0, Some(skel));
            let sit_foot_y = sit.hip_y + sit.bone_mats[i_fo_r].transform_point3(foot_r_bind).y;
            assert!(
                (sit_foot_y - foot_r_bind.y).abs() < 0.015,
                "variant {variant} seated ankle height should rest shoe sole on sidewalk, got y={sit_foot_y}"
            );
            let sit_pelvis_y = sit.hip_y + sit.bone_mats[i_pelvis].transform_point3(pelvis_bind).y;
            assert!(
                (0.45..=0.56).contains(&sit_pelvis_y),
                "variant {variant} seated pelvis should sit on bench height, got y={sit_pelvis_y:.3}"
            );
            let sit_knee = sit.bone_mats[i_th_r].transform_point3(knee_r_bind);
            assert!(
                sit_knee.z < -0.35,
                "variant {variant} seated thigh should extend forward (-Z) onto bench, got knee={sit_knee:?}"
            );
        }
    }

    #[test]
    fn quadruped_skeletal_bones_walk_and_graze_cleanly() {
        let assets = crate::assets::AssetBank::load_embedded();
        let species_cases = [
            (AnimalSpecies::Horse, ModelId::Horse(0), 0.35_f32),
            (AnimalSpecies::Cow, ModelId::Cow(0), 0.28_f32),
            (AnimalSpecies::Sheep, ModelId::Sheep(0), 0.15_f32),
            (AnimalSpecies::Mulita, ModelId::Mulita(0), 0.02_f32),
        ];

        for (species, model_id, min_graze_drop) in species_cases {
            let model = assets.get(model_id);
            let skel = model.skeleton.as_ref().expect("quadruped skeleton");
            let i_head = skel.bone_index("Head").expect("Head");
            let i_fr_l = skel.bone_index("FrontLeg_R_Lower").expect("FrontLeg_R_Lower");
            let i_bl_l = skel.bone_index("BackLeg_L_Lower").expect("BackLeg_L_Lower");

            // Find front-most snout vertex (max Z) and front-right hoof vertex (min Y near FrontLeg_R_Lower)
            let mut snout_bind = skel.bind_positions[i_head];
            for sec in &model.sections {
                for v in &sec.vertices {
                    if v.pos[2] > snout_bind.z {
                        snout_bind = Vec3::from(v.pos);
                    }
                }
            }
            let p_fr_l = skel.bind_positions[i_fr_l];
            let p_bl_l = skel.bind_positions[i_bl_l];
            let fr_hoof_bind = Vec3::new(p_fr_l.x, 0.0, p_fr_l.z);
            let bl_hoof_bind = Vec3::new(p_bl_l.x, 0.0, p_bl_l.z);

            let idle = compute_quadruped_bones(species, 0.0, 0.0, 0.0, 0.0, 0.0, skel);
            let graze = compute_quadruped_bones(species, 0.0, 0.0, 1.0, 0.0, 0.0, skel);
            let walk_a = compute_quadruped_bones(
                species,
                std::f32::consts::FRAC_PI_2,
                1.0,
                0.0,
                0.5,
                0.0,
                skel,
            );
            let walk_b = compute_quadruped_bones(
                species,
                3.0 * std::f32::consts::FRAC_PI_2,
                1.0,
                0.0,
                0.5,
                0.0,
                skel,
            );

            for mats in [&idle, &graze, &walk_a, &walk_b] {
                for m in mats {
                    assert!(m.is_finite(), "{species:?} bone matrix must be finite");
                }
            }

            // Grazing lowers snout substantially toward pasture grass while front hoof stays planted
            let idle_snout_y = idle[i_head].transform_point3(snout_bind).y;
            let graze_snout_y = graze[i_head].transform_point3(snout_bind).y;
            assert!(
                graze_snout_y < idle_snout_y - min_graze_drop,
                "{species:?} grazing must lower snout toward grass (idle={idle_snout_y:.3}, graze={graze_snout_y:.3})"
            );
            let graze_hoof_y = graze[i_fr_l].transform_point3(fr_hoof_bind).y;
            assert!(
                graze_hoof_y.abs() < 0.06,
                "{species:?} front hoof must remain planted near ground while grazing, got y={graze_hoof_y:.3}"
            );

            // Walking swings front-right and back-left legs smoothly through opposite Z excursions
            let fr_a_z = walk_a[i_fr_l].transform_point3(fr_hoof_bind).z;
            let fr_b_z = walk_b[i_fr_l].transform_point3(fr_hoof_bind).z;
            let bl_a_z = walk_a[i_bl_l].transform_point3(bl_hoof_bind).z;
            let bl_b_z = walk_b[i_bl_l].transform_point3(bl_hoof_bind).z;
            assert!(
                (fr_a_z - fr_b_z).abs() > 0.04,
                "{species:?} walking must swing front-right leg along Z (a={fr_a_z:.3}, b={fr_b_z:.3})"
            );
            assert!(
                (bl_a_z - bl_b_z).abs() > 0.01,
                "{species:?} walking must swing back-left leg along Z (a={bl_a_z:.3}, b={bl_b_z:.3})"
            );
        }
    }

    #[test]
    fn rider_customization_selects_models_headgear_and_tier_mask() {
        let mask = pack_cyclist_bone_tier_mask(None);
        assert!(!f32::from_bits(mask).is_nan());
        // Fallback bone indices: 0=Pelvis(3), 1=Spine(3), 2=Neck(1), 3=Head(0),
        // 6=Hand_L(0), 9=Hand_R(0), 12=Foot_L(0), 15=Foot_R(0), 10=Thigh_L(2), 13=Thigh_R(2)
        assert_eq!((mask >> (0 * 2)) & 3, 3);
        assert_eq!((mask >> (1 * 2)) & 3, 3);
        assert_eq!((mask >> (2 * 2)) & 3, 1);
        assert_eq!((mask >> (3 * 2)) & 3, 0);
        assert_eq!((mask >> (6 * 2)) & 3, 0);
        assert_eq!((mask >> (9 * 2)) & 3, 0);
        assert_eq!((mask >> (10 * 2)) & 3, 2);
        assert_eq!((mask >> (12 * 2)) & 3, 0);
        assert_eq!((mask >> (13 * 2)) & 3, 2);
        assert_eq!((mask >> (15 * 2)) & 3, 0);

        let spline = RouteSpline::for_biome(BiomeId::MountainClimb);
        let mut profile = default_player_profile();
        profile.body_type = BodyType::Female;
        profile.body_build = 0.75;
        profile.frame_style = BikeFrameStyle::AeroCarbon;
        profile.wheel_style = WheelStyle::TriSpoke;
        profile.jersey_design = JerseyDesign::PolkaDots;
        profile.headgear_style = HeadgearStyle::CyclingCap;

        let mut parts = Vec::new();
        build_rider_draw_parts(
            BiomeId::MountainClimb,
            &spline,
            10.0,
            0.7,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            RiderPoseMode::GearPreview(0.5),
            &profile,
            230,
            None,
            &mut parts,
        );
        assert!(parts.iter().any(|p| p.model == ModelId::BikeFrameAero));
        assert_eq!(
            parts.iter().filter(|p| p.model == ModelId::BikeWheelTriSpoke).count(),
            2
        );
        let body = parts
            .iter()
            .find(|p| p.model == ModelId::RiderBodyFemale)
            .expect("female body");
        assert!((body.skin_pose_r[0] - 0.75).abs() < 1e-6);
        assert_eq!(body.skin_pose_r[1].to_bits(), mask);
        assert_eq!(body.jersey_design, JerseyDesign::PolkaDots);
        assert!(parts.iter().any(|p| p.model == ModelId::HeadgearCyclingCap));

        // HeadgearStyle::None omits any headgear draw part
        profile.headgear_style = HeadgearStyle::None;
        parts.clear();
        build_rider_draw_parts(
            BiomeId::MountainClimb,
            &spline,
            10.0,
            0.7,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            RiderPoseMode::Pedaling,
            &profile,
            230,
            None,
            &mut parts,
        );
        assert!(!parts.iter().any(|p| matches!(
            p.model,
            ModelId::HeadgearAeroHelmet
                | ModelId::HeadgearClassicHelmet
                | ModelId::HeadgearCyclingCap
                | ModelId::HeadgearTtHelmet
        )));
    }

    #[test]
    fn wheels_and_planted_shoe_rest_flush_on_road_across_biomes_styles_and_poses() {
        let assets = crate::assets::AssetBank::load_embedded();
        let mut profile = default_player_profile();
        let mut parts = Vec::new();

        for biome in BiomeId::ALL {
            let spline = RouteSpline::for_biome(biome);
            let test_dists = [
                spline.hero_start_dist_m,
                spline.hero_start_dist_m + 37.3,
                spline.total_length_m * 0.25 + 1.8,
                spline.total_length_m * 0.62 + 2.7,
            ];
            let showcase_lat = match biome {
                BiomeId::CoastalPromenade => 2.15,
                BiomeId::MountainClimb => 0.72,
                BiomeId::RollingRuralGravel => 0.78,
            };
            let riding_lat = biome.player_lane_lat_m();

            for &wheel_style in WheelStyle::ALL {
                profile.wheel_style = wheel_style;
                let wheel_model_id = match wheel_style {
                    WheelStyle::ClassicSpoked => ModelId::BikeWheel,
                    WheelStyle::DeepAero => ModelId::BikeWheelAero,
                    WheelStyle::TriSpoke => ModelId::BikeWheelTriSpoke,
                    WheelStyle::GravelKnobby => ModelId::BikeWheelGravel,
                };
                let wheel_mesh = assets.models.get(&wheel_model_id).expect("wheel model");

                for &dist in &test_dists {
                    // Build test scenarios: Pedaling (upright + leaned + oncoming), MenuStopped, GearPreview x 8 yaw angles
                    let mut scenarios: Vec<(f32, f32, f32, f32, RiderPoseMode, String)> = vec![
                        (riding_lat, 1.0, 0.35, 0.0, RiderPoseMode::Pedaling, "Pedaling(upright)".into()),
                        (riding_lat, 1.0, 1.15, 0.18, RiderPoseMode::Pedaling, "Pedaling(lean+0.18)".into()),
                        (riding_lat, 1.0, 2.05, -0.24, RiderPoseMode::Pedaling, "Pedaling(lean-0.24)".into()),
                        (-1.15, -1.0, 0.72, 0.0, RiderPoseMode::Pedaling, "Pedaling(oncoming)".into()),
                        (showcase_lat, 1.0, 0.0, 0.0, RiderPoseMode::MenuStopped, "MenuStopped".into()),
                    ];
                    for yi in 0..8 {
                        let yaw = (yi as f32) * std::f32::consts::FRAC_PI_4;
                        scenarios.push((
                            showcase_lat,
                            1.0,
                            0.0,
                            0.0,
                            RiderPoseMode::GearPreview(yaw),
                            format!("GearPreview({}deg)", yi * 45),
                        ));
                    }

                    for (lat, dir, wheel_rad, lean_rad, pose, label) in scenarios {
                        parts.clear();
                        build_rider_draw_parts(
                            biome,
                            &spline,
                            dist,
                            lat,
                            dir,
                            wheel_rad,
                            0.4,
                            lean_rad,
                            0.0,
                            pose,
                            &profile,
                            230,
                            None,
                            &mut parts,
                        );
                        let wheel_parts: Vec<&RiderPartDraw> = parts
                            .iter()
                            .filter(|p| p.model == wheel_model_id)
                            .collect();
                        assert_eq!(wheel_parts.len(), 2, "expected rear and front wheels");

                        for (wi, wp) in wheel_parts.iter().enumerate() {
                            let wheel_name = if wi == 0 { "rear" } else { "front" };
                            let hub_world = wp.transform.transform_point3(Vec3::ZERO);
                            let road_at_hub = road_surface_y_at_xz(
                                biome,
                                &spline,
                                dist,
                                hub_world.x,
                                hub_world.z,
                            )
                            .unwrap_or_else(|| road_surface_point_y(biome, &spline, dist, lat));

                            let mut min_vert_pos = Vec3::splat(f32::MAX);
                            let mut min_clearance_to_local_road = f32::MAX;
                            for sec in &wheel_mesh.sections {
                                for v in &sec.vertices {
                                    let pw = wp.transform.transform_point3(Vec3::from(v.pos));
                                    if pw.y < min_vert_pos.y {
                                        min_vert_pos = pw;
                                    }
                                    // Check vertical clearance directly over the road triangle at this vertex's XZ
                                    if pw.y < hub_world.y - 0.25 {
                                        let road_here = road_surface_y_at_xz(
                                            biome, &spline, dist, pw.x, pw.z,
                                        )
                                        .unwrap_or(road_at_hub);
                                        let clearance = pw.y - road_here;
                                        if clearance < min_clearance_to_local_road {
                                            min_clearance_to_local_road = clearance;
                                        }
                                    }
                                }
                            }

                            let road_at_lowest = road_surface_y_at_xz(
                                biome,
                                &spline,
                                dist,
                                min_vert_pos.x,
                                min_vert_pos.z,
                            )
                            .unwrap_or(road_at_hub);
                            let lowest_vert_clearance = min_vert_pos.y - road_at_lowest;
                            assert!(
                                min_clearance_to_local_road >= -0.001,
                                "{biome:?} {wheel_style:?} {label} {wheel_name} wheel at d={dist:.1}: clips road by {:.2} mm (min_clearance={min_clearance_to_local_road:.5})",
                                -min_clearance_to_local_road * 1000.0
                            );
                            assert!(
                                min_clearance_to_local_road <= 0.008,
                                "{biome:?} {wheel_style:?} {label} {wheel_name} wheel at d={dist:.1}: floats {:.2} mm above road",
                                min_clearance_to_local_road * 1000.0
                            );
                            assert!(
                                lowest_vert_clearance >= -0.001 && lowest_vert_clearance <= 0.008,
                                "{biome:?} {wheel_style:?} {label} {wheel_name} wheel at d={dist:.1}: lowest-vertex clearance={:.2} mm outside [-1, +8] mm",
                                lowest_vert_clearance * 1000.0
                            );
                        }
                    }
                }
            }

            // Verify planted left shoe sole in MenuStopped & GearPreview rests flush on the road
            for body_type in [BodyType::Male, BodyType::Female] {
                let body_id = match body_type {
                    BodyType::Male => ModelId::RiderBodyMale,
                    BodyType::Female => ModelId::RiderBodyFemale,
                };
                let body_mesh = assets.models.get(&body_id).expect("body model");
                let skel = body_mesh.skeleton.as_ref().expect("body skeleton");
                let foot_l_idx = skel.bone_index("Foot_L").expect("Foot_L bone") as u8;

                profile.body_type = body_type;
                profile.wheel_style = WheelStyle::ClassicSpoked;
                parts.clear();
                build_rider_draw_parts(
                    biome,
                    &spline,
                    spline.hero_start_dist_m,
                    showcase_lat,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    RiderPoseMode::MenuStopped,
                    &profile,
                    230,
                    Some(skel),
                    &mut parts,
                );
                let body_part = parts
                    .iter()
                    .find(|p| p.model == body_id)
                    .expect("body draw part");
                let bones = body_part.bone_matrices.expect("bone matrices");

                let mut min_shoe_clearance = f32::MAX;
                for sec in &body_mesh.sections {
                    for (v, sw) in sec.vertices.iter().zip(sec.skin_weights.iter()) {
                        let mut w_foot = 0.0_f32;
                        for k in 0..4 {
                            if sw.joints[k] == foot_l_idx {
                                w_foot += sw.weights[k] as f32 / 255.0;
                            }
                        }
                        if w_foot < 0.5 {
                            continue;
                        }
                        let mut skinned = Vec3::ZERO;
                        let p_local = Vec3::from(v.pos);
                        for k in 0..4 {
                            let wk = sw.weights[k] as f32 / 255.0;
                            if wk > 0.0 {
                                let ji = (sw.joints[k] as usize).min(MAX_CYCLIST_BONES - 1);
                                skinned += bones[ji].transform_point3(p_local) * wk;
                            }
                        }
                        let pw = body_part.transform.transform_point3(skinned);
                        let road_here = road_surface_y_at_xz(
                            biome,
                            &spline,
                            spline.hero_start_dist_m,
                            pw.x,
                            pw.z,
                        )
                        .unwrap_or_else(|| {
                            road_surface_point_y(
                                biome,
                                &spline,
                                spline.hero_start_dist_m,
                                showcase_lat,
                            )
                        });
                        min_shoe_clearance = min_shoe_clearance.min(pw.y - road_here);
                    }
                }
                assert!(
                    min_shoe_clearance >= -0.005 && min_shoe_clearance <= 0.012,
                    "{biome:?} {body_type:?} MenuStopped planted left shoe sole clearance = {:.2} mm (expected flush near road)",
                    min_shoe_clearance * 1000.0
                );
            }
        }
    }
}

#[allow(dead_code)]
fn _keep_quat(_: Quat) {}
