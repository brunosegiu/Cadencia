use egui::{
    Align2, Color32, CornerRadius, CursorIcon, FontFamily, FontId, Pos2, Rect, Sense, Shape,
    Stroke, StrokeKind, Ui, Vec2,
};

use crate::customization::{
    rgba_to_rgb_u8, BikeFrameStyle, BodyType, ColorSwatch, GearTab, HeadgearStyle, JerseyDesign,
    WheelStyle, FRAME_SWATCHES, HAIR_SWATCHES, HEADGEAR_SWATCHES, JERSEY_SWATCHES,
    SHORTS_SWATCHES, SKIN_SWATCHES,
};
use crate::world::riders::{default_player_profile, RiderProfile};

use super::{
    draw_back_pill, draw_double_outlined_title, draw_menu_card_frame, draw_outlined_text, tr,
    was_tapped, AppScreen, HudActions, HudState, Language,
};

const INK: Color32 = Color32::from_rgb(24, 20, 16);
const CREAM: Color32 = Color32::from_rgb(245, 241, 232);
const PARCHMENT: Color32 = Color32::from_rgb(206, 198, 182);
const MUTED: Color32 = Color32::from_rgb(154, 148, 136);
const SELECTED_TAB_FILL: Color32 = Color32::from_rgb(206, 92, 58);
const GOLD_RIM: Color32 = Color32::from_rgb(246, 226, 168);

fn panel_bg() -> Color32 {
    Color32::from_rgba_unmultiplied(34, 34, 28, 236)
}
fn card_bg() -> Color32 {
    Color32::from_rgba_unmultiplied(50, 48, 40, 232)
}
fn card_hover() -> Color32 {
    Color32::from_rgba_unmultiplied(64, 60, 50, 242)
}
fn selected_fill() -> Color32 {
    Color32::from_rgba_unmultiplied(54, 114, 148, 244)
}

/// Turntable yaw presets relative to the default Gear Editor 3/4 front stance (`yaw_rot = -2.40`).
const ANGLE_PRESETS: [(&str, &str, f32); 4] = [
    ("3/4 Front", "3/4 Frontal", 0.0),
    ("Side", "Lateral", 0.83),
    ("3/4 Back", "3/4 Trasera", 1.62),
    ("Back", "Trasera", 2.40),
];

fn rgba_to_color32(rgba: [f32; 4]) -> Color32 {
    let [r, g, b] = rgba_to_rgb_u8(rgba);
    Color32::from_rgb(r, g, b)
}

fn rgba_approx_eq(a: [f32; 4], b: [f32; 4]) -> bool {
    (a[0] - b[0]).abs() < 0.025 && (a[1] - b[1]).abs() < 0.025 && (a[2] - b[2]).abs() < 0.025
}

fn active_swatch_name<'a>(swatches: &'a [ColorSwatch], current: [f32; 4], lang: Language) -> &'a str {
    for sw in swatches {
        if rgba_approx_eq(sw.rgba, current) {
            return match lang {
                Language::English => sw.name_en,
                Language::Spanish => sw.name_es,
            };
        }
    }
    tr(lang, "Custom", "Personalizado")
}

fn shade_color(c: Color32, factor: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (c.r() as f32 * factor).clamp(0.0, 255.0) as u8,
        (c.g() as f32 * factor).clamp(0.0, 255.0) as u8,
        (c.b() as f32 * factor).clamp(0.0, 255.0) as u8,
        c.a(),
    )
}

fn with_alpha(c: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
}

fn is_light_color(c: Color32) -> bool {
    let luma = 0.299 * c.r() as f32 + 0.587 * c.g() as f32 + 0.114 * c.b() as f32;
    luma > 168.0
}

fn wrap_yaw_angle(mut rad: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    let pi = std::f32::consts::PI;
    rad = (rad + pi).rem_euclid(tau) - pi;
    if rad <= -pi {
        rad += tau;
    }
    rad
}

fn angular_distance(a: f32, b: f32) -> f32 {
    wrap_yaw_angle(a - b).abs()
}

fn was_gear_tapped(ui: &Ui, resp: &egui::Response) -> bool {
    if resp.clicked() {
        return true;
    }
    let is_short_tap = ui.input(|i| {
        if i.pointer.any_released() {
            let drag_dist = i
                .pointer
                .press_origin()
                .zip(i.pointer.latest_pos())
                .map(|(a, b)| a.distance(b))
                .unwrap_or(0.0);
            drag_dist < 8.0
        } else {
            false
        }
    });
    is_short_tap && was_tapped(ui, resp)
}

fn next_rand_u64(state: &mut u64) -> u64 {
    let mut x = if *state == 0 {
        0x517C_C1B7_2722_0A95
    } else {
        *state
    };
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn pick_slice<'a, T>(state: &mut u64, items: &'a [T]) -> &'a T {
    let idx = (next_rand_u64(state) as usize) % items.len();
    &items[idx]
}

fn randomize_profile(profile: &mut RiderProfile, hud_state: &mut HudState) {
    let seed = &mut hud_state.gear_rand_state;
    profile.body_type = *pick_slice(seed, BodyType::ALL);
    let build_step = ((next_rand_u64(seed) % 17) as f32 - 8.0) / 10.0; // -0.8 .. +0.8
    profile.body_build = build_step.clamp(-1.0, 1.0);

    let skin = pick_slice(seed, SKIN_SWATCHES);
    profile.skin_color = skin.rgba;
    profile.avatar_skin = rgba_to_rgb_u8(skin.rgba);

    let hair = pick_slice(seed, HAIR_SWATCHES);
    profile.hair_color = hair.rgba;
    profile.avatar_hair = rgba_to_rgb_u8(hair.rgba);

    profile.jersey_design = *pick_slice(seed, JerseyDesign::ALL);
    let p_idx = (next_rand_u64(seed) as usize) % JERSEY_SWATCHES.len();
    let mut s_idx = (next_rand_u64(seed) as usize) % JERSEY_SWATCHES.len();
    if s_idx == p_idx {
        s_idx = (s_idx + 1) % JERSEY_SWATCHES.len();
    }
    let mut a_idx = (next_rand_u64(seed) as usize) % JERSEY_SWATCHES.len();
    if a_idx == p_idx || a_idx == s_idx {
        a_idx = (s_idx + 2) % JERSEY_SWATCHES.len();
    }
    profile.jersey_primary = JERSEY_SWATCHES[p_idx].rgba;
    profile.avatar_shirt = rgba_to_rgb_u8(profile.jersey_primary);
    profile.jersey_secondary = JERSEY_SWATCHES[s_idx].rgba;
    profile.jersey_accent = JERSEY_SWATCHES[a_idx].rgba;

    profile.shorts_color = pick_slice(seed, SHORTS_SWATCHES).rgba;

    profile.headgear_style = *pick_slice(seed, HeadgearStyle::ALL);
    let h_idx = (next_rand_u64(seed) as usize) % HEADGEAR_SWATCHES.len();
    let mut ha_idx = (next_rand_u64(seed) as usize) % HEADGEAR_SWATCHES.len();
    if ha_idx == h_idx {
        ha_idx = (ha_idx + 1) % HEADGEAR_SWATCHES.len();
    }
    profile.helmet_color = HEADGEAR_SWATCHES[h_idx].rgba;
    profile.helmet_accent = HEADGEAR_SWATCHES[ha_idx].rgba;

    profile.frame_style = *pick_slice(seed, BikeFrameStyle::ALL);
    profile.frame_color = pick_slice(seed, FRAME_SWATCHES).rgba;
    profile.wheel_style = *pick_slice(seed, WheelStyle::ALL);

    hud_state.invalidate_player_avatar(profile.name);
}

fn reset_profile_to_defaults(profile: &mut RiderProfile, hud_state: &mut HudState) {
    *profile = default_player_profile();
    hud_state.gear_preview_yaw = 0.0;
    hud_state.invalidate_player_avatar(profile.name);
}

fn draw_panel_frame(p: &egui::Painter, rect: Rect, corner: u8) {
    let shadow_rect = rect.translate(Vec2::new(0.0, 6.0)).expand(2.0);
    p.rect_filled(
        shadow_rect,
        CornerRadius::same(corner + 2),
        Color32::from_black_alpha(120),
    );
    p.rect(
        rect,
        CornerRadius::same(corner),
        panel_bg(),
        Stroke::new(2.4, Color32::from_rgba_unmultiplied(18, 16, 14, 240)),
        StrokeKind::Outside,
    );
    p.rect(
        rect.shrink(1.5),
        CornerRadius::same(corner.saturating_sub(1)),
        Color32::TRANSPARENT,
        Stroke::new(1.5, Color32::from_rgba_unmultiplied(192, 184, 164, 175)),
        StrokeKind::Inside,
    );
}

fn draw_option_card_bg(p: &egui::Painter, rect: Rect, selected: bool, hovered: bool, corner: u8) {
    let fill = if selected {
        selected_fill()
    } else if hovered {
        card_hover()
    } else {
        card_bg()
    };
    let outer_stroke = if selected {
        Stroke::new(2.0, INK)
    } else {
        Stroke::new(1.6, Color32::from_rgba_unmultiplied(20, 18, 14, 225))
    };
    let inner_rim = if selected {
        Stroke::new(1.8, GOLD_RIM)
    } else if hovered {
        Stroke::new(1.3, Color32::from_rgba_unmultiplied(220, 212, 192, 185))
    } else {
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(146, 140, 126, 115))
    };
    p.rect(rect, CornerRadius::same(corner), fill, outer_stroke, StrokeKind::Outside);
    p.rect(
        rect.shrink(1.2),
        CornerRadius::same(corner.saturating_sub(1)),
        Color32::TRANSPARENT,
        inner_rim,
        StrokeKind::Inside,
    );
    if selected {
        // Subtle Ligne Claire top-right gold selection dot
        let badge = Pos2::new(rect.max.x - 10.0, rect.min.y + 10.0);
        p.circle(badge, 4.2, GOLD_RIM, Stroke::new(1.3, INK));
    }
}

fn draw_section_header(ui: &mut Ui, title: &str, right_value: Option<&str>, scale: f32) {
    let avail_w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, 20.0 * scale), Sense::hover());
    let p = ui.painter();
    p.text(
        Pos2::new(rect.min.x, rect.center().y),
        Align2::LEFT_CENTER,
        title,
        FontId::new(11.8 * scale, FontFamily::Proportional),
        CREAM,
    );
    if let Some(val) = right_value {
        p.text(
            Pos2::new(rect.max.x, rect.center().y),
            Align2::RIGHT_CENTER,
            val,
            FontId::new(11.2 * scale, FontFamily::Proportional),
            GOLD_RIM,
        );
    }
}

fn draw_swatch_row(
    ui: &mut Ui,
    id_salt: &str,
    swatches: &[ColorSwatch],
    current: [f32; 4],
    lang: Language,
    scale: f32,
    enabled: bool,
) -> Option<[f32; 4]> {
    let mut picked = None;
    let count = swatches.len().max(1);
    let avail_w = ui.available_width();
    let gap = 6.0 * scale;
    let sw_w = ((avail_w - gap * (count as f32 - 1.0)) / count as f32).max(20.0 * scale);
    let sw_h = (if count <= 6 { 30.0 } else { 29.0 }) * scale;
    let (row_rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, sw_h + 6.0 * scale), Sense::hover());

    for (idx, sw) in swatches.iter().enumerate() {
        let x = row_rect.min.x + idx as f32 * (sw_w + gap);
        let rect = Rect::from_min_size(Pos2::new(x, row_rect.min.y + 3.0 * scale), Vec2::new(sw_w, sw_h));
        let sense = if enabled { Sense::click() } else { Sense::hover() };
        let resp = ui.interact(rect, ui.scope_id().with((id_salt, idx)), sense);
        let selected = enabled && rgba_approx_eq(current, sw.rgba);
        let base_col = rgba_to_color32(sw.rgba);
        let fill = if enabled {
            base_col
        } else {
            with_alpha(base_col, 92)
        };
        let p = ui.painter();
        let cr = (6.0 * scale) as u8;

        if enabled {
            p.rect_filled(
                rect.translate(Vec2::new(0.0, 1.5 * scale)),
                CornerRadius::same(cr),
                Color32::from_black_alpha(85),
            );
        }
        p.rect(
            rect,
            CornerRadius::same(cr),
            fill,
            Stroke::new(1.6 * scale, if enabled { INK } else { with_alpha(INK, 120) }),
            StrokeKind::Inside,
        );

        // Flat Ligne Claire upper highlight band
        if enabled {
            let sheen = Rect::from_min_size(
                Pos2::new(rect.min.x + 2.0 * scale, rect.min.y + 2.0 * scale),
                Vec2::new((rect.width() - 4.0 * scale).max(2.0), (rect.height() * 0.24).max(2.5)),
            );
            p.rect_filled(
                sheen,
                CornerRadius::same(cr.saturating_sub(2)),
                Color32::from_white_alpha(44),
            );
        }

        if selected {
            p.rect_stroke(
                rect.expand(2.2 * scale),
                CornerRadius::same(cr + 2),
                Stroke::new(2.2 * scale, GOLD_RIM),
                StrokeKind::Outside,
            );
            let dot_col = if is_light_color(base_col) { INK } else { CREAM };
            p.circle_filled(rect.center(), 3.2 * scale, dot_col);
        } else if enabled && resp.hovered() {
            p.rect_stroke(
                rect.expand(1.5 * scale),
                CornerRadius::same(cr + 1),
                Stroke::new(1.5 * scale, CREAM),
                StrokeKind::Outside,
            );
        }

        let tip = match lang {
            Language::English => sw.name_en,
            Language::Spanish => sw.name_es,
        };
        let resp = resp.on_hover_text(tip);
        if enabled && was_gear_tapped(ui, &resp) {
            picked = Some(sw.rgba);
        }
    }

    picked
}

fn draw_tab_icon(p: &egui::Painter, center: Pos2, tab: GearTab, active: bool, scale: f32) {
    let col = if active { CREAM } else { PARCHMENT };
    let st = Stroke::new(1.5 * scale, col);
    match tab {
        GearTab::Body => {
            p.circle(center + Vec2::new(0.0, -4.5 * scale), 3.3 * scale, Color32::TRANSPARENT, st);
            p.line(
                vec![
                    center + Vec2::new(-5.5 * scale, 6.0 * scale),
                    center + Vec2::new(-4.5 * scale, 0.5 * scale),
                    center + Vec2::new(4.5 * scale, 0.5 * scale),
                    center + Vec2::new(5.5 * scale, 6.0 * scale),
                ],
                st,
            );
        }
        GearTab::Maillot => {
            let pts = vec![
                center + Vec2::new(-4.0 * scale, -6.0 * scale),
                center + Vec2::new(-8.0 * scale, -2.5 * scale),
                center + Vec2::new(-5.5 * scale, 0.5 * scale),
                center + Vec2::new(-4.5 * scale, 6.5 * scale),
                center + Vec2::new(4.5 * scale, 6.5 * scale),
                center + Vec2::new(5.5 * scale, 0.5 * scale),
                center + Vec2::new(8.0 * scale, -2.5 * scale),
                center + Vec2::new(4.0 * scale, -6.0 * scale),
            ];
            p.add(Shape::closed_line(pts, st));
            p.line_segment(
                [center + Vec2::new(0.0, -4.5 * scale), center + Vec2::new(0.0, 5.5 * scale)],
                Stroke::new(1.2 * scale, col),
            );
        }
        GearTab::Head => {
            let dome = vec![
                center + Vec2::new(-7.5 * scale, 3.0 * scale),
                center + Vec2::new(-6.0 * scale, -3.0 * scale),
                center + Vec2::new(-1.0 * scale, -6.0 * scale),
                center + Vec2::new(5.5 * scale, -4.0 * scale),
                center + Vec2::new(8.0 * scale, 2.5 * scale),
            ];
            p.add(Shape::closed_line(dome, st));
            p.line_segment(
                [center + Vec2::new(-3.0 * scale, 3.0 * scale), center + Vec2::new(-0.5 * scale, 7.0 * scale)],
                Stroke::new(1.2 * scale, col),
            );
        }
        GearTab::Bike => {
            let r = 3.8 * scale;
            let wl = center + Vec2::new(-6.2 * scale, 2.8 * scale);
            let wr = center + Vec2::new(6.2 * scale, 2.8 * scale);
            p.circle(wl, r, Color32::TRANSPARENT, st);
            p.circle(wr, r, Color32::TRANSPARENT, st);
            let bb = center + Vec2::new(-0.5 * scale, 2.8 * scale);
            let seat = center + Vec2::new(-2.8 * scale, -3.5 * scale);
            let head = center + Vec2::new(3.8 * scale, -3.2 * scale);
            p.line_segment([wl, bb], st);
            p.line_segment([bb, head], st);
            p.line_segment([seat, head], st);
            p.line_segment([wl, seat], st);
            p.line_segment([head, wr], st);
        }
    }
}

fn draw_body_type_icon(
    p: &egui::Painter,
    center: Pos2,
    body_type: BodyType,
    scale: f32,
    skin: Color32,
    hair: Color32,
    jersey: Color32,
) {
    let scale = scale * 1.15;
    let ink_s = Stroke::new(1.7 * scale, INK);
    let head_c = center + Vec2::new(0.0, -13.0 * scale);

    if body_type == BodyType::Female {
        // Subtle stylized ponytail behind head
        let pony = vec![
            head_c + Vec2::new(4.5 * scale, -3.0 * scale),
            head_c + Vec2::new(11.5 * scale, -1.0 * scale),
            head_c + Vec2::new(13.0 * scale, 5.5 * scale),
            head_c + Vec2::new(8.5 * scale, 4.5 * scale),
            head_c + Vec2::new(5.5 * scale, 0.5 * scale),
        ];
        p.add(Shape::convex_polygon(pony, hair, ink_s));
    }

    // Shoulders & athletic cycling torso silhouette
    let (sh_w, waist_w, hip_w) = match body_type {
        BodyType::Female => (13.5 * scale, 8.0 * scale, 11.5 * scale),
        BodyType::Male => (17.5 * scale, 12.2 * scale, 12.0 * scale),
    };
    let torso_top = center.y - 3.5 * scale;
    let waist_y = center.y + 10.5 * scale;
    let bottom_y = center.y + 19.5 * scale;

    // Upper torso (convex trapezoid)
    let upper = vec![
        Pos2::new(center.x - sh_w, torso_top),
        Pos2::new(center.x + sh_w, torso_top),
        Pos2::new(center.x + waist_w, waist_y),
        Pos2::new(center.x - waist_w, waist_y),
    ];
    p.add(Shape::convex_polygon(upper, jersey, ink_s));

    // Lower torso / waist-to-hip (convex trapezoid)
    let lower = vec![
        Pos2::new(center.x - waist_w, waist_y),
        Pos2::new(center.x + waist_w, waist_y),
        Pos2::new(center.x + hip_w, bottom_y),
        Pos2::new(center.x - hip_w, bottom_y),
    ];
    p.add(Shape::convex_polygon(lower, shade_color(jersey, 0.85), ink_s));

    // Neck
    p.rect(
        Rect::from_center_size(center + Vec2::new(0.0, -5.5 * scale), Vec2::new(5.2 * scale, 5.5 * scale)),
        CornerRadius::same(2),
        skin,
        Stroke::new(1.4 * scale, INK),
        StrokeKind::Middle,
    );

    // Head
    p.circle(head_c, 6.8 * scale, skin, ink_s);
    // Hair cap
    let cap = vec![
        head_c + Vec2::new(-6.6 * scale, -1.0 * scale),
        head_c + Vec2::new(-5.0 * scale, -6.2 * scale),
        head_c + Vec2::new(0.0, -7.4 * scale),
        head_c + Vec2::new(5.2 * scale, -6.0 * scale),
        head_c + Vec2::new(6.6 * scale, -1.0 * scale),
        head_c + Vec2::new(2.0 * scale, -3.2 * scale),
        head_c + Vec2::new(-2.0 * scale, -3.2 * scale),
    ];
    p.add(Shape::convex_polygon(cap, hair, Stroke::new(1.4 * scale, INK)));

    // Center jersey zipper line
    p.line_segment(
        [Pos2::new(center.x, torso_top), Pos2::new(center.x, bottom_y)],
        Stroke::new(1.2 * scale, INK),
    );
}

fn draw_maillot_thumbnail(
    p: &egui::Painter,
    center: Pos2,
    scale: f32,
    design: JerseyDesign,
    primary: Color32,
    secondary: Color32,
    accent: Color32,
) {
    let s = scale * 0.92;
    let ink_s = Stroke::new(1.7 * s, INK);

    // Left & right cycling sleeves
    let sleeve_col = primary;
    let left_sleeve = vec![
        center + Vec2::new(-12.5, -17.0) * s,
        center + Vec2::new(-24.0, -7.5) * s,
        center + Vec2::new(-20.0, 3.0) * s,
        center + Vec2::new(-12.5, -0.5) * s,
    ];
    let right_sleeve = vec![
        center + Vec2::new(12.5, -17.0) * s,
        center + Vec2::new(24.0, -7.5) * s,
        center + Vec2::new(20.0, 3.0) * s,
        center + Vec2::new(12.5, -0.5) * s,
    ];
    p.add(Shape::convex_polygon(left_sleeve, sleeve_col, ink_s));
    p.add(Shape::convex_polygon(right_sleeve, sleeve_col, ink_s));

    // Accent sleeve cuff trim
    let l_cuff = vec![
        center + Vec2::new(-24.0, -7.5) * s,
        center + Vec2::new(-21.6, -1.2) * s,
        center + Vec2::new(-18.2, -3.5) * s,
        center + Vec2::new(-20.6, -9.6) * s,
    ];
    let r_cuff = vec![
        center + Vec2::new(24.0, -7.5) * s,
        center + Vec2::new(21.6, -1.2) * s,
        center + Vec2::new(18.2, -3.5) * s,
        center + Vec2::new(20.6, -9.6) * s,
    ];
    p.add(Shape::convex_polygon(l_cuff, accent, Stroke::new(1.2 * s, INK)));
    p.add(Shape::convex_polygon(r_cuff, accent, Stroke::new(1.2 * s, INK)));

    // Main jersey torso base
    let torso = Rect::from_center_size(center + Vec2::new(0.0, 2.5 * s), Vec2::new(27.0 * s, 38.0 * s));
    let cr = CornerRadius::same((5.0 * s) as u8);
    p.rect_filled(torso, cr, primary);

    let clipped = p.with_clip_rect(torso);
    match design {
        JerseyDesign::ClassicPanel => {
            // Bold central block + upper chest yoke in secondary, accent crest bar
            let panel = Rect::from_center_size(torso.center(), Vec2::new(13.5 * s, torso.height()));
            clipped.rect_filled(panel, CornerRadius::ZERO, secondary);
            let yoke = Rect::from_min_size(torso.min, Vec2::new(torso.width(), 10.5 * s));
            clipped.rect_filled(yoke, CornerRadius::ZERO, secondary);
            let band = Rect::from_min_size(
                Pos2::new(torso.min.x, torso.min.y + 10.5 * s),
                Vec2::new(torso.width(), 2.8 * s),
            );
            clipped.rect_filled(band, CornerRadius::ZERO, accent);
            clipped.line_segment(
                [Pos2::new(panel.min.x, torso.min.y + 13.0 * s), Pos2::new(panel.min.x, torso.max.y)],
                Stroke::new(1.1 * s, INK),
            );
            clipped.line_segment(
                [Pos2::new(panel.max.x, torso.min.y + 13.0 * s), Pos2::new(panel.max.x, torso.max.y)],
                Stroke::new(1.1 * s, INK),
            );
        }
        JerseyDesign::BretonStripes => {
            // Crisp horizontal Breton bands + accent chest stripe
            for i in 0..4 {
                let y = torso.min.y + (6.0 + i as f32 * 8.2) * s;
                let r = Rect::from_min_size(Pos2::new(torso.min.x, y), Vec2::new(torso.width(), 4.2 * s));
                clipped.rect_filled(r, CornerRadius::ZERO, secondary);
            }
            let trim = Rect::from_min_size(
                Pos2::new(torso.min.x, torso.min.y + 12.2 * s),
                Vec2::new(torso.width(), 2.0 * s),
            );
            clipped.rect_filled(trim, CornerRadius::ZERO, accent);
        }
        JerseyDesign::ChampionSash => {
            // Diagonal sash from top-left to bottom-right with accent border rails
            let sash = vec![
                Pos2::new(torso.min.x - 4.0 * s, torso.min.y + 4.0 * s),
                Pos2::new(torso.min.x + 8.0 * s, torso.min.y - 2.0 * s),
                Pos2::new(torso.max.x + 4.0 * s, torso.max.y - 5.0 * s),
                Pos2::new(torso.max.x - 8.0 * s, torso.max.y + 2.0 * s),
            ];
            clipped.add(Shape::convex_polygon(sash, secondary, Stroke::NONE));
            clipped.line_segment(
                [
                    Pos2::new(torso.min.x + 8.0 * s, torso.min.y - 2.0 * s),
                    Pos2::new(torso.max.x + 4.0 * s, torso.max.y - 5.0 * s),
                ],
                Stroke::new(2.2 * s, accent),
            );
            clipped.line_segment(
                [
                    Pos2::new(torso.min.x - 4.0 * s, torso.min.y + 4.0 * s),
                    Pos2::new(torso.max.x - 8.0 * s, torso.max.y + 2.0 * s),
                ],
                Stroke::new(2.2 * s, accent),
            );
        }
        JerseyDesign::AlpineChevron => {
            // Bold downward V-chevron across chest + accent echo below
            let y0 = torso.min.y + 11.0 * s;
            let mid_x = torso.center().x;
            clipped.line(
                vec![
                    Pos2::new(torso.min.x - 1.0 * s, y0),
                    Pos2::new(mid_x, y0 + 11.5 * s),
                    Pos2::new(torso.max.x + 1.0 * s, y0),
                ],
                Stroke::new(7.5 * s, secondary),
            );
            clipped.line(
                vec![
                    Pos2::new(torso.min.x - 1.0 * s, y0 + 7.0 * s),
                    Pos2::new(mid_x, y0 + 18.5 * s),
                    Pos2::new(torso.max.x + 1.0 * s, y0 + 7.0 * s),
                ],
                Stroke::new(2.6 * s, accent),
            );
        }
        JerseyDesign::PolkaDots => {
            // Classic King-of-the-Mountains polka dots + accent hem/collar
            let dots = [
                (-7.5, -10.0),
                (7.5, -10.0),
                (0.0, -3.5),
                (-8.5, 3.0),
                (8.5, 3.0),
                (0.0, 9.5),
                (-7.5, 15.0),
                (7.5, 15.0),
            ];
            for (dx, dy) in dots {
                clipped.circle_filled(torso.center() + Vec2::new(dx * s, dy * s), 3.3 * s, secondary);
            }
            let hem = Rect::from_min_size(
                Pos2::new(torso.min.x, torso.max.y - 3.6 * s),
                Vec2::new(torso.width(), 3.6 * s),
            );
            clipped.rect_filled(hem, CornerRadius::ZERO, accent);
        }
        JerseyDesign::VerticalRace => {
            // Center vertical stripe flanked by twin accent pinstripes
            let center_stripe = Rect::from_center_size(torso.center(), Vec2::new(8.2 * s, torso.height()));
            clipped.rect_filled(center_stripe, CornerRadius::ZERO, secondary);
            let l_pin = Rect::from_min_size(
                Pos2::new(center_stripe.min.x - 3.2 * s, torso.min.y),
                Vec2::new(2.0 * s, torso.height()),
            );
            let r_pin = Rect::from_min_size(
                Pos2::new(center_stripe.max.x + 1.2 * s, torso.min.y),
                Vec2::new(2.0 * s, torso.height()),
            );
            clipped.rect_filled(l_pin, CornerRadius::ZERO, accent);
            clipped.rect_filled(r_pin, CornerRadius::ZERO, accent);
        }
    }

    // Crisp outer jersey ink outline, collar, and front zipper
    p.rect_stroke(torso, cr, ink_s, StrokeKind::Middle);
    p.circle(
        Pos2::new(torso.center().x, torso.min.y + 1.5 * s),
        4.8 * s,
        Color32::from_rgb(48, 44, 38),
        Stroke::new(1.6 * s, INK),
    );
    p.line_segment(
        [Pos2::new(torso.center().x, torso.min.y + 6.2 * s), Pos2::new(torso.center().x, torso.max.y)],
        Stroke::new(1.3 * s, INK),
    );
}

fn draw_headgear_icon(
    p: &egui::Painter,
    center: Pos2,
    scale: f32,
    style: HeadgearStyle,
    main_col: Color32,
    accent_col: Color32,
    hair_col: Color32,
) {
    let s = scale * 1.18;
    let ink_s = Stroke::new(1.7 * s, INK);
    let dark_trim = Color32::from_rgb(42, 40, 38);

    match style {
        HeadgearStyle::AeroHelmet => {
            // Sleek pro-peloton vented aero helmet profile
            let shell = vec![
                center + Vec2::new(-16.0, 5.0) * s,
                center + Vec2::new(-14.0, -4.5) * s,
                center + Vec2::new(-4.0, -10.5) * s,
                center + Vec2::new(9.5, -9.0) * s,
                center + Vec2::new(17.5, 0.5) * s,
                center + Vec2::new(14.5, 5.5) * s,
            ];
            p.add(Shape::convex_polygon(shell, main_col, ink_s));
            // Accent racing rib along crown
            let rib = vec![
                center + Vec2::new(-11.0, -3.5) * s,
                center + Vec2::new(-3.0, -8.5) * s,
                center + Vec2::new(8.5, -7.0) * s,
                center + Vec2::new(13.5, -0.5) * s,
                center + Vec2::new(6.0, -3.0) * s,
                center + Vec2::new(-4.0, -3.5) * s,
            ];
            p.add(Shape::convex_polygon(rib, accent_col, Stroke::new(1.2 * s, INK)));
            // Aero vents + chin strap V
            p.line_segment([center + Vec2::new(-9.0, 1.5) * s, center + Vec2::new(-2.0, 0.5) * s], Stroke::new(2.0 * s, dark_trim));
            p.line_segment([center + Vec2::new(2.0, 0.5) * s, center + Vec2::new(9.5, 1.5) * s], Stroke::new(2.0 * s, dark_trim));
            p.line(
                vec![
                    center + Vec2::new(-6.0, 5.5) * s,
                    center + Vec2::new(1.0, 13.0) * s,
                    center + Vec2::new(7.5, 5.5) * s,
                ],
                Stroke::new(1.6 * s, dark_trim),
            );
        }
        HeadgearStyle::ClassicHelmet => {
            // Rounded commuter/endurance helmet with front peak
            let dome = vec![
                center + Vec2::new(-15.0, 5.0) * s,
                center + Vec2::new(-13.5, -4.0) * s,
                center + Vec2::new(-5.5, -10.0) * s,
                center + Vec2::new(5.5, -10.0) * s,
                center + Vec2::new(13.5, -3.5) * s,
                center + Vec2::new(15.0, 4.5) * s,
            ];
            p.add(Shape::convex_polygon(dome, main_col, ink_s));
            // Front peak visor
            let peak = vec![
                center + Vec2::new(12.5, 0.5) * s,
                center + Vec2::new(20.0, 3.0) * s,
                center + Vec2::new(18.5, 5.5) * s,
                center + Vec2::new(12.0, 4.5) * s,
            ];
            p.add(Shape::convex_polygon(peak, dark_trim, Stroke::new(1.4 * s, INK)));
            // Side accent stripe
            p.line_segment(
                [center + Vec2::new(-13.0, 1.2) * s, center + Vec2::new(12.5, 1.2) * s],
                Stroke::new(3.2 * s, accent_col),
            );
            p.circle(center + Vec2::new(-14.5, 6.2) * s, 2.4 * s, dark_trim, Stroke::new(1.2 * s, INK));
        }
        HeadgearStyle::CyclingCap => {
            // Iconic Franco-Belgian cotton casquette with upturned front brim
            let crown = vec![
                center + Vec2::new(-14.0, 5.5) * s,
                center + Vec2::new(-12.5, -4.5) * s,
                center + Vec2::new(-3.0, -9.5) * s,
                center + Vec2::new(7.0, -8.5) * s,
                center + Vec2::new(12.0, 2.5) * s,
                center + Vec2::new(11.0, 6.0) * s,
            ];
            p.add(Shape::convex_polygon(crown, main_col, ink_s));
            // Center stripe ribbon
            let ribbon = vec![
                center + Vec2::new(-3.0, -9.5) * s,
                center + Vec2::new(3.0, -9.0) * s,
                center + Vec2::new(6.0, 5.5) * s,
                center + Vec2::new(-1.0, 5.5) * s,
            ];
            p.add(Shape::convex_polygon(ribbon, accent_col, Stroke::new(1.2 * s, INK)));
            // Stylish upturned short cycling brim
            let brim = vec![
                center + Vec2::new(9.5, 2.5) * s,
                center + Vec2::new(20.5, -1.5) * s,
                center + Vec2::new(21.0, 2.0) * s,
                center + Vec2::new(10.5, 6.2) * s,
            ];
            p.add(Shape::convex_polygon(brim, dark_trim, Stroke::new(1.5 * s, INK)));
        }
        HeadgearStyle::TimeTrialHelmet => {
            // Teardrop aerodynamic TT helmet with long rear tail & wrap visor
            let tail = vec![
                center + Vec2::new(-21.0, 2.0) * s,
                center + Vec2::new(-8.0, -8.5) * s,
                center + Vec2::new(7.0, -9.5) * s,
                center + Vec2::new(15.5, -2.5) * s,
                center + Vec2::new(15.0, 5.5) * s,
                center + Vec2::new(-5.0, 5.5) * s,
            ];
            p.add(Shape::convex_polygon(tail, main_col, ink_s));
            p.line_segment(
                [center + Vec2::new(-16.0, 0.5) * s, center + Vec2::new(10.0, -6.5) * s],
                Stroke::new(2.8 * s, accent_col),
            );
            // Dark wrap-around aero visor
            let visor = vec![
                center + Vec2::new(7.5, -2.0) * s,
                center + Vec2::new(16.0, -2.0) * s,
                center + Vec2::new(16.5, 6.0) * s,
                center + Vec2::new(6.5, 6.0) * s,
            ];
            p.add(Shape::convex_polygon(visor, Color32::from_rgb(30, 36, 44), Stroke::new(1.5 * s, INK)));
            p.line_segment(
                [center + Vec2::new(9.5, 0.0) * s, center + Vec2::new(13.5, 0.0) * s],
                Stroke::new(1.3 * s, Color32::from_rgb(154, 194, 224)),
            );
        }
        HeadgearStyle::None => {
            // Stylized wind-swept hair silhouette
            let hair = vec![
                center + Vec2::new(-14.0, 3.0) * s,
                center + Vec2::new(-9.0, -7.5) * s,
                center + Vec2::new(2.0, -9.0) * s,
                center + Vec2::new(12.0, -3.5) * s,
                center + Vec2::new(11.0, 4.5) * s,
                center + Vec2::new(-4.0, 5.5) * s,
            ];
            p.add(Shape::convex_polygon(hair, hair_col, ink_s));
            // Gentle breeze lines
            let breeze = Stroke::new(1.4 * s, PARCHMENT);
            p.line_segment([center + Vec2::new(-20.0, -3.0) * s, center + Vec2::new(-13.5, -3.0) * s], breeze);
            p.line_segment([center + Vec2::new(-19.0, 1.5) * s, center + Vec2::new(-14.0, 1.5) * s], breeze);
        }
    }
}

fn draw_frame_icon(
    p: &egui::Painter,
    center: Pos2,
    scale: f32,
    style: BikeFrameStyle,
    frame_col: Color32,
) {
    let s = scale * 1.14;
    let rear_axle = center + Vec2::new(-17.0, 8.0) * s;
    let front_axle = center + Vec2::new(17.5, 8.0) * s;
    let wheel_r = 9.5 * s;

    // Ghosted tire rings for clean frame silhouette context
    let ghost = Stroke::new(1.5 * s, Color32::from_rgba_unmultiplied(190, 186, 174, 115));
    p.circle(rear_axle, wheel_r, Color32::TRANSPARENT, ghost);
    p.circle(front_axle, wheel_r, Color32::TRANSPARENT, ghost);

    let bb = center + Vec2::new(-2.5, 8.5) * s;
    let (seat_top, head_top, seatstay_y, tube_w) = match style {
        BikeFrameStyle::ClassicRoad => (
            center + Vec2::new(-8.0, -7.5) * s,
            center + Vec2::new(10.5, -7.5) * s,
            -7.5 * s,
            2.6 * s,
        ),
        BikeFrameStyle::AeroCarbon => (
            center + Vec2::new(-7.5, -7.5) * s,
            center + Vec2::new(11.0, -7.5) * s,
            -2.0 * s, // Dropped aero seatstays!
            4.2 * s,
        ),
        BikeFrameStyle::GravelAdventure => (
            center + Vec2::new(-8.5, -4.5) * s, // Sloping endurance top tube
            center + Vec2::new(10.5, -8.5) * s,
            -4.5 * s,
            3.1 * s,
        ),
        BikeFrameStyle::VintageSteel => (
            center + Vec2::new(-8.0, -8.0) * s, // Level slender steel top tube
            center + Vec2::new(10.5, -8.0) * s,
            -8.0 * s,
            2.0 * s,
        ),
    };
    let seatstay_pt = Pos2::new(
        seat_top.x + (bb.x - seat_top.x) * ((seatstay_y - (seat_top.y - center.y)) / 16.0_f32.max(1.0)).clamp(0.0, 0.5),
        center.y + seatstay_y,
    );

    let outline_w = tube_w + 2.4 * s;
    let ink_tube = Stroke::new(outline_w, INK);
    let paint_tube = Stroke::new(tube_w, frame_col);
    let tubes = [
        [rear_axle, bb],
        [rear_axle, seatstay_pt],
        [bb, seat_top],
        [bb, head_top],
        [seat_top, head_top],
        [head_top, front_axle],
    ];
    for seg in tubes {
        p.line_segment(seg, ink_tube);
    }
    for seg in tubes {
        p.line_segment(seg, paint_tube);
    }

    // Style-specific signature detail
    match style {
        BikeFrameStyle::VintageSteel => {
            // Classic chrome/silver lugs & quill stem
            let silver = Color32::from_rgb(224, 224, 218);
            p.circle_filled(seat_top, 2.2 * s, silver);
            p.circle_filled(head_top, 2.2 * s, silver);
            p.line_segment(
                [head_top, head_top + Vec2::new(2.0, -4.5) * s],
                Stroke::new(1.8 * s, silver),
            );
        }
        BikeFrameStyle::GravelAdventure => {
            // Subtle top-tube adventure bag silhouette
            let bag = Rect::from_min_size(
                Pos2::new(head_top.x - 8.5 * s, head_top.y - 3.5 * s),
                Vec2::new(7.5 * s, 3.5 * s),
            );
            p.rect(bag, CornerRadius::same(2), Color32::from_rgb(92, 74, 54), Stroke::new(1.2 * s, INK), StrokeKind::Middle);
        }
        BikeFrameStyle::AeroCarbon => {
            // Integrated aero cockpit bar
            p.line_segment(
                [head_top, head_top + Vec2::new(5.5, -1.5) * s],
                Stroke::new(2.6 * s, INK),
            );
        }
        BikeFrameStyle::ClassicRoad => {}
    }

    // Drop handlebar & saddle
    let bar_start = head_top + Vec2::new(1.5, -3.5) * s;
    p.line(
        vec![
            head_top,
            bar_start,
            bar_start + Vec2::new(4.5, 0.5) * s,
            bar_start + Vec2::new(5.5, 4.0) * s,
            bar_start + Vec2::new(2.5, 5.5) * s,
        ],
        Stroke::new(1.9 * s, CREAM),
    );
    p.line_segment(
        [seat_top + Vec2::new(-5.0, -3.2) * s, seat_top + Vec2::new(3.5, -3.2) * s],
        Stroke::new(2.4 * s, Color32::from_rgb(46, 40, 34)),
    );
}

fn draw_wheel_icon(p: &egui::Painter, center: Pos2, scale: f32, style: WheelStyle) {
    let s = scale * 1.10;
    let r_outer = 16.5 * s;
    let tire_dark = Color32::from_rgb(38, 36, 34);
    let carbon_dark = Color32::from_rgb(56, 58, 62);
    let alloy = Color32::from_rgb(208, 210, 214);

    match style {
        WheelStyle::ClassicSpoked => {
            // 8 crisp radial spokes
            for i in 0..8 {
                let a = (i as f32 / 8.0) * std::f32::consts::TAU;
                let end = center + Vec2::new(a.cos(), a.sin()) * (r_outer - 2.5 * s);
                p.line_segment([center, end], Stroke::new(1.0 * s, alloy));
            }
            p.circle(center, r_outer, Color32::TRANSPARENT, Stroke::new(3.2 * s, tire_dark));
            p.circle(center, r_outer - 2.3 * s, Color32::TRANSPARENT, Stroke::new(1.6 * s, alloy));
            p.circle(center, 2.8 * s, alloy, Stroke::new(1.3 * s, INK));
        }
        WheelStyle::DeepAero => {
            for i in 0..6 {
                let a = (i as f32 / 6.0) * std::f32::consts::TAU;
                let end = center + Vec2::new(a.cos(), a.sin()) * (r_outer - 5.2 * s);
                p.line_segment([center, end], Stroke::new(1.2 * s, Color32::from_rgb(138, 142, 148)));
            }
            // Deep 60mm aero carbon rim band
            p.circle(center, r_outer - 2.8 * s, Color32::TRANSPARENT, Stroke::new(5.6 * s, carbon_dark));
            p.circle(center, r_outer, Color32::TRANSPARENT, Stroke::new(2.4 * s, tire_dark));
            p.circle(center, r_outer - 5.4 * s, Color32::TRANSPARENT, Stroke::new(1.2 * s, INK));
            // Subtle aero white rim highlight arcs
            p.line_segment(
                [center + Vec2::new(-3.5, -r_outer + 3.0) * s, center + Vec2::new(3.5, -r_outer + 3.0) * s],
                Stroke::new(1.5 * s, CREAM),
            );
            p.circle(center, 3.0 * s, carbon_dark, Stroke::new(1.3 * s, INK));
        }
        WheelStyle::TriSpoke => {
            // 3 wide sculpted carbon airfoil blades
            for i in 0..3 {
                let a = (i as f32 / 3.0) * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
                let dir = Vec2::new(a.cos(), a.sin());
                let perp = Vec2::new(-dir.y, dir.x);
                let blade = vec![
                    center + perp * (2.6 * s),
                    center + dir * (r_outer - 3.5 * s) + perp * (1.8 * s),
                    center + dir * (r_outer - 3.5 * s) - perp * (1.8 * s),
                    center - perp * (2.6 * s),
                ];
                p.add(Shape::convex_polygon(blade, carbon_dark, Stroke::new(1.4 * s, INK)));
            }
            p.circle(center, r_outer - 2.2 * s, Color32::TRANSPARENT, Stroke::new(4.2 * s, carbon_dark));
            p.circle(center, r_outer, Color32::TRANSPARENT, Stroke::new(2.2 * s, tire_dark));
            p.circle(center, 3.8 * s, CREAM, Stroke::new(1.5 * s, INK));
        }
        WheelStyle::GravelKnobby => {
            // Knobby tread lugs around outer tire perimeter
            for i in 0..16 {
                let a = (i as f32 / 16.0) * std::f32::consts::TAU;
                let dir = Vec2::new(a.cos(), a.sin());
                p.line_segment(
                    [center + dir * (r_outer - 0.5 * s), center + dir * (r_outer + 2.4 * s)],
                    Stroke::new(2.4 * s, tire_dark),
                );
            }
            for i in 0..8 {
                let a = (i as f32 / 8.0) * std::f32::consts::TAU;
                let end = center + Vec2::new(a.cos(), a.sin()) * (r_outer - 4.5 * s);
                p.line_segment([center, end], Stroke::new(1.1 * s, Color32::from_rgb(166, 168, 170)));
            }
            // Centerlock disc brake rotor
            p.circle(center, 6.2 * s, Color32::from_rgba_unmultiplied(198, 202, 206, 150), Stroke::new(1.2 * s, INK));
            // Chunky tire + tanwall sidewall
            p.circle(center, r_outer, Color32::TRANSPARENT, Stroke::new(3.2 * s, tire_dark));
            p.circle(center, r_outer - 2.8 * s, Color32::TRANSPARENT, Stroke::new(2.4 * s, Color32::from_rgb(194, 150, 96)));
            p.circle(center, r_outer - 4.8 * s, Color32::TRANSPARENT, Stroke::new(1.5 * s, carbon_dark));
            p.circle(center, 2.6 * s, carbon_dark, Stroke::new(1.3 * s, INK));
        }
    }
}

fn draw_build_slider(
    ui: &mut Ui,
    value: &mut f32,
    lang: Language,
    scale: f32,
) {
    let avail_w = ui.available_width();
    let total_h = 44.0 * scale;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(avail_w, total_h), Sense::click_and_drag());

    let pad_x = 12.0 * scale;
    let track_min_x = rect.min.x + pad_x;
    let track_max_x = rect.max.x - pad_x;
    let track_w = (track_max_x - track_min_x).max(40.0);
    let track_y = rect.min.y + 14.0 * scale;

    if resp.dragged() || resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let t = ((pos.x - track_min_x) / track_w).clamp(0.0, 1.0);
            *value = (t * 2.0 - 1.0).clamp(-1.0, 1.0);
        }
    }

    let t = ((*value).clamp(-1.0, 1.0) + 1.0) * 0.5;
    let thumb_x = track_min_x + t * track_w;
    let center_x = track_min_x + 0.5 * track_w;

    let p = ui.painter();
    let track_rect = Rect::from_min_max(
        Pos2::new(track_min_x, track_y - 5.0 * scale),
        Pos2::new(track_max_x, track_y + 5.0 * scale),
    );
    p.rect(
        track_rect,
        CornerRadius::same((5.0 * scale) as u8),
        Color32::from_rgb(24, 24, 20),
        Stroke::new(1.6 * scale, INK),
        StrokeKind::Outside,
    );
    p.rect_stroke(
        track_rect,
        CornerRadius::same((5.0 * scale) as u8),
        Stroke::new(1.0 * scale, Color32::from_rgba_unmultiplied(150, 144, 130, 130)),
        StrokeKind::Inside,
    );

    // Active fill from center 0.0 mark toward thumb
    let fill_col = if *value < -0.02 {
        Color32::from_rgb(84, 152, 194)
    } else if *value > 0.02 {
        Color32::from_rgb(218, 126, 68)
    } else {
        GOLD_RIM
    };
    let fill_min_x = center_x.min(thumb_x);
    let fill_max_x = center_x.max(thumb_x);
    if fill_max_x - fill_min_x > 1.0 {
        let active_r = Rect::from_min_max(
            Pos2::new(fill_min_x, track_rect.min.y + 1.5 * scale),
            Pos2::new(fill_max_x, track_rect.max.y - 1.5 * scale),
        );
        p.rect_filled(active_r, CornerRadius::same((3.0 * scale) as u8), fill_col);
    }

    // Crisp vertical center tick at 0.0
    p.line_segment(
        [Pos2::new(center_x, track_y - 8.5 * scale), Pos2::new(center_x, track_y + 8.5 * scale)],
        Stroke::new(1.6 * scale, PARCHMENT),
    );

    // Tactile thumb knob
    let thumb_c = Pos2::new(thumb_x, track_y);
    let thumb_r = if resp.hovered() || resp.dragged() { 10.5 * scale } else { 9.5 * scale };
    p.circle_filled(thumb_c + Vec2::new(0.0, 2.0 * scale), thumb_r, Color32::from_black_alpha(95));
    p.circle(thumb_c, thumb_r, CREAM, Stroke::new(2.0 * scale, INK));
    p.circle_filled(thumb_c, 3.2 * scale, SELECTED_TAB_FILL);

    // Left / Center / Right captions
    let lbl_y = rect.min.y + 34.0 * scale;
    p.text(
        Pos2::new(track_min_x, lbl_y),
        Align2::LEFT_CENTER,
        tr(lang, "Thin", "Delgado"),
        FontId::new(11.0 * scale, FontFamily::Proportional),
        PARCHMENT,
    );
    let pct = (*value * 100.0).round() as i32;
    let pct_str = if pct > 0 {
        format!("+{pct}%")
    } else {
        format!("{pct}%")
    };
    p.text(
        Pos2::new(center_x, lbl_y),
        Align2::CENTER_CENTER,
        pct_str,
        FontId::new(11.0 * scale, FontFamily::Proportional),
        GOLD_RIM,
    );
    p.text(
        Pos2::new(track_max_x, lbl_y),
        Align2::RIGHT_CENTER,
        tr(lang, "Thick", "Robusto"),
        FontId::new(11.0 * scale, FontFamily::Proportional),
        PARCHMENT,
    );
}

fn draw_body_tab(
    ui: &mut Ui,
    hud_state: &mut HudState,
    profile: &mut RiderProfile,
    lang: Language,
    scale: f32,
) {
    draw_section_header(ui, tr(lang, "BODY TYPE", "TIPO DE CUERPO"), None, scale);
    ui.add_space(4.0 * scale);

    // 2 crisp selectable cards: Female (A) and Male (B)
    let avail_w = ui.available_width();
    let gap = 10.0 * scale;
    let card_w = (avail_w - gap) * 0.5;
    let card_h = 92.0 * scale;
    let (row_rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, card_h), Sense::hover());

    let skin_c = rgba_to_color32(profile.skin_color);
    let hair_c = rgba_to_color32(profile.hair_color);
    let jersey_c = rgba_to_color32(profile.jersey_primary);

    for (idx, &bt) in BodyType::ALL.iter().enumerate() {
        let card_rect = Rect::from_min_size(
            Pos2::new(row_rect.min.x + idx as f32 * (card_w + gap), row_rect.min.y),
            Vec2::new(card_w, card_h),
        );
        let resp = ui.interact(card_rect, ui.scope_id().with(("body_type_card", idx)), Sense::click());
        let selected = profile.body_type == bt;
        let p = ui.painter();
        draw_option_card_bg(p, card_rect, selected, resp.hovered(), (10.0 * scale) as u8);
        draw_body_type_icon(
            p,
            Pos2::new(card_rect.center().x, card_rect.min.y + 36.0 * scale),
            bt,
            scale,
            skin_c,
            hair_c,
            jersey_c,
        );
        let label = match bt {
            BodyType::Female => tr(lang, "Female (A)", "Femenino (A)"),
            BodyType::Male => tr(lang, "Male (B)", "Masculino (B)"),
        };
        p.text(
            Pos2::new(card_rect.center().x, card_rect.max.y - 16.0 * scale),
            Align2::CENTER_CENTER,
            label,
            FontId::new(13.0 * scale, FontFamily::Proportional),
            if selected { CREAM } else { PARCHMENT },
        );
        if was_gear_tapped(ui, &resp) {
            profile.body_type = bt;
        }
    }

    ui.add_space(16.0 * scale);

    // Body Build slider header + subtle Reset / 0 button
    let hdr_w = ui.available_width();
    let (hdr_rect, _) = ui.allocate_exact_size(Vec2::new(hdr_w, 24.0 * scale), Sense::hover());
    {
        let p = ui.painter();
        p.text(
            Pos2::new(hdr_rect.min.x, hdr_rect.center().y),
            Align2::LEFT_CENTER,
            tr(lang, "BODY BUILD", "COMPLEXIÓN"),
            FontId::new(11.8 * scale, FontFamily::Proportional),
            CREAM,
        );
    }
    let reset_w = 64.0 * scale;
    let reset_rect = Rect::from_min_size(
        Pos2::new(hdr_rect.max.x - reset_w, hdr_rect.min.y + 1.0 * scale),
        Vec2::new(reset_w, 22.0 * scale),
    );
    let reset_resp = ui.interact(reset_rect, ui.scope_id().with("btn_reset_build"), Sense::click());
    {
        let p = ui.painter();
        let fill = if reset_resp.hovered() {
            Color32::from_rgb(76, 72, 60)
        } else {
            Color32::from_rgb(54, 52, 44)
        };
        p.rect(
            reset_rect,
            CornerRadius::same((6.0 * scale) as u8),
            fill,
            Stroke::new(1.2 * scale, Color32::from_rgba_unmultiplied(178, 170, 152, 165)),
            StrokeKind::Inside,
        );
        p.text(
            reset_rect.center(),
            Align2::CENTER_CENTER,
            tr(lang, "Reset 0", "0"),
            FontId::new(10.8 * scale, FontFamily::Proportional),
            CREAM,
        );
    }
    if was_gear_tapped(ui, &reset_resp) {
        profile.body_build = 0.0;
    }

    ui.add_space(4.0 * scale);
    draw_build_slider(ui, &mut profile.body_build, lang, scale);

    ui.add_space(16.0 * scale);
    let skin_name = active_swatch_name(SKIN_SWATCHES, profile.skin_color, lang);
    draw_section_header(ui, tr(lang, "SKIN TONE", "TONO DE PIEL"), Some(skin_name), scale);
    ui.add_space(3.0 * scale);
    if let Some(rgba) = draw_swatch_row(ui, "skin_sw", SKIN_SWATCHES, profile.skin_color, lang, scale, true) {
        profile.skin_color = rgba;
        profile.avatar_skin = rgba_to_rgb_u8(rgba);
        hud_state.invalidate_player_avatar(profile.name);
    }

    ui.add_space(16.0 * scale);
    let hair_name = active_swatch_name(HAIR_SWATCHES, profile.hair_color, lang);
    draw_section_header(ui, tr(lang, "HAIR COLOR", "COLOR DE PELO"), Some(hair_name), scale);
    ui.add_space(3.0 * scale);
    if let Some(rgba) = draw_swatch_row(ui, "hair_sw", HAIR_SWATCHES, profile.hair_color, lang, scale, true) {
        profile.hair_color = rgba;
        profile.avatar_hair = rgba_to_rgb_u8(rgba);
        hud_state.invalidate_player_avatar(profile.name);
    }
}

fn draw_maillot_tab(
    ui: &mut Ui,
    hud_state: &mut HudState,
    profile: &mut RiderProfile,
    lang: Language,
    scale: f32,
) {
    draw_section_header(ui, tr(lang, "MAILLOT DESIGN", "DISEÑO DE MAILLOT"), None, scale);
    ui.add_space(4.0 * scale);

    // 2 rows x 3 cols visual pattern cards with live-colored Ligne Claire mini jerseys
    let avail_w = ui.available_width();
    let gap = 8.0 * scale;
    let cols = 3usize;
    let card_w = (avail_w - gap * (cols as f32 - 1.0)) / cols as f32;
    let card_h = 84.0 * scale;
    let rows = (JerseyDesign::ALL.len() + cols - 1) / cols;
    let grid_h = rows as f32 * card_h + (rows.saturating_sub(1)) as f32 * gap;
    let (grid_rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, grid_h), Sense::hover());

    let primary_c = rgba_to_color32(profile.jersey_primary);
    let secondary_c = rgba_to_color32(profile.jersey_secondary);
    let accent_c = rgba_to_color32(profile.jersey_accent);

    for (idx, &design) in JerseyDesign::ALL.iter().enumerate() {
        let r = idx / cols;
        let c = idx % cols;
        let card_rect = Rect::from_min_size(
            Pos2::new(
                grid_rect.min.x + c as f32 * (card_w + gap),
                grid_rect.min.y + r as f32 * (card_h + gap),
            ),
            Vec2::new(card_w, card_h),
        );
        let resp = ui.interact(card_rect, ui.scope_id().with(("maillot_design", idx)), Sense::click());
        let selected = profile.jersey_design == design;
        let p = ui.painter();
        draw_option_card_bg(p, card_rect, selected, resp.hovered(), (9.0 * scale) as u8);
        draw_maillot_thumbnail(
            p,
            Pos2::new(card_rect.center().x, card_rect.min.y + 32.0 * scale),
            scale,
            design,
            primary_c,
            secondary_c,
            accent_c,
        );
        let lbl = match lang {
            Language::English => design.label_en(),
            Language::Spanish => design.label_es(),
        };
        p.text(
            Pos2::new(card_rect.center().x, card_rect.max.y - 12.5 * scale),
            Align2::CENTER_CENTER,
            lbl,
            FontId::new(11.0 * scale, FontFamily::Proportional),
            if selected { CREAM } else { PARCHMENT },
        );
        if was_gear_tapped(ui, &resp) {
            profile.jersey_design = design;
        }
    }

    ui.add_space(12.0 * scale);
    let p_name = active_swatch_name(JERSEY_SWATCHES, profile.jersey_primary, lang);
    draw_section_header(ui, tr(lang, "PRIMARY COLOR", "COLOR PRINCIPAL"), Some(p_name), scale);
    ui.add_space(2.0 * scale);
    if let Some(rgba) = draw_swatch_row(ui, "jersey_pri", JERSEY_SWATCHES, profile.jersey_primary, lang, scale, true) {
        profile.jersey_primary = rgba;
        profile.avatar_shirt = rgba_to_rgb_u8(rgba);
        hud_state.invalidate_player_avatar(profile.name);
    }

    ui.add_space(10.0 * scale);
    let s_name = active_swatch_name(JERSEY_SWATCHES, profile.jersey_secondary, lang);
    draw_section_header(ui, tr(lang, "SECONDARY COLOR", "COLOR SECUNDARIO"), Some(s_name), scale);
    ui.add_space(2.0 * scale);
    if let Some(rgba) = draw_swatch_row(ui, "jersey_sec", JERSEY_SWATCHES, profile.jersey_secondary, lang, scale, true) {
        profile.jersey_secondary = rgba;
    }

    ui.add_space(10.0 * scale);
    let a_name = active_swatch_name(JERSEY_SWATCHES, profile.jersey_accent, lang);
    draw_section_header(ui, tr(lang, "ACCENT COLOR", "COLOR DE ACENTO"), Some(a_name), scale);
    ui.add_space(2.0 * scale);
    if let Some(rgba) = draw_swatch_row(ui, "jersey_acc", JERSEY_SWATCHES, profile.jersey_accent, lang, scale, true) {
        profile.jersey_accent = rgba;
    }

    ui.add_space(10.0 * scale);
    let sh_name = active_swatch_name(SHORTS_SWATCHES, profile.shorts_color, lang);
    draw_section_header(ui, tr(lang, "BIB SHORTS", "CULOTE"), Some(sh_name), scale);
    ui.add_space(2.0 * scale);
    if let Some(rgba) = draw_swatch_row(ui, "shorts_col", SHORTS_SWATCHES, profile.shorts_color, lang, scale, true) {
        profile.shorts_color = rgba;
    }
}

fn headgear_subtitle(style: HeadgearStyle, lang: Language) -> &'static str {
    match style {
        HeadgearStyle::AeroHelmet => tr(lang, "Pro Vented Aero", "Aero Ventilado"),
        HeadgearStyle::ClassicHelmet => tr(lang, "Endurance Shell", "Carcasa Clásica"),
        HeadgearStyle::CyclingCap => tr(lang, "Cotton Casquette", "Gorra Ciclista"),
        HeadgearStyle::TimeTrialHelmet => tr(lang, "Teardrop & Visor", "Contrarreloj Visera"),
        HeadgearStyle::None => tr(lang, "Hair Only · Open Air", "Solo Pelo · Al Aire"),
    }
}

fn draw_head_tab(
    ui: &mut Ui,
    profile: &mut RiderProfile,
    lang: Language,
    scale: f32,
) {
    draw_section_header(ui, tr(lang, "HEADWEAR STYLE", "ESTILO DE CASCO"), None, scale);
    ui.add_space(4.0 * scale);

    let main_c = rgba_to_color32(profile.helmet_color);
    let accent_c = rgba_to_color32(profile.helmet_accent);
    let hair_c = rgba_to_color32(profile.hair_color);

    // 2x2 grid for the 4 wearable headgear styles
    let wearable = [
        HeadgearStyle::AeroHelmet,
        HeadgearStyle::ClassicHelmet,
        HeadgearStyle::CyclingCap,
        HeadgearStyle::TimeTrialHelmet,
    ];
    let avail_w = ui.available_width();
    let gap = 8.0 * scale;
    let card_w = (avail_w - gap) * 0.5;
    let card_h = 84.0 * scale;
    let (grid_rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, card_h * 2.0 + gap), Sense::hover());

    for (idx, &style) in wearable.iter().enumerate() {
        let r = idx / 2;
        let c = idx % 2;
        let card_rect = Rect::from_min_size(
            Pos2::new(
                grid_rect.min.x + c as f32 * (card_w + gap),
                grid_rect.min.y + r as f32 * (card_h + gap),
            ),
            Vec2::new(card_w, card_h),
        );
        let resp = ui.interact(card_rect, ui.scope_id().with(("headgear_card", idx)), Sense::click());
        let selected = profile.headgear_style == style;
        let p = ui.painter();
        draw_option_card_bg(p, card_rect, selected, resp.hovered(), (10.0 * scale) as u8);
        draw_headgear_icon(
            p,
            Pos2::new(card_rect.center().x, card_rect.min.y + 28.0 * scale),
            scale,
            style,
            main_c,
            accent_c,
            hair_c,
        );
        let lbl = match lang {
            Language::English => style.label_en(),
            Language::Spanish => style.label_es(),
        };
        p.text(
            Pos2::new(card_rect.center().x, card_rect.max.y - 25.0 * scale),
            Align2::CENTER_CENTER,
            lbl,
            FontId::new(12.5 * scale, FontFamily::Proportional),
            if selected { CREAM } else { PARCHMENT },
        );
        p.text(
            Pos2::new(card_rect.center().x, card_rect.max.y - 11.0 * scale),
            Align2::CENTER_CENTER,
            headgear_subtitle(style, lang),
            FontId::new(10.0 * scale, FontFamily::Proportional),
            if selected { GOLD_RIM } else { MUTED },
        );
        if was_gear_tapped(ui, &resp) {
            profile.headgear_style = style;
        }
    }

    ui.add_space(gap);

    // Full-width "None (Hair Only)" pill card
    let none_h = 46.0 * scale;
    let (none_rect, none_resp) = ui.allocate_exact_size(Vec2::new(avail_w, none_h), Sense::click());
    let none_selected = profile.headgear_style == HeadgearStyle::None;
    {
        let p = ui.painter();
        draw_option_card_bg(p, none_rect, none_selected, none_resp.hovered(), (10.0 * scale) as u8);
        draw_headgear_icon(
            p,
            Pos2::new(none_rect.min.x + 36.0 * scale, none_rect.center().y + 1.0 * scale),
            scale * 0.85,
            HeadgearStyle::None,
            main_c,
            accent_c,
            hair_c,
        );
        let none_lbl = match lang {
            Language::English => HeadgearStyle::None.label_en(),
            Language::Spanish => HeadgearStyle::None.label_es(),
        };
        p.text(
            Pos2::new(none_rect.min.x + 70.0 * scale, none_rect.center().y - 6.5 * scale),
            Align2::LEFT_CENTER,
            none_lbl,
            FontId::new(13.0 * scale, FontFamily::Proportional),
            if none_selected { CREAM } else { PARCHMENT },
        );
        p.text(
            Pos2::new(none_rect.min.x + 70.0 * scale, none_rect.center().y + 8.5 * scale),
            Align2::LEFT_CENTER,
            headgear_subtitle(HeadgearStyle::None, lang),
            FontId::new(10.5 * scale, FontFamily::Proportional),
            if none_selected { GOLD_RIM } else { MUTED },
        );
    }
    if was_gear_tapped(ui, &none_resp) {
        profile.headgear_style = HeadgearStyle::None;
    }

    let has_headgear = profile.headgear_style != HeadgearStyle::None;
    ui.add_space(16.0 * scale);
    let main_right = if has_headgear {
        active_swatch_name(HEADGEAR_SWATCHES, profile.helmet_color, lang)
    } else {
        tr(lang, "Select headwear first", "Elige un casco primero")
    };
    draw_section_header(ui, tr(lang, "MAIN COLOR", "COLOR PRINCIPAL"), Some(main_right), scale);
    ui.add_space(3.0 * scale);
    if let Some(rgba) = draw_swatch_row(
        ui,
        "head_main",
        HEADGEAR_SWATCHES,
        profile.helmet_color,
        lang,
        scale,
        has_headgear,
    ) {
        profile.helmet_color = rgba;
    }

    ui.add_space(14.0 * scale);
    let acc_right = if has_headgear {
        active_swatch_name(HEADGEAR_SWATCHES, profile.helmet_accent, lang)
    } else {
        tr(lang, "Disabled", "Desactivado")
    };
    draw_section_header(ui, tr(lang, "ACCENT COLOR", "COLOR DE ACENTO"), Some(acc_right), scale);
    ui.add_space(3.0 * scale);
    if let Some(rgba) = draw_swatch_row(
        ui,
        "head_acc",
        HEADGEAR_SWATCHES,
        profile.helmet_accent,
        lang,
        scale,
        has_headgear,
    ) {
        profile.helmet_accent = rgba;
    }
}

fn frame_subtitle(style: BikeFrameStyle, lang: Language) -> &'static str {
    match style {
        BikeFrameStyle::ClassicRoad => tr(lang, "Balanced Road Geometry", "Geometría Ruta Clásica"),
        BikeFrameStyle::AeroCarbon => tr(lang, "Deep Bladed Aero Tubes", "Tubos Aero de Carbono"),
        BikeFrameStyle::GravelAdventure => tr(lang, "Endurance & Flared Bars", "Gravel · Manillar Abierto"),
        BikeFrameStyle::VintageSteel => tr(lang, "Lugged Retro Steel", "Acero Retro con Racores"),
    }
}

fn wheel_subtitle(style: WheelStyle, lang: Language) -> &'static str {
    match style {
        WheelStyle::ClassicSpoked => tr(lang, "Alloy Rim · 25mm Road", "Aro Aluminio · 25mm"),
        WheelStyle::DeepAero => tr(lang, "60mm Carbon Deep Rim", "Perfil Carbono 60mm"),
        WheelStyle::TriSpoke => tr(lang, "3-Blade Carbon Aero", "3 Aspas de Carbono"),
        WheelStyle::GravelKnobby => tr(lang, "Tanwall · Knobby Tread", "Flanco Crema · Tacos"),
    }
}

fn draw_bike_tab(
    ui: &mut Ui,
    profile: &mut RiderProfile,
    lang: Language,
    scale: f32,
) {
    draw_section_header(ui, tr(lang, "FRAME STYLE", "ESTILO DE CUADRO"), None, scale);
    ui.add_space(4.0 * scale);

    let frame_c = rgba_to_color32(profile.frame_color);
    let avail_w = ui.available_width();
    let gap = 8.0 * scale;
    let card_w = (avail_w - gap) * 0.5;
    let frame_h = 84.0 * scale;
    let (frame_grid, _) = ui.allocate_exact_size(Vec2::new(avail_w, frame_h * 2.0 + gap), Sense::hover());

    for (idx, &style) in BikeFrameStyle::ALL.iter().enumerate() {
        let r = idx / 2;
        let c = idx % 2;
        let card_rect = Rect::from_min_size(
            Pos2::new(
                frame_grid.min.x + c as f32 * (card_w + gap),
                frame_grid.min.y + r as f32 * (frame_h + gap),
            ),
            Vec2::new(card_w, frame_h),
        );
        let resp = ui.interact(card_rect, ui.scope_id().with(("bike_frame_card", idx)), Sense::click());
        let selected = profile.frame_style == style;
        let p = ui.painter();
        draw_option_card_bg(p, card_rect, selected, resp.hovered(), (10.0 * scale) as u8);
        draw_frame_icon(
            p,
            Pos2::new(card_rect.center().x, card_rect.min.y + 28.0 * scale),
            scale,
            style,
            frame_c,
        );
        let lbl = match lang {
            Language::English => style.label_en(),
            Language::Spanish => style.label_es(),
        };
        p.text(
            Pos2::new(card_rect.center().x, card_rect.max.y - 24.0 * scale),
            Align2::CENTER_CENTER,
            lbl,
            FontId::new(12.4 * scale, FontFamily::Proportional),
            if selected { CREAM } else { PARCHMENT },
        );
        p.text(
            Pos2::new(card_rect.center().x, card_rect.max.y - 10.5 * scale),
            Align2::CENTER_CENTER,
            frame_subtitle(style, lang),
            FontId::new(9.8 * scale, FontFamily::Proportional),
            if selected { GOLD_RIM } else { MUTED },
        );
        if was_gear_tapped(ui, &resp) {
            profile.frame_style = style;
        }
    }

    ui.add_space(12.0 * scale);
    let f_name = active_swatch_name(FRAME_SWATCHES, profile.frame_color, lang);
    draw_section_header(ui, tr(lang, "FRAME COLOR", "COLOR DEL CUADRO"), Some(f_name), scale);
    ui.add_space(2.0 * scale);
    if let Some(rgba) = draw_swatch_row(ui, "frame_col", FRAME_SWATCHES, profile.frame_color, lang, scale, true) {
        profile.frame_color = rgba;
    }

    ui.add_space(14.0 * scale);
    draw_section_header(ui, tr(lang, "WHEEL TYPE", "TIPO DE RUEDAS"), None, scale);
    ui.add_space(4.0 * scale);

    let wheel_h = 84.0 * scale;
    let (wheel_grid, _) = ui.allocate_exact_size(Vec2::new(avail_w, wheel_h * 2.0 + gap), Sense::hover());

    for (idx, &style) in WheelStyle::ALL.iter().enumerate() {
        let r = idx / 2;
        let c = idx % 2;
        let card_rect = Rect::from_min_size(
            Pos2::new(
                wheel_grid.min.x + c as f32 * (card_w + gap),
                wheel_grid.min.y + r as f32 * (wheel_h + gap),
            ),
            Vec2::new(card_w, wheel_h),
        );
        let resp = ui.interact(card_rect, ui.scope_id().with(("bike_wheel_card", idx)), Sense::click());
        let selected = profile.wheel_style == style;
        let p = ui.painter();
        draw_option_card_bg(p, card_rect, selected, resp.hovered(), (10.0 * scale) as u8);
        draw_wheel_icon(
            p,
            Pos2::new(card_rect.center().x, card_rect.min.y + 27.0 * scale),
            scale,
            style,
        );
        let lbl = match lang {
            Language::English => style.label_en(),
            Language::Spanish => style.label_es(),
        };
        p.text(
            Pos2::new(card_rect.center().x, card_rect.max.y - 24.0 * scale),
            Align2::CENTER_CENTER,
            lbl,
            FontId::new(12.4 * scale, FontFamily::Proportional),
            if selected { CREAM } else { PARCHMENT },
        );
        p.text(
            Pos2::new(card_rect.center().x, card_rect.max.y - 10.5 * scale),
            Align2::CENTER_CENTER,
            wheel_subtitle(style, lang),
            FontId::new(9.8 * scale, FontFamily::Proportional),
            if selected { GOLD_RIM } else { MUTED },
        );
        if was_gear_tapped(ui, &resp) {
            profile.wheel_style = style;
        }
    }
}

fn draw_footer_button(
    ui: &mut Ui,
    rect: Rect,
    id_salt: &str,
    label: &str,
    accent: bool,
    scale: f32,
) -> bool {
    let resp = ui.interact(rect, ui.scope_id().with(id_salt), Sense::click());
    let p = ui.painter();
    let cr = (9.0 * scale) as u8;
    let fill = if accent {
        if resp.hovered() {
            Color32::from_rgb(224, 108, 70)
        } else {
            SELECTED_TAB_FILL
        }
    } else if resp.hovered() {
        Color32::from_rgb(70, 66, 54)
    } else {
        Color32::from_rgb(52, 50, 42)
    };
    p.rect(rect, CornerRadius::same(cr), fill, Stroke::new(1.8 * scale, INK), StrokeKind::Outside);
    p.rect_stroke(
        rect.shrink(1.2),
        CornerRadius::same(cr.saturating_sub(1)),
        Stroke::new(
            1.2 * scale,
            if accent {
                GOLD_RIM
            } else {
                Color32::from_rgba_unmultiplied(178, 170, 152, 160)
            },
        ),
        StrokeKind::Inside,
    );
    draw_outlined_text(
        p,
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::new(13.5 * scale, FontFamily::Proportional),
        CREAM,
        INK,
        1.2 * scale,
    );
    was_gear_tapped(ui, &resp)
}

pub(super) fn draw_gear_screen(
    ctx: &egui::Context,
    hud_state: &mut HudState,
    player_profile: &mut RiderProfile,
) -> HudActions {
    let mut actions = HudActions::default();
    let screen = ctx.input(|i| i.content_rect());
    let w = screen.width().max(640.0);
    let h = screen.height().max(480.0);
    let scale_x = (w / 1280.0).clamp(0.65, 1.6);
    let scale_y = (h / 960.0).clamp(0.65, 1.6);
    let scale = scale_x.min(scale_y);
    let lang = hud_state.language;

    let left_x = 28.0 * scale_x;
    let panel_w = (434.0 * scale_x).min(w * 0.365).max(300.0 * scale);
    let top_bar_y = 24.0 * scale_y;
    let panel_top = 84.0 * scale_y;
    let panel_bottom = h - 22.0 * scale_y;
    let panel_rect = Rect::from_min_max(
        Pos2::new(left_x, panel_top),
        Pos2::new(left_x + panel_w, panel_bottom),
    );

    // 1. RIGHT-SIDE 3D TURNTABLE DRAG AREA (Background layer so Foreground pills take priority)
    let viewport_rect = Rect::from_min_max(
        Pos2::new(panel_rect.max.x + 12.0 * scale_x, 0.0),
        Pos2::new(w, h),
    );
    egui::Area::new(egui::Id::unique("cadencia_gear_turntable"))
        .order(egui::Order::Background)
        .fade_in(false)
        .fixed_pos(viewport_rect.min)
        .show(ctx, |ui| {
            let (_, resp) = ui.allocate_exact_size(viewport_rect.size(), Sense::drag());
            if resp.dragged() {
                let dx = resp.drag_delta().x;
                hud_state.gear_preview_yaw = wrap_yaw_angle(hud_state.gear_preview_yaw + dx * 0.010);
                ctx.set_cursor_icon(CursorIcon::Grabbing);
            } else if resp.hovered() {
                ctx.set_cursor_icon(CursorIcon::Grab);
            }
        });

    // 2. TOP BAR (BACK pill + double-outlined GEAR / EQUIPO header above left panel)
    let top_bar_rect = Rect::from_min_size(
        Pos2::new(left_x, top_bar_y),
        Vec2::new(panel_w, 50.0 * scale),
    );
    egui::Area::new(egui::Id::unique("cadencia_gear_top_bar"))
        .order(egui::Order::Middle)
        .fade_in(false)
        .fixed_pos(top_bar_rect.min)
        .show(ctx, |ui| {
            let (alloc_rect, _) = ui.allocate_exact_size(top_bar_rect.size(), Sense::hover());
            ui.set_clip_rect(alloc_rect.expand(18.0 * scale));
            let back_pos = Pos2::new(left_x, top_bar_y);
            if draw_back_pill(ui, back_pos, scale, lang) {
                actions.navigate_to = Some(AppScreen::MainMenu);
            }
            let back_w = 138.0 * scale;
            let title_x = left_x + back_w + (panel_w - back_w) * 0.5;
            let title_y = top_bar_y + 23.0 * scale;
            draw_double_outlined_title(
                ui.painter(),
                Pos2::new(title_x, title_y),
                tr(lang, "GEAR", "EQUIPO"),
                42.0 * scale,
                Color32::from_rgb(36, 36, 30),
                Color32::from_rgb(245, 242, 234),
                Color32::from_rgb(20, 18, 16),
            );
        });

    // 3. LEFT CUSTOMIZATION PANEL (~34% width at 1280x960, right ~64% unobstructed)
    egui::Area::new(egui::Id::unique("cadencia_gear_panel"))
        .order(egui::Order::Middle)
        .fade_in(false)
        .fixed_pos(panel_rect.min)
        .show(ctx, |ui| {
            let (alloc_panel, _) = ui.allocate_exact_size(panel_rect.size(), Sense::hover());
            ui.set_clip_rect(alloc_panel.expand(12.0 * scale));
            draw_panel_frame(ui.painter(), alloc_panel, (16.0 * scale) as u8);

            let pad_x = 16.0 * scale;
            let pad_y = 14.0 * scale;
            let inner = alloc_panel.shrink2(Vec2::new(pad_x, pad_y));
            let tabs_h = 46.0 * scale;
            let footer_h = 44.0 * scale;

            // 3a. 4 Category Tabs
            let tabs_rect = Rect::from_min_size(inner.min, Vec2::new(inner.width(), tabs_h));
            let tab_gap = 6.0 * scale;
            let tab_w = (tabs_rect.width() - tab_gap * 3.0) / 4.0;
            for (idx, &tab) in GearTab::ALL.iter().enumerate() {
                let tr_rect = Rect::from_min_size(
                    Pos2::new(tabs_rect.min.x + idx as f32 * (tab_w + tab_gap), tabs_rect.min.y),
                    Vec2::new(tab_w, tabs_h),
                );
                let resp = ui.interact(tr_rect, ui.scope_id().with(("gear_tab_btn", idx)), Sense::click());
                let active = hud_state.gear_tab == tab;
                let p = ui.painter();
                let cr = (9.0 * scale) as u8;
                let fill = if active {
                    SELECTED_TAB_FILL
                } else if resp.hovered() {
                    card_hover()
                } else {
                    card_bg()
                };
                p.rect(
                    tr_rect,
                    CornerRadius::same(cr),
                    fill,
                    Stroke::new(1.8 * scale, INK),
                    StrokeKind::Outside,
                );
                p.rect_stroke(
                    tr_rect.shrink(1.2),
                    CornerRadius::same(cr.saturating_sub(1)),
                    Stroke::new(
                        1.4 * scale,
                        if active {
                            GOLD_RIM
                        } else {
                            Color32::from_rgba_unmultiplied(156, 150, 136, 125)
                        },
                    ),
                    StrokeKind::Inside,
                );
                draw_tab_icon(
                    p,
                    Pos2::new(tr_rect.center().x, tr_rect.min.y + 15.0 * scale),
                    tab,
                    active,
                    scale,
                );
                let lbl = match tab {
                    GearTab::Body => tr(lang, "BODY", "CUERPO"),
                    GearTab::Maillot => tr(lang, "MAILLOT", "MAILLOT"),
                    GearTab::Head => tr(lang, "HEAD", "CABEZA"),
                    GearTab::Bike => tr(lang, "BIKE", "BICI"),
                };
                p.text(
                    Pos2::new(tr_rect.center().x, tr_rect.max.y - 11.0 * scale),
                    Align2::CENTER_CENTER,
                    lbl,
                    FontId::new(11.0 * scale, FontFamily::Proportional),
                    if active { CREAM } else { PARCHMENT },
                );
                if was_gear_tapped(ui, &resp) {
                    hud_state.gear_tab = tab;
                }
            }

            // Divider under tabs
            let div_top_y = tabs_rect.max.y + 10.0 * scale;
            ui.painter().line_segment(
                [Pos2::new(inner.min.x, div_top_y), Pos2::new(inner.max.x, div_top_y)],
                Stroke::new(1.2 * scale, Color32::from_rgba_unmultiplied(178, 170, 152, 95)),
            );

            // Divider above footer
            let footer_top_y = inner.max.y - footer_h;
            let div_bot_y = footer_top_y - 10.0 * scale;
            ui.painter().line_segment(
                [Pos2::new(inner.min.x, div_bot_y), Pos2::new(inner.max.x, div_bot_y)],
                Stroke::new(1.2 * scale, Color32::from_rgba_unmultiplied(178, 170, 152, 95)),
            );

            // 3b. Scrollable Tab Content Area (with crisp inner margin so outer card/swatch strokes never clip)
            let body_rect = Rect::from_min_max(
                Pos2::new(inner.min.x - 4.0 * scale, div_top_y + 6.0 * scale),
                Pos2::new(inner.max.x + 4.0 * scale, div_bot_y - 6.0 * scale),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(body_rect), |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("gear_panel_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        egui::Frame::NONE
                            .inner_margin(egui::Margin::symmetric(5, 4))
                            .show(ui, |ui| match hud_state.gear_tab {
                                GearTab::Body => draw_body_tab(ui, hud_state, player_profile, lang, scale),
                                GearTab::Maillot => draw_maillot_tab(ui, hud_state, player_profile, lang, scale),
                                GearTab::Head => draw_head_tab(ui, player_profile, lang, scale),
                                GearTab::Bike => draw_bike_tab(ui, player_profile, lang, scale),
                            });
                    });
            });

            // 3c. Footer Bar: Randomize & Reset Defaults
            let btn_gap = 10.0 * scale;
            let btn_w = (inner.width() - btn_gap) * 0.5;
            let rand_rect = Rect::from_min_size(
                Pos2::new(inner.min.x, footer_top_y + 2.0 * scale),
                Vec2::new(btn_w, footer_h - 4.0 * scale),
            );
            let reset_rect = Rect::from_min_size(
                Pos2::new(inner.min.x + btn_w + btn_gap, footer_top_y + 2.0 * scale),
                Vec2::new(btn_w, footer_h - 4.0 * scale),
            );
            if draw_footer_button(
                ui,
                rand_rect,
                "gear_btn_randomize",
                tr(lang, "Randomize", "Aleatorio"),
                true,
                scale,
            ) {
                randomize_profile(player_profile, hud_state);
            }
            if draw_footer_button(
                ui,
                reset_rect,
                "gear_btn_reset",
                tr(lang, "Reset Defaults", "Restablecer"),
                false,
                scale,
            ) {
                reset_profile_to_defaults(player_profile, hud_state);
            }
        });

    // 4. BOTTOM-RIGHT QUICK ANGLE PRESET PILL BAR + ROTATE HINT
    egui::Area::new(egui::Id::unique("cadencia_gear_angle_bar"))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .anchor(Align2::RIGHT_BOTTOM, Vec2::new(-24.0 * scale_x, -22.0 * scale_y))
        .show(ctx, |ui| {
            let pill_h = 34.0 * scale;
            let btn_w = 82.0 * scale;
            let btn_gap = 6.0 * scale;
            let pad = 8.0 * scale;
            let bar_w = ANGLE_PRESETS.len() as f32 * btn_w
                + (ANGLE_PRESETS.len() - 1) as f32 * btn_gap
                + pad * 2.0;
            let hint_h = 22.0 * scale;
            let total_h = hint_h + pill_h + pad * 2.0;

            let (outer_rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, total_h), Sense::hover());
            ui.set_clip_rect(outer_rect.expand(12.0 * scale));

            // Subtle drag hint right above the angle bar (with crisp vector chevrons)
            let hint_c = Pos2::new(outer_rect.center().x, outer_rect.min.y + 8.0 * scale);
            let p = ui.painter();
            draw_outlined_text(
                p,
                hint_c,
                Align2::CENTER_CENTER,
                tr(lang, "Drag to rotate 360°", "Arrastra para girar 360°"),
                FontId::new(11.5 * scale, FontFamily::Proportional),
                CREAM,
                INK,
                1.4 * scale,
            );
            let arrow_dx = match lang {
                Language::English => 72.0 * scale,
                Language::Spanish => 86.0 * scale,
            };
            let arrow_ink = Stroke::new(2.8 * scale, INK);
            let arrow_fill = Stroke::new(1.5 * scale, GOLD_RIM);
            let left_chev = vec![
                hint_c + Vec2::new(-arrow_dx + 4.0 * scale, -3.5 * scale),
                hint_c + Vec2::new(-arrow_dx, 0.0),
                hint_c + Vec2::new(-arrow_dx + 4.0 * scale, 3.5 * scale),
            ];
            let right_chev = vec![
                hint_c + Vec2::new(arrow_dx - 4.0 * scale, -3.5 * scale),
                hint_c + Vec2::new(arrow_dx, 0.0),
                hint_c + Vec2::new(arrow_dx - 4.0 * scale, 3.5 * scale),
            ];
            p.line(left_chev.clone(), arrow_ink);
            p.line(left_chev, arrow_fill);
            p.line(right_chev.clone(), arrow_ink);
            p.line(right_chev, arrow_fill);

            let bar_rect = Rect::from_min_size(
                Pos2::new(outer_rect.min.x, outer_rect.min.y + hint_h),
                Vec2::new(bar_w, pill_h + pad * 2.0),
            );
            draw_menu_card_frame(ui.painter(), bar_rect, false, (12.0 * scale) as u8);

            for (idx, &(lbl_en, lbl_es, yaw)) in ANGLE_PRESETS.iter().enumerate() {
                let r = Rect::from_min_size(
                    Pos2::new(
                        bar_rect.min.x + pad + idx as f32 * (btn_w + btn_gap),
                        bar_rect.min.y + pad,
                    ),
                    Vec2::new(btn_w, pill_h),
                );
                let resp = ui.interact(r, ui.scope_id().with(("angle_preset", idx)), Sense::click());
                let active = angular_distance(hud_state.gear_preview_yaw, yaw) < 0.22;
                let p = ui.painter();
                let cr = (8.0 * scale) as u8;
                let fill = if active {
                    selected_fill()
                } else if resp.hovered() {
                    card_hover()
                } else {
                    card_bg()
                };
                p.rect(r, CornerRadius::same(cr), fill, Stroke::new(1.5 * scale, INK), StrokeKind::Outside);
                if active {
                    p.rect_stroke(
                        r.shrink(1.0),
                        CornerRadius::same(cr.saturating_sub(1)),
                        Stroke::new(1.4 * scale, GOLD_RIM),
                        StrokeKind::Inside,
                    );
                }
                p.text(
                    r.center(),
                    Align2::CENTER_CENTER,
                    tr(lang, lbl_en, lbl_es),
                    FontId::new(11.5 * scale, FontFamily::Proportional),
                    if active { CREAM } else { PARCHMENT },
                );
                if was_gear_tapped(ui, &resp) {
                    hud_state.gear_preview_yaw = yaw;
                }
            }
        });

    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaw_wrapping_and_angular_distance_stay_bounded() {
        let pi = std::f32::consts::PI;
        assert!((wrap_yaw_angle(0.0)).abs() < 1e-5);
        assert!((wrap_yaw_angle(std::f32::consts::TAU)).abs() < 1e-5);
        assert!((wrap_yaw_angle(pi + 0.5) - (-pi + 0.5)).abs() < 1e-5);
        assert!(angular_distance(pi - 0.05, -pi + 0.05) < 0.11);
    }

    #[test]
    fn rgba_helpers_convert_and_match_swatches() {
        let rgb = rgba_to_rgb_u8([0.5, 1.0, 0.0, 1.0]);
        assert_eq!(rgb, [128, 255, 0]);
        assert!(rgba_approx_eq([0.31, 0.53, 0.73, 1.0], [0.315, 0.528, 0.729, 1.0]));
        assert!(!rgba_approx_eq([0.31, 0.53, 0.73, 1.0], [0.80, 0.53, 0.73, 1.0]));
    }

    #[test]
    fn randomize_and_reset_keep_profile_consistent() {
        let mut profile = default_player_profile();
        let mut hud = HudState::default();
        hud.gear_preview_yaw = 1.5;

        randomize_profile(&mut profile, &mut hud);
        assert!((-1.0..=1.0).contains(&profile.body_build));
        assert!(!rgba_approx_eq(profile.jersey_primary, profile.jersey_secondary));
        assert_eq!(profile.avatar_skin, rgba_to_rgb_u8(profile.skin_color));
        assert_eq!(profile.avatar_hair, rgba_to_rgb_u8(profile.hair_color));
        assert_eq!(profile.avatar_shirt, rgba_to_rgb_u8(profile.jersey_primary));

        reset_profile_to_defaults(&mut profile, &mut hud);
        let def = default_player_profile();
        assert_eq!(profile.body_type, def.body_type);
        assert_eq!(profile.frame_style, def.frame_style);
        assert_eq!(profile.wheel_style, def.wheel_style);
        assert_eq!(profile.jersey_design, def.jersey_design);
        assert_eq!(profile.headgear_style, def.headgear_style);
        assert_eq!(hud.gear_preview_yaw, 0.0);
    }
}
