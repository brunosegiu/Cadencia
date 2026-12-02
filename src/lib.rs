pub mod assets;
pub mod customization;
pub mod hardware;
pub mod i18n;
pub mod lod;
pub mod physics;
pub mod renderer;
pub mod ui;
pub mod world;

use std::sync::Arc;

use web_time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::assets::AssetBank;
use crate::hardware::simulator::SimulatedHardware;
use crate::hardware::{HardwareProvider, TelemetrySample, TrainerMode};
use crate::physics::{compute_draft_factor, step_physics, PhysicsParams, RiderPhysicsState};
use crate::renderer::{
    initial_free_orbit_from_mode, CameraMode, CameraOrbit, GraphicsSettings, LigneClaireRenderer,
};
use crate::ui::{draw_ui, AppScreen, HudState};
use crate::world::riders::{
    default_player_profile, spawn_ai_peloton, spawn_biome_animals, step_ai_peloton, step_animals,
    AiRider, DynamicAnimal, RiderProfile,
};
use crate::world::terrain::{build_biome_world, StaticWorldGeometry};
use crate::world::{BiomeId, RouteSpline};

pub struct CadenciaSim {
    pub screen: AppScreen,
    pub biome: BiomeId,
    pub spline: RouteSpline,
    pub world_geo: StaticWorldGeometry,
    pub physics_params: PhysicsParams,
    pub physics: RiderPhysicsState,
    pub player_profile: RiderProfile,
    pub ai_riders: Vec<AiRider>,
    pub animals: Vec<DynamicAnimal>,
    pub camera_mode: CameraMode,
    pub camera_orbit: CameraOrbit,
    pub graphics_settings: GraphicsSettings,
    pub sim_hw: SimulatedHardware,
    pub ble_hw: Option<Box<dyn HardwareProvider>>,
    pub use_simulator: bool,
    pub last_telemetry: TelemetrySample,
    pub hud_state: HudState,
    pub time_s: f32,
}

impl CadenciaSim {
    pub fn new(biome: BiomeId, camera_mode: CameraMode) -> Self {
        Self::new_with_screen(biome, AppScreen::InGame, camera_mode)
    }

    pub fn new_with_screen(biome: BiomeId, screen: AppScreen, camera_mode: CameraMode) -> Self {
        let spline = RouteSpline::for_biome(biome);
        let world_geo = build_biome_world(biome, &spline);
        let start_s = spline.sample(spline.hero_start_dist_m);
        let physics_params = PhysicsParams {
            crr: biome.crr(),
            ..Default::default()
        };
        let physics = RiderPhysicsState::new_hero_default(
            spline.hero_start_dist_m,
            start_s.pos.y,
            start_s.grade_pct,
        );
        let player_profile = default_player_profile();
        let ai_riders = spawn_ai_peloton(spline.hero_start_dist_m, spline.total_length_m);
        let animals = spawn_biome_animals(biome, &spline);
        let eff_camera = match screen {
            AppScreen::InGame => camera_mode,
            AppScreen::AvatarEditor => CameraMode::GearEditor,
            _ => CameraMode::MainMenu,
        };

        #[cfg(all(not(target_arch = "wasm32"), feature = "ble"))]
        let ble_hw: Option<Box<dyn HardwareProvider>> = hardware::ble_native::NativeBleProvider::new()
            .ok()
            .map(|b| Box::new(b) as Box<dyn HardwareProvider>);
        #[cfg(target_arch = "wasm32")]
        let ble_hw: Option<Box<dyn HardwareProvider>> =
            Some(Box::new(hardware::ble_web::WebBleProvider::new()));
        #[cfg(all(not(target_arch = "wasm32"), not(feature = "ble")))]
        let ble_hw: Option<Box<dyn HardwareProvider>> = None;

        Self {
            screen,
            biome,
            spline,
            world_geo,
            physics_params,
            physics,
            player_profile,
            ai_riders,
            animals,
            camera_mode: eff_camera,
            camera_orbit: CameraOrbit::default(),
            graphics_settings: GraphicsSettings::default(),
            sim_hw: SimulatedHardware::default(),
            ble_hw,
            use_simulator: true,
            last_telemetry: TelemetrySample::default(),
            hud_state: HudState::default(),
            time_s: 0.0,
        }
    }

    pub fn switch_biome(&mut self, next: BiomeId, renderer: Option<(&wgpu::Device, &mut LigneClaireRenderer)>) {
        let changed = self.biome != next;
        if changed {
            self.biome = next;
            self.spline = RouteSpline::for_biome(next);
            self.world_geo = build_biome_world(next, &self.spline);
            self.physics_params.crr = next.crr();
            if let Some((dev, ren)) = renderer {
                ren.upload_world(dev, &self.world_geo);
            }
        }
        let start_s = self.spline.sample(self.spline.hero_start_dist_m);
        self.physics = RiderPhysicsState::new_hero_default(
            self.spline.hero_start_dist_m,
            start_s.pos.y,
            start_s.grade_pct,
        );
        self.ai_riders = spawn_ai_peloton(self.spline.hero_start_dist_m, self.spline.total_length_m);
        self.animals = spawn_biome_animals(self.biome, &self.spline);
        self.camera_orbit.reset();
    }

    pub fn launch_world(&mut self, world: BiomeId, renderer: Option<(&wgpu::Device, &mut LigneClaireRenderer)>) {
        self.switch_biome(world, renderer);
        self.screen = AppScreen::InGame;
        self.camera_mode = CameraMode::Chase;
        self.camera_orbit.reset();
        self.hud_state.menu_open = false;
    }

    pub fn navigate_to(&mut self, next_screen: AppScreen, renderer: Option<(&wgpu::Device, &mut LigneClaireRenderer)>) {
        let was_in_game = self.screen == AppScreen::InGame;
        self.screen = next_screen;
        self.hud_state.menu_open = false;
        self.camera_orbit.reset();
        if next_screen == AppScreen::InGame {
            if matches!(self.camera_mode, CameraMode::MainMenu | CameraMode::GearEditor) {
                self.camera_mode = CameraMode::Chase;
            }
        } else if next_screen == AppScreen::AvatarEditor {
            self.camera_mode = CameraMode::GearEditor;
            self.hud_state.gear_preview_yaw = 0.0;
        } else {
            self.camera_mode = CameraMode::MainMenu;
            if was_in_game && next_screen == AppScreen::MainMenu {
                let random_bg = BiomeId::random();
                self.switch_biome(random_bg, renderer);
            }
        }
    }

    pub fn tick(&mut self, dt: f32) {
        self.time_s += dt;
        step_animals(dt, &self.spline, self.biome, &mut self.animals);
        if self.screen != AppScreen::InGame {
            return;
        }
        let sample = if self.use_simulator {
            self.sim_hw.poll_telemetry()
        } else if let Some(ble) = self.ble_hw.as_mut() {
            let s = ble.poll_telemetry();
            if s.connected {
                s
            } else {
                self.sim_hw.poll_telemetry()
            }
        } else {
            self.sim_hw.poll_telemetry()
        };
        self.last_telemetry = sample.clone();

        let route_s = self.spline.sample(self.physics.distance_m);
        let player_lat_m = self.biome.player_lane_lat_m();
        // Only same-direction riders provide aerodynamic drafting benefit
        let others: Vec<(f32, f32)> = self
            .ai_riders
            .iter()
            .filter(|r| r.direction > 0.0)
            .map(|r| (r.distance_m, r.lateral_m))
            .collect();
        let draft = compute_draft_factor(
            self.physics.distance_m,
            player_lat_m,
            &others,
            self.spline.total_length_m,
        );
        self.physics_params.rider_mass_kg = self.sim_hw.rider_weight_kg;

        step_physics(
            dt,
            sample.power_w,
            sample.cadence_rpm,
            route_s.grade_pct,
            route_s.curvature,
            draft,
            &self.physics_params,
            &mut self.physics,
        );
        step_ai_peloton(
            dt,
            &self.spline,
            self.physics.distance_m,
            player_lat_m,
            &mut self.ai_riders,
        );

        let mode = if self.sim_hw.erg_mode {
            TrainerMode::Erg {
                target_watts: self.sim_hw.erg_target_w,
            }
        } else {
            TrainerMode::Sim {
                grade_pct: route_s.grade_pct,
                crr: self.physics_params.crr,
                cw: 0.51,
            }
        };
        self.sim_hw.set_trainer_mode(mode);
        if !self.use_simulator {
            if let Some(ble) = self.ble_hw.as_mut() {
                ble.set_trainer_mode(mode);
            }
        }
    }

    pub fn cycle_camera_mode(&mut self, next: CameraMode) {
        self.camera_mode = next;
        self.camera_orbit.reset();
    }

    pub fn ble_status(&self) -> String {
        if self.use_simulator {
            self.sim_hw.status_text()
        } else if let Some(ble) = &self.ble_hw {
            ble.status_text()
        } else {
            crate::i18n::t(self.hud_state.language, "hardware.ble_unavailable").to_owned()
        }
    }
}

pub const TOUCH_SWIPE_DEADZONE_PX: f64 = 6.0;

#[derive(Debug, Clone, Default)]
pub struct OrbitInputState {
    pub middle_dragging: bool,
    pub last_cursor_pos: Option<(f64, f64)>,
    /// `(touch_id, last_pos_phys, start_pos_phys, swipe_started)`
    pub active_touch: Option<(u64, (f64, f64), (f64, f64), bool)>,
}

impl OrbitInputState {
    pub fn on_focus_lost(&mut self) {
        self.middle_dragging = false;
        self.active_touch = None;
    }

    pub fn on_middle_button(
        &mut self,
        state: ElementState,
        screen: AppScreen,
        menu_open: bool,
        pointer_blocked: bool,
        camera_mode: &mut CameraMode,
        camera_orbit: &mut CameraOrbit,
    ) -> bool {
        match state {
            ElementState::Pressed => {
                if screen == AppScreen::InGame && !menu_open && !pointer_blocked {
                    if camera_mode.is_third_person_preset() {
                        let prev_mode = *camera_mode;
                        *camera_mode = CameraMode::FreeOrbit;
                        *camera_orbit = initial_free_orbit_from_mode(prev_mode);
                        self.middle_dragging = true;
                        return true;
                    }
                    if *camera_mode == CameraMode::FreeOrbit || camera_mode.is_first_person() {
                        self.middle_dragging = true;
                    }
                }
                false
            }
            ElementState::Released => {
                self.middle_dragging = false;
                false
            }
        }
    }

    pub fn on_cursor_moved(
        &mut self,
        pos: (f64, f64),
        screen: AppScreen,
        menu_open: bool,
        scale_factor: f64,
        camera_mode: CameraMode,
        camera_orbit: &mut CameraOrbit,
    ) -> bool {
        let prev = self.last_cursor_pos.replace(pos);
        if !self.middle_dragging || menu_open || screen != AppScreen::InGame {
            if menu_open || screen != AppScreen::InGame {
                self.middle_dragging = false;
            }
            return false;
        }
        if !(camera_mode == CameraMode::FreeOrbit || camera_mode.is_first_person()) {
            return false;
        }
        let Some(prev_pos) = prev else {
            return false;
        };
        let scale = scale_factor.max(0.5);
        let dx = ((pos.0 - prev_pos.0) / scale) as f32;
        let dy = ((pos.1 - prev_pos.1) / scale) as f32;
        if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
            return false;
        }
        camera_orbit.apply_drag(dx, dy);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn on_touch(
        &mut self,
        id: u64,
        phase: TouchPhase,
        pos: (f64, f64),
        screen: AppScreen,
        menu_open: bool,
        pointer_blocked: bool,
        scale_factor: f64,
        camera_mode: &mut CameraMode,
        camera_orbit: &mut CameraOrbit,
    ) -> bool {
        if screen != AppScreen::InGame || menu_open {
            self.active_touch = None;
            return false;
        }
        let scale = scale_factor.max(0.5);
        match phase {
            TouchPhase::Started => {
                if self.active_touch.is_none() && !pointer_blocked {
                    self.active_touch = Some((id, pos, pos, false));
                }
                false
            }
            TouchPhase::Moved => {
                let Some((active_id, last_pos, start_pos, swipe_started)) =
                    self.active_touch.as_mut()
                else {
                    return false;
                };
                if *active_id != id {
                    return false;
                }
                let dx_phys = pos.0 - last_pos.0;
                let dy_phys = pos.1 - last_pos.1;
                *last_pos = pos;
                let mut transitioned = false;
                if !*swipe_started {
                    let total_dx = (pos.0 - start_pos.0) / scale;
                    let total_dy = (pos.1 - start_pos.1) / scale;
                    if (total_dx * total_dx + total_dy * total_dy).sqrt() >= TOUCH_SWIPE_DEADZONE_PX
                    {
                        *swipe_started = true;
                        if camera_mode.is_third_person_preset() {
                            let prev_mode = *camera_mode;
                            *camera_mode = CameraMode::FreeOrbit;
                            *camera_orbit = initial_free_orbit_from_mode(prev_mode);
                            transitioned = true;
                        }
                    }
                }
                if *swipe_started
                    && (*camera_mode == CameraMode::FreeOrbit || camera_mode.is_first_person())
                {
                    let dx = (dx_phys / scale) as f32;
                    let dy = (dy_phys / scale) as f32;
                    if dx.abs() >= 1e-6 || dy.abs() >= 1e-6 {
                        camera_orbit.apply_drag(dx, dy);
                        return true;
                    }
                }
                transitioned
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                if let Some((active_id, _, _, _)) = self.active_touch {
                    if active_id == id {
                        self.active_touch = None;
                    }
                }
                false
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_window_event(
        &mut self,
        event: &WindowEvent,
        screen: AppScreen,
        menu_open: bool,
        pointer_blocked: bool,
        scale_factor: f64,
        camera_mode: &mut CameraMode,
        camera_orbit: &mut CameraOrbit,
    ) -> bool {
        match event {
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Middle,
                ..
            } => self.on_middle_button(
                *state,
                screen,
                menu_open,
                pointer_blocked,
                camera_mode,
                camera_orbit,
            ),
            WindowEvent::CursorMoved { position, .. } => self.on_cursor_moved(
                (position.x, position.y),
                screen,
                menu_open,
                scale_factor,
                *camera_mode,
                camera_orbit,
            ),
            WindowEvent::Touch(t) => self.on_touch(
                t.id,
                t.phase,
                (t.location.x, t.location.y),
                screen,
                menu_open,
                pointer_blocked,
                scale_factor,
                camera_mode,
                camera_orbit,
            ),
            WindowEvent::Focused(false) => {
                self.on_focus_lost();
                false
            }
            _ => false,
        }
    }
}

struct WindowGpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: LigneClaireRenderer,
    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
    sim: CadenciaSim,
    orbit_input: OrbitInputState,
    last_frame: Instant,
    save_screenshot_flag: bool,
}

impl WindowGpuState {
    fn update_ui_zoom(egui_ctx: &egui::Context, window: &Window, width: u32, height: u32) {
        let native_ppp = (window.scale_factor() as f32).max(0.5);
        let short_edge = width.min(height).max(1) as f32;
        // Keep at least 720 logical points on the short edge so the 1280x960 UI fits high-DPI mobile screens cleanly
        let target_ppp = (short_edge / 720.0).clamp(1.0, native_ppp);
        egui_ctx.set_zoom_factor((target_ppp / native_ppp).clamp(0.25, 2.0));
    }

    async fn init(window: Arc<Window>, initial_level: Option<BiomeId>) -> Result<Self, String> {
        let size = window.inner_size();
        #[allow(unused_mut)]
        let (mut width, mut height) = (size.width, size.height);
        #[cfg(target_arch = "wasm32")]
        if width == 0 || height == 0 {
            if let Some((w, h)) = web_viewport_physical_size() {
                width = w;
                height = h;
            }
        }
        let width = width.max(1);
        let height = height.max(1);

        #[cfg(target_arch = "wasm32")]
        if !web_has_webgpu() {
            return Err(web_3d_view_error());
        }

        #[cfg(target_arch = "wasm32")]
        let instance = {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = wgpu::Backends::BROWSER_WEBGPU;
            wgpu::Instance::new(desc)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| {
                #[cfg(target_arch = "wasm32")]
                {
                    web_sys::console::error_1(&wasm_bindgen::JsValue::from_str(&format!(
                        "Failed to create graphics surface: {e}"
                    )));
                    web_3d_view_error()
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    format!("Failed to create GPU surface: {e}")
                }
            })?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| {
                #[cfg(target_arch = "wasm32")]
                {
                    web_sys::console::error_1(&wasm_bindgen::JsValue::from_str(&format!(
                        "No compatible graphics adapter found: {e}"
                    )));
                    web_3d_view_error()
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    format!("No compatible graphics adapter found ({e}).")
                }
            })?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("cadencia_device"),
                required_features: crate::renderer::preferred_device_features(&adapter),
                required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
                ..Default::default()
            })
            .await
            .map_err(|e| {
                #[cfg(target_arch = "wasm32")]
                {
                    web_sys::console::error_1(&wasm_bindgen::JsValue::from_str(&format!(
                        "Failed to initialize graphics device: {e}"
                    )));
                    web_3d_view_error()
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    format!("Failed to initialize GPU device: {e}")
                }
            })?;

        let max_dim = device.limits().max_texture_dimension_2d.max(1);
        let size_after = window.inner_size();
        let width = if size_after.width > 0 {
            size_after.width
        } else {
            width
        }
        .clamp(1, max_dim);
        let height = if size_after.height > 0 {
            size_after.height
        } else {
            height
        }
        .clamp(1, max_dim);

        let mut config = surface
            .get_default_config(&adapter, width, height)
            .ok_or_else(|| "Surface format is not supported by the selected GPU adapter.".to_owned())?;
        // VSync on by default: AutoVsync picks FifoRelaxed when available, falling back to Fifo
        // (which every backend is required to support).
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);

        let assets = AssetBank::load_embedded();
        let mut renderer = LigneClaireRenderer::new(&device, config.format, width, height, &assets);
        let (biome, screen, cam) = match initial_level {
            Some(b) => (b, AppScreen::InGame, CameraMode::Chase),
            None => (BiomeId::random(), AppScreen::MainMenu, CameraMode::MainMenu),
        };
        let sim = CadenciaSim::new_with_screen(biome, screen, cam);
        renderer.upload_world(&device, &sim.world_geo);

        let egui_ctx = egui::Context::default();
        Self::update_ui_zoom(&egui_ctx, &window, width, height);
        let egui_winit = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            renderer,
            egui_ctx,
            egui_winit,
            sim,
            orbit_input: OrbitInputState::default(),
            last_frame: Instant::now(),
            save_screenshot_flag: false,
        })
    }

    fn handle_orbit_window_event(&mut self, event: &WindowEvent, egui_consumed: bool) -> bool {
        let pointer_blocked = match event {
            WindowEvent::Touch(t) if t.phase == TouchPhase::Started => {
                let ppp = self.egui_ctx.pixels_per_point().max(0.5) as f64;
                let touch_pos =
                    egui::pos2((t.location.x / ppp) as f32, (t.location.y / ppp) as f32);
                self.egui_ctx.egui_is_using_pointer()
                    || self
                        .egui_ctx
                        .layer_id_at(touch_pos)
                        .is_some_and(|layer| layer.order != egui::Order::Background)
            }
            _ => egui_consumed || self.egui_ctx.is_pointer_over_egui(),
        };
        let scale_factor = self.window.scale_factor();
        self.orbit_input.handle_window_event(
            event,
            self.sim.screen,
            self.sim.hud_state.menu_open,
            pointer_blocked,
            scale_factor,
            &mut self.sim.camera_mode,
            &mut self.sim.camera_orbit,
        )
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            let max_dim = self.device.limits().max_texture_dimension_2d.max(1);
            let width = width.min(max_dim);
            let height = height.min(max_dim);
            if self.config.width == width && self.config.height == height {
                Self::update_ui_zoom(&self.egui_ctx, &self.window, width, height);
                return;
            }
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            self.renderer.resize(&self.device, width, height);
            Self::update_ui_zoom(&self.egui_ctx, &self.window, width, height);
        }
    }

    fn handle_key_pressed(&mut self, code: KeyCode) {
        match code {
            KeyCode::Escape | KeyCode::BrowserBack => match self.sim.screen {
                AppScreen::WorldSelect
                | AppScreen::Settings
                | AppScreen::AvatarEditor => {
                    self.sim.navigate_to(
                        AppScreen::MainMenu,
                        Some((&self.device, &mut self.renderer)),
                    );
                }
                AppScreen::InGame => {
                    self.sim.hud_state.menu_open = !self.sim.hud_state.menu_open;
                }
                AppScreen::MainMenu => {}
            },
            KeyCode::KeyC if self.sim.screen == AppScreen::InGame => {
                let next = self.sim.camera_mode.next();
                self.sim.cycle_camera_mode(next);
            }
            KeyCode::KeyM if self.sim.screen == AppScreen::InGame => {
                self.sim.hud_state.menu_open = !self.sim.hud_state.menu_open;
            }
            KeyCode::ArrowUp if self.sim.screen == AppScreen::InGame => {
                self.sim.sim_hw.target_power_w =
                    (self.sim.sim_hw.target_power_w + 15.0).min(600.0);
            }
            KeyCode::ArrowDown if self.sim.screen == AppScreen::InGame => {
                self.sim.sim_hw.target_power_w = (self.sim.sim_hw.target_power_w - 15.0).max(40.0);
            }
            KeyCode::ArrowRight if self.sim.screen == AppScreen::InGame => {
                self.sim.sim_hw.shift_gear(1);
            }
            KeyCode::ArrowLeft if self.sim.screen == AppScreen::InGame => {
                self.sim.sim_hw.shift_gear(-1);
            }
            #[cfg(not(target_arch = "wasm32"))]
            KeyCode::F12 => self.save_screenshot_flag = true,
            _ => {}
        }
    }

    fn render_and_present(&mut self) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().clamp(0.001, 0.05);
        self.last_frame = now;
        self.sim.tick(dt);

        let raw_input = self.egui_winit.take_egui_input(&self.window);
        let mut pending_actions = None;
        let head_unit_uv = self.renderer.head_unit_screen_uv;
        let mut full_output = self.egui_ctx.run_pass(raw_input, |ctx| {
            let ble_txt = self.sim.ble_status();
            let act = draw_ui(
                ctx,
                self.sim.screen,
                &mut self.sim.hud_state,
                &mut self.sim.graphics_settings,
                self.sim.biome,
                &self.sim.spline,
                &self.sim.last_telemetry,
                &self.sim.physics,
                &mut self.sim.player_profile,
                &self.sim.ai_riders,
                &mut self.sim.sim_hw,
                self.sim.use_simulator,
                &ble_txt,
                self.sim.camera_mode,
                head_unit_uv,
            );
            pending_actions = Some(act);
        });

        self.egui_winit
            .handle_platform_output(&self.window, full_output.platform_output);

        if let Some(act) = pending_actions {
            if let Some(world) = act.launch_biome {
                self.sim
                    .launch_world(world, Some((&self.device, &mut self.renderer)));
            }
            if let Some(next_screen) = act.navigate_to {
                self.sim
                    .navigate_to(next_screen, Some((&self.device, &mut self.renderer)));
            }
            if let Some(c) = act.cycle_camera {
                if self.sim.screen == AppScreen::InGame {
                    self.sim.cycle_camera_mode(c);
                }
            }
            if act.start_ble_scan {
                self.sim.use_simulator = false;
                if let Some(ble) = self.sim.ble_hw.as_mut() {
                    ble.start_scan();
                }
            }
            if act.disconnect_ble {
                if let Some(ble) = self.sim.ble_hw.as_mut() {
                    ble.disconnect();
                }
                self.sim.use_simulator = true;
            }
            if act.use_simulator {
                self.sim.use_simulator = true;
            }
            if act.request_screenshot {
                self.save_screenshot_flag = true;
            }
        }

        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                self.renderer
                    .egui_renderer
                    .update_texture(&self.device, &self.queue, *id, delta);
            }
        }

        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex) => tex,
            wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        self.renderer.render_frame(
            &self.device,
            &self.queue,
            &view,
            self.config.width,
            self.config.height,
            self.sim.biome,
            &self.sim.spline,
            &self.sim.world_geo,
            self.sim.physics.distance_m,
            self.sim.biome.player_lane_lat_m(),
            self.sim.physics.wheel_angle_rad,
            self.sim.physics.crank_angle_rad,
            self.sim.physics.lean_angle_rad,
            &self.sim.player_profile,
            &self.sim.ai_riders,
            &self.sim.animals,
            self.sim.camera_mode,
            self.sim.camera_orbit,
            self.sim.hud_state.gear_preview_yaw,
            &self.sim.graphics_settings,
            self.sim.time_s,
            Some((&paint_jobs, &screen_desc)),
        );

        for id in &full_output.textures_delta.free {
            self.renderer.egui_renderer.free_texture(id);
        }
        full_output.textures_delta.clear();

        self.queue.present(frame);

        #[cfg(not(target_arch = "wasm32"))]
        if self.save_screenshot_flag {
            self.save_screenshot_flag = false;
            let _ = render_headless_screenshot_screen(
                "screenshots/capture.png",
                self.sim.biome,
                self.sim.screen,
                self.config.width,
                self.config.height,
                self.sim.camera_mode,
            );
        }
    }
}

#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
fn load_window_icon() -> Option<winit::window::Icon> {
    let bytes = include_bytes!("../assets/icons/icon_256.png");
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .ok()?
        .into_rgba8();
    let (w, h) = img.dimensions();
    winit::window::Icon::from_rgba(img.into_raw(), w, h).ok()
}

#[cfg(target_os = "windows")]
fn apply_windows_exe_icon(window: &Window) {
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> isize;
    }
    #[link(name = "user32")]
    extern "system" {
        fn GetSystemMetrics(n_index: i32) -> i32;
        fn LoadImageW(
            h_inst: isize,
            name: *const u16,
            type_: u32,
            cx: i32,
            cy: i32,
            fu_load: u32,
        ) -> isize;
        fn SendMessageW(h_wnd: isize, msg: u32, w_param: usize, l_param: isize) -> isize;
        #[cfg(target_pointer_width = "64")]
        fn SetClassLongPtrW(h_wnd: isize, n_index: i32, dw_new_long: isize) -> isize;
        #[cfg(not(target_pointer_width = "64"))]
        fn SetClassLongW(h_wnd: isize, n_index: i32, dw_new_long: i32) -> u32;
    }

    const SM_CXICON: i32 = 11;
    const SM_CYICON: i32 = 12;
    const SM_CXSMICON: i32 = 49;
    const SM_CYSMICON: i32 = 50;
    const IMAGE_ICON: u32 = 1;
    const LR_DEFAULTSIZE: u32 = 0x0040;
    const LR_SHARED: u32 = 0x8000;
    const WM_SETICON: u32 = 0x0080;
    const ICON_SMALL: usize = 0;
    const ICON_BIG: usize = 1;
    const GCLP_HICON: i32 = -14;
    const GCLP_HICONSM: i32 = -34;

    let Ok(handle) = window.window_handle() else {
        return;
    };
    let RawWindowHandle::Win32(win32) = handle.as_raw() else {
        return;
    };
    let hwnd = win32.hwnd.get();

    unsafe {
        let hinst = GetModuleHandleW(std::ptr::null());
        let res_id_1 = 1usize as *const u16;
        let cx_big = GetSystemMetrics(SM_CXICON);
        let cy_big = GetSystemMetrics(SM_CYICON);
        let mut h_big = LoadImageW(hinst, res_id_1, IMAGE_ICON, cx_big, cy_big, LR_SHARED);
        if h_big == 0 {
            h_big = LoadImageW(hinst, res_id_1, IMAGE_ICON, 0, 0, LR_DEFAULTSIZE | LR_SHARED);
        }

        let cx_sm = GetSystemMetrics(SM_CXSMICON);
        let cy_sm = GetSystemMetrics(SM_CYSMICON);
        let mut h_sm = LoadImageW(hinst, res_id_1, IMAGE_ICON, cx_sm, cy_sm, LR_SHARED);
        if h_sm == 0 {
            h_sm = h_big;
        }

        if h_big != 0 {
            #[cfg(target_pointer_width = "64")]
            SetClassLongPtrW(hwnd, GCLP_HICON, h_big);
            #[cfg(not(target_pointer_width = "64"))]
            SetClassLongW(hwnd, GCLP_HICON, h_big as i32);
            SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_big);
        }
        if h_sm != 0 {
            #[cfg(target_pointer_width = "64")]
            SetClassLongPtrW(hwnd, GCLP_HICONSM, h_sm);
            #[cfg(not(target_pointer_width = "64"))]
            SetClassLongW(hwnd, GCLP_HICONSM, h_sm as i32);
            SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_sm);
        }
    }
}

struct CadenciaApp {
    #[allow(dead_code)]
    initial_level: Option<BiomeId>,
    state: Option<WindowGpuState>,
}

impl ApplicationHandler for CadenciaApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        #[allow(unused_mut)]
        let mut attrs = Window::default_attributes()
            .with_title("Cadencia")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 960.0));

        #[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
        {
            // Keep window hidden until GPU/world init completes so explorer.exe never times out querying WM_GETICON
            attrs = attrs.with_visible(false);

            #[cfg(target_os = "windows")]
            {
                use winit::platform::windows::{IconExtWindows, WindowAttributesExtWindows};
                let big_icon = winit::window::Icon::from_resource(1, None)
                    .ok()
                    .or_else(load_window_icon);
                let small_icon = winit::window::Icon::from_resource(
                    1,
                    Some(winit::dpi::PhysicalSize::new(32, 32)),
                )
                .ok()
                .or_else(|| big_icon.clone());
                attrs = attrs
                    .with_taskbar_icon(big_icon)
                    .with_window_icon(small_icon);
            }
            #[cfg(not(target_os = "windows"))]
            {
                attrs = attrs.with_window_icon(load_window_icon());
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            use wasm_bindgen::JsCast;
            use winit::platform::web::WindowAttributesExtWebSys;
            let canvas = web_sys::window()
                .and_then(|w| w.document())
                .and_then(|d| d.get_element_by_id("cadencia-canvas"))
                .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok());
            if let Some(c) = canvas {
                attrs = attrs.with_canvas(Some(c));
            }
        }

        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));

        #[cfg(target_os = "windows")]
        apply_windows_exe_icon(&window);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let window_ref = window.clone();
            self.state = Some(
                pollster::block_on(WindowGpuState::init(window, self.initial_level))
                    .expect("GPU init"),
            );
            #[cfg(not(target_os = "android"))]
            {
                window_ref.set_visible(true);
                #[cfg(target_os = "windows")]
                apply_windows_exe_icon(&window_ref);
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            let _ = window;
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        #[cfg(any(target_os = "android", target_os = "ios"))]
        {
            self.state = None;
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        if let WindowEvent::Resized(sz) = event {
            st.resize(sz.width, sz.height);
        }
        let touch_phase = match &event {
            WindowEvent::Touch(t) => Some(t.phase),
            _ => None,
        };
        let resp = st.egui_winit.on_window_event(&st.window, &event);
        if st.handle_orbit_window_event(&event, resp.consumed) {
            st.window.request_redraw();
        }
        if matches!(
            touch_phase,
            Some(winit::event::TouchPhase::Started | winit::event::TouchPhase::Ended)
        ) {
            // Render immediately on touch start and touch end so fast taps are never collapsed into a single egui pass
            st.render_and_present();
            st.window.request_redraw();
            return;
        }
        if resp.repaint {
            st.window.request_redraw();
        }
        if resp.consumed {
            return;
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(sz) => st.resize(sz.width, sz.height),
            WindowEvent::KeyboardInput { event: kev, .. } if kev.state == ElementState::Pressed => {
                if let PhysicalKey::Code(code) = kev.physical_key {
                    st.handle_key_pressed(code);
                }
            }
            WindowEvent::RedrawRequested => {
                st.render_and_present();
                st.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(st) = &self.state {
            st.window.request_redraw();
        }
    }
}

pub fn run_windowed(initial_level: Option<BiomeId>) {
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = CadenciaApp {
        initial_level,
        state: None,
    };
    let _ = event_loop.run_app(&mut app);
}

#[cfg(target_arch = "wasm32")]
fn web_3d_view_error() -> String {
    crate::i18n::t(crate::i18n::Language::detect_os(), "web.error_3d_view").to_owned()
}

#[cfg(target_arch = "wasm32")]
fn web_has_webgpu() -> bool {
    let Some(win) = web_sys::window() else {
        return false;
    };
    let nav = win.navigator();
    js_sys::Reflect::get(&nav, &wasm_bindgen::JsValue::from_str("gpu"))
        .map(|val| !val.is_undefined() && !val.is_null())
        .unwrap_or(false)
}

#[cfg(target_arch = "wasm32")]
fn web_viewport_physical_size() -> Option<(u32, u32)> {
    let win = web_sys::window()?;
    let css_w = win.inner_width().ok()?.as_f64()?;
    let css_h = win.inner_height().ok()?.as_f64()?;
    if css_w <= 0.0 || css_h <= 0.0 {
        return None;
    }
    let dpr = win.device_pixel_ratio().clamp(1.0, 4.0);
    let phys_w = (css_w * dpr).round().max(1.0) as u32;
    let phys_h = (css_h * dpr).round().max(1.0) as u32;
    Some((phys_w, phys_h))
}

#[cfg(target_arch = "wasm32")]
fn notify_web_ready() {
    use wasm_bindgen::JsCast;
    let Some(win) = web_sys::window() else {
        return;
    };
    if let Ok(val) = js_sys::Reflect::get(&win, &wasm_bindgen::JsValue::from_str("__cadenciaReady")) {
        if let Ok(func) = val.dyn_into::<js_sys::Function>() {
            let _ = func.call0(&wasm_bindgen::JsValue::NULL);
            return;
        }
    }
    if let Some(el) = win
        .document()
        .and_then(|d| d.get_element_by_id("cadencia-loading"))
    {
        let _ = el.set_attribute("data-state", "ready");
        let _ = el.set_attribute("hidden", "");
    }
}

#[cfg(target_arch = "wasm32")]
fn notify_web_error(message: &str) {
    use wasm_bindgen::JsCast;
    web_sys::console::error_1(&wasm_bindgen::JsValue::from_str(message));
    let Some(win) = web_sys::window() else {
        return;
    };
    if let Ok(val) = js_sys::Reflect::get(&win, &wasm_bindgen::JsValue::from_str("__cadenciaError")) {
        if let Ok(func) = val.dyn_into::<js_sys::Function>() {
            let _ = func.call1(
                &wasm_bindgen::JsValue::NULL,
                &wasm_bindgen::JsValue::from_str(message),
            );
            return;
        }
    }
    if let Some(doc) = win.document() {
        if let Some(status) = doc.get_element_by_id("cadencia-status") {
            status.set_text_content(Some(message));
        }
        if let Some(overlay) = doc.get_element_by_id("cadencia-loading") {
            let _ = overlay.set_attribute("data-state", "error");
            let _ = overlay.remove_attribute("hidden");
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn run_web() {
    console_error_panic_hook::set_once();
    use wasm_bindgen::JsCast;
    use winit::platform::web::{EventLoopExtWebSys, WindowAttributesExtWebSys};

    let event_loop = match EventLoop::new() {
        Ok(el) => el,
        Err(err) => {
            web_sys::console::error_1(&wasm_bindgen::JsValue::from_str(&format!(
                "Failed to start browser event loop: {err}"
            )));
            notify_web_error(crate::i18n::t(
                crate::i18n::Language::detect_os(),
                "web.error_start",
            ));
            return;
        }
    };

    struct WasmApp {
        cell: std::rc::Rc<std::cell::RefCell<Option<WindowGpuState>>>,
        window: Option<Arc<Window>>,
        init_started: bool,
        ready_notified: bool,
    }

    impl ApplicationHandler for WasmApp {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            if self.init_started {
                return;
            }
            self.init_started = true;

            let mut attrs = Window::default_attributes().with_title("Cadencia");
            if let Some(canvas) = web_sys::window()
                .and_then(|w| w.document())
                .and_then(|d| d.get_element_by_id("cadencia-canvas"))
                .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
            {
                if let Some((w, h)) = web_viewport_physical_size() {
                    canvas.set_width(w);
                    canvas.set_height(h);
                }
                attrs = attrs.with_canvas(Some(canvas));
            }

            let window = match event_loop.create_window(attrs) {
                Ok(w) => Arc::new(w),
                Err(err) => {
                    web_sys::console::error_1(&wasm_bindgen::JsValue::from_str(&format!(
                        "Failed to attach to canvas element: {err}"
                    )));
                    notify_web_error(crate::i18n::t(
                        crate::i18n::Language::detect_os(),
                        "web.error_start",
                    ));
                    return;
                }
            };
            self.window = Some(window.clone());

            let cell_clone = self.cell.clone();
            let win_clone = window.clone();
            wasm_bindgen_futures::spawn_local(async move {
                match WindowGpuState::init(win_clone.clone(), None).await {
                    Ok(mut st) => {
                        let cur = win_clone.inner_size();
                        if cur.width > 0 && cur.height > 0 {
                            st.resize(cur.width, cur.height);
                        }
                        *cell_clone.borrow_mut() = Some(st);
                        win_clone.request_redraw();
                    }
                    Err(err) => {
                        notify_web_error(&err);
                    }
                }
            });
        }

        fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, ev: WindowEvent) {
            let mut guard = self.cell.borrow_mut();
            let Some(st) = guard.as_mut() else {
                return;
            };
            match &ev {
                WindowEvent::Resized(sz) => st.resize(sz.width, sz.height),
                WindowEvent::ScaleFactorChanged { .. } => {
                    let cur = st.window.inner_size();
                    st.resize(cur.width, cur.height);
                }
                _ => {}
            }
            let touch_phase = match &ev {
                WindowEvent::Touch(t) => Some(t.phase),
                _ => None,
            };
            let resp = st.egui_winit.on_window_event(&st.window, &ev);
            if st.handle_orbit_window_event(&ev, resp.consumed) {
                st.window.request_redraw();
            }
            if matches!(
                touch_phase,
                Some(winit::event::TouchPhase::Started | winit::event::TouchPhase::Ended)
            ) {
                st.render_and_present();
                if !self.ready_notified {
                    self.ready_notified = true;
                    notify_web_ready();
                }
                st.window.request_redraw();
                return;
            }
            if resp.repaint {
                st.window.request_redraw();
            }
            if resp.consumed {
                return;
            }
            match ev {
                WindowEvent::CloseRequested => el.exit(),
                WindowEvent::KeyboardInput { event: kev, .. }
                    if kev.state == ElementState::Pressed =>
                {
                    if let PhysicalKey::Code(code) = kev.physical_key {
                        st.handle_key_pressed(code);
                    }
                }
                WindowEvent::RedrawRequested => {
                    let cur = st.window.inner_size();
                    if cur.width > 0 && cur.height > 0 {
                        st.resize(cur.width, cur.height);
                    }
                    st.render_and_present();
                    if !self.ready_notified {
                        self.ready_notified = true;
                        notify_web_ready();
                    }
                    st.window.request_redraw();
                }
                _ => {}
            }
        }

        fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
            if self.cell.borrow().is_some() {
                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
        }
    }

    let app = WasmApp {
        cell: std::rc::Rc::new(std::cell::RefCell::new(None)),
        window: None,
        init_started: false,
        ready_notified: false,
    };
    event_loop.spawn_app(app);
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: android_activity::AndroidApp) {
    use winit::platform::android::EventLoopBuilderExtAndroid;
    let event_loop = EventLoop::with_user_event()
        .with_android_app(app)
        .build()
        .expect("android event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = CadenciaApp {
        initial_level: None,
        state: None,
    };
    let _ = event_loop.run_app(&mut app);
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Default)]
pub struct HeadlessGearOptions {
    pub body_type: Option<crate::customization::BodyType>,
    pub body_build: Option<f32>,
    pub frame_style: Option<crate::customization::BikeFrameStyle>,
    pub wheel_style: Option<crate::customization::WheelStyle>,
    pub jersey_design: Option<crate::customization::JerseyDesign>,
    pub headgear_style: Option<crate::customization::HeadgearStyle>,
    pub gear_tab: Option<crate::customization::GearTab>,
    pub gear_yaw: Option<f32>,
    pub cam_yaw_deg: Option<f32>,
    pub cam_pitch_deg: Option<f32>,
}

#[cfg(not(target_arch = "wasm32"))]
pub fn render_headless_screenshot(
    out_path: &str,
    biome: BiomeId,
    width: u32,
    height: u32,
    camera_mode: CameraMode,
) -> Result<(), String> {
    render_headless_screenshot_screen(out_path, biome, AppScreen::InGame, width, height, camera_mode)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn render_headless_screenshot_screen(
    out_path: &str,
    biome: BiomeId,
    screen: AppScreen,
    width: u32,
    height: u32,
    camera_mode: CameraMode,
) -> Result<(), String> {
    render_headless_screenshot_at_distance(out_path, biome, screen, width, height, camera_mode, None)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn render_headless_screenshot_at_distance(
    out_path: &str,
    biome: BiomeId,
    screen: AppScreen,
    width: u32,
    height: u32,
    camera_mode: CameraMode,
    distance_override_m: Option<f32>,
) -> Result<(), String> {
    render_headless_screenshot_with_options(
        out_path,
        biome,
        screen,
        width,
        height,
        camera_mode,
        distance_override_m,
        &HeadlessGearOptions::default(),
    )
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub fn render_headless_screenshot_with_options(
    out_path: &str,
    biome: BiomeId,
    screen: AppScreen,
    width: u32,
    height: u32,
    camera_mode: CameraMode,
    distance_override_m: Option<f32>,
    gear_opts: &HeadlessGearOptions,
) -> Result<(), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| format!("adapter error: {e:?}"))?;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("cadencia_headless_dev"),
        required_features: crate::renderer::preferred_device_features(&adapter),
        required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
        ..Default::default()
    }))
    .map_err(|e| format!("device error: {e:?}"))?;

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let assets = AssetBank::load_embedded();
    let mut renderer = LigneClaireRenderer::new(&device, format, width, height, &assets);
    let mut sim = CadenciaSim::new_with_screen(biome, screen, camera_mode);
    if let Some(d) = distance_override_m {
        let s = sim.spline.sample(d);
        sim.physics = RiderPhysicsState::new_hero_default(d, s.pos.y, s.grade_pct);
        sim.ai_riders = spawn_ai_peloton(d, sim.spline.total_length_m);
    }
    if let Some(bt) = gear_opts.body_type {
        sim.player_profile.body_type = bt;
    }
    if let Some(build) = gear_opts.body_build {
        sim.player_profile.body_build = build.clamp(-1.0, 1.0);
    }
    if let Some(fs) = gear_opts.frame_style {
        sim.player_profile.frame_style = fs;
    }
    if let Some(ws) = gear_opts.wheel_style {
        sim.player_profile.wheel_style = ws;
    }
    if let Some(jd) = gear_opts.jersey_design {
        sim.player_profile.jersey_design = jd;
    }
    if let Some(hg) = gear_opts.headgear_style {
        sim.player_profile.headgear_style = hg;
    }
    if let Some(tab) = gear_opts.gear_tab {
        sim.hud_state.gear_tab = tab;
    }
    if let Some(yaw) = gear_opts.gear_yaw {
        sim.hud_state.gear_preview_yaw = yaw;
    }
    if let Some(yaw_deg) = gear_opts.cam_yaw_deg {
        sim.camera_orbit.yaw_rad = yaw_deg.to_radians();
    }
    if let Some(pitch_deg) = gear_opts.cam_pitch_deg {
        sim.camera_orbit.pitch_rad = pitch_deg.to_radians();
    }
    renderer.upload_world(&device, &sim.world_geo);

    let out_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("headless_out"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&Default::default());

    let egui_ctx = egui::Context::default();
    let pixels_per_point = (width as f32 / 1280.0).clamp(0.75, 2.0);
    // Warm up 8 frames so the 8-sample Halton(2, 3) TAA history and egui layout settle cleanly
    for frame_i in 0..8 {
        sim.time_s += 0.08;
        step_animals(0.08, &sim.spline, sim.biome, &mut sim.animals);
        sim.last_telemetry = sim.sim_hw.poll_telemetry();
        let raw_input = egui::RawInput {
            time: Some(frame_i as f64 * 0.5),
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(width as f32 / pixels_per_point, height as f32 / pixels_per_point),
            )),
            ..Default::default()
        };
        let head_unit_uv = renderer.head_unit_screen_uv;
        let mut full_out = egui_ctx.run_pass(raw_input, |ctx| {
            let ble_txt = sim.ble_status();
            let _ = draw_ui(
                ctx,
                sim.screen,
                &mut sim.hud_state,
                &mut sim.graphics_settings,
                sim.biome,
                &sim.spline,
                &sim.last_telemetry,
                &sim.physics,
                &mut sim.player_profile,
                &sim.ai_riders,
                &mut sim.sim_hw,
                sim.use_simulator,
                &ble_txt,
                sim.camera_mode,
                head_unit_uv,
            );
        });
        let paint_jobs = egui_ctx.tessellate(full_out.shapes, pixels_per_point);
        for (id, deltas) in &full_out.textures_delta.set {
            for delta in deltas {
                renderer
                    .egui_renderer
                    .update_texture(&device, &queue, *id, delta);
            }
        }
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point,
        };
        renderer.render_frame(
            &device,
            &queue,
            &out_view,
            width,
            height,
            sim.biome,
            &sim.spline,
            &sim.world_geo,
            sim.physics.distance_m,
            sim.biome.player_lane_lat_m(),
            sim.physics.wheel_angle_rad,
            sim.physics.crank_angle_rad,
            sim.physics.lean_angle_rad,
            &sim.player_profile,
            &sim.ai_riders,
            &sim.animals,
            sim.camera_mode,
            sim.camera_orbit,
            sim.hud_state.gear_preview_yaw,
            &sim.graphics_settings,
            sim.time_s,
            Some((&paint_jobs, &screen_desc)),
        );
        for id in &full_out.textures_delta.free {
            renderer.egui_renderer.free_texture(id);
        }
        full_out.textures_delta.clear();
    }

    let bytes_per_row_unpadded = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = bytes_per_row_unpadded.div_ceil(align) * align;
    let buf_size = (padded_bytes_per_row * height) as u64;

    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("screenshot_readback"),
        size: buf_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("screenshot_copy"),
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &out_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &read_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(enc.finish()));

    let slice = read_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| format!("map recv: {e}"))?
        .map_err(|e| format!("map failed: {e:?}"))?;

    let data = slice
        .get_mapped_range()
        .map_err(|e| format!("mapped_range: {e:?}"))?;
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height {
        let start = (row * padded_bytes_per_row) as usize;
        let end = start + bytes_per_row_unpadded as usize;
        pixels.extend_from_slice(&data[start..end]);
    }
    drop(data);
    read_buf.unmap();

    if let Some(parent) = std::path::Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    image::save_buffer(out_path, &pixels, width, height, image::ColorType::Rgba8)
        .map_err(|e| format!("save_buffer: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod orbit_input_tests {
    use super::*;

    #[test]
    fn touch_swipe_respects_deadzone_transitions_third_person_and_preserves_first_person() {
        let mut input = OrbitInputState::default();
        let mut mode = CameraMode::Side;
        let mut orbit = CameraOrbit::default();
        let scale = 2.0_f64; // HiDPI 2x

        // Touch start on open 3D viewport
        assert!(!input.on_touch(
            1,
            TouchPhase::Started,
            (200.0, 200.0),
            AppScreen::InGame,
            false,
            false,
            scale,
            &mut mode,
            &mut orbit,
        ));
        assert!(input.active_touch.is_some());
        assert_eq!(mode, CameraMode::Side);

        // Move 8 physical px = 4 logical px (< 6px deadzone): must NOT switch modes or orbit
        assert!(!input.on_touch(
            1,
            TouchPhase::Moved,
            (208.0, 200.0),
            AppScreen::InGame,
            false,
            false,
            scale,
            &mut mode,
            &mut orbit,
        ));
        assert_eq!(mode, CameraMode::Side, "tap below deadzone must not switch modes");
        assert!(orbit.is_zero(), "movement inside 6px deadzone must not move camera");

        // Second finger touching down and moving must be completely ignored
        assert!(!input.on_touch(
            2,
            TouchPhase::Started,
            (400.0, 400.0),
            AppScreen::InGame,
            false,
            false,
            scale,
            &mut mode,
            &mut orbit,
        ));
        assert!(!input.on_touch(
            2,
            TouchPhase::Moved,
            (600.0, 400.0),
            AppScreen::InGame,
            false,
            false,
            scale,
            &mut mode,
            &mut orbit,
        ));
        assert_eq!(mode, CameraMode::Side, "second finger must not switch modes");
        assert!(orbit.is_zero(), "second finger must be ignored");
        // Second finger ending must NOT release first finger
        assert!(!input.on_touch(
            2,
            TouchPhase::Ended,
            (600.0, 400.0),
            AppScreen::InGame,
            false,
            false,
            scale,
            &mut mode,
            &mut orbit,
        ));
        assert_eq!(input.active_touch.map(|t| t.0), Some(1));

        // First finger moves another 20 physical px = +10 logical px (total 14 logical px >= 6px):
        // transitions Side -> FreeOrbit seeded with initial_free_orbit_from_mode(Side), then applies drag!
        assert!(input.on_touch(
            1,
            TouchPhase::Moved,
            (228.0, 220.0),
            AppScreen::InGame,
            false,
            false,
            scale,
            &mut mode,
            &mut orbit,
        ));
        assert_eq!(mode, CameraMode::FreeOrbit);
        let mut expected_side_orbit = initial_free_orbit_from_mode(CameraMode::Side);
        expected_side_orbit.apply_drag(10.0, 10.0);
        assert!((orbit.yaw_rad - expected_side_orbit.yaw_rad).abs() < 1e-5);
        assert!((orbit.pitch_rad - expected_side_orbit.pitch_rad).abs() < 1e-5);

        // Ended clears active touch cleanly while staying in FreeOrbit at the rotated angle
        input.on_touch(
            1,
            TouchPhase::Ended,
            (228.0, 220.0),
            AppScreen::InGame,
            false,
            false,
            scale,
            &mut mode,
            &mut orbit,
        );
        assert!(input.active_touch.is_none());
        assert_eq!(mode, CameraMode::FreeOrbit);
        assert!((orbit.yaw_rad - expected_side_orbit.yaw_rad).abs() < 1e-5);

        // Tap (start -> move < 6px -> end) in Chase stays in Chase
        let mut tap_mode = CameraMode::Chase;
        let mut tap_orbit = CameraOrbit::default();
        assert!(!input.on_touch(
            10,
            TouchPhase::Started,
            (100.0, 100.0),
            AppScreen::InGame,
            false,
            false,
            1.0,
            &mut tap_mode,
            &mut tap_orbit,
        ));
        assert!(!input.on_touch(
            10,
            TouchPhase::Moved,
            (103.0, 102.0),
            AppScreen::InGame,
            false,
            false,
            1.0,
            &mut tap_mode,
            &mut tap_orbit,
        ));
        assert!(!input.on_touch(
            10,
            TouchPhase::Ended,
            (103.0, 102.0),
            AppScreen::InGame,
            false,
            false,
            1.0,
            &mut tap_mode,
            &mut tap_orbit,
        ));
        assert_eq!(tap_mode, CameraMode::Chase);
        assert!(tap_orbit.is_zero());

        // Touch swipe in FirstPerson and ChestPov stays in first-person and rotates look direction
        for fp_mode in [CameraMode::FirstPerson, CameraMode::ChestPov] {
            let mut m = fp_mode;
            let mut o = CameraOrbit::default();
            assert!(!input.on_touch(
                20,
                TouchPhase::Started,
                (100.0, 100.0),
                AppScreen::InGame,
                false,
                false,
                1.0,
                &mut m,
                &mut o,
            ));
            assert!(input.on_touch(
                20,
                TouchPhase::Moved,
                (140.0, 115.0),
                AppScreen::InGame,
                false,
                false,
                1.0,
                &mut m,
                &mut o,
            ));
            assert_eq!(m, fp_mode, "touch swipe in {fp_mode:?} must stay in {fp_mode:?}");
            assert!(!o.is_zero(), "touch swipe in {fp_mode:?} must rotate look");
            input.on_touch(
                20,
                TouchPhase::Ended,
                (140.0, 115.0),
                AppScreen::InGame,
                false,
                false,
                1.0,
                &mut m,
                &mut o,
            );
        }

        // Cancelled also clears cleanly
        input.on_touch(
            3,
            TouchPhase::Started,
            (100.0, 100.0),
            AppScreen::InGame,
            false,
            false,
            1.0,
            &mut mode,
            &mut orbit,
        );
        assert!(input.active_touch.is_some());
        input.on_touch(
            3,
            TouchPhase::Cancelled,
            (100.0, 100.0),
            AppScreen::InGame,
            false,
            false,
            1.0,
            &mut mode,
            &mut orbit,
        );
        assert!(input.active_touch.is_none());

        // Focused(false) clears active touch & middle drag so drags never stick
        input.on_touch(
            4,
            TouchPhase::Started,
            (100.0, 100.0),
            AppScreen::InGame,
            false,
            false,
            1.0,
            &mut mode,
            &mut orbit,
        );
        input.middle_dragging = true;
        input.on_focus_lost();
        assert!(input.active_touch.is_none());
        assert!(!input.middle_dragging);
    }

    #[test]
    fn middle_mouse_transitions_third_person_preserves_first_person_and_resets_cleanly() {
        let mut input = OrbitInputState::default();
        let mut mode = CameraMode::Chase;
        let mut orbit = CameraOrbit::default();

        // Prime cursor position
        assert!(!input.on_cursor_moved(
            (300.0, 300.0),
            AppScreen::InGame,
            false,
            1.0,
            mode,
            &mut orbit,
        ));

        // Blocked by egui UI: middle press must NOT switch mode or start dragging
        assert!(!input.on_middle_button(
            ElementState::Pressed,
            AppScreen::InGame,
            false,
            true,
            &mut mode,
            &mut orbit,
        ));
        assert!(!input.middle_dragging);
        assert_eq!(mode, CameraMode::Chase);

        // Unblocked in-game middle press in Chase transitions immediately to FreeOrbit & returns true
        assert!(input.on_middle_button(
            ElementState::Pressed,
            AppScreen::InGame,
            false,
            false,
            &mut mode,
            &mut orbit,
        ));
        assert!(input.middle_dragging);
        assert_eq!(mode, CameraMode::FreeOrbit);
        assert_eq!(orbit, initial_free_orbit_from_mode(CameraMode::Chase));

        // Dragging updates orbit
        assert!(input.on_cursor_moved(
            (400.0, 340.0),
            AppScreen::InGame,
            false,
            1.0,
            mode,
            &mut orbit,
        ));
        assert!(!orbit.is_zero());
        assert!(
            (orbit.yaw_rad - (-100.0 * crate::renderer::CAMERA_ORBIT_YAW_SENSITIVITY)).abs() < 1e-5
        );
        assert!(
            (orbit.pitch_rad - (40.0 * crate::renderer::CAMERA_ORBIT_PITCH_SENSITIVITY)).abs() < 1e-5
        );

        // Releasing stops drag while staying in FreeOrbit at the rotated angle
        assert!(!input.on_middle_button(
            ElementState::Released,
            AppScreen::InGame,
            false,
            false,
            &mut mode,
            &mut orbit,
        ));
        assert!(!input.middle_dragging);
        assert_eq!(mode, CameraMode::FreeOrbit);
        let prev_orbit = orbit;
        assert!(!input.on_cursor_moved(
            (500.0, 380.0),
            AppScreen::InGame,
            false,
            1.0,
            mode,
            &mut orbit,
        ));
        assert_eq!(orbit, prev_orbit);

        // Pressing middle mouse again while ALREADY in FreeOrbit keeps existing orbit angle
        assert!(!input.on_middle_button(
            ElementState::Pressed,
            AppScreen::InGame,
            false,
            false,
            &mut mode,
            &mut orbit,
        ));
        assert!(input.middle_dragging);
        assert_eq!(mode, CameraMode::FreeOrbit);
        assert_eq!(orbit, prev_orbit);
        input.on_middle_button(
            ElementState::Released,
            AppScreen::InGame,
            false,
            false,
            &mut mode,
            &mut orbit,
        );

        // Pressing middle mouse in Side and TurnaroundFront34 transitions to FreeOrbit seeded cleanly
        for preset in [CameraMode::Side, CameraMode::TurnaroundFront34] {
            let mut m = preset;
            let mut o = CameraOrbit::default();
            assert!(input.on_middle_button(
                ElementState::Pressed,
                AppScreen::InGame,
                false,
                false,
                &mut m,
                &mut o,
            ));
            assert_eq!(m, CameraMode::FreeOrbit);
            assert_eq!(o, initial_free_orbit_from_mode(preset));
            assert!(input.middle_dragging);
            input.on_middle_button(
                ElementState::Released,
                AppScreen::InGame,
                false,
                false,
                &mut m,
                &mut o,
            );
        }

        // Pressing middle mouse in FirstPerson and ChestPov stays in first-person and rotates look
        for fp_mode in [CameraMode::FirstPerson, CameraMode::ChestPov] {
            let mut m = fp_mode;
            let mut o = CameraOrbit::default();
            input.last_cursor_pos = Some((300.0, 300.0));
            assert!(!input.on_middle_button(
                ElementState::Pressed,
                AppScreen::InGame,
                false,
                false,
                &mut m,
                &mut o,
            ));
            assert_eq!(m, fp_mode, "middle press in {fp_mode:?} must stay in {fp_mode:?}");
            assert!(input.middle_dragging);
            assert!(input.on_cursor_moved(
                (360.0, 320.0),
                AppScreen::InGame,
                false,
                1.0,
                m,
                &mut o,
            ));
            assert_eq!(m, fp_mode);
            assert!(!o.is_zero(), "middle drag in {fp_mode:?} must rotate look");
            input.on_middle_button(
                ElementState::Released,
                AppScreen::InGame,
                false,
                false,
                &mut m,
                &mut o,
            );
        }

        // AvatarEditor middle drag is owned exclusively by gear.rs turntable (no double-rotation)
        let mut gear_mode = CameraMode::GearEditor;
        let mut gear_orbit = prev_orbit;
        assert!(!input.on_middle_button(
            ElementState::Pressed,
            AppScreen::AvatarEditor,
            false,
            false,
            &mut gear_mode,
            &mut gear_orbit,
        ));
        assert!(!input.middle_dragging);
        assert_eq!(gear_mode, CameraMode::GearEditor);
        assert!(!input.on_cursor_moved(
            (550.0, 380.0),
            AppScreen::AvatarEditor,
            false,
            1.0,
            gear_mode,
            &mut gear_orbit,
        ));
        assert_eq!(gear_orbit, prev_orbit);

        // Verify CadenciaSim resets camera_orbit on camera cycle, switch_biome, launch_world, navigate_to
        let mut sim = CadenciaSim::new(BiomeId::MountainClimb, CameraMode::FreeOrbit);
        sim.camera_orbit.apply_drag(120.0, 30.0);
        assert!(!sim.camera_orbit.is_zero());
        let next_cam = sim.camera_mode.next();
        sim.cycle_camera_mode(next_cam);
        assert!(sim.camera_orbit.is_zero());
        assert_eq!(sim.camera_mode, CameraMode::Chase);

        sim.camera_orbit.apply_drag(80.0, -20.0);
        sim.switch_biome(BiomeId::CoastalPromenade, None);
        assert!(sim.camera_orbit.is_zero());

        sim.camera_orbit.apply_drag(80.0, -20.0);
        sim.launch_world(BiomeId::RollingRuralGravel, None);
        assert!(sim.camera_orbit.is_zero());

        sim.camera_orbit.apply_drag(80.0, -20.0);
        sim.navigate_to(AppScreen::MainMenu, None);
        assert!(sim.camera_orbit.is_zero());
    }
}

#[cfg(all(test, not(any(target_arch = "wasm32", target_os = "android"))))]
mod tests {
    use super::load_window_icon;

    #[test]
    fn app_window_icon_decodes_cleanly() {
        assert!(
            load_window_icon().is_some(),
            "Embedded 256x256 PNG window icon must decode cleanly"
        );
    }
}
