#[cfg(not(target_arch = "wasm32"))]
use cadencia_lib::customization::{
    BikeFrameStyle, BodyType, GearTab, HeadgearStyle, JerseyDesign, WheelStyle,
};
#[cfg(not(target_arch = "wasm32"))]
use cadencia_lib::renderer::CameraMode;
#[cfg(not(target_arch = "wasm32"))]
use cadencia_lib::ui::AppScreen;
#[cfg(not(target_arch = "wasm32"))]
use cadencia_lib::world::BiomeId;
#[cfg(not(target_arch = "wasm32"))]
use cadencia_lib::HeadlessGearOptions;

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        env_logger::init();
        let args: Vec<String> = std::env::args().collect();
        let mut screenshot_path: Option<String> = None;
        let mut explicit_biome: Option<BiomeId> = None;
        let mut direct_level: Option<BiomeId> = None;
        let mut explicit_screen: Option<AppScreen> = None;
        let mut width = 1280_u32;
        let mut height = 960_u32;
        let mut camera = CameraMode::Chase;
        let mut distance_override_m: Option<f32> = None;
        let mut gear_opts = HeadlessGearOptions::default();

        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--screenshot" if i + 1 < args.len() => {
                    screenshot_path = Some(args[i + 1].clone());
                    i += 2;
                }
                "--distance" if i + 1 < args.len() => {
                    if let Ok(d) = args[i + 1].parse() {
                        distance_override_m = Some(d);
                    }
                    i += 2;
                }
                "--level" if i + 1 < args.len() => {
                    match BiomeId::from_str_arg(&args[i + 1]) {
                        Some(b) => {
                            direct_level = Some(b);
                            explicit_biome = Some(b);
                        }
                        None => {
                            eprintln!(
                                "Unknown level '{}'. Valid levels: cerro, rambla, campo",
                                args[i + 1]
                            );
                            std::process::exit(1);
                        }
                    }
                    i += 2;
                }
                "--biome" if i + 1 < args.len() => {
                    if let Some(b) = BiomeId::from_str_arg(&args[i + 1]) {
                        explicit_biome = Some(b);
                    }
                    i += 2;
                }
                "--screen" if i + 1 < args.len() => {
                    if let Some(s) = AppScreen::from_str_arg(&args[i + 1]) {
                        explicit_screen = Some(s);
                    }
                    i += 2;
                }
                "--width" if i + 1 < args.len() => {
                    if let Ok(w) = args[i + 1].parse() {
                        width = w;
                    }
                    i += 2;
                }
                "--height" if i + 1 < args.len() => {
                    if let Ok(h) = args[i + 1].parse() {
                        height = h;
                    }
                    i += 2;
                }
                "--camera" if i + 1 < args.len() => {
                    camera = match args[i + 1].to_ascii_lowercase().as_str() {
                        "menu" | "main_menu" => CameraMode::MainMenu,
                        "gear" | "gear_editor" => CameraMode::GearEditor,
                        "close" => CameraMode::Close,
                        "wide" => CameraMode::Wide,
                        "side" => CameraMode::Side,
                        "back" => CameraMode::TurnaroundBack,
                        "34_back" | "back34" => CameraMode::TurnaroundBack34,
                        "34_front" | "front34" => CameraMode::TurnaroundFront34,
                        "fp" | "first_person" => CameraMode::FirstPerson,
                        "chest" | "pov" | "chest_pov" => CameraMode::ChestPov,
                        "free" | "free_orbit" | "orbit" => CameraMode::FreeOrbit,
                        _ => CameraMode::Chase,
                    };
                    i += 2;
                }
                "--body" if i + 1 < args.len() => {
                    gear_opts.body_type = BodyType::from_str_arg(&args[i + 1]);
                    i += 2;
                }
                "--build" if i + 1 < args.len() => {
                    if let Ok(b) = args[i + 1].parse::<f32>() {
                        gear_opts.body_build = Some(b.clamp(-1.0, 1.0));
                    }
                    i += 2;
                }
                "--frame" if i + 1 < args.len() => {
                    gear_opts.frame_style = BikeFrameStyle::from_str_arg(&args[i + 1]);
                    i += 2;
                }
                "--wheel" if i + 1 < args.len() => {
                    gear_opts.wheel_style = WheelStyle::from_str_arg(&args[i + 1]);
                    i += 2;
                }
                "--jersey" if i + 1 < args.len() => {
                    gear_opts.jersey_design = JerseyDesign::from_str_arg(&args[i + 1]);
                    i += 2;
                }
                "--headgear" if i + 1 < args.len() => {
                    gear_opts.headgear_style = HeadgearStyle::from_str_arg(&args[i + 1]);
                    i += 2;
                }
                "--gear-tab" if i + 1 < args.len() => {
                    gear_opts.gear_tab = GearTab::from_str_arg(&args[i + 1]);
                    i += 2;
                }
                "--gear-yaw" if i + 1 < args.len() => {
                    if let Ok(y) = args[i + 1].parse::<f32>() {
                        gear_opts.gear_yaw = Some(y);
                    }
                    i += 2;
                }
                "--cam-yaw" if i + 1 < args.len() => {
                    if let Ok(y) = args[i + 1].parse::<f32>() {
                        gear_opts.cam_yaw_deg = Some(y);
                    }
                    i += 2;
                }
                "--cam-pitch" if i + 1 < args.len() => {
                    if let Ok(p) = args[i + 1].parse::<f32>() {
                        gear_opts.cam_pitch_deg = Some(p);
                    }
                    i += 2;
                }
                _ => i += 1,
            }
        }

        if let Some(out) = screenshot_path {
            let screen = explicit_screen.unwrap_or(if direct_level.is_some() || explicit_biome.is_some() {
                AppScreen::InGame
            } else {
                AppScreen::MainMenu
            });
            let biome = explicit_biome.unwrap_or_else(BiomeId::random);
            if let Err(err) = cadencia_lib::render_headless_screenshot_with_options(
                &out,
                biome,
                screen,
                width,
                height,
                camera,
                distance_override_m,
                &gear_opts,
            ) {
                eprintln!("Screenshot failed: {err}");
                std::process::exit(1);
            }
            println!("Saved screenshot to {out}");
        } else {
            cadencia_lib::run_windowed(direct_level);
        }
    }
}
