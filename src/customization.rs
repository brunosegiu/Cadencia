//! Rider, maillot, headwear, and bicycle customization types and curated
//! Franco-Belgian *Ligne Claire* color palettes.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BodyType {
    /// Body Type A (feminine athletic silhouette).
    Female,
    /// Body Type B (masculine athletic silhouette).
    #[default]
    Male,
}

impl BodyType {
    pub const ALL: &'static [Self] = &[Self::Female, Self::Male];

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Female => "A",
            Self::Male => "B",
        }
    }

    pub fn label_es(self) -> &'static str {
        match self {
            Self::Female => "A",
            Self::Male => "B",
        }
    }

    pub fn from_str_arg(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "female" | "a" | "body_a" | "type_a" | "f" | "femenino" => Some(Self::Female),
            "male" | "b" | "body_b" | "type_b" | "m" | "masculino" => Some(Self::Male),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BikeFrameStyle {
    #[default]
    ClassicRoad,
    AeroCarbon,
    GravelAdventure,
    VintageSteel,
}

impl BikeFrameStyle {
    pub const ALL: &'static [Self] = &[
        Self::ClassicRoad,
        Self::AeroCarbon,
        Self::GravelAdventure,
        Self::VintageSteel,
    ];

    pub fn label_en(self) -> &'static str {
        match self {
            Self::ClassicRoad => "Classic Road",
            Self::AeroCarbon => "Aero Carbon",
            Self::GravelAdventure => "Gravel Adventure",
            Self::VintageSteel => "Vintage Steel",
        }
    }

    pub fn label_es(self) -> &'static str {
        match self {
            Self::ClassicRoad => "Ruta Clásica",
            Self::AeroCarbon => "Aero Carbono",
            Self::GravelAdventure => "Gravel Aventura",
            Self::VintageSteel => "Acero Clásico",
        }
    }

    pub fn from_str_arg(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "classic" | "classic_road" | "road" => Some(Self::ClassicRoad),
            "aero" | "aero_carbon" | "carbon" => Some(Self::AeroCarbon),
            "gravel" | "gravel_adventure" | "adventure" => Some(Self::GravelAdventure),
            "vintage" | "vintage_steel" | "steel" | "retro" => Some(Self::VintageSteel),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WheelStyle {
    #[default]
    ClassicSpoked,
    DeepAero,
    TriSpoke,
    GravelKnobby,
}

impl WheelStyle {
    pub const ALL: &'static [Self] = &[
        Self::ClassicSpoked,
        Self::DeepAero,
        Self::TriSpoke,
        Self::GravelKnobby,
    ];

    pub fn label_en(self) -> &'static str {
        match self {
            Self::ClassicSpoked => "Classic Spoked",
            Self::DeepAero => "Deep Aero",
            Self::TriSpoke => "Tri-Spoke",
            Self::GravelKnobby => "Gravel Knobby",
        }
    }

    pub fn label_es(self) -> &'static str {
        match self {
            Self::ClassicSpoked => "Rayos Clásicos",
            Self::DeepAero => "Perfil Aero",
            Self::TriSpoke => "Tres Aspas",
            Self::GravelKnobby => "Gravel Tacos",
        }
    }

    pub fn from_str_arg(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "classic" | "classic_spoked" | "spoked" => Some(Self::ClassicSpoked),
            "aero" | "deep_aero" | "deep" => Some(Self::DeepAero),
            "trispoke" | "tri_spoke" | "tri-spoke" | "tri" | "3spoke" => Some(Self::TriSpoke),
            "gravel" | "gravel_knobby" | "knobby" => Some(Self::GravelKnobby),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum JerseyDesign {
    #[default]
    ClassicPanel,
    BretonStripes,
    ChampionSash,
    AlpineChevron,
    PolkaDots,
    VerticalRace,
}

impl JerseyDesign {
    pub const ALL: &'static [Self] = &[
        Self::ClassicPanel,
        Self::BretonStripes,
        Self::ChampionSash,
        Self::AlpineChevron,
        Self::PolkaDots,
        Self::VerticalRace,
    ];

    pub fn pattern_id(self) -> u32 {
        match self {
            Self::ClassicPanel => 0,
            Self::BretonStripes => 1,
            Self::ChampionSash => 2,
            Self::AlpineChevron => 3,
            Self::PolkaDots => 4,
            Self::VerticalRace => 5,
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::ClassicPanel => "Classic Panel",
            Self::BretonStripes => "Breton Stripes",
            Self::ChampionSash => "Champion Sash",
            Self::AlpineChevron => "Alpine Chevron",
            Self::PolkaDots => "Polka Dots",
            Self::VerticalRace => "Vertical Race",
        }
    }

    pub fn label_es(self) -> &'static str {
        match self {
            Self::ClassicPanel => "Panel Clásico",
            Self::BretonStripes => "Franjas Bretoñas",
            Self::ChampionSash => "Banda Campeón",
            Self::AlpineChevron => "Chevrón Alpino",
            Self::PolkaDots => "Lunares Montaña",
            Self::VerticalRace => "Franja Vertical",
        }
    }

    pub fn from_str_arg(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "classic" | "classic_panel" | "panel" => Some(Self::ClassicPanel),
            "breton" | "breton_stripes" | "stripes" => Some(Self::BretonStripes),
            "sash" | "champion_sash" | "champion" => Some(Self::ChampionSash),
            "chevron" | "alpine_chevron" | "alpine" => Some(Self::AlpineChevron),
            "polka" | "polka_dots" | "dots" | "kom" => Some(Self::PolkaDots),
            "vertical" | "vertical_race" | "race" => Some(Self::VerticalRace),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HeadgearStyle {
    #[default]
    AeroHelmet,
    ClassicHelmet,
    CyclingCap,
    TimeTrialHelmet,
    None,
}

impl HeadgearStyle {
    pub const ALL: &'static [Self] = &[
        Self::AeroHelmet,
        Self::ClassicHelmet,
        Self::CyclingCap,
        Self::TimeTrialHelmet,
        Self::None,
    ];

    pub fn label_en(self) -> &'static str {
        match self {
            Self::AeroHelmet => "Aero Helmet",
            Self::ClassicHelmet => "Classic Helmet",
            Self::CyclingCap => "Cycling Cap",
            Self::TimeTrialHelmet => "Time Trial",
            Self::None => "No Headwear",
        }
    }

    pub fn label_es(self) -> &'static str {
        match self {
            Self::AeroHelmet => "Casco Aero",
            Self::ClassicHelmet => "Casco Clásico",
            Self::CyclingCap => "Gorra Ciclista",
            Self::TimeTrialHelmet => "Casco Contrarreloj",
            Self::None => "Sin Casco",
        }
    }

    pub fn from_str_arg(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "aero" | "aero_helmet" => Some(Self::AeroHelmet),
            "classic" | "classic_helmet" => Some(Self::ClassicHelmet),
            "cap" | "cycling_cap" | "casquette" | "gorra" => Some(Self::CyclingCap),
            "tt" | "tt_helmet" | "time_trial" | "time_trial_helmet" | "timetrial" => {
                Some(Self::TimeTrialHelmet)
            }
            "none" | "bare" | "off" | "no_headwear" => Some(Self::None),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GearTab {
    #[default]
    Body,
    Maillot,
    Head,
    Bike,
}

impl GearTab {
    pub const ALL: &'static [Self] = &[Self::Body, Self::Maillot, Self::Head, Self::Bike];

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Body => "BODY",
            Self::Maillot => "MAILLOT",
            Self::Head => "HEAD",
            Self::Bike => "BIKE",
        }
    }

    pub fn label_es(self) -> &'static str {
        match self {
            Self::Body => "CUERPO",
            Self::Maillot => "MAILLOT",
            Self::Head => "CABEZA",
            Self::Bike => "BICI",
        }
    }

    pub fn from_str_arg(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "body" | "cuerpo" => Some(Self::Body),
            "maillot" | "jersey" | "kit" => Some(Self::Maillot),
            "head" | "headgear" | "helmet" | "cabeza" => Some(Self::Head),
            "bike" | "bici" | "bicycle" => Some(Self::Bike),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorSwatch {
    pub name_en: &'static str,
    pub name_es: &'static str,
    pub rgba: [f32; 4],
}

/// Converts normalized `[0.0..=1.0]` RGBA into 8-bit RGB for portrait avatars.
pub fn rgba_to_rgb_u8(rgba: [f32; 4]) -> [u8; 3] {
    [
        (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

/// Curated Franco-Belgian *Ligne Claire* jersey palette (10 colors).
pub const JERSEY_SWATCHES: &[ColorSwatch] = &[
    ColorSwatch {
        name_en: "Steel Blue",
        name_es: "Azul Acero",
        rgba: [0.310, 0.530, 0.730, 1.0],
    },
    ColorSwatch {
        name_en: "Vermilion",
        name_es: "Bermellón",
        rgba: [0.770, 0.310, 0.290, 1.0],
    },
    ColorSwatch {
        name_en: "Maillot Ochre",
        name_es: "Ocre Maillot",
        rgba: [0.910, 0.750, 0.310, 1.0],
    },
    ColorSwatch {
        name_en: "Cream Ivory",
        name_es: "Marfil Crema",
        rgba: [0.935, 0.905, 0.825, 1.0],
    },
    ColorSwatch {
        name_en: "Alpine Pine",
        name_es: "Pino Alpino",
        rgba: [0.220, 0.480, 0.360, 1.0],
    },
    ColorSwatch {
        name_en: "Midnight Navy",
        name_es: "Azul Marino",
        rgba: [0.180, 0.255, 0.435, 1.0],
    },
    ColorSwatch {
        name_en: "Terracotta",
        name_es: "Terracota",
        rgba: [0.805, 0.440, 0.285, 1.0],
    },
    ColorSwatch {
        name_en: "Coastal Teal",
        name_es: "Turquesa Costero",
        rgba: [0.265, 0.575, 0.590, 1.0],
    },
    ColorSwatch {
        name_en: "Ink Charcoal",
        name_es: "Carbón Tinta",
        rgba: [0.215, 0.230, 0.255, 1.0],
    },
    ColorSwatch {
        name_en: "Bordeaux",
        name_es: "Burdeos",
        rgba: [0.545, 0.225, 0.290, 1.0],
    },
];

/// Curated bib shorts palette (6 colors).
pub const SHORTS_SWATCHES: &[ColorSwatch] = &[
    ColorSwatch {
        name_en: "Ink Charcoal",
        name_es: "Carbón Tinta",
        rgba: [0.165, 0.175, 0.195, 1.0],
    },
    ColorSwatch {
        name_en: "Marine Navy",
        name_es: "Azul Marino",
        rgba: [0.155, 0.215, 0.325, 1.0],
    },
    ColorSwatch {
        name_en: "Espresso",
        name_es: "Café Expreso",
        rgba: [0.260, 0.205, 0.175, 1.0],
    },
    ColorSwatch {
        name_en: "Slate Graphite",
        name_es: "Grafito Pizarra",
        rgba: [0.295, 0.315, 0.345, 1.0],
    },
    ColorSwatch {
        name_en: "Forest Olive",
        name_es: "Oliva Bosque",
        rgba: [0.235, 0.305, 0.225, 1.0],
    },
    ColorSwatch {
        name_en: "Burgundy",
        name_es: "Borgoña",
        rgba: [0.355, 0.170, 0.205, 1.0],
    },
];

/// Curated headwear shell & accent palette (10 colors).
pub const HEADGEAR_SWATCHES: &[ColorSwatch] = &[
    ColorSwatch {
        name_en: "Slate Grey",
        name_es: "Gris Pizarra",
        rgba: [0.430, 0.460, 0.500, 1.0],
    },
    ColorSwatch {
        name_en: "Crimson",
        name_es: "Carmesí",
        rgba: [0.780, 0.310, 0.290, 1.0],
    },
    ColorSwatch {
        name_en: "Chalk White",
        name_es: "Blanco Tiza",
        rgba: [0.935, 0.925, 0.890, 1.0],
    },
    ColorSwatch {
        name_en: "Tour Ochre",
        name_es: "Ocre Tour",
        rgba: [0.910, 0.750, 0.310, 1.0],
    },
    ColorSwatch {
        name_en: "Steel Blue",
        name_es: "Azul Acero",
        rgba: [0.310, 0.530, 0.730, 1.0],
    },
    ColorSwatch {
        name_en: "Matte Ink",
        name_es: "Negro Tinta",
        rgba: [0.195, 0.210, 0.235, 1.0],
    },
    ColorSwatch {
        name_en: "Racing Green",
        name_es: "Verde Carrera",
        rgba: [0.225, 0.465, 0.340, 1.0],
    },
    ColorSwatch {
        name_en: "Celeste",
        name_es: "Celeste",
        rgba: [0.515, 0.765, 0.735, 1.0],
    },
    ColorSwatch {
        name_en: "Terracotta",
        name_es: "Terracota",
        rgba: [0.805, 0.440, 0.285, 1.0],
    },
    ColorSwatch {
        name_en: "Midnight Navy",
        name_es: "Azul Marino",
        rgba: [0.185, 0.260, 0.430, 1.0],
    },
];

/// Curated bicycle frame paint palette (10 colors).
pub const FRAME_SWATCHES: &[ColorSwatch] = &[
    ColorSwatch {
        name_en: "Slate Blue",
        name_es: "Azul Pizarra",
        rgba: [0.463, 0.525, 0.588, 1.0],
    },
    ColorSwatch {
        name_en: "Celeste Mint",
        name_es: "Celeste Clásico",
        rgba: [0.475, 0.755, 0.705, 1.0],
    },
    ColorSwatch {
        name_en: "Corsa Red",
        name_es: "Rojo Corsa",
        rgba: [0.765, 0.255, 0.240, 1.0],
    },
    ColorSwatch {
        name_en: "British Green",
        name_es: "Verde Inglés",
        rgba: [0.205, 0.415, 0.305, 1.0],
    },
    ColorSwatch {
        name_en: "Champagne",
        name_es: "Champán",
        rgba: [0.855, 0.750, 0.510, 1.0],
    },
    ColorSwatch {
        name_en: "Raw Carbon",
        name_es: "Carbono Mate",
        rgba: [0.225, 0.240, 0.265, 1.0],
    },
    ColorSwatch {
        name_en: "Pearl Ivory",
        name_es: "Marfil Perla",
        rgba: [0.910, 0.885, 0.825, 1.0],
    },
    ColorSwatch {
        name_en: "Cobalt",
        name_es: "Cobalto",
        rgba: [0.235, 0.430, 0.705, 1.0],
    },
    ColorSwatch {
        name_en: "Burnt Copper",
        name_es: "Cobre Tostado",
        rgba: [0.735, 0.420, 0.245, 1.0],
    },
    ColorSwatch {
        name_en: "Vintage Plum",
        name_es: "Ciruela Clásico",
        rgba: [0.485, 0.225, 0.295, 1.0],
    },
];

/// Curated warm skin tone palette (6 tones).
pub const SKIN_SWATCHES: &[ColorSwatch] = &[
    ColorSwatch {
        name_en: "Fair Porcelain",
        name_es: "Claro Porcelana",
        rgba: [0.935, 0.790, 0.680, 1.0],
    },
    ColorSwatch {
        name_en: "Warm Peach",
        name_es: "Durazno Cálido",
        rgba: [0.886, 0.698, 0.549, 1.0],
    },
    ColorSwatch {
        name_en: "Golden Olive",
        name_es: "Oliva Dorado",
        rgba: [0.805, 0.610, 0.455, 1.0],
    },
    ColorSwatch {
        name_en: "Sunlit Tan",
        name_es: "Bronceado",
        rgba: [0.695, 0.495, 0.355, 1.0],
    },
    ColorSwatch {
        name_en: "Warm Chestnut",
        name_es: "Castaño Cálido",
        rgba: [0.540, 0.365, 0.255, 1.0],
    },
    ColorSwatch {
        name_en: "Rich Espresso",
        name_es: "Ébano Cálido",
        rgba: [0.365, 0.240, 0.175, 1.0],
    },
];

/// Curated hair color palette (6 tones).
pub const HAIR_SWATCHES: &[ColorSwatch] = &[
    ColorSwatch {
        name_en: "Ink Black",
        name_es: "Negro Tinta",
        rgba: [0.135, 0.120, 0.115, 1.0],
    },
    ColorSwatch {
        name_en: "Dark Espresso",
        name_es: "Castaño Oscuro",
        rgba: [0.255, 0.170, 0.120, 1.0],
    },
    ColorSwatch {
        name_en: "Chestnut",
        name_es: "Castaño",
        rgba: [0.520, 0.335, 0.205, 1.0],
    },
    ColorSwatch {
        name_en: "Copper Auburn",
        name_es: "Cobrizo",
        rgba: [0.690, 0.355, 0.195, 1.0],
    },
    ColorSwatch {
        name_en: "Golden Blonde",
        name_es: "Rubio Dorado",
        rgba: [0.820, 0.680, 0.395, 1.0],
    },
    ColorSwatch {
        name_en: "Silver Slate",
        name_es: "Plata",
        rgba: [0.710, 0.720, 0.735, 1.0],
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_customization_enums_roundtrip_and_have_bilingual_labels() {
        for &b in BodyType::ALL {
            assert!(!b.label_en().is_empty());
            assert!(!b.label_es().is_empty());
        }
        assert_eq!(BodyType::Female.label_en(), "A");
        assert_eq!(BodyType::Female.label_es(), "A");
        assert_eq!(BodyType::Male.label_en(), "B");
        assert_eq!(BodyType::Male.label_es(), "B");
        assert_eq!(BodyType::from_str_arg("female"), Some(BodyType::Female));
        assert_eq!(BodyType::from_str_arg("A"), Some(BodyType::Female));
        assert_eq!(BodyType::from_str_arg("male"), Some(BodyType::Male));
        assert_eq!(BodyType::from_str_arg("B"), Some(BodyType::Male));
        assert_eq!(BodyType::from_str_arg("unknown"), None);

        for &f in BikeFrameStyle::ALL {
            assert!(!f.label_en().is_empty());
            assert!(!f.label_es().is_empty());
        }
        assert_eq!(BikeFrameStyle::from_str_arg("classic"), Some(BikeFrameStyle::ClassicRoad));
        assert_eq!(BikeFrameStyle::from_str_arg("aero"), Some(BikeFrameStyle::AeroCarbon));
        assert_eq!(BikeFrameStyle::from_str_arg("gravel"), Some(BikeFrameStyle::GravelAdventure));
        assert_eq!(BikeFrameStyle::from_str_arg("vintage"), Some(BikeFrameStyle::VintageSteel));
        assert_eq!(BikeFrameStyle::from_str_arg("invalid"), None);

        for &w in WheelStyle::ALL {
            assert!(!w.label_en().is_empty());
            assert!(!w.label_es().is_empty());
        }
        assert_eq!(WheelStyle::from_str_arg("classic"), Some(WheelStyle::ClassicSpoked));
        assert_eq!(WheelStyle::from_str_arg("aero"), Some(WheelStyle::DeepAero));
        assert_eq!(WheelStyle::from_str_arg("trispoke"), Some(WheelStyle::TriSpoke));
        assert_eq!(WheelStyle::from_str_arg("gravel"), Some(WheelStyle::GravelKnobby));
        assert_eq!(WheelStyle::from_str_arg("square"), None);

        for (idx, &j) in JerseyDesign::ALL.iter().enumerate() {
            assert_eq!(j.pattern_id(), idx as u32);
            assert!(!j.label_en().is_empty());
            assert!(!j.label_es().is_empty());
        }
        assert_eq!(JerseyDesign::from_str_arg("classic"), Some(JerseyDesign::ClassicPanel));
        assert_eq!(JerseyDesign::from_str_arg("breton"), Some(JerseyDesign::BretonStripes));
        assert_eq!(JerseyDesign::from_str_arg("sash"), Some(JerseyDesign::ChampionSash));
        assert_eq!(JerseyDesign::from_str_arg("chevron"), Some(JerseyDesign::AlpineChevron));
        assert_eq!(JerseyDesign::from_str_arg("polka"), Some(JerseyDesign::PolkaDots));
        assert_eq!(JerseyDesign::from_str_arg("vertical"), Some(JerseyDesign::VerticalRace));
        assert_eq!(JerseyDesign::from_str_arg("plaid"), None);

        for &h in HeadgearStyle::ALL {
            assert!(!h.label_en().is_empty());
            assert!(!h.label_es().is_empty());
        }
        assert_eq!(HeadgearStyle::from_str_arg("aero"), Some(HeadgearStyle::AeroHelmet));
        assert_eq!(HeadgearStyle::from_str_arg("classic"), Some(HeadgearStyle::ClassicHelmet));
        assert_eq!(HeadgearStyle::from_str_arg("cap"), Some(HeadgearStyle::CyclingCap));
        assert_eq!(HeadgearStyle::from_str_arg("tt"), Some(HeadgearStyle::TimeTrialHelmet));
        assert_eq!(HeadgearStyle::from_str_arg("none"), Some(HeadgearStyle::None));
        assert_eq!(HeadgearStyle::from_str_arg("sombrero"), None);

        for &t in GearTab::ALL {
            assert!(!t.label_en().is_empty());
            assert!(!t.label_es().is_empty());
        }
        assert_eq!(GearTab::default(), GearTab::Body);
        assert_eq!(GearTab::from_str_arg("body"), Some(GearTab::Body));
        assert_eq!(GearTab::from_str_arg("maillot"), Some(GearTab::Maillot));
        assert_eq!(GearTab::from_str_arg("head"), Some(GearTab::Head));
        assert_eq!(GearTab::from_str_arg("bike"), Some(GearTab::Bike));
        assert_eq!(GearTab::from_str_arg("shoes"), None);
    }

    #[test]
    fn curated_swatches_have_expected_counts_and_valid_rgba() {
        assert_eq!(JERSEY_SWATCHES.len(), 10);
        assert_eq!(SHORTS_SWATCHES.len(), 6);
        assert_eq!(HEADGEAR_SWATCHES.len(), 10);
        assert_eq!(FRAME_SWATCHES.len(), 10);
        assert_eq!(SKIN_SWATCHES.len(), 6);
        assert_eq!(HAIR_SWATCHES.len(), 6);

        let all_slices: &[&[ColorSwatch]] = &[
            JERSEY_SWATCHES,
            SHORTS_SWATCHES,
            HEADGEAR_SWATCHES,
            FRAME_SWATCHES,
            SKIN_SWATCHES,
            HAIR_SWATCHES,
        ];
        for slice in all_slices {
            for s in *slice {
                assert!(!s.name_en.is_empty());
                assert!(!s.name_es.is_empty());
                for ch in s.rgba {
                    assert!((0.0..=1.0).contains(&ch), "invalid channel {ch} in {}", s.name_en);
                }
                assert!((s.rgba[3] - 1.0).abs() < 1e-6);
            }
        }
        assert_eq!(rgba_to_rgb_u8([0.0, 0.5, 1.0, 1.0]), [0, 128, 255]);
    }
}
