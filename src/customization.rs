//! Rider, maillot, headwear, and bicycle customization types and curated
//! Franco-Belgian *Ligne Claire* color palettes.

use crate::i18n::{t, Language};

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

    pub fn label_key(self) -> &'static str {
        match self {
            Self::Female => "body.a",
            Self::Male => "body.b",
        }
    }

    pub fn label(self, lang: Language) -> &'static str {
        t(lang, self.label_key())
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

    pub fn label_key(self) -> &'static str {
        match self {
            Self::ClassicRoad => "frame.classic_road.label",
            Self::AeroCarbon => "frame.aero_carbon.label",
            Self::GravelAdventure => "frame.gravel_adventure.label",
            Self::VintageSteel => "frame.vintage_steel.label",
        }
    }

    pub fn label(self, lang: Language) -> &'static str {
        t(lang, self.label_key())
    }

    pub fn subtitle_key(self) -> &'static str {
        match self {
            Self::ClassicRoad => "frame.classic_road.subtitle",
            Self::AeroCarbon => "frame.aero_carbon.subtitle",
            Self::GravelAdventure => "frame.gravel_adventure.subtitle",
            Self::VintageSteel => "frame.vintage_steel.subtitle",
        }
    }

    pub fn subtitle(self, lang: Language) -> &'static str {
        t(lang, self.subtitle_key())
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

    pub fn label_key(self) -> &'static str {
        match self {
            Self::ClassicSpoked => "wheel.classic_spoked.label",
            Self::DeepAero => "wheel.deep_aero.label",
            Self::TriSpoke => "wheel.tri_spoke.label",
            Self::GravelKnobby => "wheel.gravel_knobby.label",
        }
    }

    pub fn label(self, lang: Language) -> &'static str {
        t(lang, self.label_key())
    }

    pub fn subtitle_key(self) -> &'static str {
        match self {
            Self::ClassicSpoked => "wheel.classic_spoked.subtitle",
            Self::DeepAero => "wheel.deep_aero.subtitle",
            Self::TriSpoke => "wheel.tri_spoke.subtitle",
            Self::GravelKnobby => "wheel.gravel_knobby.subtitle",
        }
    }

    pub fn subtitle(self, lang: Language) -> &'static str {
        t(lang, self.subtitle_key())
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

    pub fn label_key(self) -> &'static str {
        match self {
            Self::ClassicPanel => "jersey.classic_panel",
            Self::BretonStripes => "jersey.breton_stripes",
            Self::ChampionSash => "jersey.champion_sash",
            Self::AlpineChevron => "jersey.alpine_chevron",
            Self::PolkaDots => "jersey.polka_dots",
            Self::VerticalRace => "jersey.vertical_race",
        }
    }

    pub fn label(self, lang: Language) -> &'static str {
        t(lang, self.label_key())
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

    pub fn label_key(self) -> &'static str {
        match self {
            Self::AeroHelmet => "headgear.aero_helmet.label",
            Self::ClassicHelmet => "headgear.classic_helmet.label",
            Self::CyclingCap => "headgear.cycling_cap.label",
            Self::TimeTrialHelmet => "headgear.time_trial_helmet.label",
            Self::None => "headgear.none.label",
        }
    }

    pub fn label(self, lang: Language) -> &'static str {
        t(lang, self.label_key())
    }

    pub fn subtitle_key(self) -> &'static str {
        match self {
            Self::AeroHelmet => "headgear.aero_helmet.subtitle",
            Self::ClassicHelmet => "headgear.classic_helmet.subtitle",
            Self::CyclingCap => "headgear.cycling_cap.subtitle",
            Self::TimeTrialHelmet => "headgear.time_trial_helmet.subtitle",
            Self::None => "headgear.none.subtitle",
        }
    }

    pub fn subtitle(self, lang: Language) -> &'static str {
        t(lang, self.subtitle_key())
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

    pub fn label_key(self) -> &'static str {
        match self {
            Self::Body => "gear.tab.body",
            Self::Maillot => "gear.tab.maillot",
            Self::Head => "gear.tab.head",
            Self::Bike => "gear.tab.bike",
        }
    }

    pub fn label(self, lang: Language) -> &'static str {
        t(lang, self.label_key())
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
    pub name_key: &'static str,
    pub rgba: [f32; 4],
}

impl ColorSwatch {
    pub fn name(self, lang: Language) -> &'static str {
        t(lang, self.name_key)
    }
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
        name_key: "color.steel_blue",
        rgba: [0.310, 0.530, 0.730, 1.0],
    },
    ColorSwatch {
        name_key: "color.vermilion",
        rgba: [0.770, 0.310, 0.290, 1.0],
    },
    ColorSwatch {
        name_key: "color.maillot_ochre",
        rgba: [0.910, 0.750, 0.310, 1.0],
    },
    ColorSwatch {
        name_key: "color.cream_ivory",
        rgba: [0.935, 0.905, 0.825, 1.0],
    },
    ColorSwatch {
        name_key: "color.alpine_pine",
        rgba: [0.220, 0.480, 0.360, 1.0],
    },
    ColorSwatch {
        name_key: "color.midnight_navy",
        rgba: [0.180, 0.255, 0.435, 1.0],
    },
    ColorSwatch {
        name_key: "color.terracotta",
        rgba: [0.805, 0.440, 0.285, 1.0],
    },
    ColorSwatch {
        name_key: "color.coastal_teal",
        rgba: [0.265, 0.575, 0.590, 1.0],
    },
    ColorSwatch {
        name_key: "color.ink_charcoal",
        rgba: [0.215, 0.230, 0.255, 1.0],
    },
    ColorSwatch {
        name_key: "color.bordeaux",
        rgba: [0.545, 0.225, 0.290, 1.0],
    },
];

/// Curated bib shorts palette (6 colors).
pub const SHORTS_SWATCHES: &[ColorSwatch] = &[
    ColorSwatch {
        name_key: "color.ink_charcoal",
        rgba: [0.165, 0.175, 0.195, 1.0],
    },
    ColorSwatch {
        name_key: "color.marine_navy",
        rgba: [0.155, 0.215, 0.325, 1.0],
    },
    ColorSwatch {
        name_key: "color.espresso",
        rgba: [0.260, 0.205, 0.175, 1.0],
    },
    ColorSwatch {
        name_key: "color.slate_graphite",
        rgba: [0.295, 0.315, 0.345, 1.0],
    },
    ColorSwatch {
        name_key: "color.forest_olive",
        rgba: [0.235, 0.305, 0.225, 1.0],
    },
    ColorSwatch {
        name_key: "color.burgundy",
        rgba: [0.355, 0.170, 0.205, 1.0],
    },
];

/// Curated headwear shell & accent palette (10 colors).
pub const HEADGEAR_SWATCHES: &[ColorSwatch] = &[
    ColorSwatch {
        name_key: "color.slate_grey",
        rgba: [0.430, 0.460, 0.500, 1.0],
    },
    ColorSwatch {
        name_key: "color.crimson",
        rgba: [0.780, 0.310, 0.290, 1.0],
    },
    ColorSwatch {
        name_key: "color.chalk_white",
        rgba: [0.935, 0.925, 0.890, 1.0],
    },
    ColorSwatch {
        name_key: "color.tour_ochre",
        rgba: [0.910, 0.750, 0.310, 1.0],
    },
    ColorSwatch {
        name_key: "color.steel_blue",
        rgba: [0.310, 0.530, 0.730, 1.0],
    },
    ColorSwatch {
        name_key: "color.matte_ink",
        rgba: [0.195, 0.210, 0.235, 1.0],
    },
    ColorSwatch {
        name_key: "color.racing_green",
        rgba: [0.225, 0.465, 0.340, 1.0],
    },
    ColorSwatch {
        name_key: "color.celeste",
        rgba: [0.515, 0.765, 0.735, 1.0],
    },
    ColorSwatch {
        name_key: "color.terracotta",
        rgba: [0.805, 0.440, 0.285, 1.0],
    },
    ColorSwatch {
        name_key: "color.midnight_navy",
        rgba: [0.185, 0.260, 0.430, 1.0],
    },
];

/// Curated bicycle frame paint palette (10 colors).
pub const FRAME_SWATCHES: &[ColorSwatch] = &[
    ColorSwatch {
        name_key: "color.slate_blue",
        rgba: [0.463, 0.525, 0.588, 1.0],
    },
    ColorSwatch {
        name_key: "color.celeste_mint",
        rgba: [0.475, 0.755, 0.705, 1.0],
    },
    ColorSwatch {
        name_key: "color.corsa_red",
        rgba: [0.765, 0.255, 0.240, 1.0],
    },
    ColorSwatch {
        name_key: "color.british_green",
        rgba: [0.205, 0.415, 0.305, 1.0],
    },
    ColorSwatch {
        name_key: "color.champagne",
        rgba: [0.855, 0.750, 0.510, 1.0],
    },
    ColorSwatch {
        name_key: "color.raw_carbon",
        rgba: [0.225, 0.240, 0.265, 1.0],
    },
    ColorSwatch {
        name_key: "color.pearl_ivory",
        rgba: [0.910, 0.885, 0.825, 1.0],
    },
    ColorSwatch {
        name_key: "color.cobalt",
        rgba: [0.235, 0.430, 0.705, 1.0],
    },
    ColorSwatch {
        name_key: "color.burnt_copper",
        rgba: [0.735, 0.420, 0.245, 1.0],
    },
    ColorSwatch {
        name_key: "color.vintage_plum",
        rgba: [0.485, 0.225, 0.295, 1.0],
    },
];

/// Curated warm skin tone palette (6 tones).
pub const SKIN_SWATCHES: &[ColorSwatch] = &[
    ColorSwatch {
        name_key: "color.skin.fair_porcelain",
        rgba: [0.935, 0.790, 0.680, 1.0],
    },
    ColorSwatch {
        name_key: "color.skin.warm_peach",
        rgba: [0.886, 0.698, 0.549, 1.0],
    },
    ColorSwatch {
        name_key: "color.skin.golden_olive",
        rgba: [0.805, 0.610, 0.455, 1.0],
    },
    ColorSwatch {
        name_key: "color.skin.sunlit_tan",
        rgba: [0.695, 0.495, 0.355, 1.0],
    },
    ColorSwatch {
        name_key: "color.skin.warm_chestnut",
        rgba: [0.540, 0.365, 0.255, 1.0],
    },
    ColorSwatch {
        name_key: "color.skin.rich_espresso",
        rgba: [0.365, 0.240, 0.175, 1.0],
    },
];

/// Curated hair color palette (6 tones).
pub const HAIR_SWATCHES: &[ColorSwatch] = &[
    ColorSwatch {
        name_key: "color.hair.ink_black",
        rgba: [0.135, 0.120, 0.115, 1.0],
    },
    ColorSwatch {
        name_key: "color.hair.dark_espresso",
        rgba: [0.255, 0.170, 0.120, 1.0],
    },
    ColorSwatch {
        name_key: "color.hair.chestnut",
        rgba: [0.520, 0.335, 0.205, 1.0],
    },
    ColorSwatch {
        name_key: "color.hair.copper_auburn",
        rgba: [0.690, 0.355, 0.195, 1.0],
    },
    ColorSwatch {
        name_key: "color.hair.golden_blonde",
        rgba: [0.820, 0.680, 0.395, 1.0],
    },
    ColorSwatch {
        name_key: "color.hair.silver_slate",
        rgba: [0.710, 0.720, 0.735, 1.0],
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::i18n::has_key;

    #[test]
    fn all_customization_enums_roundtrip_and_resolve_in_all_languages() {
        for &b in BodyType::ALL {
            for lang in Language::ALL {
                assert!(has_key(lang, b.label_key()));
                assert!(!b.label(lang).is_empty());
            }
        }
        assert_eq!(BodyType::Female.label(Language::English), "A");
        assert_eq!(BodyType::Female.label(Language::Spanish), "A");
        assert_eq!(BodyType::Male.label(Language::English), "B");
        assert_eq!(BodyType::Male.label(Language::Spanish), "B");
        assert_eq!(BodyType::from_str_arg("female"), Some(BodyType::Female));
        assert_eq!(BodyType::from_str_arg("A"), Some(BodyType::Female));
        assert_eq!(BodyType::from_str_arg("male"), Some(BodyType::Male));
        assert_eq!(BodyType::from_str_arg("B"), Some(BodyType::Male));
        assert_eq!(BodyType::from_str_arg("unknown"), None);

        for &f in BikeFrameStyle::ALL {
            for lang in Language::ALL {
                assert!(has_key(lang, f.label_key()));
                assert!(has_key(lang, f.subtitle_key()));
                assert!(!f.label(lang).is_empty());
                assert!(!f.subtitle(lang).is_empty());
            }
        }
        assert_eq!(BikeFrameStyle::from_str_arg("classic"), Some(BikeFrameStyle::ClassicRoad));
        assert_eq!(BikeFrameStyle::from_str_arg("aero"), Some(BikeFrameStyle::AeroCarbon));
        assert_eq!(BikeFrameStyle::from_str_arg("gravel"), Some(BikeFrameStyle::GravelAdventure));
        assert_eq!(BikeFrameStyle::from_str_arg("vintage"), Some(BikeFrameStyle::VintageSteel));
        assert_eq!(BikeFrameStyle::from_str_arg("invalid"), None);

        for &w in WheelStyle::ALL {
            for lang in Language::ALL {
                assert!(has_key(lang, w.label_key()));
                assert!(has_key(lang, w.subtitle_key()));
                assert!(!w.label(lang).is_empty());
                assert!(!w.subtitle(lang).is_empty());
            }
        }
        assert_eq!(WheelStyle::from_str_arg("classic"), Some(WheelStyle::ClassicSpoked));
        assert_eq!(WheelStyle::from_str_arg("aero"), Some(WheelStyle::DeepAero));
        assert_eq!(WheelStyle::from_str_arg("trispoke"), Some(WheelStyle::TriSpoke));
        assert_eq!(WheelStyle::from_str_arg("gravel"), Some(WheelStyle::GravelKnobby));
        assert_eq!(WheelStyle::from_str_arg("square"), None);

        for (idx, &j) in JerseyDesign::ALL.iter().enumerate() {
            assert_eq!(j.pattern_id(), idx as u32);
            for lang in Language::ALL {
                assert!(has_key(lang, j.label_key()));
                assert!(!j.label(lang).is_empty());
            }
        }
        assert_eq!(JerseyDesign::from_str_arg("classic"), Some(JerseyDesign::ClassicPanel));
        assert_eq!(JerseyDesign::from_str_arg("breton"), Some(JerseyDesign::BretonStripes));
        assert_eq!(JerseyDesign::from_str_arg("sash"), Some(JerseyDesign::ChampionSash));
        assert_eq!(JerseyDesign::from_str_arg("chevron"), Some(JerseyDesign::AlpineChevron));
        assert_eq!(JerseyDesign::from_str_arg("polka"), Some(JerseyDesign::PolkaDots));
        assert_eq!(JerseyDesign::from_str_arg("vertical"), Some(JerseyDesign::VerticalRace));
        assert_eq!(JerseyDesign::from_str_arg("plaid"), None);

        for &h in HeadgearStyle::ALL {
            for lang in Language::ALL {
                assert!(has_key(lang, h.label_key()));
                assert!(has_key(lang, h.subtitle_key()));
                assert!(!h.label(lang).is_empty());
                assert!(!h.subtitle(lang).is_empty());
            }
        }
        assert_eq!(HeadgearStyle::from_str_arg("aero"), Some(HeadgearStyle::AeroHelmet));
        assert_eq!(HeadgearStyle::from_str_arg("classic"), Some(HeadgearStyle::ClassicHelmet));
        assert_eq!(HeadgearStyle::from_str_arg("cap"), Some(HeadgearStyle::CyclingCap));
        assert_eq!(HeadgearStyle::from_str_arg("tt"), Some(HeadgearStyle::TimeTrialHelmet));
        assert_eq!(HeadgearStyle::from_str_arg("none"), Some(HeadgearStyle::None));
        assert_eq!(HeadgearStyle::from_str_arg("sombrero"), None);

        for &tab in GearTab::ALL {
            for lang in Language::ALL {
                assert!(has_key(lang, tab.label_key()));
                assert!(!tab.label(lang).is_empty());
            }
        }
        assert_eq!(GearTab::default(), GearTab::Body);
        assert_eq!(GearTab::from_str_arg("body"), Some(GearTab::Body));
        assert_eq!(GearTab::from_str_arg("maillot"), Some(GearTab::Maillot));
        assert_eq!(GearTab::from_str_arg("head"), Some(GearTab::Head));
        assert_eq!(GearTab::from_str_arg("bike"), Some(GearTab::Bike));
        assert_eq!(GearTab::from_str_arg("shoes"), None);
    }

    #[test]
    fn curated_swatches_have_expected_counts_valid_rgba_and_localized_keys() {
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
                for lang in Language::ALL {
                    assert!(
                        has_key(lang, s.name_key),
                        "missing swatch key '{}' in '{}'",
                        s.name_key,
                        lang.code()
                    );
                    assert!(!s.name(lang).is_empty());
                }
                for ch in s.rgba {
                    assert!((0.0..=1.0).contains(&ch), "invalid channel {ch} in {}", s.name_key);
                }
                assert!((s.rgba[3] - 1.0).abs() < 1e-6);
            }
        }
        assert_eq!(rgba_to_rgb_u8([0.0, 0.5, 1.0, 1.0]), [0, 128, 255]);
    }
}
