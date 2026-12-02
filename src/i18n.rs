//! Key-based localization backed by embedded plain-text `.txt` catalogs in `assets/lang/`.
//!
//! Each language file (`assets/lang/en.txt`, `assets/lang/es.txt`) contains `key = value`
//! entries embedded at compile time via `include_str!` so Windows, Linux, Android, and Web
//! builds all resolve strings identically with zero filesystem dependency and zero per-frame
//! allocations.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const EN_SRC: &str = include_str!("../assets/lang/en.txt");
const ES_SRC: &str = include_str!("../assets/lang/es.txt");

static EN_TABLE: OnceLock<HashMap<String, String>> = OnceLock::new();
static ES_TABLE: OnceLock<HashMap<String, String>> = OnceLock::new();
static MISSING_KEY_CACHE: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();

const MAX_INTERNED_MISSING_KEYS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    English,
    Spanish,
}

impl Language {
    pub const ALL: [Language; 2] = [Language::English, Language::Spanish];

    pub fn code(self) -> &'static str {
        match self {
            Language::English => "en",
            Language::Spanish => "es",
        }
    }

    pub fn display_name(self) -> &'static str {
        t(self, "lang.name")
    }

    pub fn from_locale_tag(tag: &str) -> Option<Self> {
        let lower = tag.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return None;
        }
        let primary = lower
            .split(['-', '_', '.', '@', ','])
            .next()
            .unwrap_or(lower.as_str());
        match primary {
            "es" | "spa" | "spanish" | "espanol" | "español" => Some(Language::Spanish),
            "en" | "eng" | "english" => Some(Language::English),
            _ => None,
        }
    }

    /// Queries the user's preferred language from the operating system / browser runtime.
    /// Defaults to `Language::English` if the OS locale is neither Spanish nor English.
    pub fn detect_os() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            for var in ["CADENCIA_LANG", "LC_ALL", "LC_MESSAGES", "LANGUAGE", "LANG"] {
                if let Ok(val) = std::env::var(var) {
                    if let Some(lang) = Self::from_locale_tag(&val) {
                        return lang;
                    }
                }
            }
        }

        #[cfg(target_os = "windows")]
        {
            #[link(name = "kernel32")]
            extern "system" {
                fn GetUserDefaultUILanguage() -> u16;
            }
            // Win32 PRIMARYLANGID is the low 10 bits of LANGID:
            // 0x0A = LANG_SPANISH, 0x09 = LANG_ENGLISH
            let lang_id = unsafe { GetUserDefaultUILanguage() };
            let primary_lang = lang_id & 0x03FF;
            if primary_lang == 0x0A {
                return Language::Spanish;
            }
            if primary_lang == 0x09 {
                return Language::English;
            }
        }

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            use std::ffi::c_void;
            #[link(name = "CoreFoundation", kind = "framework")]
            extern "C" {
                fn CFLocaleCopyCurrent() -> *const c_void;
                fn CFLocaleGetIdentifier(locale: *const c_void) -> *const c_void;
                fn CFStringGetCString(
                    the_string: *const c_void,
                    buffer: *mut u8,
                    buffer_size: isize,
                    encoding: u32,
                ) -> u8;
                fn CFRelease(cf: *const c_void);
            }
            const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
            unsafe {
                let locale = CFLocaleCopyCurrent();
                if !locale.is_null() {
                    let ident = CFLocaleGetIdentifier(locale);
                    let mut buf = [0u8; 64];
                    let ok = if !ident.is_null() {
                        CFStringGetCString(
                            ident,
                            buf.as_mut_ptr(),
                            buf.len() as isize,
                            K_CF_STRING_ENCODING_UTF8,
                        ) != 0
                    } else {
                        false
                    };
                    CFRelease(locale);
                    if ok {
                        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                        if let Ok(s) = std::str::from_utf8(&buf[..len]) {
                            if let Some(lang) = Self::from_locale_tag(s) {
                                return lang;
                            }
                        }
                    }
                }
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            if let Some(win) = web_sys::window() {
                if let Some(tag) = win.navigator().language() {
                    if let Some(lang) = Self::from_locale_tag(&tag) {
                        return lang;
                    }
                }
            }
        }

        Language::English
    }
}

fn unescape_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Parses a plain-text localization catalog (`key = value` per line).
///
/// - Blank lines and `#` comment lines are ignored.
/// - `\n`, `\t`, and `\\` escape sequences in values are unescaped.
/// - Malformed lines, empty keys, keys with whitespace, empty values, and duplicate keys
///   return `Err`.
pub fn parse_lang_file(src: &str) -> Result<HashMap<String, String>, String> {
    let mut map = HashMap::new();
    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let line = if idx == 0 {
            raw_line.strip_prefix('\u{feff}').unwrap_or(raw_line)
        } else {
            raw_line
        };
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((raw_key, raw_val)) = trimmed.split_once('=') else {
            return Err(format!(
                "line {line_no}: expected 'key = value', got '{trimmed}'"
            ));
        };
        let key = raw_key.trim();
        if key.is_empty() {
            return Err(format!("line {line_no}: empty localization key"));
        }
        if key.chars().any(char::is_whitespace) {
            return Err(format!(
                "line {line_no}: localization key '{key}' contains whitespace"
            ));
        }
        let val = unescape_value(raw_val.trim());
        if val.is_empty() {
            return Err(format!(
                "line {line_no}: empty localization value for key '{key}'"
            ));
        }
        if map.insert(key.to_owned(), val).is_some() {
            return Err(format!(
                "line {line_no}: duplicate localization key '{key}'"
            ));
        }
    }
    Ok(map)
}

fn lang_table(lang: Language) -> &'static HashMap<String, String> {
    match lang {
        Language::English => EN_TABLE.get_or_init(|| {
            parse_lang_file(EN_SRC).expect("embedded assets/lang/en.txt must parse cleanly")
        }),
        Language::Spanish => ES_TABLE.get_or_init(|| {
            parse_lang_file(ES_SRC).expect("embedded assets/lang/es.txt must parse cleanly")
        }),
    }
}

fn intern_missing_key(key: &str) -> &'static str {
    let cache = MISSING_KEY_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = cache.lock() {
        if let Some(&existing) = guard.get(key) {
            return existing;
        }
        if guard.len() < MAX_INTERNED_MISSING_KEYS {
            let leaked: &'static str = Box::leak(key.to_owned().into_boxed_str());
            guard.insert(key.to_owned(), leaked);
            return leaked;
        }
    }
    "<missing>"
}

fn lookup_with_fallback<'a>(
    primary: &'a HashMap<String, String>,
    fallback: &'a HashMap<String, String>,
    key: &str,
) -> Option<&'a str> {
    primary
        .get(key)
        .or_else(|| fallback.get(key))
        .map(String::as_str)
}

/// Looks up a localized string for `lang` and `key` in O(1) with zero per-frame allocations.
///
/// Falls back to English if a future language misses `key`. If `key` is unknown in all tables,
/// triggers a `debug_assert!` in debug/test builds and returns the key name itself in release.
pub fn t(lang: Language, key: &str) -> &'static str {
    let primary = lang_table(lang);
    let fallback = lang_table(Language::English);
    if let Some(val) = lookup_with_fallback(primary, fallback, key) {
        return val;
    }
    debug_assert!(
        false,
        "Missing localization key '{key}' for language '{}'",
        lang.code()
    );
    intern_missing_key(key)
}

/// Returns `true` if `key` is explicitly defined in `lang`'s catalog file.
pub fn has_key(lang: Language, key: &str) -> bool {
    lang_table(lang).contains_key(key)
}

/// Returns a sorted list of all localization keys defined in `lang`'s catalog file.
pub fn keys(lang: Language) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = lang_table(lang).keys().map(String::as_str).collect();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn embedded_catalogs_parse_cleanly_with_exact_key_parity_and_no_empty_values() {
        let en = parse_lang_file(EN_SRC).expect("en.txt must parse without errors");
        let es = parse_lang_file(ES_SRC).expect("es.txt must parse without errors");

        assert!(!en.is_empty(), "en.txt must not be empty");
        assert!(!es.is_empty(), "es.txt must not be empty");

        let en_keys: BTreeSet<&str> = en.keys().map(String::as_str).collect();
        let es_keys: BTreeSet<&str> = es.keys().map(String::as_str).collect();

        let only_in_en: Vec<&str> = en_keys.difference(&es_keys).copied().collect();
        let only_in_es: Vec<&str> = es_keys.difference(&en_keys).copied().collect();
        assert!(
            only_in_en.is_empty() && only_in_es.is_empty(),
            "en.txt and es.txt key mismatch! only in en: {only_in_en:?}; only in es: {only_in_es:?}"
        );

        for lang in Language::ALL {
            let ks = keys(lang);
            assert_eq!(ks.len(), en_keys.len());
            for k in ks {
                assert!(has_key(lang, k));
                let val = t(lang, k);
                assert!(
                    !val.trim().is_empty(),
                    "empty translation for '{k}' in '{}'",
                    lang.code()
                );
            }
        }
    }

    #[test]
    fn catalogs_contain_zero_forbidden_tech_or_art_style_jargon() {
        const FORBIDDEN: &[&str] = &[
            "ligne claire",
            "rust",
            "webgpu",
            "wasm",
            "wgpu",
            "navigator.gpu",
        ];

        for lang in Language::ALL {
            for k in keys(lang) {
                let val = t(lang, k);
                let lower = val.to_ascii_lowercase();
                for &term in FORBIDDEN {
                    assert!(
                        !lower.contains(term),
                        "forbidden term '{term}' found in [{}] {k} = '{val}'",
                        lang.code()
                    );
                }
            }
        }

        // Body types must remain A and B in both languages
        assert_eq!(t(Language::English, "body.a"), "A");
        assert_eq!(t(Language::Spanish, "body.a"), "A");
        assert_eq!(t(Language::English, "body.b"), "B");
        assert_eq!(t(Language::Spanish, "body.b"), "B");
    }

    #[test]
    fn parser_handles_comments_escapes_and_rejects_invalid_input() {
        let src = "\u{feff}\n# Comment line\n  # Indented comment\n\nfoo.bar = Hello\\nWorld\\t\\\\ok\n";
        let parsed = parse_lang_file(src).expect("valid file should parse");
        assert_eq!(parsed.get("foo.bar").map(String::as_str), Some("Hello\nWorld\t\\ok"));

        // Missing '='
        assert!(parse_lang_file("bad_line_without_equals").is_err());
        // Empty key
        assert!(parse_lang_file(" = value").is_err());
        // Whitespace in key
        assert!(parse_lang_file("bad key = value").is_err());
        // Empty value
        assert!(parse_lang_file("empty.val =   ").is_err());
        // Duplicate key
        assert!(parse_lang_file("dup.key = one\ndup.key = two\n").is_err());
    }

    #[test]
    fn lookup_falls_back_to_english_when_key_missing_from_primary() {
        let en = parse_lang_file("only.en = Hello\nboth = World\n").unwrap();
        let partial = parse_lang_file("both = Mundo\n").unwrap();

        assert_eq!(lookup_with_fallback(&partial, &en, "both"), Some("Mundo"));
        assert_eq!(lookup_with_fallback(&partial, &en, "only.en"), Some("Hello"));
        assert_eq!(lookup_with_fallback(&partial, &en, "missing.key"), None);
    }

    #[test]
    fn language_codes_display_names_locale_tags_and_os_detection() {
        assert_eq!(Language::English.code(), "en");
        assert_eq!(Language::Spanish.code(), "es");
        assert_eq!(Language::English.display_name(), "English");
        assert_eq!(Language::Spanish.display_name(), "Español");

        assert_eq!(Language::from_locale_tag("en"), Some(Language::English));
        assert_eq!(Language::from_locale_tag("en-US"), Some(Language::English));
        assert_eq!(Language::from_locale_tag("en_GB.UTF-8"), Some(Language::English));
        assert_eq!(Language::from_locale_tag("es"), Some(Language::Spanish));
        assert_eq!(Language::from_locale_tag("es-UY"), Some(Language::Spanish));
        assert_eq!(Language::from_locale_tag("es_ES.UTF-8"), Some(Language::Spanish));
        assert_eq!(Language::from_locale_tag("Spanish"), Some(Language::Spanish));
        assert_eq!(Language::from_locale_tag("fr-FR"), None);
        assert_eq!(Language::from_locale_tag(""), None);

        let detected = Language::detect_os();
        assert!(Language::ALL.contains(&detected));
    }
}
