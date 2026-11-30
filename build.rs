use std::path::{Path, PathBuf};
use std::process::Command;

fn find_windows_rc() -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in ["rc.exe", "llvm-rc.exe", "windres.exe"] {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    let kits_root = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if kits_root.is_dir() {
        let mut versions: Vec<PathBuf> = std::fs::read_dir(kits_root)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        versions.sort();
        for ver_dir in versions.into_iter().rev() {
            for arch in ["x64", "arm64", "x86"] {
                let rc = ver_dir.join(arch).join("rc.exe");
                if rc.is_file() {
                    return Some(rc);
                }
            }
        }
    }

    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let ndk_llvm_rc = Path::new(&local_app_data)
            .join(r"Android\Sdk\ndk\26.1.10909125\toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-rc.exe");
        if ndk_llvm_rc.is_file() {
            return Some(ndk_llvm_rc);
        }
    }

    None
}

fn main() {
    println!("cargo:rerun-if-changed=assets/icons/cadencia.rc");
    println!("cargo:rerun-if-changed=assets/icons/cadencia.ico");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let icon_dir = manifest_dir.join("assets").join("icons");
    let rc_path = icon_dir.join("cadencia.rc");
    let res_path = out_dir.join("cadencia.res");

    let rc_exe = find_windows_rc().expect("Unable to locate rc.exe or llvm-rc.exe to embed Windows app icon");
    let exe_name = rc_exe
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

    let status = if exe_name.contains("windres") {
        Command::new(&rc_exe)
            .current_dir(&icon_dir)
            .args([
                "-i",
                rc_path.to_str().expect("utf8 rc path"),
                "-o",
                res_path.to_str().expect("utf8 res path"),
                "-O",
                "coff",
            ])
            .status()
    } else if exe_name.contains("llvm-rc") {
        Command::new(&rc_exe)
            .current_dir(&icon_dir)
            .args([
                "/fo",
                res_path.to_str().expect("utf8 res path"),
                rc_path.to_str().expect("utf8 rc path"),
            ])
            .status()
    } else {
        Command::new(&rc_exe)
            .current_dir(&icon_dir)
            .args([
                "/nologo",
                "/fo",
                res_path.to_str().expect("utf8 res path"),
                rc_path.to_str().expect("utf8 rc path"),
            ])
            .status()
    };

    let status = status.expect("Failed to execute Windows resource compiler");
    if !status.success() {
        panic!("Resource compiler {:?} failed with status {}", rc_exe, status);
    }

    println!("cargo:rustc-link-arg-bin=cadencia={}", res_path.display());
}
