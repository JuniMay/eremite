//! Compiles remaining C, Objective-C SDK shims, and assembly files under `src/`
//! directly with `clang` and `ar` when the `engine` feature is active.
//! When `engine` is off (such as for `eremite-app`), emits no link flags.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::SystemTime;

/// Apple frameworks linked when building the native engine on macOS.
const FRAMEWORKS: &[&str] = &[
    "Metal",
    "Foundation",
    "IOKit",
    "ImageIO",
    "CoreGraphics",
    "AVFoundation",
    "CoreMedia",
    "CoreVideo",
    "AudioToolbox",
];

/// pkg-config libraries required by the native image codecs.
const PKG_LIBS: &[&str] = &["libjpeg", "libwebp"];

/// Default fallback worker count when OS parallelism cannot be queried.
const FALLBACK_JOBS: usize = 4;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(threads_pthread)");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ENGINE");
    println!("cargo:rerun-if-env-changed=EREMITE_THREADS");
    println!("cargo:rerun-if-env-changed=CC");
    if env::var_os("CARGO_FEATURE_ENGINE").is_none() {
        return;
    }

    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().expect("core/ sits in workspace root");
    let src_dir = root.join("src");
    let objc_dir = manifest.join("objc");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj_root = out_dir.join("obj");

    println!("cargo:rerun-if-changed={}", src_dir.display());
    println!("cargo:rerun-if-changed={}", objc_dir.display());
    let mut sources = Vec::new();
    let mut newest_header = mtime(&manifest.join("build.rs"));
    collect_files(root, &objc_dir, &mut sources, &mut newest_header);
    collect_files(root, &src_dir, &mut sources, &mut newest_header);
    sources.sort();

    let cc = env::var("CC").unwrap_or_else(|_| "clang".to_string());
    let threads_flag = match env::var("EREMITE_THREADS").as_deref() {
        Ok("pthread") => {
            println!("cargo:rustc-cfg=threads_pthread");
            "-DEREMITE_THREADS_PTHREAD"
        }
        Ok("gcd") | Err(_) => "-DEREMITE_THREADS_GCD",
        Ok(other) => panic!("unsupported EREMITE_THREADS value: {other}"),
    };

    let cflags_out = pkg_config("--cflags", PKG_LIBS);
    let mut base_flags = vec![
        "-std=c23".to_string(),
        "-O2".to_string(),
        "-Wall".to_string(),
        "-Wextra".to_string(),
        format!("-I{}", src_dir.display()),
        threads_flag.to_string(),
    ];
    base_flags.extend(cflags_out);

    let archive = out_dir.join("liberemite_c.a");
    if !sources.is_empty() {
        let objects: Vec<PathBuf> = sources
            .iter()
            .map(|src| {
                let rel = src.strip_prefix(root).expect("under workspace root");
                let mut name = rel.as_os_str().to_os_string();
                name.push(".o");
                obj_root.join(name)
            })
            .collect();

        let jobs = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(FALLBACK_JOBS)
            .min(sources.len().max(1));
        let next = AtomicUsize::new(0);
        let any_rebuilt = AtomicBool::new(false);
        let failed = AtomicBool::new(false);

        std::thread::scope(|scope| {
            for _ in 0..jobs {
                let cc = &cc;
                let base_flags = &base_flags;
                let sources = &sources;
                let objects = &objects;
                let next = &next;
                let any_rebuilt = &any_rebuilt;
                let failed = &failed;
                scope.spawn(move || {
                    loop {
                        if failed.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= sources.len() {
                            break;
                        }
                        let src = &sources[idx];
                        let obj = &objects[idx];
                        let src_t = mtime(src).max(newest_header);
                        if obj.exists() && mtime(obj) >= src_t {
                            continue;
                        }
                        if let Some(parent) = obj.parent() {
                            fs::create_dir_all(parent).expect("create object dir");
                        }
                        let status = Command::new(cc)
                            .args(base_flags)
                            .arg("-c")
                            .arg(src)
                            .arg("-o")
                            .arg(obj)
                            .status()
                            .expect("invoke C compiler");
                        if !status.success() {
                            failed.store(true, Ordering::Relaxed);
                            break;
                        }
                        any_rebuilt.store(true, Ordering::Relaxed);
                    }
                });
            }
        });
        assert!(!failed.load(Ordering::Relaxed), "native compilation failed");

        let manifest_path = out_dir.join("sources.list");
        let manifest_text = sources
            .iter()
            .map(|p| p.to_string_lossy())
            .collect::<Vec<_>>()
            .join("\n");
        let list_changed =
            fs::read_to_string(&manifest_path).ok().as_deref() != Some(&manifest_text);
        if any_rebuilt.load(Ordering::Relaxed) || list_changed || !archive.exists() {
            let _ = fs::remove_file(&archive);
            let status = Command::new("ar")
                .arg("rcs")
                .arg(&archive)
                .args(&objects)
                .status()
                .expect("invoke ar");
            assert!(status.success(), "ar rcs failed");
            fs::write(&manifest_path, manifest_text).expect("write sources.list");
        }

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=eremite_c");
    }

    for framework in FRAMEWORKS {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    println!("cargo:rustc-link-lib=objc");
    println!("cargo:rustc-link-lib=icucore");
    for flag in pkg_config("--libs", PKG_LIBS) {
        if let Some(dir) = flag.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={dir}");
        } else if let Some(lib) = flag.strip_prefix("-l") {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}

/// Recursively collects native sources (excluding `src/cli/`) and tracks the
/// newest header timestamp so header edits recompile cleanly.
fn collect_files(
    src_root: &Path,
    dir: &Path,
    sources: &mut Vec<PathBuf>,
    newest_header: &mut SystemTime,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    println!("cargo:rerun-if-changed={}", dir.display());
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if path.strip_prefix(src_root).ok() == Some(Path::new("src/cli")) {
                continue;
            }
            collect_files(src_root, &path, sources, newest_header);
            continue;
        }
        match path.extension().and_then(|e| e.to_str()) {
            Some("c" | "m" | "S") => sources.push(path),
            Some("h") => {
                let t = mtime(&path);
                if t > *newest_header {
                    *newest_header = t;
                }
            }
            _ => {}
        }
    }
}

/// Runs `pkg-config` for `mode` and splits whitespace-separated flags.
fn pkg_config(mode: &str, libs: &[&str]) -> Vec<String> {
    let output = Command::new("pkg-config")
        .arg(mode)
        .args(libs)
        .output()
        .expect("run pkg-config");
    assert!(
        output.status.success(),
        "pkg-config {mode} failed for {libs:?}"
    );
    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

/// Returns a file's modification time, or `UNIX_EPOCH` when unavailable.
fn mtime(path: &Path) -> SystemTime {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}
