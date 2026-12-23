//! Build script. Three jobs:
//!   1. In a published build (`ATLAS_RELEASE_BUILD` set, as `scripts/build-clean.ps1` does), embed the
//!      git short SHA and commit date, which `update.rs` compares against the newest GitHub release.
//!      Any other build says "unknown", which disables the update check.
//!   2. On Windows, embed the app icon (`resources/atlas.ico`) into the .exe so it shows in
//!      Explorer, the taskbar, and a desktop shortcut. A no-op on every other target.
//!   3. With the MSVC linker, link reproducibly.
use std::process::Command;

/// The trimmed output of a git command; None when git fails or prints nothing.
fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).env("TZ", "UTC").output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?.trim().to_string();
    (output.status.success() && !text.is_empty()).then_some(text)
}

fn main() {
    // --- 1. commit SHA and date -> ATLAS_GIT_SHA, ATLAS_BUILD_TIME -------------------------------
    // Published builds only: anywhere else they would change the exe on every commit, and Periscope
    // hashes the exe to decide what to re-render. The date is forced to UTC in a fixed format, so it
    // sorts like GitHub's `published_at` without parsing.
    println!("cargo:rerun-if-env-changed=ATLAS_RELEASE_BUILD");
    let release = std::env::var_os("ATLAS_RELEASE_BUILD").is_some();
    let stamp = |args: &[&str]| {
        release.then(|| git(args)).flatten().unwrap_or_else(|| "unknown".to_string())
    };
    println!("cargo:rustc-env=ATLAS_GIT_SHA={}", stamp(&["rev-parse", "--short=7", "HEAD"]));
    let date = ["show", "-s", "--date=format-local:%Y-%m-%dT%H:%M:%SZ", "--format=%cd", "HEAD"];
    println!("cargo:rustc-env=ATLAS_BUILD_TIME={}", stamp(&date));
    if release {
        // HEAD moves on a checkout, its reflog on every commit too.
        for name in ["HEAD", "logs/HEAD"] {
            if let Some(path) = git(&["rev-parse", "--git-path", name]) {
                println!("cargo:rerun-if-changed={path}");
            }
        }
    }

    // Equal sources link to equal bytes: a content hash in the PE header, not the link time.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/Brepro");
    }

    // --- 2. Windows icon embed -----------------------------------------------------------------
    println!("cargo:rerun-if-changed=resources/atlas.ico");
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("resources/atlas.ico");
        if let Err(e) = res.compile() {
            // Never fail the whole build over the icon: if the resource compiler is unavailable the
            // exe simply ships without an embedded icon (the runtime window icon still applies).
            println!("cargo:warning=atlas icon embed skipped: {e}");
        }
    }
}
