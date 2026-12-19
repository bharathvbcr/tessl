//! The text checks `scripts/check_release_ready.sh` and the release workflow
//! make on README.md, CHANGELOG.md and Cargo.lock.
//!
//! ```text
//! release_check readme            README.md    VERSION
//! release_check changelog         CHANGELOG.md VERSION
//! release_check changelog-version CHANGELOG.md
//! release_check unreleased        CHANGELOG.md
//! release_check lock              Cargo.lock   CRATE VERSION
//! release_check sync-lock         Cargo.lock   CRATE VERSION
//! release_check changelog-section [--dry-run] CHANGELOG.md VERSION
//! ```
//!
//! The first three fail (exit 1, `error: ...` on stderr) when the version the
//! file states is missing or is not `VERSION`. `changelog-section` prints the
//! body of the `## [VERSION]` section, trimmed, and fails when there is none;
//! the release workflow publishes it as the GitHub Release notes.
//!
//! Standalone on purpose: standard library only, no `tessl` import, so the
//! gate compiles with a bare `rustc --edition 2021` before anything else in the
//! crate (the Metal toolchain included) has been built.
//!
//! These replace three inline `python3 -` heredocs and one in release.yml.
//! Their matching rules are the old regular expressions, written out:
//!
//! * README: the first `**Status** | [`X.Y.Z`]` anywhere in the file;
//! * CHANGELOG: the first line that begins `## [X.Y.Z]`;
//! * Cargo.lock: the first line `name = "CRATE"` whose very next line starts
//!   `version = "`, up to the next quote;
//! * section: the first `## [VERSION]` anywhere (not only at a line start),
//!   through the end of that line, up to the next `\n## [` or the end of the
//!   file. Two headings on consecutive lines therefore make the first section
//!   swallow the second, as the Python did.
//!
//! Files are read the way Python's `Path.read_text()` read them: UTF-8, with
//! `\r\n` and lone `\r` folded to `\n`.

use std::process::ExitCode;

/// Python's `str.isspace`: Unicode white space plus the four ASCII separators
/// `\x1c`..`\x1f`.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.strip()`.
fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

/// Universal-newline decoding: `\r\n` and `\r` both become `\n`.
fn universal_newlines(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Where each line of `text` starts, as byte offsets (`^` under `re.M`).
fn line_starts(text: &str) -> impl Iterator<Item = usize> + '_ {
    std::iter::once(0).chain(text.match_indices('\n').map(|(i, _)| i + 1))
}

/// `N+.N+.N+` (ASCII digits) at the start of `s`, greedy; the text it spans.
fn dotted_triple(s: &str) -> Option<&str> {
    let b = s.as_bytes();
    let mut i = 0;
    for part in 0..3 {
        let start = i;
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if i == start {
            return None;
        }
        if part < 2 {
            if b.get(i) != Some(&b'.') {
                return None;
            }
            i += 1;
        }
    }
    Some(&s[..i])
}

/// `N+.N+.N+` with an optional `-dev` pre-release suffix at the start of `s`.
fn version_token(s: &str) -> Option<&str> {
    let triple = dotted_triple(s)?;
    if s[triple.len()..].starts_with("-dev") {
        Some(&s[..triple.len() + 4])
    } else {
        Some(triple)
    }
}

/// Parse an exact `X.Y.Z` triple into numeric components for ordering checks.
fn parse_triple(s: &str) -> Option<(u64, u64, u64)> {
    let triple = dotted_triple(s)?;
    if triple.len() != s.len() {
        return None;
    }
    let mut parts = s.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    Some((major, minor, patch))
}

/// Compare a file's version against `expected` from Cargo.toml.
/// In release mode (`--release`), `expected` must be exact `x.y.z` and `found`
/// must equal it. Outside release mode, a `-dev` version in Cargo.toml accepts
/// either an exact `-dev` match or a published `x.y.z` `<=` the `-dev` base.
fn version_matches(found: &str, expected: &str, release_mode: bool) -> bool {
    if release_mode {
        return !expected.ends_with("-dev") && found == expected;
    }
    if found == expected {
        return true;
    }
    if let Some(base) = expected.strip_suffix("-dev") {
        if let (Some(f), Some(b)) = (parse_triple(found), parse_triple(base)) {
            return f <= b;
        }
    }
    false
}

/// `**Status** | [`X.Y.Z`]` (or `-dev`): the version of the first such badge.
fn readme_version(text: &str) -> Option<String> {
    const OPEN: &str = "**Status** | [`";
    text.match_indices(OPEN).find_map(|(at, _)| {
        let rest = &text[at + OPEN.len()..];
        let v = version_token(rest)?;
        rest[v.len()..].starts_with("`]").then(|| v.to_string())
    })
}

/// `## [X.Y.Z]` (or `-dev`) at the start of the first line that has one.
fn changelog_version(text: &str) -> Option<String> {
    line_starts(text).find_map(|at| {
        let rest = text[at..].strip_prefix("## [")?;
        let v = version_token(rest)?;
        rest[v.len()..].starts_with(']').then(|| v.to_string())
    })
}

/// The `version` of the first `[[package]]` named `crate`: the line
/// `name = "<crate>"` immediately followed by a `version = "..."` line.
fn lock_version(text: &str, krate: &str) -> Option<String> {
    let head = format!("name = \"{krate}\"\nversion = \"");
    line_starts(text).find_map(|at| {
        let rest = text[at..].strip_prefix(head.as_str())?;
        let end = rest.find('"')?;
        (end > 0).then(|| rest[..end].to_string())
    })
}

/// The trimmed body of the first `## [version]` section, or `None`.
fn changelog_section(text: &str, version: &str) -> Option<String> {
    let heading = format!("## [{version}]");
    text.match_indices(heading.as_str()).find_map(|(at, _)| {
        let after = at + heading.len();
        // `[^\n]*\n`: the rest of the heading line, which must end in a newline.
        let body = after + text[after..].find('\n')? + 1;
        // `(.*?)(?=\n## \[|\Z)`: the shortest body followed by a new heading or the end.
        let end = text[body..].find("\n## [").map_or(text.len(), |i| body + i);
        Some(py_strip(&text[body..end]).to_string())
    })
}

/// The body of the `## [Unreleased]` section up to the next `## [` heading line
/// (including one immediately on the following line) or EOF.
fn unreleased_section(text: &str) -> Option<&str> {
    let at = line_starts(text).find(|&i| text[i..].starts_with("## [Unreleased]"))?;
    let after = at + "## [Unreleased]".len();
    let Some(nl) = text[after..].find('\n') else {
        return Some("");
    };
    let body = &text[after + nl + 1..];
    let end = line_starts(body)
        .find(|&i| body[i..].starts_with("## ["))
        .unwrap_or(body.len());
    Some(&body[..end])
}

/// Dry-run changelog extraction: returns the exact `## [version]` section when
/// present, or — for `-dev` versions only — falls back to the newest released
/// section prefixed with a clear preview banner.
fn changelog_section_dry_run(text: &str, version: &str) -> Result<String, String> {
    if let Some(body) = changelog_section(text, version) {
        return Ok(body);
    }
    if !version.ends_with("-dev") {
        return Err(format!("CHANGELOG section for {version} not found"));
    }
    let fallback = changelog_version(text)
        .filter(|found| version_matches(found, version, false))
        .ok_or_else(|| {
            format!("CHANGELOG section for {version} not found (no fallback release section in CHANGELOG.md)")
        })?;
    let body =
        changelog_section(text, &fallback).ok_or_else(|| format!("CHANGELOG section for {fallback} not found"))?;
    Ok(format!(
        "> **Dry-run preview**: No changelog section exists for `{version}` yet; showing notes from `{fallback}`.\n\n{body}"
    ))
}

/// Replace the `version = "..."` value of the first `[[package]]` named `krate`
/// in `path`, preserving the file's original line endings.
fn sync_lock_in_place(path: &str, krate: &str, version: &str) -> Result<(), String> {
    if version.is_empty() || version.contains(['"', '\n', '\r']) {
        return Err(format!("error: invalid version '{version}'"));
    }
    let raw = std::fs::read(path).map_err(|e| format!("error: cannot read {path}: {e}"))?;
    let text = String::from_utf8(raw).map_err(|e| format!("error: {path} is not UTF-8: {e}"))?;
    let name_line = format!("name = \"{krate}\"");
    let span = line_starts(&text).find_map(|at| {
        let after_name = text[at..].strip_prefix(name_line.as_str())?;
        let after_nl = after_name
            .strip_prefix("\r\n")
            .or_else(|| after_name.strip_prefix('\n'))?;
        let after_ver = after_nl.strip_prefix("version = \"")?;
        let end_rel = after_ver.find('"')?;
        let existing = &after_ver[..end_rel];
        if existing.contains(['\n', '\r']) {
            return None;
        }
        let ver_start = text.len() - after_ver.len();
        Some((ver_start, ver_start + end_rel))
    });
    let Some((start, end)) = span else {
        return Err(format!("error: {path} has no package entry for {krate}"));
    };
    if &text[start..end] == version {
        return Ok(());
    }
    let mut updated = String::with_capacity(text.len() - (end - start) + version.len());
    updated.push_str(&text[..start]);
    updated.push_str(version);
    updated.push_str(&text[end..]);
    std::fs::write(path, updated).map_err(|e| format!("error: cannot write {path}: {e}"))
}

fn read(path: &str) -> Result<String, String> {
    let raw = std::fs::read(path).map_err(|e| format!("error: cannot read {path}: {e}"))?;
    let text = String::from_utf8(raw).map_err(|e| format!("error: {path} is not UTF-8: {e}"))?;
    Ok(universal_newlines(&text))
}

/// `$(...)` in the shell script dropped trailing newlines before comparing; a
/// version cannot hold one except through the lock file's `[^"]+`, which can.
fn shell_value(v: &str) -> &str {
    v.trim_end_matches('\n')
}

fn run(args: &[String]) -> Result<Option<String>, String> {
    let (release_mode, args) = if args.first().map(String::as_str) == Some("--release") {
        (true, &args[1..])
    } else {
        (false, args)
    };
    let arg = |i: usize| args.get(i).map(String::as_str);
    match (arg(0), args.len()) {
        (Some("readme"), 3) => {
            if release_mode && args[2].ends_with("-dev") {
                return Err(format!(
                    "error: release tag cannot use pre-release version '{}'",
                    args[2]
                ));
            }
            let found = readme_version(&read(&args[1])?).unwrap_or_default();
            if !version_matches(&found, &args[2], release_mode) {
                let shown = if found.is_empty() { "<missing>" } else { &found };
                return Err(format!(
                    "error: README Status is '{shown}' but Cargo.toml is '{}'",
                    args[2]
                ));
            }
            Ok(None)
        }
        (Some("changelog"), 3) => {
            if release_mode && args[2].ends_with("-dev") {
                return Err(format!(
                    "error: release tag cannot use pre-release version '{}'",
                    args[2]
                ));
            }
            let found = changelog_version(&read(&args[1])?).unwrap_or_default();
            if !version_matches(&found, &args[2], release_mode) {
                let shown = if found.is_empty() { "<missing>" } else { &found };
                return Err(format!(
                    "error: newest CHANGELOG version is '{shown}' but Cargo.toml is '{}'",
                    args[2]
                ));
            }
            Ok(None)
        }
        (Some("changelog-version"), 2) => match changelog_version(&read(&args[1])?) {
            Some(v) => Ok(Some(v)),
            None => Err("error: newest CHANGELOG version is '<missing>'".to_string()),
        },
        (Some("lock"), 4) => {
            // An absent entry (or one the shell script cannot compare) passes,
            // as in the script: only a stated, different version is drift.
            let found = lock_version(&read(&args[1])?, &args[2]).unwrap_or_default();
            let found = shell_value(&found);
            if !found.is_empty() && found != args[3] {
                return Err(format!(
                    "error: Cargo.lock has {} {found} but Cargo.toml is {}",
                    args[2], args[3]
                ));
            }
            Ok(None)
        }
        (Some("sync-lock"), 4) => {
            sync_lock_in_place(&args[1], &args[2], &args[3])?;
            Ok(None)
        }
        (Some("changelog-section"), 3) => match changelog_section(&read(&args[1])?, &args[2]) {
            Some(body) => Ok(Some(body)),
            None => Err(format!("CHANGELOG section for {} not found", args[2])),
        },
        (Some("unreleased"), 2) => {
            let text = read(&args[1])?;
            if let Some(body) = unreleased_section(&text) {
                let bullets: Vec<&str> = body
                    .lines()
                    .map(str::trim_start)
                    .filter(|l| l.starts_with("- ") || l.starts_with("* ") || l.starts_with("+ "))
                    .collect();
                if !bullets.is_empty() {
                    return Err(format!(
                        "error: CHANGELOG.md still has {} item(s) under ## [Unreleased]; \
                         move them into the release section before tagging",
                        bullets.len()
                    ));
                }
            }
            Ok(None)
        }
        (Some("changelog-section"), 4) if args[1] == "--dry-run" => {
            if release_mode {
                return Err("error: --dry-run cannot be combined with --release".to_string());
            }
            changelog_section_dry_run(&read(&args[2])?, &args[3]).map(Some)
        }
        _ => Err(
            "usage: release_check [--release] readme README VERSION | changelog CHANGELOG VERSION | \
                  changelog-version CHANGELOG | unreleased CHANGELOG | lock CARGO_LOCK CRATE VERSION | \
                  sync-lock CARGO_LOCK CRATE VERSION | \
                  changelog-section [--dry-run] CHANGELOG VERSION"
                .to_string(),
        ),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(Some(body)) => {
            println!("{body}");
            ExitCode::SUCCESS
        }
        Ok(None) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
    }
}
