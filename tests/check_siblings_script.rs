//! `scripts/check_siblings.sh` holds the sibling layout to resolving. This
//! holds the script to failing.
//!
//! It exists because the script shipped once with a coverage check that could
//! not fire: the guard counted every `path` containing `..`, which includes the
//! in-repository `go/engine -> ../..`, so a parser blind to BOTH ojas
//! dependencies still reported success. A guard nobody has watched fail is not
//! a guard, and reading the script is not watching it fail.
//!
//! Each case builds a throwaway tree, runs the real script in it, and asserts
//! the exit status and the words the author has to read. std-only, no device,
//! no cargo in the fixtures that must not reach cargo: the three layout cases
//! fail before step 4, which is the only step that runs cargo.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn script() -> PathBuf {
    repo().join("scripts/check_siblings.sh")
}

/// A fixture tree: a primary git checkout holding the real script and whatever
/// manifests the case needs. Under the target directory, so a case leaves
/// nothing in the working tree.
fn fixture(name: &str, manifests: &[(&str, &str)], git_init: bool) -> PathBuf {
    let dir = repo().join("target/check_siblings_fixtures").join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("scripts")).expect("create fixture");
    fs::copy(script(), dir.join("scripts/check_siblings.sh")).expect("copy script");
    for (path, body) in manifests {
        let p = dir.join(path);
        fs::create_dir_all(p.parent().unwrap()).expect("create manifest dir");
        fs::write(&p, body).expect("write manifest");
    }
    if git_init {
        run(&dir, "git", &["init", "-q"]);
        run(&dir, "git", &["add", "-A"]);
    }
    dir
}

fn run(dir: &Path, program: &str, args: &[&str]) -> Output {
    Command::new(program)
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap_or_else(|e| panic!("spawn {program}: {e}"))
}

struct Ran {
    code: i32,
    text: String,
}

fn check_siblings(dir: &Path, args: &[&str]) -> Ran {
    let out = Command::new(dir.join("scripts/check_siblings.sh"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run check_siblings.sh");
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    Ran {
        code: out.status.code().unwrap_or(-1),
        text,
    }
}

const ROOT_WITH_SIBLING: &str = r#"[package]
name = "fake"
version = "0.0.0"

[dependencies]
ojas-core = { version = "0.1.0", path = "../ojas/ojas-core" }
"#;

/// The real repository passes. Not a tautology: it is the only case that proves
/// the parser still matches the manifests it is pointed at, which is what every
/// failing case below is defined against.
#[test]
fn the_real_checkout_passes() {
    let out = Command::new(script())
        .current_dir(repo())
        .output()
        .expect("run check_siblings.sh");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "the real checkout must pass: {}{}",
        text,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        text.contains("of them leaving this repository"),
        "the summary must report the sibling count: {text}"
    );
}

/// An absent sibling is a layout diagnosis, and must be reported as one rather
/// than as cargo's package error.
#[test]
fn an_absent_sibling_fails_and_names_the_layout() {
    let dir = fixture("absent-sibling", &[("Cargo.toml", ROOT_WITH_SIBLING)], true);
    let ran = check_siblings(&dir, &[]);
    assert_eq!(ran.code, 1, "must fail: {}", ran.text);
    assert!(ran.text.contains("MISSING"), "{}", ran.text);
    assert!(
        ran.text.contains("do not resolve"),
        "must name the unresolved dependencies: {}",
        ran.text
    );
    assert!(
        ran.text.contains("<parent>/ojas"),
        "must print the layout it needs: {}",
        ran.text
    );
}

/// The regression this test file was written for. A parser that matches no
/// out-of-repository path must fail, even though an in-repository `../..`
/// resolves: counting that one is how the guard came to be unable to fire.
#[test]
fn a_parser_blind_to_the_siblings_fails_even_though_an_in_repo_path_resolves() {
    let dir = fixture(
        "parser-blind",
        &[
            // Single-quoted TOML: valid, and invisible to a double-quote-only
            // parser. This is the shape that demonstrated the hole.
            (
                "Cargo.toml",
                "[package]\nname = \"fake\"\nversion = \"0.0.0\"\n\n[dependencies]\nojas-core = { path = '../ojas/ojas-core' }\n",
            ),
            // An in-repository `..` dependency that always resolves.
            (
                "go/engine/Cargo.toml",
                "[package]\nname = \"engine\"\nversion = \"0.0.0\"\n\n[dependencies]\nfake = { path = \"../..\" }\n",
            ),
        ],
        true,
    );
    // With the sibling absent AND the parser seeing it, this fails at MISSING.
    // The point of the case is that it must not pass when the parser does not
    // see it, so assert on the guard's own words.
    let ran = check_siblings(&dir, &[]);
    assert_eq!(ran.code, 1, "must fail: {}", ran.text);
    assert!(
        ran.text.contains("MISSING") || ran.text.contains("not one of them leaves this"),
        "must either see the sibling or refuse to report success: {}",
        ran.text
    );
    assert!(
        !ran.text.contains("==> siblings ok"),
        "must never reach the success line: {}",
        ran.text
    );
}

/// Both TOML string forms are parsed. The sibling exists here, so a parser that
/// sees the single-quoted path reaches the resolve steps; one that does not
/// trips the coverage guard. Either way it must not report success.
#[test]
fn a_single_quoted_path_is_parsed() {
    let dir = fixture(
        "single-quoted",
        &[(
            "Cargo.toml",
            "[package]\nname = \"fake\"\nversion = \"0.0.0\"\n\n[dependencies]\nojas-core = { path = '../ojas/ojas-core' }\n",
        )],
        true,
    );
    let ran = check_siblings(&dir, &[]);
    assert!(
        ran.text.contains("MISSING   Cargo.toml -> ../ojas/ojas-core"),
        "the single-quoted path must be seen and reported: {}",
        ran.text
    );
}

/// No manifests at all is a broken walk, not a pass.
#[test]
fn no_tracked_manifests_fails() {
    let dir = fixture("no-manifests", &[], true);
    let ran = check_siblings(&dir, &[]);
    assert_eq!(ran.code, 1, "must fail: {}", ran.text);
    assert!(
        ran.text.contains("found no Cargo.toml"),
        "must name the broken walk: {}",
        ran.text
    );
}

/// A bad flag is a usage error (2), distinct from a failed check (1), so a
/// mistyped invocation cannot read as a layout verdict.
#[test]
fn a_bad_flag_is_a_usage_error_not_a_verdict() {
    let dir = fixture("bad-flag", &[("Cargo.toml", ROOT_WITH_SIBLING)], true);
    let ran = check_siblings(&dir, &["--bogus"]);
    assert_eq!(ran.code, 2, "usage errors exit 2: {}", ran.text);
    assert!(ran.text.contains("usage:"), "{}", ran.text);
}

/// The script's own resolve set must match the lockfiles the repository tracks,
/// which is what stops the named subset in step 4 from going stale. Read from
/// the script's text rather than re-run, so this is a source check with no
/// cargo in it.
#[test]
fn the_expected_lockfile_set_is_the_tracked_set() {
    let text = fs::read_to_string(script()).expect("read script");
    let expected: Vec<&str> = text
        .lines()
        .find_map(|l| l.strip_prefix("EXPECTED_LOCKS=\""))
        .expect("EXPECTED_LOCKS in the script")
        .trim_end_matches('"')
        .split_whitespace()
        .collect();
    let out = run(&repo(), "git", &["ls-files", "*Cargo.lock"]);
    let mut tracked: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|s| s.to_string())
        .collect();
    tracked.sort();
    let mut want: Vec<String> = expected.iter().map(|s| s.to_string()).collect();
    want.sort();
    assert_eq!(
        tracked, want,
        "EXPECTED_LOCKS and the tracked lockfiles have diverged; see step 5 in the script"
    );

    let resolve: Vec<&str> = text
        .lines()
        .find_map(|l| l.strip_prefix("RESOLVE_LOCKS=\""))
        .expect("RESOLVE_LOCKS in the script")
        .trim_end_matches('"')
        .split_whitespace()
        .collect();
    for lock in &resolve {
        assert!(
            want.iter().any(|w| w == lock),
            "{lock} is resolved but not accounted for in EXPECTED_LOCKS"
        );
        assert!(
            repo().join(lock).is_file(),
            "{lock} is in RESOLVE_LOCKS but not on disk"
        );
    }
    assert!(
        resolve.contains(&"go/engine/Cargo.lock"),
        "go/engine has its own [workspace] and the go job builds it --locked; \
         it must stay in the resolve set"
    );
}

fn bootstrap_script() -> PathBuf {
    repo().join("scripts/bootstrap_workspace.sh")
}

fn run_bootstrap(dir: &Path, args: &[&str]) -> Ran {
    let out = Command::new(dir.join("scripts/bootstrap_workspace.sh"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run bootstrap_workspace.sh");
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    Ran {
        code: out.status.code().unwrap_or(-1),
        text,
    }
}

const SENTINEL_ROOT_LOCK: &str = "# sentinel root lockfile\nversion = 4\n";
const SENTINEL_ENGINE_LOCK: &str = "# sentinel engine lockfile\nversion = 4\n";

fn pinned_ojas_rev() -> String {
    let manifest = fs::read_to_string(repo().join("Cargo.toml")).expect("read root Cargo.toml");
    let line = manifest
        .lines()
        .find(|l| l.trim_start().starts_with("ojas-core") && l.contains("https://github.com/bharathvbcr/ojas.git"))
        .expect("ojas-core git dependency in Cargo.toml");
    let after = line.split("rev = \"").nth(1).expect("rev = \"...\" on ojas-core line");
    after.split('"').next().expect("closing quote for rev").to_string()
}

/// Builds a self-contained `<parent>/{ojas,tessl}` fixture under
/// `target/check_siblings_fixtures/<name>` with minimal offline-resolvable
/// sibling crates and sentinel lockfiles that Cargo mutates when `--locked`
/// is dropped.
fn sibling_workspace_fixture(name: &str) -> (PathBuf, PathBuf) {
    let parent = repo().join("target/check_siblings_fixtures").join(name);
    let _ = fs::remove_dir_all(&parent);
    let rev = pinned_ojas_rev();

    // Minimal sibling ojas crates required by bootstrap_workspace.sh and Cargo.
    for crate_name in ["ojas-core", "ojas-io"] {
        let crate_dir = parent.join("ojas").join(crate_name);
        fs::create_dir_all(crate_dir.join("src")).expect("create ojas crate dir");
        fs::write(
            crate_dir.join("Cargo.toml"),
            format!("[workspace]\n\n[package]\nname = \"{crate_name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        )
        .expect("write ojas Cargo.toml");
        fs::write(crate_dir.join("src/lib.rs"), "pub fn ok() {}\n").expect("write ojas lib.rs");
    }

    let tessl = parent.join("tessl");
    fs::create_dir_all(tessl.join("scripts")).expect("create scripts dir");
    fs::create_dir_all(tessl.join(".cargo")).expect("create .cargo dir");
    fs::create_dir_all(tessl.join("src")).expect("create src dir");
    fs::create_dir_all(tessl.join("go/engine/src")).expect("create go/engine/src dir");
    fs::create_dir_all(tessl.join("bench/tok_hf_native")).expect("create bench dir");
    fs::create_dir_all(tessl.join("numcheck")).expect("create numcheck dir");

    fs::copy(script(), tessl.join("scripts/check_siblings.sh")).expect("copy check_siblings.sh");
    fs::copy(bootstrap_script(), tessl.join("scripts/bootstrap_workspace.sh")).expect("copy bootstrap_workspace.sh");

    fs::write(
        tessl.join(".cargo/config.local.toml.example"),
        concat!(
            "[patch.\"https://github.com/bharathvbcr/ojas.git\"]\n",
            "ojas-core = { path = \"../ojas/ojas-core\" }\n",
            "ojas-io = { path = \"../ojas/ojas-io\" }\n",
        ),
    )
    .expect("write config.local.toml.example");

    fs::write(
        tessl.join("Cargo.toml"),
        format!(
            "[workspace]\n\n\
             [package]\n\
             name = \"fake-tessl\"\n\
             version = \"0.1.0\"\n\
             edition = \"2021\"\n\n\
             [dependencies]\n\
             ojas-core = {{ version = \"0.1.0\", git = \"https://github.com/bharathvbcr/ojas.git\", rev = \"{rev}\" }}\n\
             ojas-io = {{ version = \"0.1.0\", git = \"https://github.com/bharathvbcr/ojas.git\", rev = \"{rev}\" }}\n"
        ),
    )
    .expect("write root Cargo.toml");
    fs::write(tessl.join("src/lib.rs"), "pub fn ok() {}\n").expect("write root lib.rs");
    fs::write(tessl.join("Cargo.lock"), SENTINEL_ROOT_LOCK).expect("write root Cargo.lock");

    fs::write(
        tessl.join("go/engine/Cargo.toml"),
        concat!(
            "[workspace]\n\n",
            "[package]\n",
            "name = \"fake-engine\"\n",
            "version = \"0.1.0\"\n",
            "edition = \"2021\"\n\n",
            "[dependencies]\n",
            "fake-tessl = { path = \"../..\" }\n",
        ),
    )
    .expect("write engine Cargo.toml");
    fs::write(tessl.join("go/engine/src/lib.rs"), "pub fn ok() {}\n").expect("write engine lib.rs");
    fs::write(tessl.join("go/engine/Cargo.lock"), SENTINEL_ENGINE_LOCK).expect("write engine Cargo.lock");

    fs::write(tessl.join("bench/tok_hf_native/Cargo.lock"), "version = 4\n").expect("write bench Cargo.lock");
    fs::write(tessl.join("numcheck/Cargo.lock"), "version = 4\n").expect("write numcheck Cargo.lock");

    run(&tessl, "git", &["init", "-q"]);
    run(&tessl, "git", &["add", "-A"]);

    (parent, tessl)
}

#[test]
fn local_config_patch_drops_locked_and_leaves_lockfiles_clean() {
    let (_parent, tessl) = sibling_workspace_fixture("local-config-immutability");
    fs::copy(
        tessl.join(".cargo/config.local.toml.example"),
        tessl.join(".cargo/config.local.toml"),
    )
    .expect("copy config.local.toml");

    let ran = check_siblings(&tessl, &[]);
    assert_eq!(ran.code, 0, "expected success: {}", ran.text);
    assert!(
        ran.text.contains("detected sibling ojas patch in") && ran.text.contains(".cargo/config.local.toml"),
        "must detect patch in .cargo/config.local.toml: {}",
        ran.text
    );
    assert!(
        ran.text.contains("==> siblings ok"),
        "must report siblings ok: {}",
        ran.text
    );
    assert_eq!(
        fs::read_to_string(tessl.join("Cargo.lock")).expect("read root Cargo.lock"),
        SENTINEL_ROOT_LOCK,
        "root Cargo.lock must not be mutated by preflight"
    );
    assert_eq!(
        fs::read_to_string(tessl.join("go/engine/Cargo.lock")).expect("read engine Cargo.lock"),
        SENTINEL_ENGINE_LOCK,
        "go/engine/Cargo.lock must not be mutated by preflight"
    );
}

#[test]
fn bootstrap_local_mode_generates_config_preserves_existing_and_passes() {
    let (_parent, tessl) = sibling_workspace_fixture("bootstrap-local-mode");
    let local_cfg = tessl.join(".cargo/config.local.toml");

    let ran = run_bootstrap(&tessl, &[]);
    assert_eq!(ran.code, 0, "bootstrap local mode must pass: {}", ran.text);
    assert!(ran.text.contains("==> siblings ok"), "{}", ran.text);
    assert!(local_cfg.is_file(), "must generate .cargo/config.local.toml");
    assert_eq!(
        fs::read_to_string(tessl.join("Cargo.lock")).expect("read root Cargo.lock"),
        SENTINEL_ROOT_LOCK,
        "root Cargo.lock must remain clean after bootstrap"
    );
    assert_eq!(
        fs::read_to_string(tessl.join("go/engine/Cargo.lock")).expect("read engine Cargo.lock"),
        SENTINEL_ENGINE_LOCK,
        "go/engine/Cargo.lock must remain clean after bootstrap"
    );

    let mut custom = fs::read_to_string(&local_cfg).expect("read local config");
    custom.push_str("\n# user-custom-local\n");
    fs::write(&local_cfg, &custom).expect("write custom local config");

    let kept = run_bootstrap(&tessl, &[]);
    assert_eq!(kept.code, 0, "re-run without --force must pass: {}", kept.text);
    assert!(
        kept.text.contains("keeping existing"),
        "must report keeping existing file: {}",
        kept.text
    );
    assert!(
        fs::read_to_string(&local_cfg)
            .expect("re-read local config")
            .contains("# user-custom-local"),
        "existing .cargo/config.local.toml must be preserved without --force"
    );

    let forced = run_bootstrap(&tessl, &["--force"]);
    assert_eq!(forced.code, 0, "re-run with --force must pass: {}", forced.text);
    assert!(
        !fs::read_to_string(&local_cfg)
            .expect("re-read overwritten local config")
            .contains("# user-custom-local"),
        "--force must overwrite .cargo/config.local.toml from template"
    );
}

#[test]
fn bootstrap_parent_mode_generates_parent_config_preserves_existing_and_resolves_without_flag() {
    let (parent, tessl) = sibling_workspace_fixture("bootstrap-parent-mode");
    let parent_cfg = parent.join(".cargo/config.toml");

    let ran = run_bootstrap(&tessl, &["--parent"]);
    assert_eq!(ran.code, 0, "bootstrap --parent must pass: {}", ran.text);
    assert!(ran.text.contains("==> siblings ok"), "{}", ran.text);
    assert!(parent_cfg.is_file(), "must generate <parent>/.cargo/config.toml");
    assert!(
        !tessl.join(".cargo/config.local.toml").exists(),
        "--parent mode must not create .cargo/config.local.toml"
    );

    let parent_body = fs::read_to_string(&parent_cfg).expect("read parent config");
    assert!(
        parent_body.contains("path = \"ojas/ojas-core\""),
        "parent config must rewrite ../ojas/ to ojas/: {parent_body}"
    );
    assert!(
        !parent_body.contains("\"../ojas/"),
        "parent config must not retain ../ojas/ paths: {parent_body}"
    );
    assert_eq!(
        fs::read_to_string(tessl.join("Cargo.lock")).expect("read root Cargo.lock"),
        SENTINEL_ROOT_LOCK,
        "root Cargo.lock must remain clean after --parent bootstrap"
    );
    assert_eq!(
        fs::read_to_string(tessl.join("go/engine/Cargo.lock")).expect("read engine Cargo.lock"),
        SENTINEL_ENGINE_LOCK,
        "go/engine/Cargo.lock must remain clean after --parent bootstrap"
    );

    // Plain `cargo metadata --offline` without `--config` must resolve sibling ojas crates.
    let meta = run(&tessl, "cargo", &["metadata", "--offline", "--format-version", "1"]);
    assert!(
        meta.status.success(),
        "plain cargo metadata --offline must succeed under parent config: {}",
        String::from_utf8_lossy(&meta.stderr)
    );
    let meta_stdout = String::from_utf8_lossy(&meta.stdout);
    assert!(
        meta_stdout.contains("ojas/ojas-core/Cargo.toml"),
        "plain cargo metadata must resolve sibling ojas-core: {meta_stdout}"
    );

    // Overwrite protection on <parent>/.cargo/config.toml.
    let mut custom = parent_body;
    custom.push_str("\n# user-custom-parent\n");
    fs::write(&parent_cfg, &custom).expect("write custom parent config");

    let kept = run_bootstrap(&tessl, &["--parent"]);
    assert_eq!(kept.code, 0, "re-run --parent without --force must pass: {}", kept.text);
    assert!(
        kept.text.contains("keeping existing"),
        "must report keeping existing parent config: {}",
        kept.text
    );
    assert!(
        fs::read_to_string(&parent_cfg)
            .expect("re-read parent config")
            .contains("# user-custom-parent"),
        "existing <parent>/.cargo/config.toml must be preserved without --force"
    );

    let forced = run_bootstrap(&tessl, &["--parent", "--force"]);
    assert_eq!(forced.code, 0, "re-run --parent --force must pass: {}", forced.text);
    assert!(
        !fs::read_to_string(&parent_cfg)
            .expect("re-read overwritten parent config")
            .contains("# user-custom-parent"),
        "--parent --force must overwrite <parent>/.cargo/config.toml"
    );
}

#[test]
fn bootstrap_rejects_conflicting_mode_flags() {
    let (_parent, tessl) = sibling_workspace_fixture("bootstrap-conflicting-flags");
    let ran = run_bootstrap(&tessl, &["--parent", "--local"]);
    assert_eq!(ran.code, 2, "conflicting flags must exit 2: {}", ran.text);
    assert!(ran.text.contains("usage:"), "{}", ran.text);
}

#[test]
fn no_stale_patch_crates_io_references_in_onboarding_docs_or_scripts() {
    for rel in [
        "README.md",
        ".gitignore",
        "docs/developer-guide.md",
        "scripts/check_siblings.sh",
    ] {
        let body = fs::read_to_string(repo().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        assert!(
            !body.contains("[patch.crates-io]"),
            "{rel} still contains stale [patch.crates-io] reference"
        );
    }
}

fn local_config_example() -> PathBuf {
    repo().join(".cargo/config.local.toml.example")
}

/// A nested fixture tree (`<fixtures>/<name>/tessl`) that has all four tracked
/// lockfiles and a clean manifest, so `check_siblings.sh` reaches step 4 and
/// step 5 without touching the parent directory of other fixtures.
fn nested_workspace_fixture(name: &str, with_sibling_ojas: bool) -> (PathBuf, PathBuf) {
    let parent = repo().join("target/check_siblings_fixtures").join(name);
    let _ = fs::remove_dir_all(&parent);
    let dir = parent.join("tessl");
    fs::create_dir_all(dir.join("scripts")).expect("create scripts dir");
    fs::create_dir_all(dir.join(".cargo")).expect("create .cargo dir");
    fs::copy(script(), dir.join("scripts/check_siblings.sh")).expect("copy check_siblings.sh");
    fs::copy(bootstrap_script(), dir.join("scripts/bootstrap_workspace.sh")).expect("copy bootstrap_workspace.sh");
    fs::copy(local_config_example(), dir.join(".cargo/config.local.toml.example"))
        .expect("copy config.local.toml.example");

    let tracked_files = [
        ("Cargo.toml", "[package]\nname = \"fake\"\nversion = \"0.0.0\"\n"),
        (
            "go/engine/Cargo.toml",
            "[package]\nname = \"engine\"\nversion = \"0.0.0\"\n",
        ),
        ("Cargo.lock", "# fake lock\n"),
        ("go/engine/Cargo.lock", "# fake lock\n"),
        ("bench/tok_hf_native/Cargo.lock", "# fake lock\n"),
        ("numcheck/Cargo.lock", "# fake lock\n"),
    ];
    for (rel, body) in tracked_files {
        let p = dir.join(rel);
        fs::create_dir_all(p.parent().unwrap()).expect("create parent dir");
        fs::write(&p, body).expect("write tracked file");
    }

    run(&dir, "git", &["init", "-q"]);
    run(&dir, "git", &["add", "-A"]);

    if with_sibling_ojas {
        for crate_name in ["ojas-core", "ojas-io"] {
            let p = parent.join("ojas").join(crate_name).join("Cargo.toml");
            fs::create_dir_all(p.parent().unwrap()).expect("create fake ojas dir");
            fs::write(&p, format!("[package]\nname = \"{crate_name}\"\nversion = \"0.1.0\"\n"))
                .expect("write fake ojas manifest");
        }
    }

    (parent, dir)
}

/// Write a fake `cargo` executable in `parent/fake-bin/cargo` and return the
/// directory to prepend to `PATH`.
fn install_fake_cargo(parent: &Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let bin_dir = parent.join("fake-bin");
    fs::create_dir_all(&bin_dir).expect("create fake-bin");
    let cargo = bin_dir.join("cargo");
    fs::write(&cargo, body).expect("write fake cargo");
    fs::set_permissions(&cargo, fs::Permissions::from_mode(0o755)).expect("chmod fake cargo");
    bin_dir
}

fn run_with_path(dir: &Path, program: &Path, args: &[&str], bin_dir: &Path) -> Ran {
    let old_path = std::env::var("PATH").unwrap_or_default();
    let new_path = format!("{}:{old_path}", bin_dir.display());
    let out = Command::new(program)
        .args(args)
        .current_dir(dir)
        .env("PATH", new_path)
        .output()
        .unwrap_or_else(|e| panic!("run {}: {e}", program.display()));
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    Ran {
        code: out.status.code().unwrap_or(-1),
        text,
    }
}

/// `.cargo/config.local.toml` containing `[patch."https://github.com/bharathvbcr/ojas.git"]`
/// must drop `--locked` and pass `--config .cargo/config.local.toml` to `cargo metadata`.
#[test]
fn local_config_patch_drops_locked_and_passes_config() {
    let (parent, dir) = nested_workspace_fixture("local-config-patch", false);
    fs::copy(local_config_example(), dir.join(".cargo/config.local.toml")).expect("copy local config");

    let log_path = parent.join("cargo.args");
    let fake_cargo = format!(
        "#!/usr/bin/env bash\n\
         echo \"$*\" >> \"{}\"\n\
         for arg in \"$@\"; do\n\
           if [ \"$arg\" = \"--locked\" ]; then\n\
             echo \"error: cannot update the lock file because --locked was passed\" >&2\n\
             exit 1\n\
           fi\n\
         done\n\
         exit 0\n",
        log_path.display()
    );
    let bin_dir = install_fake_cargo(&parent, &fake_cargo);

    let ran = run_with_path(&dir, &dir.join("scripts/check_siblings.sh"), &[], &bin_dir);
    assert_eq!(ran.code, 0, "must pass with local patch config: {}", ran.text);
    assert!(
        ran.text.contains("detected sibling ojas patch in") && ran.text.contains(".cargo/config.local.toml"),
        "must report local config patch detection: {}",
        ran.text
    );
    assert!(
        ran.text.contains("==> siblings ok"),
        "must reach success line: {}",
        ran.text
    );

    let logged = fs::read_to_string(&log_path).expect("read cargo args log");
    let lines: Vec<&str> = logged.lines().collect();
    assert_eq!(
        lines.len(),
        2,
        "must invoke cargo metadata for both lockfiles: {logged}"
    );
    for line in lines {
        assert!(
            !line.contains("--locked"),
            "must not pass --locked when local patch config is present: {line}"
        );
        assert!(
            line.contains("--config") && line.contains(".cargo/config.local.toml"),
            "must pass --config .cargo/config.local.toml: {line}"
        );
    }
}

/// Without any sibling ojas patch table (whether `.cargo/config.local.toml` is
/// absent or contains unrelated settings), `check_siblings.sh` must retain `--locked`.
#[test]
fn without_patch_config_keeps_locked() {
    let (parent, dir) = nested_workspace_fixture("no-patch-keeps-locked", false);
    let log_path = parent.join("cargo.args");
    let fake_cargo = format!(
        "#!/usr/bin/env bash\n\
         echo \"$*\" >> \"{}\"\n\
         exit 0\n",
        log_path.display()
    );
    let bin_dir = install_fake_cargo(&parent, &fake_cargo);

    // Case 1: no .cargo/config.local.toml at all.
    let ran = run_with_path(&dir, &dir.join("scripts/check_siblings.sh"), &[], &bin_dir);
    assert_eq!(ran.code, 0, "must pass: {}", ran.text);
    assert!(
        !ran.text.contains("detected sibling ojas patch"),
        "must not claim a patch was detected: {}",
        ran.text
    );
    let logged = fs::read_to_string(&log_path).expect("read cargo args log");
    let lines: Vec<&str> = logged.lines().collect();
    assert_eq!(lines.len(), 2, "must resolve both lockfiles: {logged}");
    for line in lines {
        assert!(line.contains("--locked"), "must retain --locked: {line}");
        assert!(!line.contains("--config"), "must not pass --config: {line}");
    }

    // Case 2: .cargo/config.local.toml exists without the ojas.git patch table.
    fs::write(&log_path, "").expect("clear log");
    fs::write(dir.join(".cargo/config.local.toml"), "[build]\njobs = 4\n").expect("write non-patch local config");
    let ran = run_with_path(&dir, &dir.join("scripts/check_siblings.sh"), &[], &bin_dir);
    assert_eq!(ran.code, 0, "must pass: {}", ran.text);
    assert!(
        !ran.text.contains("detected sibling ojas patch"),
        "unrelated local config must not drop --locked: {}",
        ran.text
    );
    let logged = fs::read_to_string(&log_path).expect("read cargo args log");
    let lines: Vec<&str> = logged.lines().collect();
    assert_eq!(lines.len(), 2, "must resolve both lockfiles: {logged}");
    for line in lines {
        assert!(
            line.contains("--locked"),
            "must retain --locked for non-patch local config: {line}"
        );
        assert!(
            line.contains("--config") && line.contains(".cargo/config.local.toml"),
            "must still pass --config .cargo/config.local.toml: {line}"
        );
    }
}

/// `scripts/bootstrap_workspace.sh` creates `.cargo/config.local.toml` from the
/// template, runs `check_siblings.sh` successfully without `--locked`, preserves
/// user edits unless `--force` is passed, and overwrites when `--force` is passed.
#[test]
fn bootstrap_workspace_creates_local_config_and_runs_preflight() {
    let (parent, dir) = nested_workspace_fixture("bootstrap-e2e", true);
    let log_path = parent.join("cargo.args");
    let fake_cargo = format!(
        "#!/usr/bin/env bash\n\
         echo \"$*\" >> \"{}\"\n\
         for arg in \"$@\"; do\n\
           if [ \"$arg\" = \"--locked\" ]; then\n\
             echo \"error: cannot update the lock file because --locked was passed\" >&2\n\
             exit 1\n\
           fi\n\
         done\n\
         exit 0\n",
        log_path.display()
    );
    let bin_dir = install_fake_cargo(&parent, &fake_cargo);

    let bootstrap = dir.join("scripts/bootstrap_workspace.sh");
    let local_cfg = dir.join(".cargo/config.local.toml");
    let template_body = fs::read_to_string(dir.join(".cargo/config.local.toml.example")).expect("read template");

    // Initial bootstrap creates .cargo/config.local.toml and passes preflight.
    let ran = run_with_path(&dir, &bootstrap, &[], &bin_dir);
    assert_eq!(ran.code, 0, "bootstrap must succeed: {}", ran.text);
    assert!(
        ran.text.contains("wrote .cargo/config.local.toml"),
        "must report writing local config: {}",
        ran.text
    );
    assert!(
        ran.text.contains("==> siblings ok"),
        "must reach siblings ok: {}",
        ran.text
    );
    assert_eq!(
        fs::read_to_string(&local_cfg).expect("read generated local config"),
        template_body
    );

    // Re-running without --force must preserve user customizations.
    let customized = format!("{template_body}# user-custom\n");
    fs::write(&local_cfg, &customized).expect("write custom local config");
    let ran = run_with_path(&dir, &bootstrap, &[], &bin_dir);
    assert_eq!(ran.code, 0, "re-run must succeed: {}", ran.text);
    assert!(
        ran.text.contains("keeping existing .cargo/config.local.toml"),
        "must report keeping existing file: {}",
        ran.text
    );
    assert_eq!(
        fs::read_to_string(&local_cfg).expect("read preserved local config"),
        customized
    );

    // Re-running with --force overwrites from template.
    let ran = run_with_path(&dir, &bootstrap, &["--force"], &bin_dir);
    assert_eq!(ran.code, 0, "--force must succeed: {}", ran.text);
    assert!(
        ran.text.contains("wrote .cargo/config.local.toml"),
        "must report overwriting local config: {}",
        ran.text
    );
    assert_eq!(
        fs::read_to_string(&local_cfg).expect("read overwritten local config"),
        template_body
    );
}

/// `scripts/bootstrap_workspace.sh` fails cleanly before writing
/// `.cargo/config.local.toml` when the sibling `../ojas` checkout is missing.
#[test]
fn bootstrap_workspace_fails_when_sibling_ojas_is_missing() {
    let (_parent, dir) = nested_workspace_fixture("bootstrap-missing-ojas", false);
    let out = Command::new(dir.join("scripts/bootstrap_workspace.sh"))
        .current_dir(&dir)
        .output()
        .expect("run bootstrap_workspace.sh");
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    assert_eq!(
        out.status.code().unwrap_or(-1),
        1,
        "must fail when ../ojas is absent: {text}"
    );
    assert!(
        text.contains("sibling ojas checkout not found"),
        "must name missing sibling ojas: {text}"
    );
    assert!(
        !dir.join(".cargo/config.local.toml").exists(),
        "must not write .cargo/config.local.toml when sibling ojas is missing"
    );
}

/// When `cargo metadata` fails to resolve an `ojas-*` crate without a local
/// config, `check_siblings.sh` must point to the git patch table and
/// `./scripts/bootstrap_workspace.sh` (not `[patch.crates-io]`).
#[test]
fn missing_ojas_error_points_to_git_patch_and_bootstrap() {
    let (parent, dir) = nested_workspace_fixture("missing-ojas-guidance", false);
    let fake_cargo = "#!/usr/bin/env bash\n\
         echo 'error: no matching package named `ojas-core` found' >&2\n\
         exit 101\n";
    let bin_dir = install_fake_cargo(&parent, fake_cargo);

    let ran = run_with_path(&dir, &dir.join("scripts/check_siblings.sh"), &[], &bin_dir);
    assert_eq!(ran.code, 1, "must fail: {}", ran.text);
    assert!(
        ran.text.contains("[patch.\"https://github.com/bharathvbcr/ojas.git\"]"),
        "must name git patch table: {}",
        ran.text
    );
    assert!(
        ran.text.contains("./scripts/bootstrap_workspace.sh"),
        "must point to bootstrap_workspace.sh: {}",
        ran.text
    );
    assert!(
        !ran.text.contains("patch.crates-io"),
        "must not mention stale patch.crates-io: {}",
        ran.text
    );
}
