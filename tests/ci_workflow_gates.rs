//! Every workflow job that is not provably GitHub-hosted must carry the guard.
//!
//! A self-hosted runner executes whatever a pull request's workflow says. Each
//! job in `.github/workflows/*.yml|yaml` therefore has to be one of:
//!   * `runs-on` made only of explicit GitHub-hosted labels (`macos-*`,
//!     `ubuntu-*`, `windows-*`), or
//!   * guarded: its `if:` is exactly [`GUARD`] (whitespace-normalised, optionally
//!     wrapped in `${{ }}`).
//!
//! Anything else (custom labels, a group/labels map, a `${{ }}` expression, a
//! reusable-workflow `uses:` job, a missing `runs-on`) is not provably hosted and
//! fails closed without the guard. The guard is an accident filter, not a
//! security boundary: a fork's PR can edit the workflow file. The owner settings
//! named in ci.yml are the real controls. The parser is deliberately small and
//! std-only; what it cannot read it treats as not hosted.

use std::path::PathBuf;

/// The canonical `if:` expression for dedicated bare-metal jobs (`bench`), whitespace-normalised.
const GUARD: &str = "vars.HAS_METAL_RUNNER == 'true' && (github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository)";

/// The canonical `if:` expression for ephemeral cloud GPU jobs (`gpu`), whitespace-normalised.
const EPHEMERAL_GPU_GUARD: &str = "vars.EPHEMERAL_METAL_RUNNER_ENABLED == 'true' && ((github.event_name == 'push' && github.ref == 'refs/heads/main') || github.event_name == 'schedule' || github.event_name == 'workflow_dispatch' || (github.event_name == 'pull_request' && github.event.pull_request.head.repo.full_name == github.repository && contains(github.event.pull_request.labels.*.name, 'run-gpu')))";

/// Same-repository pull-request conjunction clause used by `if:` guards (e.g. teardown OIDC jobs).
const SAME_REPO_PR_CLAUSE: &str =
    "(github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository)";

const HOSTED_PREFIXES: &[&str] = &["macos-", "ubuntu-", "windows-"];

#[derive(Debug)]
struct Job {
    id: String,
    hosted: bool,
    guarded: bool,
    same_repo_pr_guarded: bool,
    has_environment: bool,
    has_id_token_write: bool,
}

fn indent(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

fn is_blank_or_comment(line: &str) -> bool {
    let t = line.trim();
    t.is_empty() || t.starts_with('#')
}

fn norm(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Drop a trailing ` # comment` that is outside quotes.
fn strip_comment(s: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut prev = ' ';
    for (i, c) in s.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None if c == '#' && prev.is_whitespace() => return &s[..i],
            None => {}
        }
        prev = c;
    }
    s
}

/// Split `key: value` at the key colon, unquoting the key. None if not a mapping line.
fn split_key(line: &str) -> Option<(String, String)> {
    let t = line.trim_start();
    if let Some(q) = t.chars().next().filter(|c| *c == '"' || *c == '\'') {
        let end = t[1..].find(q)? + 1;
        let rest = t[end + 1..].trim_start().strip_prefix(':')?;
        return Some((t[1..end].to_string(), rest.trim().to_string()));
    }
    let (k, v) = t.split_once(':')?;
    if k.contains(' ') || k.starts_with('-') {
        return None;
    }
    // `key:value` without a space is a plain scalar in YAML, not a mapping.
    if !v.is_empty() && !v.starts_with(' ') {
        return None;
    }
    Some((k.to_string(), v.trim().to_string()))
}

/// The value of a property whose key line is `lines[0]`: inline text plus every
/// following more-indented line. Block scalars (`|`, `>`) keep their content;
/// everything else drops comment-only lines and trailing comments.
fn value_of(lines: &[&str], key_indent: usize, inline: &str) -> String {
    let body: Vec<&str> = lines[1..]
        .iter()
        .take_while(|l| l.trim().is_empty() || indent(l) > key_indent)
        .copied()
        .collect();
    if inline.starts_with('|') || inline.starts_with('>') {
        return norm(&body.join(" "));
    }
    let mut parts = vec![strip_comment(inline).trim().to_string()];
    for l in body {
        if !is_blank_or_comment(l) {
            parts.push(strip_comment(l).trim().to_string());
        }
    }
    norm(&parts.join(" "))
}

fn runs_on_is_hosted(value: &str) -> bool {
    if value.is_empty() || value.contains("${{") {
        return false;
    }
    let cleaned: String = value
        .chars()
        .map(|c| {
            if matches!(c, '[' | ']' | ',' | '"' | '\'') {
                ' '
            } else {
                c
            }
        })
        .collect();
    let mut any = false;
    for tok in cleaned.split_whitespace() {
        if tok == "-" {
            continue;
        }
        let label_ok = HOSTED_PREFIXES.iter().any(|p| tok.starts_with(p))
            && tok
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_'));
        if !label_ok {
            return false;
        }
        any = true;
    }
    any
}

fn normalize_if_expr(value: &str) -> String {
    let v = value.trim();
    let v = v
        .strip_prefix('"')
        .and_then(|x| x.strip_suffix('"'))
        .unwrap_or(v)
        .trim();
    let v = match v.strip_prefix("${{").and_then(|x| x.strip_suffix("}}")) {
        Some(inner) => inner.trim(),
        None => v,
    };
    norm(v)
}

fn guard_matches(value: &str) -> bool {
    let normalized = normalize_if_expr(value);
    normalized == GUARD || normalized == EPHEMERAL_GPU_GUARD
}

/// Split an expression on top-level `&&` operators. Returns `None` if a top-level
/// `||` is present (which could bypass the conjunction).
fn top_level_and_terms(expr: &str) -> Option<Vec<&str>> {
    let bytes = expr.as_bytes();
    let mut terms = Vec::new();
    let mut start = 0;
    let mut depth: usize = 0;
    let mut quote: Option<u8> = None;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) if b == q => quote = None,
            Some(_) => {}
            None if b == b'\'' || b == b'"' => quote = Some(b),
            None if b == b'(' => depth += 1,
            None if b == b')' => depth = depth.saturating_sub(1),
            None if depth == 0 && i + 1 < bytes.len() && b == b'|' && bytes[i + 1] == b'|' => {
                return None;
            }
            None if depth == 0 && i + 1 < bytes.len() && b == b'&' && bytes[i + 1] == b'&' => {
                terms.push(expr[start..i].trim());
                i += 2;
                start = i;
                continue;
            }
            None => {}
        }
        i += 1;
    }
    terms.push(expr[start..].trim());
    Some(terms)
}

fn if_enforces_same_repo_pr(value: &str) -> bool {
    let normalized = normalize_if_expr(value);
    if normalized == GUARD || normalized == EPHEMERAL_GPU_GUARD {
        return true;
    }
    top_level_and_terms(&normalized).is_some_and(|terms| {
        terms.iter().any(|t| {
            *t == SAME_REPO_PR_CLAUSE
                || *t == "github.event.pull_request.head.repo.full_name == github.repository"
                || *t == "github.event_name != 'pull_request'"
        })
    })
}

fn environment_is_declared(lines: &[&str], env_indent: usize, inline: &str) -> bool {
    let clean = unquote(strip_comment(inline).trim());
    if !clean.is_empty() && !matches!(clean, "{}" | "null" | "~") {
        return true;
    }
    for l in &lines[1..] {
        if is_blank_or_comment(l) {
            continue;
        }
        if indent(l) <= env_indent {
            break;
        }
        if let Some((k, v)) = split_key(l) {
            if k == "name" {
                let name = unquote(strip_comment(&v).trim());
                if !name.is_empty() && !matches!(name, "null" | "~") {
                    return true;
                }
            }
        }
    }
    false
}

fn permissions_grants_id_token_write(lines: &[&str], perm_indent: usize, inline: &str) -> bool {
    let clean = unquote(strip_comment(inline).trim());
    if clean == "write-all" {
        return true;
    }
    if let Some(inner) = clean.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        for entry in inner.split(',') {
            if let Some((k, v)) = entry.split_once(':') {
                if unquote(k.trim()) == "id-token" && unquote(v.trim()) == "write" {
                    return true;
                }
            }
        }
        return false;
    }
    if !clean.is_empty() {
        return false;
    }
    for l in &lines[1..] {
        if is_blank_or_comment(l) {
            continue;
        }
        if indent(l) <= perm_indent {
            break;
        }
        if let Some((k, v)) = split_key(l) {
            if k == "id-token" && unquote(strip_comment(&v).trim()) == "write" {
                return true;
            }
        }
    }
    false
}

fn workflow_has_pull_request_trigger(text: &str) -> bool {
    let lines: Vec<&str> = text.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if is_blank_or_comment(line) || indent(line) != 0 {
            continue;
        }
        let Some((key, inline)) = split_key(line) else {
            continue;
        };
        if key != "on" {
            continue;
        }
        let clean = strip_comment(&inline).trim();
        if !clean.is_empty() {
            let cleaned: String = clean
                .chars()
                .map(|c| {
                    if matches!(c, '[' | ']' | ',' | '"' | '\'') {
                        ' '
                    } else {
                        c
                    }
                })
                .collect();
            return cleaned
                .split_whitespace()
                .any(|t| matches!(t, "pull_request" | "pull_request_target"));
        }
        let trigger_indent = lines[i + 1..]
            .iter()
            .take_while(|l| is_blank_or_comment(l) || indent(l) > 0)
            .find(|l| !is_blank_or_comment(l))
            .map(|l| indent(l));
        let Some(ti) = trigger_indent else {
            return false;
        };
        for next in &lines[i + 1..] {
            if is_blank_or_comment(next) {
                continue;
            }
            if indent(next) == 0 {
                break;
            }
            if indent(next) != ti {
                continue;
            }
            let trimmed = next[ti..].trim();
            if let Some(after_dash) = trimmed.strip_prefix('-') {
                let item = unquote(strip_comment(after_dash).trim());
                if matches!(item, "pull_request" | "pull_request_target") {
                    return true;
                }
            } else if let Some((tk, _)) = split_key(trimmed) {
                if matches!(tk.as_str(), "pull_request" | "pull_request_target") {
                    return true;
                }
            }
        }
        return false;
    }
    false
}

fn top_level_grants_id_token_write(text: &str) -> bool {
    let lines: Vec<&str> = text.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if is_blank_or_comment(line) || indent(line) != 0 {
            continue;
        }
        if let Some((key, inline)) = split_key(line) {
            if key == "permissions" {
                return permissions_grants_id_token_write(&lines[i..], 0, &inline);
            }
        }
    }
    false
}

fn parse_jobs(text: &str) -> Vec<Job> {
    let lines: Vec<&str> = text.lines().collect();
    let Some(start) = lines.iter().position(|l| {
        indent(l) == 0 && matches!(split_key(l), Some((k, v)) if k == "jobs" && strip_comment(&v).trim().is_empty())
    }) else {
        return Vec::new();
    };
    let section: Vec<&str> = lines[start + 1..]
        .iter()
        .take_while(|l| is_blank_or_comment(l) || indent(l) > 0)
        .copied()
        .collect();
    let Some(job_indent) = section.iter().find(|l| !is_blank_or_comment(l)).map(|l| indent(l)) else {
        return Vec::new();
    };
    let top_id_token_write = top_level_grants_id_token_write(text);
    let mut jobs = Vec::new();
    let mut i = 0;
    while i < section.len() {
        let l = section[i];
        let head = if !is_blank_or_comment(l) && indent(l) == job_indent {
            split_key(l).filter(|(_, v)| strip_comment(v).trim().is_empty())
        } else {
            None
        };
        let Some((id, _)) = head else {
            i += 1;
            continue;
        };
        let end = section[i + 1..]
            .iter()
            .position(|l| !is_blank_or_comment(l) && indent(l) <= job_indent)
            .map_or(section.len(), |n| i + 1 + n);
        jobs.push(analyse(&id, &section[i + 1..end], top_id_token_write));
        i = end;
    }
    jobs
}

fn is_pinned_ojas_reusable(uses_val: &str) -> bool {
    let v = strip_comment(uses_val).trim();
    let Some((path, sha)) = v.split_once('@') else {
        return false;
    };
    path.starts_with("bharathvbcr/ojas/.github/workflows/reusable-")
        && path.ends_with(".yml")
        && sha.len() == 40
        && sha.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f'))
}

fn with_runs_on_is_hosted(lines: &[&str], with_indent: usize) -> bool {
    for l in &lines[1..] {
        if is_blank_or_comment(l) {
            continue;
        }
        if indent(l) <= with_indent {
            break;
        }
        if let Some((k, v)) = split_key(l) {
            if k == "runs-on" {
                return runs_on_is_hosted(strip_comment(&v).trim());
            }
        }
    }
    false
}

fn analyse(id: &str, body: &[&str], top_id_token_write: bool) -> Job {
    let prop_indent = body.iter().find(|l| !is_blank_or_comment(l)).map(|l| indent(l));
    let (mut hosted, mut guarded, mut uses) = (false, false, false);
    let (mut pinned_reusable, mut with_hosted) = (false, false);
    let (mut same_repo_pr_guarded, mut has_environment) = (false, false);
    let mut job_id_token_write: Option<bool> = None;
    if let Some(pi) = prop_indent {
        for (n, l) in body.iter().enumerate() {
            if is_blank_or_comment(l) || indent(l) != pi {
                continue;
            }
            let Some((key, inline)) = split_key(l) else { continue };
            match key.as_str() {
                "runs-on" => hosted = runs_on_is_hosted(&value_of(&body[n..], pi, &inline)),
                "if" => {
                    let val = value_of(&body[n..], pi, &inline);
                    guarded = guard_matches(&val);
                    same_repo_pr_guarded = if_enforces_same_repo_pr(&val);
                }
                "environment" => has_environment = environment_is_declared(&body[n..], pi, &inline),
                "permissions" => {
                    job_id_token_write = Some(permissions_grants_id_token_write(&body[n..], pi, &inline));
                }
                "uses" => {
                    uses = true;
                    pinned_reusable = is_pinned_ojas_reusable(&inline);
                }
                "with" => with_hosted = with_runs_on_is_hosted(&body[n..], pi),
                _ => {}
            }
        }
    }
    Job {
        id: id.to_string(),
        hosted: if uses { pinned_reusable && with_hosted } else { hosted },
        guarded,
        same_repo_pr_guarded,
        has_environment,
        has_id_token_write: job_id_token_write.unwrap_or(top_id_token_write),
    }
}

/// Jobs that are neither provably hosted nor guarded.
fn violations(text: &str) -> Vec<String> {
    parse_jobs(text)
        .into_iter()
        .filter(|j| !j.hosted && !j.guarded)
        .map(|j| j.id)
        .collect()
}

/// Jobs on `pull_request`-triggered workflows that grant `id-token: write`
/// without either enforcing a same-repository PR guard or declaring a protected
/// `environment:`.
fn id_token_pr_violations(text: &str) -> Vec<String> {
    if !workflow_has_pull_request_trigger(text) {
        return Vec::new();
    }
    parse_jobs(text)
        .into_iter()
        .filter(|j| j.has_id_token_write && !j.same_repo_pr_guarded && !j.has_environment)
        .map(|j| j.id)
        .collect()
}

fn workflow_files() -> Vec<(String, String)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".github/workflows");
    let mut out: Vec<(String, String)> = std::fs::read_dir(&dir)
        .expect("read .github/workflows")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("yml" | "yaml")))
        .map(|p| {
            let text = std::fs::read_to_string(&p).expect("read workflow");
            (p.file_name().unwrap().to_string_lossy().into_owned(), text)
        })
        .collect();
    out.sort();
    out
}

#[test]
fn every_workflow_job_is_hosted_or_guarded() {
    let files = workflow_files();
    assert!(files.iter().any(|(n, _)| n == "ci.yml"), "ci.yml must be scanned");
    for (name, text) in &files {
        let v = violations(text);
        assert!(v.is_empty(), "{name}: jobs neither GitHub-hosted nor guarded: {v:?}");
    }
}

#[test]
fn the_real_ci_workflow_guards_gpu_and_bench_and_hosts_the_rest() {
    let files = workflow_files();
    let text = &files.iter().find(|(n, _)| n == "ci.yml").expect("ci.yml").1;
    let jobs = parse_jobs(text);
    for id in ["gpu", "bench"] {
        let j = jobs
            .iter()
            .find(|j| j.id == id)
            .unwrap_or_else(|| panic!("job {id} not parsed"));
        assert!(j.guarded && !j.hosted, "{j:?}");
    }
    for id in ["provision-metal-gpu", "teardown-metal-gpu"] {
        let j = jobs
            .iter()
            .find(|j| j.id == id)
            .unwrap_or_else(|| panic!("job {id} not parsed"));
        assert!(j.hosted && j.has_id_token_write && j.same_repo_pr_guarded, "{j:?}");
    }
    let provision = jobs
        .iter()
        .find(|j| j.id == "provision-metal-gpu")
        .expect("provision-metal-gpu");
    assert!(provision.guarded && provision.has_environment, "{provision:?}");
    let teardown = jobs
        .iter()
        .find(|j| j.id == "teardown-metal-gpu")
        .expect("teardown-metal-gpu");
    assert!(
        !teardown.has_environment,
        "teardown must not block cleanup on manual environment approval: {teardown:?}"
    );
    for id in ["fmt", "kernel-emulator", "check", "go", "msrv"] {
        let j = jobs
            .iter()
            .find(|j| j.id == id)
            .unwrap_or_else(|| panic!("job {id} not parsed"));
        assert!(j.hosted && !j.guarded, "{j:?}");
    }
}

fn wf(job: &str) -> String {
    format!("name: x\non: push\njobs:\n{job}")
}

const G: &str = GUARD;

#[test]
fn adversarial_variants_are_rejected() {
    let bad: Vec<(&str, String)> = vec![
        ("custom label", wf("  a:\n    runs-on: [self-hosted, macOS]\n")),
        ("inline custom label", wf("  a:\n    runs-on: my-box\n")),
        (
            "continuation-line label",
            wf("  a:\n    runs-on: [macos-26,\n      self-hosted]\n"),
        ),
        (
            "list on following lines",
            wf("  a:\n    runs-on:\n      - macos-26\n      - self-hosted\n"),
        ),
        (
            "group map",
            wf("  a:\n    runs-on:\n      group: metal\n      labels: macos-26\n"),
        ),
        ("matrix expression", wf("  a:\n    runs-on: ${{ matrix.os }}\n")),
        ("quoted key", wf("  a:\n    \"runs-on\": self-hosted\n")),
        ("quoted key and value", wf("  a:\n    'runs-on': 'self-hosted'\n")),
        (
            "4-space indent",
            "name: x\njobs:\n    a:\n        runs-on: self-hosted\n".to_string(),
        ),
        ("uses job", wf("  a:\n    uses: ./.github/workflows/gpu.yml\n")),
        (
            "uses job with hosted runs-on",
            wf("  a:\n    runs-on: macos-26\n    uses: o/r/.github/workflows/w.yml@v1\n"),
        ),
        ("missing runs-on", wf("  a:\n    steps: []\n")),
        (
            "true bypass",
            wf(&format!("  a:\n    if: true || {G}\n    runs-on: self-hosted\n")),
        ),
        (
            "bypass inside wrapper",
            wf(&format!(
                "  a:\n    if: ${{{{ true || {G} }}}}\n    runs-on: self-hosted\n"
            )),
        ),
        (
            "variable gate only",
            wf("  a:\n    if: ${{ vars.HAS_METAL_RUNNER == 'true' }}\n    runs-on: self-hosted\n"),
        ),
        (
            "guard in a comment",
            wf(&format!("  a:\n    # if: {G}\n    runs-on: self-hosted\n")),
        ),
        (
            "guard in a trailing comment",
            wf("  a:\n    if: true # vars.HAS_METAL_RUNNER == 'true'\n    runs-on: self-hosted\n"),
        ),
        (
            "guard in a step",
            wf(&format!(
                "  a:\n    runs-on: self-hosted\n    steps:\n      - if: {G}\n        run: x\n"
            )),
        ),
        (
            "hosted label with a self-hosted label",
            wf("  a:\n    runs-on: ubuntu-latest, self-hosted\n"),
        ),
        (
            "ephemeral gpu variable gate only",
            wf("  a:\n    if: ${{ vars.EPHEMERAL_METAL_RUNNER_ENABLED == 'true' }}\n    runs-on: self-hosted\n"),
        ),
        (
            "ephemeral gpu label-only pull_request guard without same-repo check",
            wf("  a:\n    if: ${{ vars.EPHEMERAL_METAL_RUNNER_ENABLED == 'true' && ((github.event_name == 'push' && github.ref == 'refs/heads/main') || github.event_name == 'schedule' || github.event_name == 'workflow_dispatch' || (github.event_name == 'pull_request' && contains(github.event.pull_request.labels.*.name, 'run-gpu'))) }}\n    runs-on: ${{ needs.provision-metal-gpu.outputs.runner_label }}\n"),
        ),
        ("lookalike prefix", wf("  a:\n    runs-on: macosx\n")),
    ];
    for (what, text) in &bad {
        assert_eq!(violations(text), ["a"], "{what} must be rejected");
    }
}

#[test]
fn correct_variants_pass() {
    let ok: Vec<(&str, String)> = vec![
        ("hosted macos", wf("  a:\n    runs-on: macos-26\n")),
        ("hosted flow list", wf("  a:\n    runs-on: [ubuntu-latest, \"windows-2022\"]\n")),
        ("hosted list lines", wf("  a:\n    runs-on:\n      - ubuntu-24.04\n")),
        (
            "hosted 4-space",
            "name: x\njobs:\n    a:\n        runs-on: ubuntu-latest\n".to_string(),
        ),
        ("guarded plain", wf(&format!("  a:\n    if: {G}\n    runs-on: self-hosted\n"))),
        (
            "guarded wrapper",
            wf(&format!("  a:\n    if: ${{{{ {G} }}}}\n    runs-on: [self-hosted]\n")),
        ),
        (
            "guarded wrapper with comment",
            wf(&format!("  a:\n    if: ${{{{ {G} }}}} # why\n    runs-on: [self-hosted]\n")),
        ),
        (
            "guarded folded >-",
            wf("  a:\n    if: >-\n      ${{ vars.HAS_METAL_RUNNER == 'true' &&\n      (github.event_name != 'pull_request' ||\n      github.event.pull_request.head.repo.full_name == github.repository) }}\n    runs-on: self-hosted\n"),
        ),
        (
            "guarded literal |",
            wf(&format!("  a:\n    if: |\n      {G}\n    runs-on: self-hosted\n")),
        ),
        (
            "ephemeral gpu guard",
            wf(&format!(
                "  a:\n    if: ${{{{ {EPHEMERAL_GPU_GUARD} }}}}\n    runs-on: ${{{{ needs.provision-metal-gpu.outputs.runner_label }}}}\n"
            )),
        ),
        (
            "guarded group map",
            wf(&format!("  a:\n    if: {G}\n    runs-on:\n      group: metal\n")),
        ),
    ];
    for (what, text) in &ok {
        assert!(violations(text).is_empty(), "{what} must pass: {:?}", violations(text));
    }
}

#[test]
fn every_job_is_found_across_a_file() {
    let text = wf("  a:\n    runs-on: macos-26\n  b:\n    runs-on: self-hosted\n  c:\n    runs-on: ubuntu-latest\n");
    assert_eq!(parse_jobs(&text).len(), 3);
    assert_eq!(violations(&text), ["b"]);
}

#[test]
fn a_second_workflow_file_is_checked_too() {
    let files = [
        ("ok.yml", wf("  a:\n    runs-on: macos-26\n")),
        ("bad.yaml", wf("  a:\n    runs-on: self-hosted\n")),
    ];
    let bad: Vec<&str> = files
        .iter()
        .filter(|(_, t)| !violations(t).is_empty())
        .map(|(n, _)| *n)
        .collect();
    assert_eq!(bad, ["bad.yaml"]);
    let real: Vec<String> = workflow_files().into_iter().map(|(n, _)| n).collect();
    assert!(real.len() >= 3, "every workflow file is scanned, saw {real:?}");
}

fn unquote(s: &str) -> &str {
    let s = s.trim();
    if s.len() >= 2 && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\''))) {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

fn is_block_scalar_header(inline: &str) -> bool {
    let v = strip_comment(inline).trim();
    v.starts_with('|') || v.starts_with('>')
}

/// Split either `key: val` or `- key: val`, returning `(key_indent, key, inline_val)`.
fn split_key_or_item(line: &str) -> Option<(usize, String, String)> {
    let base = indent(line);
    let trimmed = &line[base..];
    if let Some(after_dash) = trimmed.strip_prefix("- ") {
        let extra = after_dash.len() - after_dash.trim_start_matches(' ').len();
        let (k, v) = split_key(&after_dash[extra..])?;
        return Some((base + 2 + extra, k, v));
    }
    let (k, v) = split_key(trimmed)?;
    Some((base, k, v))
}

fn is_full_lower_hex_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Non-local `uses:` entries (step-level or job-level) not pinned to a 40-char
/// lowercase hex commit SHA.
fn unpinned_uses_violations(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut block_indent: Option<usize> = None;

    for (idx, line) in text.lines().enumerate() {
        let lineno = idx + 1;
        if let Some(bi) = block_indent {
            if line.trim().is_empty() || indent(line) > bi {
                continue;
            }
            block_indent = None;
        }
        if is_blank_or_comment(line) {
            continue;
        }
        let Some((_, key, inline)) = split_key_or_item(line) else {
            continue;
        };
        if is_block_scalar_header(&inline) {
            block_indent = Some(indent(line));
            continue;
        }
        if key == "uses" {
            let raw = unquote(strip_comment(&inline).trim());
            if raw.starts_with("./") {
                continue;
            }
            let pinned = raw
                .rsplit_once('@')
                .is_some_and(|(target, rev)| !target.is_empty() && is_full_lower_hex_sha(rev));
            if !pinned {
                out.push(format!("line {lineno}: unpinned uses '{raw}'"));
            }
        }
    }
    out
}

/// `actions/checkout` steps that do not explicitly set `persist-credentials: false`.
fn checkout_persist_credentials_violations(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut block_indent: Option<usize> = None;
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];
        if let Some(bi) = block_indent {
            if line.trim().is_empty() || indent(line) > bi {
                i += 1;
                continue;
            }
            block_indent = None;
        }
        if is_blank_or_comment(line) {
            i += 1;
            continue;
        }
        let Some((key_indent, key, inline)) = split_key_or_item(line) else {
            i += 1;
            continue;
        };
        if is_block_scalar_header(&inline) {
            block_indent = Some(indent(line));
            i += 1;
            continue;
        }
        if key == "steps" && strip_comment(&inline).trim().is_empty() {
            let section_start = i + 1;
            let section_end = lines[section_start..]
                .iter()
                .position(|l| !is_blank_or_comment(l) && indent(l) <= key_indent)
                .map_or(lines.len(), |n| section_start + n);
            check_steps_slice(&lines[section_start..section_end], section_start, &mut out);
            i = section_end;
            continue;
        }
        i += 1;
    }
    out
}

fn check_steps_slice(section: &[&str], base_line_idx: usize, out: &mut Vec<String>) {
    let Some(item_indent) = section.iter().find(|l| !is_blank_or_comment(l)).map(|l| indent(l)) else {
        return;
    };

    let mut i = 0;
    while i < section.len() {
        let l = section[i];
        if is_blank_or_comment(l) || indent(l) != item_indent || !l[item_indent..].starts_with('-') {
            i += 1;
            continue;
        }
        let end = section[i + 1..]
            .iter()
            .position(|next| !is_blank_or_comment(next) && indent(next) <= item_indent)
            .map_or(section.len(), |n| i + 1 + n);
        check_single_step(&section[i..end], item_indent, base_line_idx + i, out);
        i = end;
    }
}

fn check_single_step(step: &[&str], item_indent: usize, start_line_idx: usize, out: &mut Vec<String>) {
    let mut checkout_lineno: Option<usize> = None;
    let mut has_persist_false = false;
    let mut block_indent: Option<usize> = None;
    let mut i = 0;

    while i < step.len() {
        let line = step[i];
        if let Some(bi) = block_indent {
            if line.trim().is_empty() || indent(line) > bi {
                i += 1;
                continue;
            }
            block_indent = None;
        }
        if is_blank_or_comment(line) {
            i += 1;
            continue;
        }
        let is_first_item_line = i == 0 && indent(line) == item_indent;
        let Some((key_indent, key, inline)) = split_key_or_item(line) else {
            i += 1;
            continue;
        };
        if !is_first_item_line && indent(line) <= item_indent {
            i += 1;
            continue;
        }
        if is_block_scalar_header(&inline) {
            block_indent = Some(indent(line));
            i += 1;
            continue;
        }
        if key == "uses" {
            let raw = unquote(strip_comment(&inline).trim());
            let target = raw.split('@').next().unwrap_or(raw);
            if target.eq_ignore_ascii_case("actions/checkout") {
                checkout_lineno = Some(start_line_idx + i + 1);
            }
        } else if key == "with" && strip_comment(&inline).trim().is_empty() {
            let with_start = i + 1;
            let with_end = step[with_start..]
                .iter()
                .position(|next| !is_blank_or_comment(next) && indent(next) <= key_indent)
                .map_or(step.len(), |n| with_start + n);
            let mut with_block_indent: Option<usize> = None;
            for wl in &step[with_start..with_end] {
                if let Some(bi) = with_block_indent {
                    if wl.trim().is_empty() || indent(wl) > bi {
                        continue;
                    }
                    with_block_indent = None;
                }
                if is_blank_or_comment(wl) {
                    continue;
                }
                if let Some((wk, wv)) = split_key(wl) {
                    if is_block_scalar_header(&wv) {
                        with_block_indent = Some(indent(wl));
                        continue;
                    }
                    if wk == "persist-credentials" && unquote(strip_comment(&wv).trim()) == "false" {
                        has_persist_false = true;
                    }
                }
            }
            i = with_end;
            continue;
        }
        i += 1;
    }

    if let Some(lineno) = checkout_lineno {
        if !has_persist_false {
            out.push(format!(
                "line {lineno}: actions/checkout missing persist-credentials: false"
            ));
        }
    }
}

/// Parses an explicit top-level `permissions:` declaration. Returns `None` if
/// absent, empty, malformed, or overly broad (`write-all`).
fn top_level_permissions(text: &str) -> Option<Vec<(String, String)>> {
    let lines: Vec<&str> = text.lines().collect();
    let mut block_indent: Option<usize> = None;

    for (i, line) in lines.iter().enumerate() {
        if let Some(bi) = block_indent {
            if line.trim().is_empty() || indent(line) > bi {
                continue;
            }
            block_indent = None;
        }
        if is_blank_or_comment(line) {
            continue;
        }
        if indent(line) != 0 {
            continue;
        }
        let Some((key, inline)) = split_key(line) else {
            continue;
        };
        if is_block_scalar_header(&inline) {
            block_indent = Some(0);
            continue;
        }
        if key != "permissions" {
            continue;
        }
        let clean = strip_comment(&inline).trim();
        if clean == "{}" {
            return Some(Vec::new());
        }
        if clean == "read-all" {
            return Some(vec![("*".to_string(), "read".to_string())]);
        }
        if !clean.is_empty() {
            return None;
        }
        let mut entries = Vec::new();
        for next in &lines[i + 1..] {
            if is_blank_or_comment(next) {
                continue;
            }
            if indent(next) == 0 {
                break;
            }
            let (scope, val) = split_key(next)?;
            let access = unquote(strip_comment(&val).trim());
            if access.is_empty() || access == "write-all" {
                return None;
            }
            entries.push((scope, access.to_string()));
        }
        return if entries.is_empty() { None } else { Some(entries) };
    }
    None
}

fn permissions_violations(text: &str) -> Vec<String> {
    if top_level_permissions(text).is_none() {
        vec!["missing or invalid top-level permissions:".to_string()]
    } else {
        Vec::new()
    }
}

#[test]
fn every_workflow_pins_actions_to_full_commit_sha() {
    let files = workflow_files();
    assert!(files.iter().any(|(n, _)| n == "ci.yml"), "ci.yml must be scanned");
    for (name, text) in &files {
        let v = unpinned_uses_violations(text);
        assert!(v.is_empty(), "{name}: unpinned action references: {v:?}");
    }
}

#[test]
fn every_workflow_checkout_disables_persist_credentials() {
    let files = workflow_files();
    assert!(files.iter().any(|(n, _)| n == "ci.yml"), "ci.yml must be scanned");
    for (name, text) in &files {
        let v = checkout_persist_credentials_violations(text);
        assert!(
            v.is_empty(),
            "{name}: actions/checkout without persist-credentials: false: {v:?}"
        );
    }
}

#[test]
fn every_workflow_declares_top_level_permissions() {
    let files = workflow_files();
    assert!(files.iter().any(|(n, _)| n == "ci.yml"), "ci.yml must be scanned");
    for (name, text) in &files {
        let v = permissions_violations(text);
        assert!(v.is_empty(), "{name}: {v:?}");
        if name == "ci.yml" || name == "metal-compile.yml" {
            let perms = top_level_permissions(text).expect("permissions parsed");
            assert_eq!(
                perms,
                vec![("contents".to_string(), "read".to_string())],
                "{name}: expected minimal contents: read permissions"
            );
        }
    }
}

#[test]
fn planted_unpinned_actions_are_rejected() {
    const SHA: &str = "11d5960a326750d5838078e36cf38b85af677262";
    let bad = [
        (
            "mutable major tag",
            "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@v4\n",
        ),
        (
            "mutable branch ref",
            "jobs:\n  a:\n    steps:\n      - uses: dtolnay/rust-toolchain@stable\n",
        ),
        (
            "short sha",
            "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@11d5960a\n",
        ),
        (
            "uppercase hex sha",
            "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@11D5960A326750D5838078E36CF38B85AF677262\n",
        ),
        (
            "missing ref",
            "jobs:\n  a:\n    steps:\n      - uses: actions/checkout\n",
        ),
        (
            "named step mutable tag",
            "jobs:\n  a:\n    steps:\n      - name: Py\n        uses: actions/setup-python@v5\n",
        ),
        (
            "reusable workflow tag",
            "jobs:\n  a:\n    uses: owner/repo/.github/workflows/ci.yml@main\n",
        ),
        (
            "quoted mutable tag",
            "jobs:\n  a:\n    steps:\n      - \"uses\": 'actions/checkout@v4'\n",
        ),
    ];
    for (what, text) in bad {
        assert!(!unpinned_uses_violations(text).is_empty(), "{what} must be rejected");
    }

    let ok = format!(
        "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@{SHA} # v4.4.0\n      - uses: ./local-action\n      - run: |\n          echo \"uses: actions/checkout@v4\"\n"
    );
    assert!(
        unpinned_uses_violations(&ok).is_empty(),
        "valid pinned SHA, local action, and run block text must pass: {:?}",
        unpinned_uses_violations(&ok)
    );
}

#[test]
fn planted_checkout_without_persist_credentials_false_is_rejected() {
    const SHA: &str = "11d5960a326750d5838078e36cf38b85af677262";
    let bad = [
        (
            "no with block",
            format!("jobs:\n  a:\n    steps:\n      - uses: actions/checkout@{SHA}\n"),
        ),
        (
            "with block missing persist-credentials",
            format!(
                "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@{SHA}\n        with:\n          path: repo\n"
            ),
        ),
        (
            "persist-credentials true",
            format!(
                "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@{SHA}\n        with:\n          persist-credentials: true\n"
            ),
        ),
        (
            "commented out persist-credentials",
            format!(
                "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@{SHA}\n        with:\n          # persist-credentials: false\n          path: repo\n"
            ),
        ),
        (
            "named step missing persist-credentials",
            format!(
                "jobs:\n  a:\n    steps:\n      - name: Checkout\n        uses: actions/checkout@{SHA}\n        with:\n          path: repo\n"
            ),
        ),
    ];
    for (what, text) in &bad {
        assert!(
            !checkout_persist_credentials_violations(text).is_empty(),
            "{what} must be rejected"
        );
    }

    let ok = format!(
        "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@{SHA} # v4.4.0\n        with:\n          path: repo\n          persist-credentials: false\n      - name: Checkout sibling\n        uses: actions/checkout@{SHA} # v4.4.0\n        with:\n          persist-credentials: false\n"
    );
    assert!(
        checkout_persist_credentials_violations(&ok).is_empty(),
        "valid checkouts must pass: {:?}",
        checkout_persist_credentials_violations(&ok)
    );
}

#[test]
fn every_pull_request_id_token_job_is_same_repo_guarded_or_environment_gated() {
    let files = workflow_files();
    assert!(files.iter().any(|(n, _)| n == "ci.yml"), "ci.yml must be scanned");
    for (name, text) in &files {
        let v = id_token_pr_violations(text);
        assert!(
            v.is_empty(),
            "{name}: pull_request workflow jobs granting id-token: write without same-repo guard or environment: {v:?}"
        );
    }
}

#[test]
fn planted_unprotected_id_token_pr_jobs_are_rejected() {
    let bad = [
        (
            "pr workflow id-token write without guard or environment",
            "name: x\non:\n  pull_request:\n    types: [opened, synchronize]\njobs:\n  a:\n    runs-on: ubuntu-latest\n    permissions:\n      contents: read\n      id-token: write\n",
        ),
        (
            "pr workflow id-token write with label-only guard",
            "name: x\non: [push, pull_request]\njobs:\n  a:\n    if: ${{ vars.EPHEMERAL_METAL_RUNNER_ENABLED == 'true' && (github.event_name == 'pull_request' && contains(github.event.pull_request.labels.*.name, 'run-gpu')) }}\n    runs-on: ubuntu-latest\n    permissions:\n      id-token: write\n",
        ),
        (
            "pr workflow id-token write with top-level or bypass",
            "name: x\non: pull_request\njobs:\n  a:\n    if: ${{ true || (github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository) }}\n    runs-on: ubuntu-latest\n    permissions:\n      id-token: write\n",
        ),
        (
            "pr workflow id-token write with empty environment",
            "name: x\non:\n  pull_request:\njobs:\n  a:\n    environment:\n    runs-on: ubuntu-latest\n    permissions:\n      id-token: write\n",
        ),
        (
            "pr workflow inherited top-level id-token write",
            "name: x\non:\n  pull_request:\npermissions:\n  id-token: write\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        ),
    ];
    for (what, text) in bad {
        assert_eq!(id_token_pr_violations(text), ["a"], "{what} must be rejected");
    }

    let ok = [
        (
            "pr workflow id-token write with scalar environment",
            "name: x\non:\n  pull_request:\njobs:\n  a:\n    environment: gpu-runners\n    runs-on: ubuntu-latest\n    permissions:\n      id-token: write\n",
        ),
        (
            "pr workflow id-token write with mapping environment",
            "name: x\non:\n  pull_request:\njobs:\n  a:\n    environment:\n      name: gpu-runners\n    runs-on: ubuntu-latest\n    permissions:\n      id-token: write\n",
        ),
        (
            "pr workflow id-token write with same-repo teardown guard",
            "name: x\non:\n  pull_request:\njobs:\n  a:\n    if: ${{ always() && needs.provision.outputs.instance_id != '' && (github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository) }}\n    runs-on: ubuntu-latest\n    permissions:\n      id-token: write\n",
        ),
        (
            "push-only workflow id-token write",
            "name: x\non:\n  push:\n    branches: [main]\njobs:\n  a:\n    runs-on: ubuntu-latest\n    permissions:\n      id-token: write\n",
        ),
    ];
    for (what, text) in ok {
        assert!(
            id_token_pr_violations(text).is_empty(),
            "{what} must pass: {:?}",
            id_token_pr_violations(text)
        );
    }
}

#[test]
fn planted_missing_or_empty_permissions_is_rejected() {
    let bad = [
        (
            "missing permissions",
            "name: x\non: push\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        ),
        (
            "commented permissions",
            "name: x\non: push\n# permissions:\n#   contents: read\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        ),
        (
            "empty permissions block",
            "name: x\non: push\npermissions:\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        ),
        (
            "write-all permissions",
            "name: x\non: push\npermissions: write-all\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        ),
        (
            "job-only permissions without top-level",
            "name: x\non: push\njobs:\n  a:\n    permissions:\n      contents: read\n    runs-on: ubuntu-latest\n",
        ),
    ];
    for (what, text) in bad {
        assert!(!permissions_violations(text).is_empty(), "{what} must be rejected");
    }

    for (what, text) in [
        (
            "contents read",
            "name: x\non: push\npermissions:\n  contents: read\njobs: {}\n",
        ),
        ("empty flow map", "name: x\non: push\npermissions: {}\njobs: {}\n"),
    ] {
        assert!(
            permissions_violations(text).is_empty(),
            "{what} must pass: {:?}",
            permissions_violations(text)
        );
    }
}

#[test]
fn release_workflows_share_lockfile_sync_script() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    assert!(
        manifest.join("scripts/sync_release_lockfiles.sh").is_file(),
        "scripts/sync_release_lockfiles.sh must exist"
    );
    let files = workflow_files();
    let release = files
        .iter()
        .find(|(n, _)| n == "release.yml")
        .map(|(_, t)| t.as_str())
        .expect("release.yml must exist");
    let release_please = files
        .iter()
        .find(|(n, _)| n == "release-please.yml")
        .map(|(_, t)| t.as_str())
        .expect("release-please.yml must exist");

    assert!(
        release.contains("./scripts/sync_release_lockfiles.sh"),
        "release.yml advance-dev must invoke ./scripts/sync_release_lockfiles.sh"
    );
    assert!(
        !release.contains("for lock_path in"),
        "release.yml must not keep an inline Python lockfile rewrite loop"
    );
    assert!(
        release_please.contains("./scripts/sync_release_lockfiles.sh"),
        "release-please.yml must invoke ./scripts/sync_release_lockfiles.sh"
    );
}

#[test]
fn release_workflow_guards_dry_run_changelog_staging() {
    let files = workflow_files();
    let release = files
        .iter()
        .find(|(n, _)| n == "release.yml")
        .map(|(_, t)| t.as_str())
        .expect("release.yml must exist");

    assert!(
        release.contains("changelog-section --dry-run CHANGELOG.md \"$VERSION\""),
        "release.yml must use changelog-section --dry-run for dry-run staging"
    );
    assert!(
        release.contains("release-notes-dry-run.md"),
        "release.yml must separate dry-run preview notes from release-notes.md"
    );
    assert!(
        release.contains("changelog-section CHANGELOG.md \"$VERSION\" > \"${STAGE_DIR}/release-notes.md\""),
        "release.yml must keep strict changelog-section extraction for real releases"
    );
}
