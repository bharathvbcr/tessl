#!/usr/bin/env python3
"""Synchronize and verify manifest- and source-generated doc sections in tessl.

Usage:
    python3 scripts/sync_docs.py          # regenerate marker blocks in place
    python3 scripts/sync_docs.py --check  # fail if any generated block or doc check drifts
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RETIRED_ABI13_PYTHON_SYMBOLS = (
    "train_step",
    "train_step_ragged",
    "train_forward",
    "train_backward",
    "train_discard",
    "adamw_init",
    "adamw_free",
    "adamw_step",
    "adamw_step_count",
    "adamw_state",
    "load_adamw_state",
    "grad_sq_norm",
    "chunk_gated_delta_rule",
    "patch_transformers_qwen3_5",
)

RETIRED_ABI13_QWEN35_DOC_PATTERNS = (
    r"`Qwen35Model::train_step`",
    r"`Qwen35Model::train_step_ragged_into`",
    r"`train_backward_into`",
    r"`Qwen35Grads`",
    r"`PendingStep`",
    r"`tessl_qwen35_train_step_ragged`",
)


def parse_gusset_pins() -> tuple[str, str]:
    go_mod = (ROOT / "go/go.mod").read_text(encoding="utf-8")
    m_go = re.search(
        r"^\s*(?:require\s+)?github\.com/bharathvbcr/gusset\s+(\S+)",
        go_mod,
        re.MULTILINE,
    )
    if not m_go:
        raise RuntimeError("Could not find github.com/bharathvbcr/gusset in go/go.mod")
    go_tag = m_go.group(1)

    cargo_toml = (ROOT / "go/engine/Cargo.toml").read_text(encoding="utf-8")
    m_cargo = re.search(
        r'^\s*gusset_core\s*=.*tag\s*=\s*"([^"]+)"',
        cargo_toml,
        re.MULTILINE,
    )
    if not m_cargo:
        raise RuntimeError("Could not find gusset_core tag pin in go/engine/Cargo.toml")
    cargo_tag = m_cargo.group(1)
    return cargo_tag, go_tag


def parse_capi_surface() -> tuple[int, list[str]]:
    capi_rs = (ROOT / "src/capi.rs").read_text(encoding="utf-8")
    m_ver = re.search(r"pub const TESSL_ABI_VERSION:\s*u32\s*=\s*(\d+);", capi_rs)
    if not m_ver:
        raise RuntimeError("Could not find TESSL_ABI_VERSION in src/capi.rs")
    abi_version = int(m_ver.group(1))
    exports = re.findall(
        r'pub (?:unsafe )?extern "C" fn (tessl_[a-zA-Z0-9_]+)\s*\(',
        capi_rs,
    )
    if not exports:
        raise RuntimeError("Could not find any exported tessl_* functions in src/capi.rs")
    return abi_version, exports


def render_gusset_go_readme(cargo_tag: str, go_tag: str) -> str:
    return (
        f"**Dependency, and its pin.** The binding adds one dependency, `gusset`, pinned\n"
        f"to release tag `{go_tag}`: `tag = \"{cargo_tag}\"` in `go/engine/Cargo.toml` and\n"
        f"`github.com/bharathvbcr/gusset {go_tag}` in `go/go.mod`, with no `replace`."
    )


def render_gusset_dev_guide(cargo_tag: str, go_tag: str) -> str:
    return (
        f"gusset, the in-process Go/Rust bridge, is not a path dependency of tessl. "
        f"The Go binding's engine crate pins release tag `{cargo_tag}` (`go/engine/Cargo.toml:24`) "
        f"and `go/go.mod` requires `github.com/bharathvbcr/gusset {go_tag}` from the module proxy "
        f"(no `replace`). A local checkout is needed only to build ojas itself (`AGENTS.md:16-20`). "
        f"sparsl, the sparse and scan compute extension, is a companion project and not a dependency "
        f"(`README.md`, \"Related Projects\")."
    )


def render_capi_surface(abi_version: int, exports: list[str]) -> str:
    lines = [
        f"## C ABI Surface (`TESSL_ABI_VERSION = {abi_version}`)",
        "",
        "Exported from [`src/capi.rs`](../src/capi.rs):",
        "",
    ]
    lines.extend(f"- `{name}`" for name in exports)
    return "\n".join(lines)


def replace_marker(text: str, marker: str, body: str, path: Path) -> str:
    begin = f"<!-- BEGIN GENERATED: {marker} -->"
    end = f"<!-- END GENERATED: {marker} -->"
    pattern = re.compile(
        re.escape(begin) + r"\n.*?\n" + re.escape(end),
        re.DOTALL,
    )
    if not pattern.search(text):
        raise RuntimeError(f"Missing marker {marker!r} in {path.relative_to(ROOT)}")
    replacement = f"{begin}\n{body}\n{end}"
    return pattern.sub(lambda _: replacement, text, count=1)


def check_python_readme_snippets(errors: list[str], abi_version: int) -> None:
    readme = ROOT / "python/README.md"
    text = readme.read_text(encoding="utf-8")

    # Verify Python __init__.py matches src/capi.rs ABI version.
    init_py = (ROOT / "python/tessl_torch/__init__.py").read_text(encoding="utf-8")
    m_py_abi = re.search(r"^_ABI_VERSION\s*=\s*(\d+)", init_py, re.MULTILINE)
    if not m_py_abi or int(m_py_abi.group(1)) != abi_version:
        errors.append(
            f"python/tessl_torch/__init__.py _ABI_VERSION does not match src/capi.rs ({abi_version})"
        )

    # Check every python code fence parses cleanly and contains no retired ABI 13 symbols.
    code_blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    if not code_blocks:
        errors.append("python/README.md contains no ```python code blocks")
    for idx, block in enumerate(code_blocks, start=1):
        try:
            ast.parse(block)
        except SyntaxError as exc:
            errors.append(f"python/README.md python snippet #{idx} syntax error: {exc}")
        for sym in RETIRED_ABI13_PYTHON_SYMBOLS:
            if re.search(rf"\b{re.escape(sym)}\b", block):
                errors.append(
                    f"python/README.md python snippet #{idx} references retired ABI 13 symbol `{sym}`"
                )


def check_qwen35_doc_no_retired_live_sections(errors: list[str]) -> None:
    path = ROOT / "docs/qwen35.md"
    text = path.read_text(encoding="utf-8")
    # Strip the top ABI 14 retirement banner (blockquote lines at top of file)
    # when checking for retired live-API references.
    body_lines = [line for line in text.splitlines() if not line.startswith("> ")]
    body = "\n".join(body_lines)
    for pat in RETIRED_ABI13_QWEN35_DOC_PATTERNS:
        if re.search(pat, body):
            errors.append(
                f"docs/qwen35.md still contains retired ABI 13 reference matching {pat}"
            )


def check_ojas_metal_readme_links(errors: list[str]) -> None:
    readme = ROOT / "ojas-metal/README.md"
    text = readme.read_text(encoding="utf-8")
    for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        rel = target.split("#", 1)[0]
        if not rel:
            continue
        resolved = (readme.parent / rel).resolve()
        if not resolved.exists():
            errors.append(f"ojas-metal/README.md has broken relative link: {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated doc sections and doc invariants without modifying files.",
    )
    args = parser.parse_args()

    cargo_tag, go_tag = parse_gusset_pins()
    abi_version, exports = parse_capi_surface()

    updates: list[tuple[Path, list[tuple[str, str]]]] = [
        (
            ROOT / "go/README.md",
            [("gusset-pin-go-readme", render_gusset_go_readme(cargo_tag, go_tag))],
        ),
        (
            ROOT / "docs/developer-guide.md",
            [("gusset-pin-dev-guide", render_gusset_dev_guide(cargo_tag, go_tag))],
        ),
        (
            ROOT / "python/README.md",
            [("capi-abi-surface", render_capi_surface(abi_version, exports))],
        ),
    ]

    errors: list[str] = []
    changed: list[str] = []

    for path, markers in updates:
        original = path.read_text(encoding="utf-8")
        updated = original
        for marker, body in markers:
            updated = replace_marker(updated, marker, body, path)
        if updated != original:
            rel = str(path.relative_to(ROOT))
            if args.check:
                errors.append(
                    f"{rel} is out of date with manifests/source; run `python3 scripts/sync_docs.py`"
                )
            else:
                path.write_text(updated, encoding="utf-8")
                changed.append(rel)

    if args.check:
        check_python_readme_snippets(errors, abi_version)
        check_qwen35_doc_no_retired_live_sections(errors)
        check_ojas_metal_readme_links(errors)

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if args.check:
        print("docs sync ok: gusset pins, C ABI 14 surface, Python snippets, and ojas-metal links verified")
    elif changed:
        print("updated: " + ", ".join(changed))
    else:
        print("docs already up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
