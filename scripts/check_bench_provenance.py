#!/usr/bin/env python3
"""Device-free benchmark provenance gate for tessl README.md.

Runs on hosted Linux/macOS CI without Metal hardware, PyTorch, or MLX.
Blocks unbacked, imported (PROVENANCE.md), retired, dirty-tree, noisy
(EXCEEDS 10%), or refused paired verdict citations in README.md.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

BEGIN_MARKER = "<!-- bench-provenance:begin -->"
END_MARKER = "<!-- bench-provenance:end -->"

RE_BENCH_REF = re.compile(
    r"bench/results/([A-Za-z0-9][A-Za-z0-9._-]*)(?:/([A-Za-z0-9._/-]+))?(?::([0-9,-]+))?"
)
RE_PROVENANCE_ITEM = re.compile(r"^\s*-\s*`([^`]+)`")
RE_DIRTY_FILES = re.compile(r"dirty files:\s*([0-9]+)", re.IGNORECASE)
RE_TMP_PATH = re.compile(r"""(?:^|[\s"'`(>])(/tmp/[A-Za-z0-9._/-]+)""")
RE_REFUSED_VERDICT = re.compile(
    r"""(?:no verdict|refused by bench_paired|"(?:verdict|status)"\s*:\s*"refused")""",
    re.IGNORECASE,
)
RE_GFLOPS_CLAIM = re.compile(r"\b[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?\s*GFLOP/s\b", re.IGNORECASE)

RETIRED_ARTIFACTS = {
    "qwen35_train_step_bf16_m5pro.txt",
}

RETRACTED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("retracted single-run 26,642 GFLOP/s peak", re.compile(r"26,642\s*GFLOP/s", re.IGNORECASE)),
    ("retracted +11% panel-swizzle gain", re.compile(r"\+11%")),
    ("retracted 0.60x panel-swizzle gain", re.compile(r"0\.60[×x]")),
    ("retracted 0.76x panel-swizzle gain", re.compile(r"0\.76[×x]")),
    ("retracted 2.44x bf16 train_step ratio", re.compile(r"2\.44[×x]")),
    ("retracted 1.6-2.4x fused epilogue claim", re.compile(r"1\.6[–-]2\.4[×x]")),
]


def load_imported_artifacts(results_dir: Path) -> set[str]:
    provenance = results_dir / "PROVENANCE.md"
    if not provenance.is_file():
        return set()
    imported: set[str] = set()
    for line in provenance.read_text(encoding="utf-8").splitlines():
        m = RE_PROVENANCE_ITEM.match(line)
        if m:
            name = m.group(1).strip()
            if name:
                imported.add(name)
    return imported


def check_readme_provenance(repo_root: Path) -> list[str]:
    readme = repo_root / "README.md"
    if not readme.is_file():
        return [f"README.md not found under {repo_root}"]

    results_dir = repo_root / "bench" / "results"
    imported = load_imported_artifacts(results_dir)
    lines = readme.read_text(encoding="utf-8").splitlines()

    errors: list[str] = []
    seen: set[str] = set()

    def add(msg: str) -> None:
        if msg not in seen:
            seen.add(msg)
            errors.append(msg)

    in_fence = False
    in_marked = False
    saw_begin = False
    saw_end = False
    marked_valid_artifacts = 0
    marked_gflops_lines: list[tuple[int, str]] = []

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue

        if BEGIN_MARKER in line:
            saw_begin = True
            in_marked = True
            continue
        if END_MARKER in line:
            saw_end = True
            in_marked = False
            continue

        if in_fence:
            continue

        for desc, pat in RETRACTED_PATTERNS:
            if pat.search(line):
                add(f"README.md:{idx}: contains {desc}")

        for tm in RE_TMP_PATH.finditer(line):
            add(f"README.md:{idx}: uncommitted /tmp/ path {tm.group(1)!r}")

        if in_marked and RE_GFLOPS_CLAIM.search(line):
            marked_gflops_lines.append((idx, stripped))

        for m in RE_BENCH_REF.finditer(line):
            raw_ref = m.group(0)
            first = m.group(1).rstrip("./")
            sub = (m.group(2) or "").rstrip("./")
            rel = f"{first}/{sub}" if sub else first

            if first in RETIRED_ARTIFACTS or rel in RETIRED_ARTIFACTS:
                add(f"README.md:{idx}: {raw_ref}: cites retired artifact")
                continue

            if first in imported or rel in imported:
                add(f"README.md:{idx}: {raw_ref}: listed as an imported artifact in PROVENANCE.md")
                continue

            target = results_dir / rel
            if not target.exists():
                add(f"README.md:{idx}: {raw_ref}: benchmark artifact does not exist")
                continue

            art_files: list[Path] = []
            if target.is_file():
                art_files.append(target)
            elif target.is_dir():
                for name in ("summary.md", "README.md"):
                    p = target / name
                    if p.is_file():
                        art_files.append(p)

            art_ok = True
            for art in art_files:
                art_lines = art.read_text(encoding="utf-8", errors="replace").splitlines()
                rel_art = art.relative_to(repo_root).as_posix()

                for al in art_lines:
                    dm = RE_DIRTY_FILES.search(al)
                    if dm and int(dm.group(1)) > 0:
                        add(f"README.md:{idx}: {raw_ref}: {rel_art} has dirty git tree (dirty files: {dm.group(1)})")
                        art_ok = False
                        break

                for al in art_lines:
                    tm = RE_TMP_PATH.search(al)
                    if tm:
                        add(f"README.md:{idx}: {raw_ref}: {rel_art} references uncommitted /tmp/ path {tm.group(1)!r}")
                        art_ok = False
                        break

                for al in art_lines:
                    if "EXCEEDS 10%" in al:
                        add(f"README.md:{idx}: {raw_ref}: {rel_art} contains \"EXCEEDS 10%\" drift warning")
                        art_ok = False
                        break

                for al in art_lines:
                    if RE_REFUSED_VERDICT.search(al):
                        add(f"README.md:{idx}: {raw_ref}: {rel_art} records a refused paired verdict")
                        art_ok = False
                        break

            if in_marked and art_ok and first != "PROVENANCE.md":
                marked_valid_artifacts += 1

    if not (saw_begin and saw_end):
        add(f"README.md: missing {BEGIN_MARKER} / {END_MARKER} section markers")

    if marked_gflops_lines and marked_valid_artifacts == 0:
        for ln, text in marked_gflops_lines:
            add(f"README.md:{ln}: GFLOP/s claim without a valid committed artifact in marked section: {text}")

    return errors


def main(argv: list[str]) -> int:
    root = Path(argv[1]).resolve() if len(argv) > 1 else Path(__file__).resolve().parent.parent
    errors = check_readme_provenance(root)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        return 1
    print("bench-provenance: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
