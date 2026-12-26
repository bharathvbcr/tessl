#!/usr/bin/env python3
"""Device-free CI provenance checker for README.md and architecture benchmark docs.

Validates that:
1. No retired or imported (bench/results/PROVENANCE.md) benchmark artifact is
   cited in README.md or scanned architecture docs (e.g.
   docs/apple-silicon/fusion_and_placement.md).
2. Marked performance sections (<!-- bench-provenance:begin --> ...
   <!-- bench-provenance:end -->) exist and are balanced in README.md.
3. Every cited bench/results/ artifact inside scanned sections exists, is not
   listed as imported in bench/results/PROVENANCE.md, and (unless it is the
   PROVENANCE.md index or an explicit refusal verdict log) is backed by a
   passing bench_paired --evidence JSON artifact with valid provenance,
   methodology, even rounds >= 4, and ratio spreads <= 1.25x.
4. No scanned doc applies [V] verification tags or cites external sibling-repo
   paths (../, SpikeTrack/, gemma-metal/) to back performance claims.
5. No scanned table row or prose paragraph publishes quantitative throughput
   (GFLOP/s), speedup, or bandwidth claims without citing a passing committed
   --evidence JSON artifact.

Runs on hosted Linux and macOS CI runners using Python 3 stdlib only (no GPU,
no PyTorch, no MLX).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

MAX_SPREAD_BOUND = 1.25
BEGIN_MARKER = "<!-- bench-provenance:begin -->"
END_MARKER = "<!-- bench-provenance:end -->"

RETIRED_ARTIFACTS = {
    "qwen35_train_step_bf16_m5pro.txt",
}

ALLOWED_INDEX_FILES = {
    "PROVENANCE.md",
}

DEFAULT_EXTRA_DOCS = (
    "docs/apple-silicon/fusion_and_placement.md",
)

RESULT_PATH_RE = re.compile(r"bench/results/([A-Za-z0-9_./-]+)")
SIBLING_REPO_PATH_RE = re.compile(
    r"(?:^|[\s\"'`(>./])((?:SpikeTrack|gemma-metal)/[A-Za-z0-9._/-]*)"
)
PARENT_PATH_RE = re.compile(r"(?:^|[\s\"'`(>/])(\.\./[A-Za-z0-9._/-]*)")
VERIFIED_TAG_RE = re.compile(r"\[V(?:\b[^\]]*)?\]")
IMPORTED_ITEM_RE = re.compile(r"^\s*-\s*`([^`]+)`\s*$")
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

GFLOPS_CLAIM_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s*GFLOP/s\b", re.IGNORECASE)
BANDWIDTH_CLAIM_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*%\s+of\s+(?:the\s+)?(?:\d[\d,.-]*\s*GB/s\s+)?(?:read\s+|memory\s+)?(?:bandwidth|ceiling)"
    r"|\b\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*GB/s\b)",
    re.IGNORECASE,
)
SPEEDUP_ROW_RE = re.compile(r"(?:\b\d+(?:\.\d+)?\s*[×x]\b|\+\d+(?:\.\d+)?%)")
SPEEDUP_PROSE_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*[×x]\s+(?:faster|slower|of\s+(?:tessl|the\s+fp\d+|the\s+exact)|the\s+frame|speedup)\b"
    r"|\b(?:frame|necks?|trunk|seghead|head)\s+\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*[×x]\b)",
    re.IGNORECASE,
)


def parse_imported_results(provenance_path: Path) -> set[str]:
    """Parse bench/results/PROVENANCE.md and return the imported filenames."""
    if not provenance_path.is_file():
        raise ValueError(f"missing provenance index: {provenance_path}")
    imported: set[str] = set()
    for line in provenance_path.read_text(encoding="utf-8").splitlines():
        m = IMPORTED_ITEM_RE.match(line)
        if m:
            imported.add(m.group(1).strip())
    if not imported:
        raise ValueError(
            f"parsed 0 imported artifacts from {provenance_path}; refusing to pass open"
        )
    return imported


def extract_marked_sections(readme_text: str) -> tuple[list[str], list[str]]:
    """Extract all <!-- bench-provenance:begin --> ... <!-- bench-provenance:end --> blocks."""
    errors: list[str] = []
    sections: list[str] = []
    pos = 0
    while True:
        start = readme_text.find(BEGIN_MARKER, pos)
        if start == -1:
            if readme_text.find(END_MARKER, pos) != -1:
                errors.append(
                    f"README.md has unmatched {END_MARKER} without {BEGIN_MARKER}"
                )
            break
        end = readme_text.find(END_MARKER, start + len(BEGIN_MARKER))
        if end == -1:
            errors.append(
                f"README.md has unclosed {BEGIN_MARKER} without matching {END_MARKER}"
            )
            break
        nested = readme_text.find(BEGIN_MARKER, start + len(BEGIN_MARKER), end)
        if nested != -1:
            errors.append(f"README.md has nested {BEGIN_MARKER} markers")
            break
        sections.append(readme_text[start + len(BEGIN_MARKER) : end])
        pos = end + len(END_MARKER)

    if not sections and not errors:
        errors.append(
            f"README.md contains no marked performance section ({BEGIN_MARKER} ... {END_MARKER})"
        )
    return sections, errors


def _is_finite_pos(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0.0


def _check_ratio_interval(
    lo: Any, hi: Any, spread_limit: float, label: str, errors: list[str]
) -> None:
    if not (_is_finite_pos(lo) and _is_finite_pos(hi)):
        errors.append(f"{label}: non-positive or non-finite ratio bounds (lo={lo!r}, hi={hi!r})")
        return
    if hi < lo:
        errors.append(f"{label}: inverted ratio bounds (lo={lo}, hi={hi})")
        return
    ratio_spread = hi / lo
    if ratio_spread > spread_limit + 1e-9 or ratio_spread > MAX_SPREAD_BOUND + 1e-9:
        errors.append(
            f"{label}: observed ratio spread {ratio_spread:.4f}x exceeds bound "
            f"(limit={min(spread_limit, MAX_SPREAD_BOUND):.2f}x, lo={lo}, hi={hi})"
        )


def validate_evidence_json(
    json_path: Path, imported_names: set[str], rel_label: str
) -> list[str]:
    """Validate a committed bench_paired --evidence (or derived summary) JSON artifact."""
    errors: list[str] = []
    if json_path.name in imported_names:
        errors.append(
            f"{rel_label}: listed as an unverified imported artifact in bench/results/PROVENANCE.md"
        )
        return errors
    if not json_path.is_file():
        errors.append(f"{rel_label}: JSON evidence file does not exist")
        return errors

    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"{rel_label}: invalid JSON ({exc})")
        return errors

    if not isinstance(data, dict):
        errors.append(f"{rel_label}: top-level JSON must be an object")
        return errors

    # 1. Rounds check (even, >= 4)
    rounds = data.get("rounds")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 4 or rounds % 2 != 0:
        errors.append(
            f"{rel_label}: missing or invalid 'rounds' (expected even integer >= 4, got {rounds!r})"
        )

    # 2. Hard max_ratio_spread bound (<= 1.25)
    max_spread = data.get("max_ratio_spread")
    if not _is_finite_pos(max_spread) or max_spread < 1.0 or max_spread > MAX_SPREAD_BOUND + 1e-9:
        errors.append(
            f"{rel_label}: 'max_ratio_spread' must be in [1.0, {MAX_SPREAD_BOUND}], got {max_spread!r}"
        )
        effective_limit = MAX_SPREAD_BOUND
    else:
        effective_limit = min(float(max_spread), MAX_SPREAD_BOUND)

    # 3. Methodology block (required by bench_paired --evidence)
    methodology = data.get("methodology")
    if not isinstance(methodology, dict) or not methodology.get("drift_gate"):
        errors.append(
            f"{rel_label}: missing bench_paired --evidence 'methodology.drift_gate'"
        )

    # 4. Provenance block (required by bench_paired --evidence)
    prov = data.get("provenance")
    if not isinstance(prov, dict):
        errors.append(f"{rel_label}: missing bench_paired --evidence 'provenance' object")
    else:
        git_info = prov.get("git")
        if not isinstance(git_info, dict) or not (
            isinstance(git_info.get("revision"), str) and git_info["revision"].strip()
        ):
            errors.append(f"{rel_label}: provenance.git.revision is missing or empty")

        inputs = prov.get("inputs")
        if not isinstance(inputs, dict) or not inputs:
            errors.append(f"{rel_label}: provenance.inputs must be a non-empty object")
        else:
            has_sha = any(
                isinstance(entry, dict)
                and isinstance(entry.get("sha256"), str)
                and HEX64_RE.match(entry["sha256"])
                for entry in inputs.values()
            )
            if not has_sha:
                errors.append(
                    f"{rel_label}: provenance.inputs must contain at least one sha256 input digest"
                )

        if not (isinstance(prov.get("device"), dict) or isinstance(prov.get("host"), dict)):
            errors.append(f"{rel_label}: provenance must record 'device' or 'host' metadata")

        if not (
            isinstance(prov.get("finished_at_utc"), str)
            and prov["finished_at_utc"].strip()
        ):
            errors.append(f"{rel_label}: provenance.finished_at_utc is missing or empty")

    # 5. Validate observed ratio spreads across artifact schemas
    kind = data.get("kind")

    if kind == "gemm_peaks_summary":
        if data.get("parity_verified") is not True:
            errors.append(f"{rel_label}: gemm_peaks_summary must set parity_verified=true")
        matched = data.get("precision_matched_peaks")
        trading = data.get("accuracy_trading_peaks")
        if not isinstance(matched, dict) or not isinstance(trading, dict):
            errors.append(
                f"{rel_label}: gemm_peaks_summary must separate precision_matched_peaks and accuracy_trading_peaks"
            )
        else:
            for k in matched:
                if "tf32" in k.lower():
                    errors.append(
                        f"{rel_label}: tf32-relaxed key {k!r} must not appear in precision_matched_peaks"
                    )
            for group_name, group in (
                ("precision_matched_peaks", matched),
                ("accuracy_trading_peaks", trading),
            ):
                for key, entry in group.items():
                    if not isinstance(entry, dict):
                        errors.append(f"{rel_label}: {group_name}.{key} must be an object")
                        continue
                    sp = entry.get("ratio_spread_max")
                    if not _is_finite_pos(sp) or sp > effective_limit + 1e-9:
                        errors.append(
                            f"{rel_label}: {group_name}.{key}.ratio_spread_max={sp!r} exceeds {effective_limit:.2f}x"
                        )
        return errors

    if kind == "panel_walk_paired":
        if data.get("parity_bit_exact") is not True:
            errors.append(f"{rel_label}: panel_walk_paired must set parity_bit_exact=true")
        shapes = data.get("shapes")
        if not isinstance(shapes, list) or not shapes:
            errors.append(f"{rel_label}: panel_walk_paired must contain non-empty 'shapes'")
        else:
            for item in shapes:
                if not isinstance(item, dict):
                    continue
                sname = item.get("label", "<unknown>")
                if item.get("self_spread_exceeds_10pct") is True:
                    errors.append(f"{rel_label}: shape {sname} flagged EXCEEDS 10%")
                if item.get("production_err") != 0.0:
                    errors.append(
                        f"{rel_label}: shape {sname} production_err={item.get('production_err')!r} != 0"
                    )
                for var in item.get("variants", []):
                    vname = var.get("kernel", "<variant>")
                    if var.get("err") != 0.0:
                        errors.append(
                            f"{rel_label}: {sname}/{vname} err={var.get('err')!r} != 0"
                        )
                    _check_ratio_interval(
                        var.get("ratio_lo"),
                        var.get("ratio_hi"),
                        effective_limit,
                        f"{rel_label}:{sname}/{vname}",
                        errors,
                    )
        return errors

    # Standard bench_paired Format::Rows ("comparisons") or Workloads/Metrics ("summary")
    comparisons = data.get("comparisons")
    summary = data.get("summary")
    if not isinstance(comparisons, list) and not isinstance(summary, list):
        errors.append(
            f"{rel_label}: missing 'comparisons' or 'summary' section from bench_paired --evidence"
        )
        return errors

    if isinstance(comparisons, list):
        for cmp_entry in comparisons:
            if not isinstance(cmp_entry, dict):
                continue
            clabel = cmp_entry.get("label", "<comparison>")
            geo = cmp_entry.get("paired_geomean")
            if isinstance(geo, dict):
                _check_ratio_interval(
                    geo.get("min"),
                    geo.get("max"),
                    effective_limit,
                    f"{rel_label}:{clabel}/paired_geomean",
                    errors,
                )
            for row in cmp_entry.get("per_key", []):
                if not isinstance(row, dict):
                    continue
                kname = row.get("key", "<key>")
                r = row.get("ratio")
                if isinstance(r, dict):
                    _check_ratio_interval(
                        r.get("min"),
                        r.get("max"),
                        effective_limit,
                        f"{rel_label}:{clabel}/{kname}",
                        errors,
                    )

    if isinstance(summary, list):
        for item in summary:
            if not isinstance(item, dict):
                continue
            wname = item.get("workload", "<workload>")
            for lane_name, lane_val in item.items():
                if not isinstance(lane_val, dict):
                    continue
                for rel_key in ("vs_base", "vs_prev"):
                    rel = lane_val.get(rel_key)
                    if isinstance(rel, dict):
                        _check_ratio_interval(
                            rel.get("lo"),
                            rel.get("hi"),
                            effective_limit,
                            f"{rel_label}:{wname}/{lane_name}/{rel_key}",
                            errors,
                        )

    return errors


def _is_refusal_verdict_file(artifact_path: Path, surrounding_text: str) -> bool:
    if not artifact_path.name.endswith("_verdict.txt"):
        return False
    lower_ctx = surrounding_text.lower()
    if any(tok in lower_ctx for tok in ("refused", "no ratio published", "no verdict")):
        return True
    try:
        head = artifact_path.read_text(encoding="utf-8")[:512].lower()
    except OSError:
        return False
    return "no verdict" in head or "no ratio is reported" in head


def _is_non_claim_table_row(line: str) -> bool:
    lower = line.lower()
    return any(
        tok in lower
        for tok in (
            "pending quiet head run",
            "refused",
            "no ratio published",
            "no verified head artifact yet",
            "retracted",
        )
    )


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return False
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    return all(bool(c) and set(c) <= set("-: ") for c in cells)


def _check_section_provenance(
    root: Path,
    doc_label: str,
    section_label: str,
    section: str,
    imported_names: set[str],
    errors: list[str],
) -> None:
    """Validate artifacts, sibling paths, [V] labels, and quantitative claims in a section."""
    validated_json_artifacts: set[str] = set()

    # Reject sibling-repo paths (../, SpikeTrack/, gemma-metal/) inside scanned sections.
    for lineno, line in enumerate(section.splitlines(), start=1):
        for match in SIBLING_REPO_PATH_RE.finditer(line):
            sib = match.group(1).rstrip(".,;:")
            errors.append(
                f"{section_label}: line {lineno} cites external sibling-repo path {sib!r} "
                f"(not verifiable in this repository)"
            )
        for match in PARENT_PATH_RE.finditer(line):
            rel_parent = match.group(1).rstrip(".,;:")
            errors.append(
                f"{section_label}: line {lineno} cites parent/sibling path {rel_parent!r} "
                f"(not verifiable in this repository)"
            )

    # Validate every bench/results/ citation inside the section.
    for match in RESULT_PATH_RE.finditer(section):
        rel = match.group(1)
        fname = Path(rel).name
        if fname in ALLOWED_INDEX_FILES:
            continue
        if fname in RETIRED_ARTIFACTS or fname in imported_names:
            # Already reported by the global scan.
            continue

        artifact_path = root / "bench" / "results" / rel
        if not artifact_path.is_file():
            errors.append(
                f"{section_label}: cited artifact bench/results/{rel} does not exist"
            )
            continue

        # Grab surrounding line for refusal-verdict context.
        line_start = section.rfind("\n", 0, match.start()) + 1
        line_end = section.find("\n", match.end())
        if line_end == -1:
            line_end = len(section)
        surrounding = section[line_start:line_end]

        if _is_refusal_verdict_file(artifact_path, surrounding):
            continue

        if artifact_path.suffix == ".json":
            json_target = artifact_path
            json_label = f"bench/results/{rel}"
        elif artifact_path.suffix == ".txt":
            candidate = artifact_path.with_suffix(".json")
            if not candidate.is_file():
                errors.append(
                    f"{section_label}: bench/results/{rel} has no sibling "
                    f"bench_paired --evidence JSON artifact ({candidate.name})"
                )
                continue
            json_target = candidate
            json_label = f"bench/results/{Path(rel).with_suffix('.json')}"
        else:
            errors.append(
                f"{section_label}: unsupported artifact type bench/results/{rel} "
                f"(expected .json evidence artifact)"
            )
            continue

        if json_label not in validated_json_artifacts:
            art_errors = validate_evidence_json(json_target, imported_names, json_label)
            if art_errors:
                errors.extend(art_errors)
            else:
                validated_json_artifacts.add(json_label)

    # Check that no table row or prose paragraph applies [V] or makes
    # quantitative throughput/speedup/bandwidth claims without a passing JSON artifact.
    paragraphs = re.split(r"\n\s*\n", section)
    for para in paragraphs:
        stripped = para.strip()
        if not stripped:
            continue
        para_cites = {
            f"bench/results/{Path(m.group(1)).with_suffix('.json')}"
            for m in RESULT_PATH_RE.finditer(para)
            if Path(m.group(1)).name not in ALLOWED_INDEX_FILES
            and not Path(m.group(1)).name.endswith("_verdict.txt")
        }
        para_has_passing_evidence = bool(para_cites & validated_json_artifacts)

        if VERIFIED_TAG_RE.search(stripped) and not para_has_passing_evidence:
            preview = " ".join(stripped.split())[:120]
            errors.append(
                f"{section_label}: uses [V] verification label without a passing committed "
                f"--evidence JSON artifact: {preview!r}"
            )

        lines = stripped.splitlines()
        if lines[0].lstrip().startswith("|"):
            # Markdown table: inspect data rows (skip header + separator).
            for row_idx, row in enumerate(lines):
                if row_idx == 0 or _is_table_separator(row):
                    continue
                if not row.lstrip().startswith("|"):
                    continue
                if _is_non_claim_table_row(row):
                    continue
                if (
                    GFLOPS_CLAIM_RE.search(row)
                    or SPEEDUP_ROW_RE.search(row)
                    or BANDWIDTH_CLAIM_RE.search(row)
                ):
                    row_cites = {
                        f"bench/results/{Path(m.group(1)).with_suffix('.json')}"
                        for m in RESULT_PATH_RE.finditer(row)
                        if Path(m.group(1)).name not in ALLOWED_INDEX_FILES
                        and not Path(m.group(1)).name.endswith("_verdict.txt")
                    }
                    if not (row_cites & validated_json_artifacts) and not para_has_passing_evidence:
                        errors.append(
                            f"{section_label}: table row publishes quantitative claim "
                            f"without a passing committed --evidence JSON artifact: {row.strip()}"
                        )
        else:
            # Prose paragraph: flag throughput, speedup, or bandwidth claims lacking evidence.
            lower = stripped.lower()
            if "retracted" in lower or "pending" in lower:
                continue
            if (
                GFLOPS_CLAIM_RE.search(stripped)
                or SPEEDUP_PROSE_RE.search(stripped)
                or BANDWIDTH_CLAIM_RE.search(stripped)
            ):
                if not para_has_passing_evidence:
                    preview = " ".join(stripped.split())[:120]
                    errors.append(
                        f"{section_label}: paragraph publishes quantitative claim "
                        f"without a passing committed --evidence JSON artifact: {preview!r}"
                    )


def check_doc_provenance(
    root: Path,
    doc_path: Path,
    imported_names: set[str],
    doc_label: str | None = None,
) -> list[str]:
    """Validate an entire markdown document (such as docs/apple-silicon/fusion_and_placement.md)."""
    if doc_label is None:
        try:
            doc_label = doc_path.relative_to(root).as_posix()
        except ValueError:
            doc_label = str(doc_path)

    if not doc_path.is_file():
        return [f"doc not found: {doc_label}"]

    errors: list[str] = []
    doc_text = doc_path.read_text(encoding="utf-8")

    # Global check for retired or imported artifact citations.
    for lineno, line in enumerate(doc_text.splitlines(), start=1):
        for match in RESULT_PATH_RE.finditer(line):
            rel = match.group(1)
            fname = Path(rel).name
            if fname in RETIRED_ARTIFACTS:
                errors.append(
                    f"{doc_label}:{lineno}: cites retired artifact bench/results/{rel}"
                )
            elif fname in imported_names:
                errors.append(
                    f"{doc_label}:{lineno}: cites imported unverified artifact bench/results/{rel} "
                    f"(listed in bench/results/PROVENANCE.md)"
                )

    _check_section_provenance(root, doc_label, doc_label, doc_text, imported_names, errors)
    return errors


def check_readme_provenance(
    root: Path,
    readme_path: Path | None = None,
    provenance_path: Path | None = None,
    extra_docs: list[Path] | None = None,
    *,
    require_extra_docs: bool = False,
) -> list[str]:
    """Run all provenance checks and return a list of error strings (empty on pass)."""
    readme_path = readme_path or (root / "README.md")
    provenance_path = provenance_path or (root / "bench/results/PROVENANCE.md")

    errors: list[str] = []
    if not readme_path.is_file():
        return [f"README not found: {readme_path}"]

    try:
        imported_names = parse_imported_results(provenance_path)
    except ValueError as exc:
        return [str(exc)]

    readme_text = readme_path.read_text(encoding="utf-8")

    # Global check across the entire README for retired, imported, or sibling-repo citations.
    for lineno, line in enumerate(readme_text.splitlines(), start=1):
        for match in RESULT_PATH_RE.finditer(line):
            rel = match.group(1)
            fname = Path(rel).name
            if fname in RETIRED_ARTIFACTS:
                errors.append(
                    f"README.md:{lineno}: cites retired artifact bench/results/{rel}"
                )
            elif fname in imported_names:
                errors.append(
                    f"README.md:{lineno}: cites imported unverified artifact bench/results/{rel} "
                    f"(listed in bench/results/PROVENANCE.md)"
                )
        for match in SIBLING_REPO_PATH_RE.finditer(line):
            sib = match.group(1).rstrip(".,;:")
            errors.append(
                f"README.md:{lineno}: cites external sibling-repo path {sib!r} "
                f"(not verifiable in this repository)"
            )

    sections, marker_errors = extract_marked_sections(readme_text)
    errors.extend(marker_errors)
    for idx, section in enumerate(sections, start=1):
        _check_section_provenance(
            root,
            "README.md",
            f"marked section #{idx}",
            section,
            imported_names,
            errors,
        )

    if extra_docs is None:
        docs_to_check: list[Path] = []
        for rel_doc in DEFAULT_EXTRA_DOCS:
            cand = root / rel_doc
            if cand.is_file() or require_extra_docs:
                docs_to_check.append(cand)
    else:
        docs_to_check = extra_docs

    for doc_path in docs_to_check:
        errors.extend(check_doc_provenance(root, doc_path, imported_names))

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify README.md and architecture doc benchmark claims have valid --evidence provenance."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: parent of scripts/).",
    )
    parser.add_argument(
        "--readme",
        type=Path,
        default=None,
        help="Path to README.md (default: <root>/README.md).",
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        default=None,
        help="Path to PROVENANCE.md (default: <root>/bench/results/PROVENANCE.md).",
    )
    parser.add_argument(
        "--doc",
        dest="extra_docs",
        action="append",
        type=Path,
        default=None,
        help="Additional markdown doc(s) to scan (default: docs/apple-silicon/fusion_and_placement.md).",
    )
    args = parser.parse_args(argv)

    errors = check_readme_provenance(
        args.root,
        args.readme,
        args.provenance,
        args.extra_docs,
        require_extra_docs=True,
    )
    if errors:
        print("bench-provenance: FAILED", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    checked_docs = ["README.md"] + (
        [str(p) for p in args.extra_docs] if args.extra_docs is not None else list(DEFAULT_EXTRA_DOCS)
    )
    print(f"bench-provenance: OK (verified {', '.join(checked_docs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
