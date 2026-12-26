#!/usr/bin/env python3
"""Device-free CI provenance checker for README.md benchmark claims.

Validates that:
1. No retired or imported (bench/results/PROVENANCE.md) benchmark artifact is
   cited in README.md.
2. Marked performance sections (<!-- bench-provenance:begin --> ...
   <!-- bench-provenance:end -->) exist and are balanced.
3. Every cited bench/results/ artifact inside marked sections exists, is not
   listed as imported in bench/results/PROVENANCE.md, and (unless it is the
   PROVENANCE.md index or an explicit refusal verdict log) is backed by a
   passing bench_paired --evidence JSON artifact with valid provenance,
   methodology, even rounds >= 4, and ratio spreads <= 1.25x.
4. No marked-section table row or prose paragraph publishes quantitative
   throughput (GFLOP/s), speedup, or bandwidth claims without citing a passing
   committed --evidence JSON artifact. STRICT_DOCS are held to this throughout.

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

# Docs whose whole body is held to the marked-section rules, not only the text
# between bench-provenance markers.
STRICT_DOCS = ("docs/apple-silicon/fusion_and_placement.md",)

TEMPLATE_RESULT_NAMES = {
    "RESULT.json",
    "gemm_paired_head",
    "panel_walk_head",
}

RESULT_PATH_RE = re.compile(r"bench/results/([A-Za-z0-9_./-]+)")
IMPORTED_ITEM_RE = re.compile(r"^\s*-\s*`([^`]+)`\s*$")
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
SIBLING_REPO_PATH_RE = re.compile(r"(?:^|[\s\"'`(>./])((?:SpikeTrack|gemma-metal)/[^\s\"'`)>]*)")
CLAIM_ID_RE = re.compile(r"\bclaim:([a-z0-9][a-z0-9._-]*)\b")
PARENT_PATH_RE = re.compile(r"(?:^|[\s\"'`(>])((?:\.\./)+[A-Za-z0-9._/-]*)")
VERIFIED_BADGE_RE = re.compile(r"\[V(?:\b[^\]]*)?\]")
CODE_SPAN_V_RE = re.compile(r"`[^`]*\[V(?:\b[^\]]*)?\][^`]*`")
ACTIVE_SPEEDUP_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*[×x]\b|\b\d[\d,]*(?:\.\d+)?\s*GFLOP/s\b|\b\d+(?:\.\d+)?%\s+of\s+(?:the\s+)?(?:bandwidth|peak))",
    re.IGNORECASE,
)

GFLOPS_CLAIM_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s*GFLOP/s\b", re.IGNORECASE)
SPEEDUP_ROW_RE = re.compile(r"(?:\b\d+(?:\.\d+)?\s*[×x]\b|\+\d+(?:\.\d+)?%)")
BANDWIDTH_CLAIM_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*%\s+of\s+(?:the\s+)?(?:\d[\d,.-]*\s*GB/s\s+)?(?:read\s+|memory\s+)?(?:bandwidth|ceiling)"
    r"|\b\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*GB/s\b)",
    re.IGNORECASE,
)
SPEEDUP_PROSE_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*[×x]\s+(?:faster|slower|of\s+(?:tessl|the\s+fp\d+|the\s+exact)|the\s+exact|the\s+frame|speedup)\b"
    r"|\b(?:frame|necks?|trunk|seghead|head)\s+\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*[×x](?!\w))",
    re.IGNORECASE,
)

TMP_PATH_RE = re.compile(r"""(?:^|[\s"'`(>])(/tmp/[A-Za-z0-9._/-]+)""")

RETRACTED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("retracted single-run 26,642 GFLOP/s peak", re.compile(r"26,642\s*GFLOP/s", re.IGNORECASE)),
    ("retracted +11% panel-swizzle gain", re.compile(r"\+11%")),
    ("retracted 0.60x panel-swizzle gain", re.compile(r"0\.60[×x]")),
    ("retracted 0.76x panel-swizzle gain", re.compile(r"0\.76[×x]")),
    ("retracted 2.44x bf16 train_step ratio", re.compile(r"2\.44[×x]")),
    ("retracted 1.6-2.4x fused epilogue claim", re.compile(r"1\.6[–-]2\.4[×x]")),
]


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


def discover_docs(root: Path) -> list[Path]:
    """Recursively discover README.md and all docs/**/*.md files under root."""
    docs: list[Path] = []
    readme = root / "README.md"
    if readme.is_file():
        docs.append(readme)
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        for path in sorted(docs_dir.rglob("*.md")):
            if path.is_file():
                docs.append(path)
    return docs


def _resolve_result_artifact(root: Path, rel: str) -> Path | None:
    """Resolve bench/results/<rel> (supporting stem refs when .json/.txt/.svg exist)."""
    cleaned = rel.rstrip(".,;:)")
    base = root / "bench" / "results" / cleaned
    if base.is_file() or base.is_dir():
        return base
    for ext in (".json", ".txt", ".svg", ".md"):
        cand = root / "bench" / "results" / f"{cleaned}{ext}"
        if cand.is_file():
            return cand
    return None


def _is_template_result_ref(rel: str) -> bool:
    cleaned = rel.rstrip(".,;:)")
    if cleaned.endswith("_"):
        return True
    name = Path(cleaned).name
    return name in TEMPLATE_RESULT_NAMES


def validate_claims_manifest(
    root: Path, imported_names: set[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, str], list[str]]:
    """Load and validate bench/claims.json if present."""
    claims_by_id: dict[str, dict[str, Any]] = {}
    verified_artifacts: dict[str, str] = {}
    retracted_artifacts: dict[str, str] = {}
    errors: list[str] = []

    manifest_path = root / "bench" / "claims.json"
    if not manifest_path.is_file():
        return claims_by_id, verified_artifacts, retracted_artifacts, errors

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return claims_by_id, verified_artifacts, retracted_artifacts, [
            f"bench/claims.json: invalid JSON ({exc})"
        ]

    if not isinstance(data, dict):
        return claims_by_id, verified_artifacts, retracted_artifacts, [
            "bench/claims.json: top-level JSON must be an object"
        ]

    if data.get("schema_version") != 1:
        errors.append(
            f"bench/claims.json: unsupported schema_version {data.get('schema_version')!r} (expected 1)"
        )

    claims = data.get("claims")
    if not isinstance(claims, list) or not claims:
        errors.append("bench/claims.json: 'claims' must be a non-empty list")
        return claims_by_id, verified_artifacts, retracted_artifacts, errors

    for idx, entry in enumerate(claims):
        if not isinstance(entry, dict):
            errors.append(f"bench/claims.json: claims[{idx}] must be an object")
            continue
        cid = entry.get("id")
        if not isinstance(cid, str) or not cid.strip():
            errors.append(f"bench/claims.json: claims[{idx}] missing non-empty 'id'")
            continue
        cid = cid.strip()
        if cid in claims_by_id:
            errors.append(f"bench/claims.json: duplicate claim id {cid!r}")
            continue
        claims_by_id[cid] = entry

        summary = entry.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            errors.append(f"bench/claims.json: claim {cid!r} missing 'summary'")

        doc_list = entry.get("docs", [])
        if isinstance(doc_list, list):
            for doc_rel in doc_list:
                if not isinstance(doc_rel, str) or not (root / doc_rel).is_file():
                    errors.append(
                        f"bench/claims.json: claim {cid!r} references missing doc {doc_rel!r}"
                    )
        else:
            errors.append(f"bench/claims.json: claim {cid!r} 'docs' must be a list")

        status = entry.get("status")
        evidence = entry.get("evidence")
        extra_artifacts = entry.get("artifacts", [])
        if not isinstance(extra_artifacts, list):
            errors.append(f"bench/claims.json: claim {cid!r} 'artifacts' must be a list")
            extra_artifacts = []

        if status == "verified":
            if not isinstance(evidence, str) or not evidence.startswith("bench/results/"):
                errors.append(
                    f"bench/claims.json: verified claim {cid!r} must provide a bench/results/ evidence path"
                )
                continue
            rel = evidence[len("bench/results/") :]
            fname = Path(rel).name
            if fname in RETIRED_ARTIFACTS:
                errors.append(
                    f"bench/claims.json: verified claim {cid!r} cites retired artifact {evidence}"
                )
                continue
            ev_path = root / evidence
            if ev_path.suffix == ".txt":
                json_target = ev_path.with_suffix(".json")
                json_label = str(Path(evidence).with_suffix(".json"))
            else:
                json_target = ev_path
                json_label = evidence
            art_errors = validate_evidence_json(json_target, imported_names, f"bench/claims.json:{cid} ({json_label})")
            if art_errors:
                errors.extend(art_errors)
            else:
                verified_artifacts[evidence] = cid
                verified_artifacts[json_label] = cid
                for extra in extra_artifacts:
                    if isinstance(extra, str):
                        verified_artifacts[extra] = cid
        elif status == "retracted":
            reason = entry.get("retracted_reason")
            if not isinstance(reason, str) or not reason.strip():
                errors.append(
                    f"bench/claims.json: retracted claim {cid!r} missing 'retracted_reason'"
                )
            if isinstance(evidence, str) and evidence:
                retracted_artifacts[evidence] = cid
            for extra in extra_artifacts:
                if isinstance(extra, str):
                    retracted_artifacts[extra] = cid
        elif status == "refused":
            if not isinstance(evidence, str) or not evidence.startswith("bench/results/"):
                errors.append(
                    f"bench/claims.json: refused claim {cid!r} must provide a bench/results/ verdict artifact"
                )
                continue
            ev_path = root / evidence
            if not ev_path.is_file() or not _is_refusal_verdict_file(ev_path, ""):
                errors.append(
                    f"bench/claims.json: refused claim {cid!r} evidence {evidence} is missing or not a refusal verdict"
                )
        else:
            errors.append(
                f"bench/claims.json: claim {cid!r} has invalid status {status!r} "
                f"(expected 'verified', 'retracted', or 'refused')"
            )

    return claims_by_id, verified_artifacts, retracted_artifacts, errors


def _check_section(
    root: Path,
    section_label: str,
    section: str,
    imported_names: set[str],
    retracted_artifacts: dict[str, str],
) -> list[str]:
    """Validate the artifact citations and quantitative claims of one block of text."""
    errors: list[str] = []
    validated_json_artifacts: set[str] = set()

    for match in RESULT_PATH_RE.finditer(section):
        rel = match.group(1).rstrip(".,;:)")
        fname = Path(rel).name
        if fname in ALLOWED_INDEX_FILES:
            continue
        if fname in RETIRED_ARTIFACTS or fname in imported_names:
            continue

        full_rel = f"bench/results/{rel}"
        if full_rel in retracted_artifacts:
            errors.append(
                f"{section_label}: {full_rel} backs retracted claim "
                f"{retracted_artifacts[full_rel]!r} in bench/claims.json"
            )
            continue

        artifact_path = root / "bench" / "results" / rel
        if not artifact_path.is_file():
            errors.append(
                f"{section_label}: cited artifact bench/results/{rel} does not exist"
            )
            continue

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
            if "EXCEEDS 10%" in artifact_path.read_text(encoding="utf-8", errors="replace"):
                errors.append(
                    f"{section_label}: bench/results/{rel} contains \"EXCEEDS 10%\" drift warning"
                )
                continue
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

    paragraphs = re.split(r"\n\s*\n", section)
    for para in paragraphs:
        stripped = para.strip()
        if not stripped:
            continue
        para_cites = {
            f"bench/results/{Path(m.group(1).rstrip('.,;:)')).with_suffix('.json')}"
            for m in RESULT_PATH_RE.finditer(para)
            if Path(m.group(1).rstrip(".,;:)")).name not in ALLOWED_INDEX_FILES
            and not Path(m.group(1).rstrip(".,;:)")).name.endswith("_verdict.txt")
        }
        para_has_passing_evidence = bool(para_cites & validated_json_artifacts)

        lines = stripped.splitlines()
        if lines[0].lstrip().startswith("|"):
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
                        f"bench/results/{Path(m.group(1).rstrip('.,;:)')).with_suffix('.json')}"
                        for m in RESULT_PATH_RE.finditer(row)
                        if Path(m.group(1).rstrip(".,;:)")).name not in ALLOWED_INDEX_FILES
                        and not Path(m.group(1).rstrip(".,;:)")).name.endswith("_verdict.txt")
                    }
                    if not (row_cites & validated_json_artifacts) and not para_has_passing_evidence:
                        errors.append(
                            f"{section_label}: table row publishes quantitative claim "
                            f"without a passing committed --evidence JSON artifact: {row.strip()}"
                        )
        else:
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

    return errors


def _check_marked_sections(
    root: Path,
    doc_label: str,
    doc_text: str,
    imported_names: set[str],
    require_markers: bool,
    retracted_artifacts: dict[str, str],
    strict: bool = False,
) -> list[str]:
    """Validate <!-- bench-provenance:begin --> ... <!-- bench-provenance:end --> blocks.

    A strict doc is validated as one section covering its whole text.
    """
    errors: list[str] = []
    if strict:
        return _check_section(
            root, doc_label, doc_text, imported_names, retracted_artifacts
        )
    if not require_markers and BEGIN_MARKER not in doc_text and END_MARKER not in doc_text:
        return errors

    sections, marker_errors = extract_marked_sections(doc_text)
    errors.extend(
        e.replace("README.md", doc_label, 1) if e.startswith("README.md") else f"{doc_label}: {e}"
        for e in marker_errors
    )
    if not sections:
        return errors

    for idx, section in enumerate(sections, start=1):
        errors.extend(
            _check_section(
                root,
                f"{doc_label} marked section #{idx}",
                section,
                imported_names,
                retracted_artifacts,
            )
        )

    return errors


def _check_retracted_figures(doc_label: str, doc_text: str) -> list[str]:
    """Reject retracted figures and uncommitted /tmp/ paths outside fenced code."""
    errors: list[str] = []
    in_fence = False
    for lineno, line in enumerate(doc_text.splitlines(), start=1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for desc, pat in RETRACTED_PATTERNS:
            if pat.search(line):
                errors.append(f"{doc_label}:{lineno}: contains {desc}")
        for tm in TMP_PATH_RE.finditer(line):
            errors.append(
                f"{doc_label}:{lineno}: references uncommitted /tmp/ path {tm.group(1)!r}"
            )
    return errors


def _check_doc_lines(
    root: Path,
    doc_label: str,
    doc_text: str,
    imported_names: set[str],
    claims_by_id: dict[str, dict[str, Any]],
    verified_artifacts: dict[str, str],
    retracted_artifacts: dict[str, str],
    check_missing_results: bool,
    skip_fenced_citations: bool = False,
) -> list[str]:
    """Run repo-wide provenance checks over every line of a markdown document."""
    errors: list[str] = []
    in_fence = False
    for lineno, line in enumerate(doc_text.splitlines(), start=1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
        lower = line.lower()
        is_retracted_note = "retracted" in lower or "superseded" in lower
        line_has_verified_claim = False

        # 1. Reject sibling-repo paths (SpikeTrack/, gemma-metal/).
        for sm in SIBLING_REPO_PATH_RE.finditer(line):
            errors.append(
                f"{doc_label}:{lineno}: sibling-repo path {sm.group(1)!r} is not allowed in committed docs"
            )

        # A strict doc may not link out of this repository either.
        for pm in PARENT_PATH_RE.finditer(line) if doc_label in STRICT_DOCS else ():
            if pm.group(1).count("../") > doc_label.count("/"):
                errors.append(
                    f"{doc_label}:{lineno}: sibling-repo path {pm.group(1)!r} leaves this repository"
                )

        # 2. Validate claim:<id> references against bench/claims.json.
        for cm in CLAIM_ID_RE.finditer(line):
            cid = cm.group(1)
            rec = claims_by_id.get(cid)
            if rec is None:
                errors.append(
                    f"{doc_label}:{lineno}: unknown claim reference 'claim:{cid}' (not in bench/claims.json)"
                )
                continue
            status = rec.get("status")
            if status == "verified":
                line_has_verified_claim = True
            elif status == "retracted":
                clean_line = CODE_SPAN_V_RE.sub("", line)
                if not is_retracted_note and (
                    VERIFIED_BADGE_RE.search(clean_line) or ACTIVE_SPEEDUP_RE.search(line)
                ):
                    errors.append(
                        f"{doc_label}:{lineno}: retracted claim {cid!r} cited with active speedup or [V] label"
                    )

        # 3. Validate bench/results/ citations (retired, imported, retracted, missing).
        for match in RESULT_PATH_RE.finditer(line):
            rel = match.group(1).rstrip(".,;:)")
            fname = Path(rel).name
            full_rel = f"bench/results/{rel}"
            if fname in ALLOWED_INDEX_FILES:
                continue
            # A path in a README command example is an argument, not a citation.
            if in_fence and skip_fenced_citations:
                continue
            if fname in RETIRED_ARTIFACTS:
                errors.append(
                    f"{doc_label}:{lineno}: cites retired artifact bench/results/{rel}"
                )
                continue
            if fname in imported_names:
                errors.append(
                    f"{doc_label}:{lineno}: cites imported unverified artifact bench/results/{rel} "
                    f"(listed in bench/results/PROVENANCE.md)"
                )
                continue
            if full_rel in verified_artifacts:
                line_has_verified_claim = True
            if full_rel in retracted_artifacts and not is_retracted_note:
                errors.append(
                    f"{doc_label}:{lineno}: {full_rel} backs retracted claim "
                    f"{retracted_artifacts[full_rel]!r} in bench/claims.json"
                )
            if check_missing_results and not _is_template_result_ref(rel):
                if _resolve_result_artifact(root, rel) is None:
                    errors.append(
                        f"{doc_label}:{lineno}: cited artifact bench/results/{rel} does not exist"
                    )

        # 4. Reject unverified [V] labels unless backed by a verified manifest claim.
        clean_line = CODE_SPAN_V_RE.sub("", line)
        if VERIFIED_BADGE_RE.search(clean_line) and not line_has_verified_claim:
            errors.append(
                f"{doc_label}:{lineno}: unverified [V] label without a verified claim in bench/claims.json"
            )

    return errors


def check_readme_provenance(
    root: Path,
    readme_path: Path | None = None,
    provenance_path: Path | None = None,
) -> list[str]:
    """Run all provenance checks across README.md and docs/**/*.md (empty list on pass)."""
    provenance_path = provenance_path or (root / "bench/results/PROVENANCE.md")

    try:
        imported_names = parse_imported_results(provenance_path)
    except ValueError as exc:
        return [str(exc)]

    claims_by_id, verified_artifacts, retracted_artifacts, errors = validate_claims_manifest(
        root, imported_names
    )

    if readme_path is not None:
        if not readme_path.is_file():
            return [f"README not found: {readme_path}"]
        doc_paths = [readme_path]
        primary_readme = readme_path
    else:
        primary_readme = root / "README.md"
        if not primary_readme.is_file():
            return [f"README not found: {primary_readme}"]
        doc_paths = discover_docs(root)

    for doc_path in doc_paths:
        try:
            doc_label = doc_path.relative_to(root).as_posix()
        except ValueError:
            doc_label = doc_path.name
        doc_text = doc_path.read_text(encoding="utf-8")
        is_primary_readme = doc_path.resolve() == primary_readme.resolve()

        errors.extend(
            _check_doc_lines(
                root,
                doc_label,
                doc_text,
                imported_names,
                claims_by_id,
                verified_artifacts,
                retracted_artifacts,
                check_missing_results=not is_primary_readme,
                skip_fenced_citations=is_primary_readme,
            )
        )
        if is_primary_readme:
            errors.extend(_check_retracted_figures(doc_label, doc_text))
        errors.extend(
            _check_marked_sections(
                root,
                doc_label,
                doc_text,
                imported_names,
                require_markers=is_primary_readme,
                retracted_artifacts=retracted_artifacts,
                strict=doc_label in STRICT_DOCS,
            )
        )

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify README.md and docs/**/*.md benchmark claims have valid --evidence provenance."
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
        help="Optional single markdown file to check instead of scanning README.md and docs/**/*.md.",
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        default=None,
        help="Path to PROVENANCE.md (default: <root>/bench/results/PROVENANCE.md).",
    )
    args = parser.parse_args(argv)

    doc_count = 1 if args.readme is not None else len(discover_docs(args.root))
    errors = check_readme_provenance(args.root, args.readme, args.provenance)
    if errors:
        print("bench-provenance: FAILED", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"bench-provenance: OK ({doc_count} docs and bench/claims.json verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
