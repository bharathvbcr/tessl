#!/usr/bin/env python3
"""Host-only unit tests for benchmark provenance enforcement and paired scripts.

Runs on hosted Linux and macOS CI runners using Python 3 stdlib only (no Metal
GPU, no PyTorch, no MLX).
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import check_bench_provenance as cbp  # noqa: E402
import summarize_gemm_peaks as sgp  # noqa: E402


def _make_evidence_provenance() -> dict:
    return {
        "git": {"available": True, "revision": "0123456789abcdef0123456789abcdef01234567", "dirty": False},
        "host": {"machine": "arm64", "cpu_count": 18},
        "inputs": {
            "driver": {
                "path": "target/release/bench_paired",
                "sha256": "a" * 64,
            }
        },
        "finished_at_utc": "2026-12-16T00:00:00Z",
    }


def _make_rows_artifact(
    comparisons: list[dict],
    *,
    rounds: int = 6,
    max_spread: float = 1.25,
    include_provenance: bool = True,
) -> dict:
    doc = {
        "rounds": rounds,
        "format": "Rows",
        "max_ratio_spread": max_spread,
        "methodology": {"drift_gate": "max/min paired ratio spread"},
        "comparisons": comparisons,
        "git_sha": "0123456789abcdef",
        "torch_version": "2.15.0",
        "mlx_version": "0.32.3",
        "macos_version": "27.2",
        "device_name": "Apple M5 Pro",
    }
    if include_provenance:
        doc["provenance"] = _make_evidence_provenance()
    return doc


def _make_comparison(a: str, b: str, gflops: float, ratio_min: float, ratio_max: float, shape: str = "square_4096") -> dict:
    med = (ratio_min + ratio_max) / 2.0
    return {
        "label": f"{a} / {b}",
        "a": a,
        "b": b,
        "paired_geomean": {"median": med, "min": ratio_min, "max": ratio_max},
        "per_key": [
            {
                "key": shape,
                "ratio": {"median": med, "min": ratio_min, "max": ratio_max},
                "a_value": {"median": gflops, "min": gflops * 0.99, "max": gflops * 1.01},
                "b_value": {"median": gflops / med, "min": gflops / med * 0.99, "max": gflops / med * 1.01},
            }
        ],
    }


class ProvenanceCheckerTests(unittest.TestCase):
    def test_real_repo_readme_passes(self) -> None:
        errors = cbp.check_readme_provenance(ROOT)
        self.assertEqual(errors, [], f"Expected real README.md to pass, got: {errors}")

    def test_cli_real_repo_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "check_bench_provenance.py")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("bench-provenance: OK", proc.stdout)

    def test_rejects_imported_artifact_from_provenance_md(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `gemm_speed_ladder_m5pro.json`\n", encoding="utf-8"
            )
            (tmp / "bench/results/gemm_speed_ladder_m5pro.json").write_text("{}", encoding="utf-8")
            readme = tmp / "README.md"
            readme.write_text(
                "<!-- bench-provenance:begin -->\n"
                "See `bench/results/gemm_speed_ladder_m5pro.json`.\n"
                "<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(any("imported" in e.lower() for e in errors), errors)

    def test_rejects_retired_qwen35_train_step_citation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `splitk_gate_m5pro.txt`\n", encoding="utf-8"
            )
            (tmp / "bench/results/qwen35_train_step_bf16_m5pro.txt").write_text("legacy", encoding="utf-8")
            readme = tmp / "README.md"
            readme.write_text(
                "Measured 2.44x in `bench/results/qwen35_train_step_bf16_m5pro.txt`.\n"
                "<!-- bench-provenance:begin -->\n"
                "No claims.\n"
                "<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(any("retired" in e.lower() for e in errors), errors)

    def test_rejects_missing_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `splitk_gate_m5pro.txt`\n", encoding="utf-8"
            )
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\n"
                "Artifact: `bench/results/does_not_exist.json`\n"
                "<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(any("does not exist" in e for e in errors), errors)

    def test_rejects_missing_evidence_provenance_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `splitk_gate_m5pro.txt`\n", encoding="utf-8"
            )
            bad_doc = _make_rows_artifact(
                [_make_comparison("tensorops-bf16", "mps-bf16", 25000.0, 1.00, 1.05)],
                include_provenance=False,
            )
            (tmp / "bench/results/no_prov.json").write_text(json.dumps(bad_doc), encoding="utf-8")
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\n"
                "Artifact: `bench/results/no_prov.json`\n"
                "<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(any("provenance" in e.lower() for e in errors), errors)

    def test_rejects_spread_exceeding_1_25x(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `splitk_gate_m5pro.txt`\n", encoding="utf-8"
            )
            noisy_doc = _make_rows_artifact(
                [_make_comparison("tensorops-bf16", "mps-bf16", 25000.0, 1.00, 1.35)],
                max_spread=1.25,
            )
            (tmp / "bench/results/noisy.json").write_text(json.dumps(noisy_doc), encoding="utf-8")
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\n"
                "Artifact: `bench/results/noisy.json`\n"
                "<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(any("spread" in e.lower() for e in errors), errors)

    def test_rejects_unbacked_peak_table_in_marked_section(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `splitk_gate_m5pro.txt`\n", encoding="utf-8"
            )
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\n"
                "| Precision | Peak |\n"
                "|---|---:|\n"
                "| bf16 | 26,642 GFLOP/s |\n"
                "<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(any("without a passing committed --evidence" in e for e in errors), errors)

    def test_real_repo_has_valid_claims_manifest_and_scans_docs(self) -> None:
        self.assertTrue((ROOT / "bench/claims.json").is_file())
        docs = cbp.discover_docs(ROOT)
        rel_docs = {p.relative_to(ROOT).as_posix() for p in docs}
        self.assertIn("README.md", rel_docs)
        self.assertIn("docs/apple-silicon/fusion_and_placement.md", rel_docs)
        self.assertEqual(cbp.check_readme_provenance(ROOT), [])

    def test_discovers_subdir_doc_and_rejects_unverified_v_speedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "docs/apple-silicon").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `splitk_gate_m5pro.txt`\n", encoding="utf-8"
            )
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\nNo claims.\n<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )
            (tmp / "docs/apple-silicon/new_note.md").write_text(
                "### New placement [V]\nRuns 0.80x faster.\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(
                any("docs/apple-silicon/new_note.md:1" in e and "unverified [V]" in e for e in errors),
                errors,
            )

    def test_rejects_sibling_repo_paths_in_subdir_docs(self) -> None:
        for path_ref in (
            "SpikeTrack/bench/results/coreml-trunk/README.md",
            "gemma-metal/bench/results/gemv_fraction_of_peak_20261104/",
        ):
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                (tmp / "bench/results").mkdir(parents=True)
                (tmp / "docs/nested").mkdir(parents=True)
                (tmp / "bench/results/PROVENANCE.md").write_text(
                    "# Imported\n- `splitk_gate_m5pro.txt`\n", encoding="utf-8"
                )
                (tmp / "README.md").write_text(
                    "<!-- bench-provenance:begin -->\nNo claims.\n<!-- bench-provenance:end -->\n",
                    encoding="utf-8",
                )
                (tmp / "docs/nested/design.md").write_text(
                    f"Measured in `{path_ref}`.\n",
                    encoding="utf-8",
                )
                errors = cbp.check_readme_provenance(tmp)
                self.assertTrue(any("sibling-repo path" in e for e in errors), errors)

    def test_rejects_imported_artifact_in_subdir_doc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "docs/nested").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `gemv_q4_simd_m5pro.txt`\n", encoding="utf-8"
            )
            (tmp / "bench/results/gemv_q4_simd_m5pro.txt").write_text("imported", encoding="utf-8")
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\nNo claims.\n<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )
            (tmp / "docs/nested/q4.md").write_text(
                "See `bench/results/gemv_q4_simd_m5pro.txt`.\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(
                any("docs/nested/q4.md" in e and "imported" in e.lower() for e in errors),
                errors,
            )

    def test_claims_manifest_validation_and_retraction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "docs/nested").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `splitk_gate_m5pro.txt`\n", encoding="utf-8"
            )
            good_doc = _make_rows_artifact(
                [_make_comparison("tensorops-bf16", "mps-bf16", 25000.0, 1.00, 1.05)]
            )
            (tmp / "bench/results/good.json").write_text(json.dumps(good_doc), encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "repo": "tessl",
                "claims": [
                    {
                        "id": "good-gemm",
                        "status": "verified",
                        "summary": "Passing paired GEMM",
                        "evidence": "bench/results/good.json",
                        "docs": ["docs/nested/perf.md"],
                    },
                    {
                        "id": "old-q4",
                        "status": "retracted",
                        "summary": "Retracted Q4 GEMV claim",
                        "evidence": None,
                        "retracted_reason": "External checkout absent",
                        "docs": ["docs/nested/perf.md"],
                    },
                ],
            }
            (tmp / "bench/claims.json").write_text(json.dumps(manifest), encoding="utf-8")
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\nNo claims.\n<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )

            # Valid verified [V] + retracted note passes.
            (tmp / "docs/nested/perf.md").write_text(
                "GEMM [V] (`claim:good-gemm`, `bench/results/good.json`).\n"
                "Old Q4 (`claim:old-q4`) is retracted.\n",
                encoding="utf-8",
            )
            self.assertEqual(cbp.check_readme_provenance(tmp), [])

            # Retracted claim with active speedup fails.
            (tmp / "docs/nested/perf.md").write_text(
                "Q4 GEMV runs 2.0x faster (`claim:old-q4`).\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(any("retracted claim" in e for e in errors), errors)

            # Unknown claim ID fails.
            (tmp / "docs/nested/perf.md").write_text(
                "See `claim:missing-id`.\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(any("unknown claim reference" in e for e in errors), errors)

    def test_rejects_sibling_paths_in_fusion_and_placement(self) -> None:
        cases = [
            "See `../../../ojas/gemma-metal/DECISIONS.md` (D20).\n",
            "Source: `SpikeTrack/bench/results/coreml-trunk/README.md`.\n",
            "Measured in `ojas/gemma-metal/bench/results/gemv_fraction_of_peak_20261104/`.\n",
        ]
        for body in cases:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                (tmp / "bench/results").mkdir(parents=True)
                (tmp / "docs/apple-silicon").mkdir(parents=True)
                (tmp / "bench/results/PROVENANCE.md").write_text(
                    "# Imported\n- `gemv_q4_simd_m5pro.txt`\n", encoding="utf-8"
                )
                (tmp / "README.md").write_text(
                    "<!-- bench-provenance:begin -->\nNo claims.\n<!-- bench-provenance:end -->\n",
                    encoding="utf-8",
                )
                (tmp / "docs/apple-silicon/fusion_and_placement.md").write_text(body, encoding="utf-8")
                errors = cbp.check_readme_provenance(tmp)
                self.assertTrue(
                    any("sibling" in e.lower() for e in errors),
                    f"Expected sibling-path error for {body!r}, got: {errors}",
                )

    def test_rejects_verified_tag_without_passing_evidence_json(self) -> None:
        cases = [
            "### Where a compiled graph won [V]\n\nRetracted.\n",
            "Retracted note [V] without any evidence artifact.\n",
            "The segmentation head [V numbers, I cause] was faster.\n",
        ]
        for body in cases:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                (tmp / "bench/results").mkdir(parents=True)
                (tmp / "docs/apple-silicon").mkdir(parents=True)
                (tmp / "bench/results/PROVENANCE.md").write_text(
                    "# Imported\n- `gemv_q4_simd_m5pro.txt`\n", encoding="utf-8"
                )
                (tmp / "README.md").write_text(
                    "<!-- bench-provenance:begin -->\nNo claims.\n<!-- bench-provenance:end -->\n",
                    encoding="utf-8",
                )
                (tmp / "docs/apple-silicon/fusion_and_placement.md").write_text(body, encoding="utf-8")
                errors = cbp.check_readme_provenance(tmp)
                self.assertTrue(
                    any("[V]" in e for e in errors),
                    f"Expected [V] error for {body!r}, got: {errors}",
                )

    def test_rejects_imported_gemv_q4_snapshot_in_fusion_doc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "docs/apple-silicon").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `gemv_q4_simd_m5pro.txt`\n", encoding="utf-8"
            )
            (tmp / "bench/results/gemv_q4_simd_m5pro.txt").write_text("imported", encoding="utf-8")
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\nNo claims.\n<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )
            (tmp / "docs/apple-silicon/fusion_and_placement.md").write_text(
                "Q4 GEMV streams at 83-89% of bandwidth ceiling (`bench/results/gemv_q4_simd_m5pro.txt`).\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(any("imported" in e.lower() for e in errors), errors)
            self.assertTrue(any("quantitative claim" in e.lower() for e in errors), errors)

    def test_rejects_unbacked_bandwidth_and_speedup_claims_in_fusion_doc(self) -> None:
        cases = [
            "Q4 GEMV streams 83-89% of the 275-281 GB/s read ceiling.\n",
            "The necks and segmentation head are 2-4x faster as Core ML programs.\n",
            "Running the trunk program takes frame 0.80x in fp32.\n",
        ]
        for body in cases:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                (tmp / "bench/results").mkdir(parents=True)
                (tmp / "docs/apple-silicon").mkdir(parents=True)
                (tmp / "bench/results/PROVENANCE.md").write_text(
                    "# Imported\n- `gemv_q4_simd_m5pro.txt`\n", encoding="utf-8"
                )
                (tmp / "README.md").write_text(
                    "<!-- bench-provenance:begin -->\nNo claims.\n<!-- bench-provenance:end -->\n",
                    encoding="utf-8",
                )
                (tmp / "docs/apple-silicon/fusion_and_placement.md").write_text(body, encoding="utf-8")
                errors = cbp.check_readme_provenance(tmp)
                self.assertTrue(
                    any("quantitative claim" in e.lower() for e in errors),
                    f"Expected quantitative claim error for {body!r}, got: {errors}",
                )

    def test_allows_retracted_wording_in_fusion_doc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "docs/apple-silicon").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `gemv_q4_simd_m5pro.txt`\n", encoding="utf-8"
            )
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\nNo claims.\n<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )
            (tmp / "docs/apple-silicon/fusion_and_placement.md").write_text(
                "# Fusion and placement\n\n"
                "Earlier external SpikeTrack and gemma-metal figures are **retracted** pending quiet in-tree paired runs.\n\n"
                "| region | status |\n"
                "|---|---|\n"
                "| ViT trunk | **Retracted** pending quiet in-tree paired run |\n\n"
                "Imported snapshots in `bench/results/PROVENANCE.md` remain unverified.\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertEqual(errors, [], f"Expected clean retracted doc to pass, got: {errors}")

    def test_rejects_retracted_claims_and_tmp_paths_globally(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `splitk_gate_m5pro.txt`\n", encoding="utf-8"
            )
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\n"
                "Pending.\n"
                "<!-- bench-provenance:end -->\n"
                "Swizzle gives +11% and 0.60×; see `/tmp/local_run.json`.\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(any("+11%" in e for e in errors), errors)
            self.assertTrue(any("0.60x" in e for e in errors), errors)
            self.assertTrue(any("/tmp/local_run.json" in e for e in errors), errors)

    def test_rejects_exceeds_10_percent_in_txt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `splitk_gate_m5pro.txt`\n", encoding="utf-8"
            )
            (tmp / "bench/results/gemm_panel_walk_m5pro.txt").write_text(
                "  EXCEEDS 10%: ratios below are not comparable\n", encoding="utf-8"
            )
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\n"
                "See `bench/results/gemm_panel_walk_m5pro.txt`.\n"
                "<!-- bench-provenance:end -->\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertTrue(any("EXCEEDS 10%" in e for e in errors), errors)

    def test_ignores_fenced_code_blocks_for_global_scan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench/results").mkdir(parents=True)
            (tmp / "bench/results/PROVENANCE.md").write_text(
                "# Imported\n- `gemm_speed_ladder_m5pro.json`\n", encoding="utf-8"
            )
            (tmp / "README.md").write_text(
                "<!-- bench-provenance:begin -->\n"
                "Pending.\n"
                "<!-- bench-provenance:end -->\n"
                "```bash\n"
                "bench_paired --out /tmp/out.json --ref bench/results/gemm_speed_ladder_m5pro.json\n"
                "```\n",
                encoding="utf-8",
            )
            errors = cbp.check_readme_provenance(tmp)
            self.assertEqual(errors, [], errors)

    def test_claims_manifest_rejects_non_list_docs_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "bench").mkdir()
            claim = {
                "id": "old",
                "status": "retracted",
                "summary": "Retracted claim",
                "retracted_reason": "External checkout absent",
                "docs": "README.md",
                "artifacts": "bench/results/old.json",
            }
            (tmp / "bench/claims.json").write_text(
                json.dumps({"schema_version": 1, "claims": [claim]}), encoding="utf-8"
            )
            errors = cbp.validate_claims_manifest(tmp, set())[3]
            self.assertTrue(any("'docs' must be a list" in e for e in errors), errors)
            self.assertTrue(any("'artifacts' must be a list" in e for e in errors), errors)


class GemmPairedContractTests(unittest.TestCase):
    def test_help_and_syntax(self) -> None:
        script = SCRIPTS_DIR / "bench_gemm_paired.sh"
        syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(syn.returncode, 0, syn.stderr)
        hlp = subprocess.run([str(script), "--help"], capture_output=True, text=True, check=False)
        self.assertEqual(hlp.returncode, 0, hlp.stderr)
        self.assertIn("gemm_peaks_summary.json", hlp.stdout)

    def test_rejects_max_spread_above_1_25(self) -> None:
        script = SCRIPTS_DIR / "bench_gemm_paired.sh"
        proc = subprocess.run(
            [str(script), "--max-spread", "1.50"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)

    def test_passing_run_emits_valid_peaks_summary_with_separated_tf32(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "out"
            fake_paired = tmp / "fake_bench_paired"
            fake_sweep = tmp / "fake_bench_gemm_sweep"
            fake_sweep.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            fake_sweep.chmod(0o755)

            matched_doc = _make_rows_artifact(
                [
                    _make_comparison("tensorops-bf16", "mps-bf16", 24500.0, 1.02, 1.08, "square_4096"),
                    _make_comparison("tensorops-f32", "mps-f32", 6500.0, 0.98, 1.04, "square_2048"),
                ]
            )
            tf32_doc = _make_rows_artifact(
                [
                    _make_comparison("tensorops-tf32", "mps-f32", 15900.0, 1.05, 1.12, "mlp_up"),
                ]
            )
            (tmp / "matched.json").write_text(json.dumps(matched_doc), encoding="utf-8")
            (tmp / "tf32.json").write_text(json.dumps(tf32_doc), encoding="utf-8")

            fake_paired.write_text(
                f"""#!/usr/bin/env bash
set -euo pipefail
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "--out" ]; then out="$2"; shift 2; else shift; fi
done
case "$out" in
  *gemm_precision_matched.json) cp "{tmp / 'matched.json'}" "$out" ;;
  *gemm_tf32_relaxed.json) cp "{tmp / 'tf32.json'}" "$out" ;;
  *) echo '{{}}' > "$out" ;;
esac
""",
                encoding="utf-8",
            )
            fake_paired.chmod(0o755)

            env = dict(os.environ)
            env["BENCH_PAIRED_BIN"] = str(fake_paired)
            env["BENCH_SWEEP_BIN"] = str(fake_sweep)
            proc = subprocess.run(
                [str(SCRIPTS_DIR / "bench_gemm_paired.sh"), "--lanes", "torch", "--out-dir", str(out_dir)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            peaks_path = out_dir / "gemm_peaks_summary.json"
            self.assertTrue(peaks_path.is_file())
            peaks = json.loads(peaks_path.read_text(encoding="utf-8"))
            self.assertIn("bf16", peaks["precision_matched_peaks"])
            self.assertIn("f32_exact", peaks["precision_matched_peaks"])
            self.assertNotIn("tf32_relaxed", peaks["precision_matched_peaks"])
            self.assertIn("tf32_relaxed", peaks["accuracy_trading_peaks"])
            self.assertEqual(cbp.validate_evidence_json(peaks_path, set(), "gemm_peaks_summary.json"), [])

    def test_refuses_noisy_spread_without_publishing_peaks_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "out"
            fake_paired = tmp / "fake_bench_paired"
            fake_sweep = tmp / "fake_bench_gemm_sweep"
            fake_sweep.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            fake_sweep.chmod(0o755)
            fake_paired.write_text("#!/usr/bin/env bash\nexit 3\n", encoding="utf-8")
            fake_paired.chmod(0o755)

            env = dict(os.environ)
            env["BENCH_PAIRED_BIN"] = str(fake_paired)
            env["BENCH_SWEEP_BIN"] = str(fake_sweep)
            proc = subprocess.run(
                [str(SCRIPTS_DIR / "bench_gemm_paired.sh"), "--lanes", "torch", "--out-dir", str(out_dir)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 3, proc.stdout + proc.stderr)
            self.assertFalse((out_dir / "gemm_peaks_summary.json").exists())


class PanelWalkPairedContractTests(unittest.TestCase):
    SAMPLE_GOOD_OUTPUT = """\
interleaved A/B: 8 rounds (order reversed every other round), 5 timed calls per arm per round after 4 warmup

walk_nn_both  M=4096 N=4096 K=4096   production 4.642 ms  29605 GFLOP/s  (self-spread 5.1%, err 0.00e0)
  mm_bf16_coop_128x64_sg4_walkg            4.704       29219    0.99× [0.98–1.00]      0.00e0

ntp_lmhead_50304  M=4096 N=50304 K=768   production 10.479 ms  30202 GFLOP/s  (self-spread 4.2%, err 0.00e0)
  mm_bf16_nt_coop_128x64_sg4              15.100       20960    1.44× [1.41–1.47]      0.00e0
"""

    def test_help_syntax_and_usage_guards(self) -> None:
        script = SCRIPTS_DIR / "bench_panel_walk_paired.sh"
        syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(syn.returncode, 0, syn.stderr)
        hlp = subprocess.run([str(script), "--help"], capture_output=True, text=True, check=False)
        self.assertEqual(hlp.returncode, 0, hlp.stderr)
        self.assertIn("TESSL_GEMM_TUNE=1", hlp.stdout)

        odd = subprocess.run([str(script), "--rounds", "5"], capture_output=True, text=True, check=False)
        self.assertEqual(odd.returncode, 2)
        hi = subprocess.run([str(script), "--max-spread", "1.30"], capture_output=True, text=True, check=False)
        self.assertEqual(hi.returncode, 2)

    def _run_with_mock_tune(self, output_text: str, exit_code: int = 0) -> tuple[subprocess.CompletedProcess[str], Path]:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        tmp = Path(td.name)
        out_dir = tmp / "out"
        mock_bin = tmp / "mock_tnnt_tune"
        payload = tmp / "payload.txt"
        payload.write_text(output_text, encoding="utf-8")
        mock_bin.write_text(
            f"#!/usr/bin/env bash\ncat '{payload}'\nexit {exit_code}\n",
            encoding="utf-8",
        )
        mock_bin.chmod(stat.S_IRWXU)
        env = dict(os.environ)
        env["BENCH_TNNT_TUNE_BIN"] = str(mock_bin)
        proc = subprocess.run(
            [str(SCRIPTS_DIR / "bench_panel_walk_paired.sh"), "--out-dir", str(out_dir)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc, out_dir

    def test_passing_quiet_run_publishes_provenance_json(self) -> None:
        proc, out_dir = self._run_with_mock_tune(self.SAMPLE_GOOD_OUTPUT, exit_code=0)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        art = out_dir / "panel_walk_paired.json"
        self.assertTrue(art.is_file())
        self.assertEqual(cbp.validate_evidence_json(art, set(), "panel_walk_paired.json"), [])

    def test_refuses_noisy_spread_without_publishing(self) -> None:
        noisy = self.SAMPLE_GOOD_OUTPUT.replace(
            "(self-spread 4.2%, err 0.00e0)",
            "(self-spread 14.8%, err 0.00e0)\n  EXCEEDS 10%: ratios below are not comparable",
        )
        proc, out_dir = self._run_with_mock_tune(noisy, exit_code=3)
        self.assertEqual(proc.returncode, 3, proc.stdout + proc.stderr)
        self.assertFalse((out_dir / "panel_walk_paired.json").exists())

    def test_refuses_non_bit_exact_parity_without_publishing(self) -> None:
        bad_parity = self.SAMPLE_GOOD_OUTPUT.replace("0.00e0", "1.25e-5", 1)
        proc, out_dir = self._run_with_mock_tune(bad_parity, exit_code=0)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("parity", proc.stderr.lower())
        self.assertFalse((out_dir / "panel_walk_paired.json").exists())


if __name__ == "__main__":
    unittest.main()
