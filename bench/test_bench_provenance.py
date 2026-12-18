#!/usr/bin/env python3
"""Host-only unit tests for tessl benchmark provenance enforcement."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import check_bench_provenance as cbp  # noqa: E402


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

    def _make_repo(self, readme_text: str, results: dict[str, str] | None = None) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        (root / "bench/results").mkdir(parents=True)
        (root / "bench/results/PROVENANCE.md").write_text(
            "# Imported\n- `gemm_speed_ladder_m5pro.json`\n", encoding="utf-8"
        )
        for name, content in (results or {}).items():
            p = root / "bench/results" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        (root / "README.md").write_text(readme_text, encoding="utf-8")
        return root

    def test_rejects_imported_artifact(self) -> None:
        root = self._make_repo(
            "<!-- bench-provenance:begin -->\n"
            "See `bench/results/gemm_speed_ladder_m5pro.json`.\n"
            "<!-- bench-provenance:end -->\n",
            {"gemm_speed_ladder_m5pro.json": "{}"},
        )
        errors = cbp.check_readme_provenance(root)
        self.assertTrue(any("PROVENANCE.md" in e for e in errors), errors)

    def test_rejects_retired_qwen35_train_step(self) -> None:
        root = self._make_repo(
            "See `bench/results/qwen35_train_step_bf16_m5pro.txt`.\n"
            "<!-- bench-provenance:begin -->\n"
            "Pending.\n"
            "<!-- bench-provenance:end -->\n",
            {"qwen35_train_step_bf16_m5pro.txt": "legacy\n"},
        )
        errors = cbp.check_readme_provenance(root)
        self.assertTrue(any("retired" in e for e in errors), errors)

    def test_rejects_exceeds_10_percent(self) -> None:
        root = self._make_repo(
            "<!-- bench-provenance:begin -->\n"
            "See `bench/results/gemm_panel_walk_m5pro.txt`.\n"
            "<!-- bench-provenance:end -->\n",
            {"gemm_panel_walk_m5pro.txt": "  EXCEEDS 10%: ratios below are not comparable\n"},
        )
        errors = cbp.check_readme_provenance(root)
        self.assertTrue(any("EXCEEDS 10%" in e for e in errors), errors)

    def test_rejects_refused_paired_verdict(self) -> None:
        root = self._make_repo(
            "<!-- bench-provenance:begin -->\n"
            "See `bench/results/verdict.txt`.\n"
            "<!-- bench-provenance:end -->\n",
            {"verdict.txt": "NO VERDICT AT THE 1.25x BOUND\n"},
        )
        errors = cbp.check_readme_provenance(root)
        self.assertTrue(any("refused paired verdict" in e for e in errors), errors)

    def test_rejects_missing_artifact(self) -> None:
        root = self._make_repo(
            "<!-- bench-provenance:begin -->\n"
            "See `bench/results/missing_file.json`.\n"
            "<!-- bench-provenance:end -->\n",
        )
        errors = cbp.check_readme_provenance(root)
        self.assertTrue(any("does not exist" in e for e in errors), errors)

    def test_rejects_retracted_claims_and_unbacked_peaks(self) -> None:
        root = self._make_repo(
            "<!-- bench-provenance:begin -->\n"
            "| bf16 | **26,642 GFLOP/s** |\n"
            "<!-- bench-provenance:end -->\n"
            "Swizzle gives +11% and 0.60×.\n",
        )
        errors = cbp.check_readme_provenance(root)
        self.assertTrue(any("26,642" in e for e in errors), errors)
        self.assertTrue(any("+11%" in e for e in errors), errors)
        self.assertTrue(any("0.60x" in e for e in errors), errors)

    def test_ignores_fenced_cli_out_examples(self) -> None:
        root = self._make_repo(
            "<!-- bench-provenance:begin -->\n"
            "Pending.\n"
            "<!-- bench-provenance:end -->\n"
            "```bash\n"
            "bench_paired --out bench/results/not_committed_yet.json\n"
            "```\n",
        )
        errors = cbp.check_readme_provenance(root)
        self.assertEqual(errors, [], errors)


if __name__ == "__main__":
    unittest.main()
