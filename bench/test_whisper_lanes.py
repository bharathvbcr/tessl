#!/usr/bin/env python3
"""Host-only stdlib unit tests for the Whisper paired comparator lanes and parity gate.

Runs without GPU, MLX, ctranslate2, whisper.cpp, torch, or numpy:
  python3 -I bench/test_whisper_lanes.py
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import whisper_common as wc  # noqa: E402
import whisper_cpp  # noqa: E402
import whisper_ctranslate2  # noqa: E402
import whisper_mlx  # noqa: E402
import whisper_ref_parity  # noqa: E402


class WhisperWerAndParityTests(unittest.TestCase):
    def test_wer_normalizes_case_and_punctuation(self):
        self.assertEqual(wc.word_error_rate("Hello, World!", "hello world"), 0.0)
        self.assertAlmostEqual(
            wc.word_error_rate("the quick brown fox", "the fast brown fox"),
            0.25,
            places=12,
        )
        self.assertEqual(wc.word_error_rate("", ""), 0.0)
        self.assertEqual(wc.word_error_rate("", "spurious"), 1.0)

    def test_npy_f32_roundtrip_and_nonfinite_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "vec.npy"
            vals = [0.25, -1.5, 3.0, 0.0, 12.75, -0.125]
            wc.write_npy_f32(p, [2, 3], vals)
            shape, got = wc.read_npy_f32(p)
            self.assertEqual(shape, (2, 3))
            self.assertEqual(got, vals)
            with self.assertRaises(ValueError):
                wc.write_npy_f32(Path(tmp) / "bad.npy", [2], [1.0, math.nan])

    def test_tensor_parity_passes_within_bound_and_fails_on_drift_or_argmax_flip(self):
        ref = [1.0, 2.0, 4.0, 0.5]
        close = [1.0005, 1.9995, 4.0005, 0.5]
        rep = wc.check_tensor_parity("logits", ref, close, max_rel_err=1e-3, require_argmax=True)
        self.assertLess(rep["max_rel_err"], 1e-3)

        drifted = [1.0, 2.0, 4.5, 0.5]
        with self.assertRaises(ValueError):
            wc.check_tensor_parity("logits", ref, drifted, max_rel_err=1e-2, require_argmax=True)

        flipped = [1.0, 4.01, 4.0, 0.5]
        with self.assertRaises(ValueError):
            wc.check_tensor_parity("logits", ref, flipped, max_rel_err=0.6, require_argmax=True)

        with self.assertRaises(ValueError):
            wc.check_tensor_parity("logits", ref, [1.0, math.nan, 4.0, 0.5], max_rel_err=1.0, require_argmax=False)

        with self.assertRaises(ValueError):
            wc.check_tensor_parity("logits", ref, ref[:3], max_rel_err=1.0, require_argmax=False)

    def test_score_tessl_dump_passes_and_rejects_wer_or_logit_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = Path(tmp) / "ref"
            tessl_dir = Path(tmp) / "tessl"
            ref_dir.mkdir()
            tessl_dir.mkdir()

            enc = [0.5, -0.25, 1.0, 0.75]
            logits = [-1.0, 0.2, 3.5, 1.1]
            wc.write_npy_f32(ref_dir / "ref_encoder_hidden.npy", [2, 2], enc)
            wc.write_npy_f32(ref_dir / "ref_decoder_logits_step0.npy", [4], logits)
            (ref_dir / "ref_parity.json").write_text(
                json.dumps({"transcript": "this is a real speech clip"}),
                encoding="utf-8",
            )

            wc.write_npy_f32(tessl_dir / "encoder_hidden.npy", [2, 2], [v + 1e-4 for v in enc])
            wc.write_npy_f32(tessl_dir / "decoder_logits_step0.npy", [4], [v + 1e-4 for v in logits])
            (tessl_dir / "tessl_parity.json").write_text(
                json.dumps({"transcript": "This is a real speech clip."}),
                encoding="utf-8",
            )

            rep = whisper_ref_parity.score_tessl_dump(
                ref_dir, tessl_dir, max_rel_err=1e-2, max_wer=0.05, require_argmax=True
            )
            self.assertTrue(rep["parity_passed"])
            self.assertEqual(rep["wer"], 0.0)

            # Corrupt transcript -> WER gate fails closed.
            (tessl_dir / "tessl_parity.json").write_text(
                json.dumps({"transcript": "completely wrong words here"}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                whisper_ref_parity.score_tessl_dump(
                    ref_dir, tessl_dir, max_rel_err=1e-2, max_wer=0.05, require_argmax=True
                )


class WhisperSpreadAndLaneCliTests(unittest.TestCase):
    def test_spread_gate_accepts_within_1_25_and_refuses_above(self):
        st = wc.summarize_samples([100.0, 110.0, 120.0], max_spread=1.25)
        self.assertAlmostEqual(st["spread"], 1.2, places=4)
        self.assertAlmostEqual(st["ms_min"], 100.0, places=4)
        self.assertAlmostEqual(st["ms_median"], 110.0, places=4)
        with self.assertRaises(wc.SpreadGateError):
            wc.summarize_samples([100.0, 110.0, 130.0], max_spread=1.25)
        with self.assertRaises(ValueError):
            wc.summarize_samples([100.0, 110.0], max_spread=1.50)

    def test_lane_cli_parsers_accept_valid_args_and_refuse_bad_spread(self):
        base = ["--model", "/tmp/m", "--audio", "/tmp/a.wav", "--max-spread", "1.25", "--iters", "3"]
        a_ct2 = whisper_ctranslate2.parse_args(base + ["--device", "cpu", "--compute-type", "int8"])
        self.assertEqual((a_ct2.device, a_ct2.compute_type, a_ct2.max_spread), ("cpu", "int8", 1.25))

        a_mlx = whisper_mlx.parse_args(base + ["--dtype", "bf16"])
        self.assertEqual((a_mlx.dtype, a_mlx.max_spread), ("bf16", 1.25))

        a_cpp = whisper_cpp.parse_args(base + ["--threads", "4"])
        self.assertEqual((a_cpp.threads, a_cpp.max_spread), (4, 1.25))
        cmd = whisper_cpp.build_cli_cmd(a_cpp)
        self.assertIn("-bo", cmd)
        self.assertIn("-tp", cmd)
        self.assertIn("-nt", cmd)

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            whisper_ctranslate2.parse_args(["--model", "/tmp/m", "--audio", "/tmp/a.wav", "--max-spread", "1.5"])

        with self.assertRaises(SystemExit):
            whisper_cpp._validate_cli_arg("--language", "-en")
        with self.assertRaises(SystemExit):
            whisper_cpp._validate_cli_arg("--model", "/tmp/bad\x00.bin")
        self.assertIsNone(whisper_cpp._resolve_executable("/nonexistent/whisper-cli-xyz"))

    def test_whisper_cpp_lane_end_to_end_with_fake_binary_and_wer_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake_whisper_cli"
            fake.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = \"--version\" ]; then echo 'whisper.cpp v1.7.4'; exit 0; fi\n"
                "echo 'hello paired world'\n",
                encoding="utf-8",
            )
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)

            # Passing WER gate emits single-line JSON array compatible with bench_paired --format workloads.
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    os.path.join(HERE, "whisper_cpp.py"),
                    "--whisper-cpp-bin",
                    str(fake),
                    "--model",
                    "/tmp/ggml-tiny.bin",
                    "--audio",
                    "/tmp/speech.wav",
                    "--warmup",
                    "1",
                    "--iters",
                    "3",
                    "--workload",
                    "whisper-30s",
                    "--reference-text",
                    "Hello paired world!",
                    "--max-wer",
                    "0.0",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
            rows = json.loads(last_line)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["workload"], "whisper-30s")
            self.assertEqual(row["backend"], "whisper.cpp")
            self.assertEqual(row["runtime_version"], "whisper.cpp v1.7.4")
            self.assertGreater(row["ms_min"], 0.0)
            self.assertEqual(row["wer"], 0.0)
            self.assertTrue(row["parity_passed"])

            # Failing WER gate exits non-zero and prints no timing JSON to stdout.
            bad = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    os.path.join(HERE, "whisper_cpp.py"),
                    "--whisper-cpp-bin",
                    str(fake),
                    "--model",
                    "/tmp/ggml-tiny.bin",
                    "--audio",
                    "/tmp/speech.wav",
                    "--warmup",
                    "0",
                    "--iters",
                    "1",
                    "--reference-text",
                    "totally different reference transcript",
                    "--max-wer",
                    "0.05",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(bad.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()
