#!/usr/bin/env python3
"""Reference Whisper parity oracle (`transformers` f32) and scorer.

Two modes:
1. Dump reference outputs from a real HuggingFace Whisper checkpoint and 30 s
   speech audio file:
     python3 bench/whisper_ref_parity.py \\
       --model /path/to/hf-whisper-dir \\
       --audio /path/to/speech_30s.wav \\
       --out-dir /tmp/whisper_ref

   Writes:
   - `ref_encoder_hidden.npy` (`[T_enc, d_model]`, float32)
   - `ref_decoder_logits_step0.npy` (`[vocab_size]`, float32)
   - `ref_parity.json` (greedy token IDs, transcript, runtime versions, audio SHA-256)

2. Score a `bench_whisper --dump-parity <dir>` directory against a reference
   directory (fail-closed: exits non-zero on encoder drift, decoder logit drift,
   argmax mismatch, or WER breach):
     python3 bench/whisper_ref_parity.py \\
       --ref-dir /tmp/whisper_ref \\
       --score-tessl /tmp/tessl_dump \\
       --max-rel-err 0.05 \\
       --max-wer 0.05
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import wave
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import whisper_common as wc  # noqa: E402


def parse_args(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Whisper f32 reference parity oracle and scorer")
    ap.add_argument("--model", default=None, help="HuggingFace Whisper snapshot directory (for dump mode)")
    ap.add_argument("--audio", default=None, help="16 kHz WAV/audio file (for dump mode)")
    ap.add_argument("--language", default="en", help="Language code for greedy SOT prompt (default: en)")
    ap.add_argument("--max-tokens", type=int, default=224, help="Greedy decode token cap (default: 224)")
    ap.add_argument("--out-dir", default=None, help="Output directory for reference .npy and ref_parity.json")
    ap.add_argument("--ref-dir", default=None, help="Existing reference directory (for --score-tessl mode)")
    ap.add_argument("--score-tessl", default=None, help="Directory written by `bench_whisper --dump-parity`")
    ap.add_argument("--max-rel-err", type=float, default=5e-2, help="Max allowed relative error (default: 0.05)")
    ap.add_argument("--max-wer", type=float, default=0.05, help="Max allowed WER (default: 0.05)")
    ap.add_argument(
        "--no-require-argmax",
        action="store_true",
        help="Do not require exact top-1 argmax match on step-0 logits (e.g. int8)",
    )
    args = ap.parse_args(argv)
    if args.max_tokens < 1:
        raise SystemExit("--max-tokens must be >= 1")
    if not (0.0 <= args.max_wer <= 1.0):
        raise SystemExit("--max-wer must be in [0.0, 1.0]")
    if args.max_rel_err < 0.0:
        raise SystemExit("--max-rel-err must be >= 0.0")
    if args.score_tessl is None and (args.model is None or args.audio is None or args.out_dir is None):
        raise SystemExit("dump mode requires --model, --audio, and --out-dir (or use --ref-dir + --score-tessl)")
    if args.score_tessl is not None and args.ref_dir is None and args.out_dir is None:
        raise SystemExit("--score-tessl requires --ref-dir (or --out-dir)")
    return args


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_pcm_16k_wav(audio_path: str) -> list[float]:
    with wave.open(audio_path, "rb") as wf:
        if wf.getframerate() != 16000 or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(
                f"{audio_path}: expected 16 kHz mono 16-bit PCM WAV "
                f"(got rate={wf.getframerate()}, ch={wf.getnchannels()}, width={wf.getsampwidth()})"
            )
        raw = wf.readframes(wf.getnframes())
    import struct

    n = len(raw) // 2
    samples = struct.unpack(f"<{n}h", raw)
    return [s / 32768.0 for s in samples]


def score_tessl_dump(
    ref_dir: str | os.PathLike[str],
    tessl_dir: str | os.PathLike[str],
    *,
    max_rel_err: float,
    max_wer: float,
    require_argmax: bool,
) -> dict:
    tpath = Path(tessl_dir)
    _, enc = wc.read_npy_f32(tpath / "encoder_hidden.npy")
    _, logits = wc.read_npy_f32(tpath / "decoder_logits_step0.npy")
    meta = json.loads((tpath / "tessl_parity.json").read_text(encoding="utf-8"))
    transcript = str(meta.get("transcript", ""))
    return wc.verify_parity_dir(
        ref_dir,
        encoder_hidden=enc,
        decoder_logits_step0=logits,
        transcript=transcript,
        max_rel_err=max_rel_err,
        max_wer=max_wer,
        require_argmax=require_argmax,
    )


def dump_reference(args) -> Path:
    import numpy as np
    import torch
    import transformers
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()

    try:
        pcm = np.asarray(load_pcm_16k_wav(args.audio), dtype=np.float32)
    except Exception:
        import librosa

        pcm, _ = librosa.load(args.audio, sr=16000, mono=True)
        pcm = np.asarray(pcm, dtype=np.float32)

    pcm_30s = pcm[: 16000 * 30]
    inputs = processor.feature_extractor(pcm_30s, sampling_rate=16000, return_tensors="pt")
    input_features = inputs.input_features.to(torch.float32)

    forced_ids = processor.get_decoder_prompt_ids(language=args.language, task="transcribe", no_timestamps=True)
    sot_id = int(model.config.decoder_start_token_id)
    prompt = [sot_id] + [int(tok_id) for _, tok_id in forced_ids]
    prompt_tensor = torch.tensor([prompt], dtype=torch.long)

    with torch.no_grad():
        enc_out = model.model.encoder(input_features)
        enc_hidden = enc_out.last_hidden_state[0].cpu().numpy().astype(np.float32)

        dec_out = model(
            encoder_outputs=enc_out,
            decoder_input_ids=prompt_tensor,
            use_cache=False,
        )
        step0_logits = dec_out.logits[0, -1].cpu().numpy().astype(np.float32)

        gen_ids = model.generate(
            input_features,
            forced_decoder_ids=forced_ids,
            do_sample=False,
            num_beams=1,
            max_new_tokens=args.max_tokens,
        )
        transcript = processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()

    wc.write_npy_f32(out_dir / "ref_encoder_hidden.npy", list(enc_hidden.shape), enc_hidden.ravel().tolist())
    wc.write_npy_f32(out_dir / "ref_decoder_logits_step0.npy", [int(step0_logits.size)], step0_logits.ravel().tolist())
    meta = {
        "model": os.path.basename(args.model.rstrip("/")) or args.model,
        "audio_sha256": sha256_file(args.audio),
        "language": args.language,
        "prompt_ids": prompt,
        "generated_ids": [int(x) for x in gen_ids[0].tolist()],
        "transcript": transcript,
        "runtime_version": f"transformers=={transformers.__version__},torch=={torch.__version__}",
    }
    (out_dir / "ref_parity.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ref_dir = Path(args.ref_dir) if args.ref_dir else None
    if args.model and args.audio and args.out_dir:
        try:
            ref_dir = dump_reference(args)
        except Exception as exc:
            print(f"whisper_ref_parity: dump failed: {exc}", file=sys.stderr)
            return 1
    if args.score_tessl:
        assert ref_dir is not None
        try:
            report = score_tessl_dump(
                ref_dir,
                args.score_tessl,
                max_rel_err=args.max_rel_err,
                max_wer=args.max_wer,
                require_argmax=not args.no_require_argmax,
            )
        except Exception as exc:
            print(f"whisper_ref_parity: parity/WER gate failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
