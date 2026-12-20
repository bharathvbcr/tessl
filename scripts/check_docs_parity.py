#!/usr/bin/env python3
"""Verify tessl documentation parity:

1. Metal kernel source file count in kernels/*.metal matches README.md,
   src/lib.rs, and docs/architecture.md, and the quoted entry-point count
   is consistent across all three files.
2. Python docs (python/tessl_torch/__init__.py and python/README.md) contain
   no draft merge banners and no live examples calling retired ABI 13
   training/AdamW methods.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def check_kernel_counts() -> list[str]:
    errors: list[str] = []
    live_sources = len(list((ROOT / "kernels").glob("*.metal")))

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    lib_rs = (ROOT / "src" / "lib.rs").read_text(encoding="utf-8")
    arch_md = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")

    # Flatten rustdoc //! continuations for src/lib.rs.
    lib_flat = lib_rs.replace("\n//! ", " ")

    patterns = [
        ("README.md (text)", readme, r"(\d+) Metal source files providing (\d+) kernel entry points"),
        ("README.md (diagram)", readme, r"(\d+) Kernel Sources \((\d+) Entry Points\)"),
        ("src/lib.rs", lib_flat, r"(\d+) Metal sources compile to (\d+) kernel entry points"),
        ("docs/architecture.md", arch_md, r"current figures \((\d+) sources, (\d+) entry points\)"),
    ]

    entry_counts: dict[str, int] = {}
    for label, text, pat in patterns:
        m = re.search(pat, text)
        if not m:
            errors.append(f"{label}: missing expected kernel count pattern `{pat}`")
            continue
        sources, entries = int(m.group(1)), int(m.group(2))
        if sources != live_sources:
            errors.append(
                f"{label}: quotes {sources} kernel sources, but kernels/*.metal has {live_sources}"
            )
        entry_counts[label] = entries

    if len(set(entry_counts.values())) > 1:
        summary = ", ".join(f"{k}={v}" for k, v in entry_counts.items())
        errors.append(f"entry-point count mismatch across docs: {summary}")

    return errors


def check_python_docs() -> list[str]:
    errors: list[str] = []
    files = [
        ROOT / "python" / "README.md",
        ROOT / "python" / "tessl_torch" / "__init__.py",
    ]
    forbidden_patterns = [
        (r"DO-NOT-MERGE-BEFORE-AB", "draft merge banner"),
        (r"\bmodel\.train_step\b", "retired ABI 13 call `model.train_step`"),
        (r"\bmodel\.train_forward\b", "retired ABI 13 call `model.train_forward`"),
        (r"\bmodel\.train_backward\b", "retired ABI 13 call `model.train_backward`"),
        (r"\bmodel\.train_discard\b", "retired ABI 13 call `model.train_discard`"),
        (r"\bmodel\.grads\b", "retired ABI 13 call `model.grads`"),
        (r"\bmodel\.grad_sq_norm\b", "retired ABI 13 call `model.grad_sq_norm`"),
        (r"\bmodel\.adamw_", "retired ABI 13 call `model.adamw_*`"),
        (r"\bload_adamw_state\b", "retired ABI 13 symbol `load_adamw_state`"),
        (r"\badamw_step\b", "retired ABI 13 symbol `adamw_step`"),
        (r"\badamw_init\b", "retired ABI 13 symbol `adamw_init`"),
    ]

    for path in files:
        rel = path.relative_to(ROOT)
        text = path.read_text(encoding="utf-8")
        for pat, desc in forbidden_patterns:
            for m in re.finditer(pat, text):
                line_no = text.count("\n", 0, m.start()) + 1
                errors.append(f"{rel}:{line_no}: contains {desc}")

    return errors


def main() -> int:
    errors = check_kernel_counts() + check_python_docs()
    if errors:
        for err in errors:
            print(f"error: {err}", file=sys.stderr)
        return 1
    print("docs parity: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
