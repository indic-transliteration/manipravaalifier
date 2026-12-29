"""Thin Python wrapper invoking the `manipravaalifier` Rust CLI / ONNX engine."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional


def _find_binary() -> str:
    local = Path(__file__).resolve().parent.parent / "target" / "release" / "manipravaalifier"
    if local.is_file():
        return str(local)
    which = shutil.which("manipravaalifier")
    if which:
        return which
    raise FileNotFoundError(
        "manipravaalifier binary not found. Build with `cargo build --release` in indic-transliteration/manipravaalifier."
    )


def manipravaalify(
    text: str,
    *,
    markdown: bool = False,
    model_dir: Optional[str] = None,
    passes: int = 1,
    edit_threshold: float = 0.50,
    use_lexicon: bool = True,
    int8: bool = False,
) -> str:
    """Restore mangled Sanskrit forms in Devanāgarī Maṇipravāḷa text while preserving Tamil."""
    cmd = [_find_binary(), "run", "--passes", str(passes), "--edit-threshold", str(edit_threshold)]
    if markdown:
        cmd.append("--markdown")
    if model_dir:
        cmd.extend(["--model-dir", model_dir])
    if not use_lexicon:
        cmd.append("--no-lexicon")
    if int8:
        cmd.append("--int8")
    res = subprocess.run(cmd, input=text, text=True, capture_output=True, check=True)
    return res.stdout
