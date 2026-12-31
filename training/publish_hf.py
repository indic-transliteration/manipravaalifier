#!/usr/bin/env python3
"""Publish trained ONNX models, dual FST dictionaries, and MODEL_CARD.md to
https://huggingface.co/sanskrit-coders/manipravaalifier-slp1.

Reads `[hugging_face]` token safely from ~/gitland/vvasuki-git/sysconf/kunchikA/tokens.toml
(never prints or logs the token).
"""

import argparse
import os
import subprocess
import sys
import tomllib
from pathlib import Path


HF_REPO = "sanskrit-coders/manipravaalifier-slp1"
TOKENS_TOML = Path.home() / "gitland/vvasuki-git/sysconf/kunchikA/tokens.toml"


def load_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok:
        return env_tok.strip()
    if TOKENS_TOML.is_file():
        in_section = False
        section_lines = []
        for line in TOKENS_TOML.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("[") and s.endswith("]"):
                in_section = s == "[hugging_face]"
                continue
            if in_section and s and not s.startswith("#"):
                section_lines.append(line)
        if section_lines:
            hf = tomllib.loads("\n".join(section_lines))
            for key in ("write", "token", "key", "api_key", "default", "sanskrit_coders"):
                val = hf.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            for val in hf.values():
                if isinstance(val, str) and val.strip():
                    return val.strip()
    raise RuntimeError("No Hugging Face token found in HF_TOKEN or tokens.toml [hugging_face].")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default=HF_REPO)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
        from huggingface_hub import HfApi

    repo = Path(__file__).resolve().parent.parent
    files = [
        (repo / "models/MODEL_CARD.md", "README.md"),
        (repo / "models/config.json", "config.json"),
        (repo / "models/train_report.json", "train_report.json"),
        (repo / "eval/eval_report.json", "eval_report.json"),
        (repo / "training/codec_spec.json", "codec_spec.json"),
        (repo / "models/manipravaalifier_slp1.onnx", "manipravaalifier_slp1.onnx"),
        (repo / "models/manipravaalifier_slp1.onnx.data", "manipravaalifier_slp1.onnx.data"),
        (repo / "models/manipravaalifier_slp1_int8.onnx", "manipravaalifier_slp1_int8.onnx"),
        (repo / "data/sanskrit.fst", "sanskrit.fst"),
        (repo / "data/tamil_native.fst", "tamil_native.fst"),
    ]
    present = [(src, dst) for src, dst in files if src.is_file()]
    print(f"Prepared {len(present)} files for {args.repo_id}:")
    for src, dst in present:
        print(f"  {dst:36s} ({src.stat().st_size / 1e6:6.2f} MB)")

    if args.dry_run:
        return

    token = load_hf_token()
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    for src, dst in present:
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=dst,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Upload {dst}",
        )
        print(f"  Uploaded {dst}", flush=True)
    # Remove stale external .onnx.data sidecar if model is now single-file
    if not (repo / "models/manipravaalifier_slp1.onnx.data").is_file():
        try:
            existing = set(api.list_repo_files(repo_id=args.repo_id, repo_type="model"))
            if "manipravaalifier_slp1.onnx.data" in existing:
                api.delete_file(
                    path_in_repo="manipravaalifier_slp1.onnx.data",
                    repo_id=args.repo_id,
                    repo_type="model",
                    commit_message="Remove obsolete external .onnx.data sidecar (v0.2.0 uses single-file ONNX)",
                )
                print("  Deleted obsolete manipravaalifier_slp1.onnx.data", flush=True)
        except Exception as e:
            print(f"  WARN could not check/delete stale .onnx.data: {e}", flush=True)
    print(f"Published cleanly to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
