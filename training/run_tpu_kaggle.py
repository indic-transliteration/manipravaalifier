#!/usr/bin/env python3
"""Runner script executed inside Kaggle interactive Tpu1VmV38 session via `doc-curation remote-jobs kaggle-run`."""

import os
import subprocess
import sys
from pathlib import Path


def main():
    print("Python:", sys.version, flush=True)
    print("TPU devices:", list(Path("/dev").glob("accel*")), list(Path("/dev").glob("vfio*")), flush=True)

    # Check if torch_xla is already pre-installed in the TPU VM container
    try:
        import torch
        import torch_xla
        import torch_xla.core.xla_model as xm

        print("Preinstalled torch:", torch.__version__, "torch_xla:", torch_xla.__version__, flush=True)
    except Exception as e:
        print("Need to install matched torch_xla:", e, flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "torch==2.9.0", "torch_xla==2.9.0", "libtpu==0.0.21.1"]
        )

    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxscript"])

    # Locate dataset in /kaggle/input
    data_dir = None
    for p in Path("/kaggle/input").rglob("train_packed.npz"):
        data_dir = p.parent
        break
    if data_dir is None:
        raise FileNotFoundError(f"train_packed.npz not found under /kaggle/input: {list(Path('/kaggle/input').rglob('*'))[:20]}")
    print("Using data_dir:", data_dir, flush=True)

    out_dir = Path("/kaggle/working")
    # Write latest train script from inline / dataset
    train_script = data_dir / "train_manipravaalifier.py"
    cmd = [
        sys.executable,
        "-u",
        str(train_script),
        "--data-dir",
        str(data_dir),
        "--codec-spec",
        str(data_dir / "codec_spec.json"),
        "--out-dir",
        str(out_dir),
        "--epochs",
        "16",
        "--batch-size",
        "128",
        "--d-model",
        "256",
        "--n-layers",
        "8",
        "--n-heads",
        "8",
        "--d-ff",
        "1024",
        "--lr",
        "1e-3",
        "--max-train-minutes",
        "35.0",
        "--tpu",
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)
    best_pt = out_dir / "best.pt"
    if best_pt.is_file():
        best_pt.unlink()
    print("Working outputs:", [(p.name, round(p.stat().st_size / 1e6, 2)) for p in sorted(out_dir.iterdir())], flush=True)


if __name__ == "__main__":
    main()
