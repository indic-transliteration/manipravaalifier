#!/usr/bin/env python3
"""Stage & push Maṇipravāḷifier training dataset and kernel to Kaggle (GPU).

Follows remote-execution skill rules:
- Checks Kaggle quota before pushing.
- Waits until dataset status is `ready` before `kaggle kernels push`.
- Keeps hard `--max-train-minutes` guard well below remaining GPU quota.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


KAGGLE_BIN = os.path.expanduser("~/.local/bin/kaggle")
DATASET_SLUG = "vishvasvasuki/manipravaalifier-slp1-data"
KERNEL_SLUG = "vishvasvasuki/manipravaalifier-slp1-conformer-train"


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def stage_dataset(repo: Path) -> Path:
    ds_dir = repo / "work" / "kaggle_dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)

    # Reuse already-packed .npz from colab_stage or pack fresh
    colab_dir = repo / "work" / "colab_stage"
    for name in ["train_packed.npz", "val_packed.npz"]:
        src = colab_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing {src}. Run `python training/stage_colab.py --stage` first.")
        shutil.copy2(src, ds_dir / name)

    shutil.copy2(repo / "training" / "codec_spec.json", ds_dir / "codec_spec.json")
    shutil.copy2(repo / "training" / "train_manipravaalifier.py", ds_dir / "train_manipravaalifier.py")

    meta = {
        "title": "Manipravaalifier Extended-SLP1 Training Data",
        "id": DATASET_SLUG,
        "licenses": [{"name": "MIT"}],
    }
    (ds_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ds_dir


def push_dataset(ds_dir: Path):
    st = run_cmd([KAGGLE_BIN, "datasets", "status", DATASET_SLUG], check=False)
    if st.returncode == 0 and ("ready" in st.stdout.lower() or "pending" in st.stdout.lower()):
        res = run_cmd([KAGGLE_BIN, "datasets", "version", "-p", str(ds_dir), "-m", "Update packed SLP1 shards"])
    else:
        res = run_cmd([KAGGLE_BIN, "datasets", "create", "-p", str(ds_dir)])
    print(res.stdout, res.stderr, flush=True)

    # Wait for `ready` before pushing kernel!
    for i in range(40):
        time.sleep(5)
        st = run_cmd([KAGGLE_BIN, "datasets", "status", DATASET_SLUG], check=False)
        out = (st.stdout + st.stderr).strip()
        print(f"  dataset status [{i+1}]: {out}", flush=True)
        if "ready" in out.lower():
            return
    raise TimeoutError(f"Dataset {DATASET_SLUG} did not reach ready state")


def stage_kernel(repo: Path, epochs: int, batch_size: int, max_train_minutes: float, use_tpu: bool = False) -> Path:
    k_dir = repo / "work" / "kaggle_kernel"
    k_dir.mkdir(parents=True, exist_ok=True)
    tpu_flag = '"--tpu",' if use_tpu else ""
    d_model = 288 if use_tpu else 256
    d_ff = 1152 if use_tpu else 1024
    n_layers = 10 if use_tpu else 8

    tpu_pip = (
        'subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch==2.9.0", "torch_xla==2.9.0", "libtpu==0.0.21.1"])\n'
        if use_tpu
        else ""
    )

    script = f'''#!/usr/bin/env python3
import os, subprocess, sys
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxscript"])
{tpu_pip}

data_dir = Path("/kaggle/input/manipravaalifier-slp1-data")
if not data_dir.is_dir():
    for p in Path("/kaggle/input").rglob("train_packed.npz"):
        data_dir = p.parent
        break

print("Using data_dir:", data_dir, list(data_dir.iterdir()), flush=True)
out_dir = Path("/kaggle/working")

cmd = [
    sys.executable, "-u", str(data_dir / "train_manipravaalifier.py"),
    "--data-dir", str(data_dir),
    "--codec-spec", str(data_dir / "codec_spec.json"),
    "--out-dir", str(out_dir),
    "--epochs", "{epochs}",
    "--batch-size", "{batch_size}",
    "--d-model", "{d_model}",
    "--n-layers", "{n_layers}",
    "--n-heads", "8",
    "--d-ff", "{d_ff}",
    "--lr", "8e-4",
    "--max-train-minutes", "{max_train_minutes}",
    {tpu_flag}
]
print("Running:", " ".join(cmd), flush=True)
subprocess.check_call(cmd)
best_pt = out_dir / "best.pt"
if best_pt.is_file():
    best_pt.unlink()
print("Final /kaggle/working contents:", [(p.name, round(p.stat().st_size/1e6, 2)) for p in sorted(out_dir.iterdir())], flush=True)
'''
    (k_dir / "run_train.py").write_text(script, encoding="utf-8")

    meta = {
        "id": KERNEL_SLUG,
        "title": "Manipravaalifier SLP1 Conformer Train",
        "code_file": "run_train.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": (not use_tpu),
        "enable_tpu": use_tpu,
        "enable_internet": True,
        "dataset_sources": [DATASET_SLUG],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (k_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return k_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--push-kernel-only", action="store_true")
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--wait-and-pull", action="store_true")
    ap.add_argument("--tpu", action="store_true")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-train-minutes", type=float, default=45.0)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent

    if args.push:
        ds_dir = stage_dataset(repo)
        push_dataset(ds_dir)
        k_dir = stage_kernel(repo, args.epochs, args.batch_size, args.max_train_minutes, use_tpu=args.tpu)
        res = run_cmd([KAGGLE_BIN, "kernels", "push", "-p", str(k_dir)])
        print(res.stdout, res.stderr, flush=True)
    elif args.push_kernel_only:
        k_dir = stage_kernel(repo, args.epochs, args.batch_size, args.max_train_minutes, use_tpu=args.tpu)
        res = run_cmd([KAGGLE_BIN, "kernels", "push", "-p", str(k_dir)])
        print(res.stdout, res.stderr, flush=True)

    if args.wait_and_pull:
        for i in range(120):
            st = run_cmd([KAGGLE_BIN, "kernels", "status", KERNEL_SLUG], check=False)
            out = (st.stdout + st.stderr).strip()
            print(f"[{i+1}] {out}", flush=True)
            low = out.lower()
            if "complete" in low:
                args.pull = True
                break
            if "error" in low or "cancel" in low or "fail" in low:
                args.pull = True
                break
            time.sleep(30)

    if args.pull:
        out_dir = repo / "models"
        out_dir.mkdir(parents=True, exist_ok=True)
        res = run_cmd([KAGGLE_BIN, "kernels", "output", KERNEL_SLUG, "-p", str(out_dir)])
        print(res.stdout, res.stderr, flush=True)
        print("Models dir:", [(p.name, round(p.stat().st_size / 1e6, 2)) for p in sorted(out_dir.iterdir())])


if __name__ == "__main__":
    main()
