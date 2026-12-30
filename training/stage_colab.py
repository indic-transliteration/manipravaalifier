#!/usr/bin/env python3
"""Pack training shards into compact .npz, build a Colab T4 GPU training notebook,
upload to Google Drive, and download trained ONNX models back from Drive.
"""

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np


DEFAULT_OAUTH_KEY = os.path.expanduser(
    "~/gitland/vvasuki-git/sysconf/kunchikA/google/proofing/ocr_app_oauth.json"
)
DEFAULT_FOLDER_KEY = "0B1_QBT-hoqqVa0xDRHFmM2EzWUk"  # artha अर्थ / ocr-test (or MyDrive folder)
BATCH_ZIP_NAME = "manipravaalifier_v2_batch.zip"
NOTEBOOK_NAME = "manipravaalifier_v2_colab.ipynb"
RESULTS_ZIP_NAME = "manipravaalifier_v2_models.zip"


def pack_jsonl_to_npz(jsonl_path: Path, npz_path: Path):
    ids_list, cats_list, ops_list, skt_list, is_tam_list = [], [], [], [], []
    offsets = [0]
    total = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            ids = d["ids"]
            if not ids:
                continue
            ids_list.append(np.asarray(ids, dtype=np.int16))
            cats_list.append(np.asarray(d["cats"], dtype=np.uint8))
            ops_list.append(np.asarray(d["ops"], dtype=np.int16))
            skt_list.append(np.asarray(d["skt"], dtype=np.uint8))
            src = d.get("source", "")
            is_tam_list.append(1 if src.startswith(("pure_tamil", "val_pure_tamil")) else 0)
            total += len(ids)
            offsets.append(total)

    np.savez_compressed(
        npz_path,
        ids=np.concatenate(ids_list),
        cats=np.concatenate(cats_list),
        ops=np.concatenate(ops_list),
        skt=np.concatenate(skt_list),
        offsets=np.asarray(offsets, dtype=np.int64),
        is_tam=np.asarray(is_tam_list, dtype=np.uint8),
    )
    print(f"Packed {jsonl_path.name} -> {npz_path.name} ({len(is_tam_list)} seqs, {npz_path.stat().st_size / 1e6:.2f} MB)")


def make_cell(src: str, kind: str = "code"):
    lines = src.splitlines(keepends=True)
    if kind == "code":
        return {
            "cell_type": "code",
            "metadata": {},
            "source": lines,
            "execution_count": None,
            "outputs": [],
        }
    return {"cell_type": kind, "metadata": {}, "source": lines}


def build_notebook(nb_path: Path, epochs: int = 16, batch_size: int = 64):
    cells = [
        make_cell(
            f"# Maṇipravāḷifier Conformer Training (Extended-SLP1 → ONNX)\n\n"
            f"Trains a 10-layer Bidirectional Conformer Edit-Tagger (`d_model=320`, ~13.8M params) "
            f"on `{BATCH_ZIP_NAME}` and exports FP32 + INT8 ONNX weights to `{RESULTS_ZIP_NAME}`.",
            kind="markdown",
        ),
        make_cell(
            "#@title 1. Check T4 GPU runtime\n"
            "!nvidia-smi\n"
            "import torch\n"
            "assert torch.cuda.is_available(), 'Switch to Runtime -> Change runtime type -> T4 GPU!'\n"
            "print('GPU ready:', torch.cuda.get_device_name(0))\n"
        ),
        make_cell(
            "#@title 2. Mount Google Drive\n"
            "from pathlib import Path\n"
            "if not Path('/content/drive/MyDrive').is_dir():\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "print('Drive mounted:', Path('/content/drive/MyDrive').is_dir())\n"
        ),
        make_cell(
            "#@title 3. Install ONNX export dependencies\n"
            "!pip install -q onnx onnxruntime onnxscript\n"
        ),
        make_cell(
            f"#@title 4. Locate and unpack {BATCH_ZIP_NAME}\n"
            "import shutil, subprocess, sys, zipfile\n"
            "from pathlib import Path\n"
            f"ZIP_NAME = '{BATCH_ZIP_NAME}'\n"
            "BATCH_DRIVE_ID = '1NJ1q6iWZRN2X-KM2tdh3sDrSFvym5-XD'\n"
            "BATCH = Path('/content/manipravaalifier_batch')\n"
            "DRIVE = Path('/content/drive/MyDrive')\n"
            "cands = [Path('/content') / ZIP_NAME, DRIVE / ZIP_NAME, DRIVE / 'artha अर्थ' / 'ocr-test' / ZIP_NAME, DRIVE / 'remote_jobs' / ZIP_NAME]\n"
            "src = next((p for p in cands if p.is_file()), None)\n"
            "if src is None and DRIVE.is_dir():\n"
            "    src = next(iter(sorted(DRIVE.rglob(ZIP_NAME))[:1]), None)\n"
            "if src is None:\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'])\n"
            "    dst = Path('/content') / ZIP_NAME\n"
            "    subprocess.check_call(['gdown', '--id', BATCH_DRIVE_ID, '-O', str(dst)])\n"
            "    src = dst\n"
            "assert src is not None and src.is_file(), f'Could not locate or download {ZIP_NAME}!'\n"
            "if BATCH.exists(): shutil.rmtree(BATCH)\n"
            "with zipfile.ZipFile(src) as zf: zf.extractall(BATCH)\n"
            "print('Unpacked:', src, '->', list(BATCH.iterdir()))\n"
        ),
        make_cell(
            f"#@title 5. Train Conformer Edit-Tagger & Export ONNX\n"
            "import os, subprocess, sys\n"
            "from pathlib import Path\n"
            "OUT = Path('/content/manipravaalifier_out')\n"
            "OUT.mkdir(parents=True, exist_ok=True)\n"
            "cmd = [\n"
            "    sys.executable, '-u', str(BATCH / 'train_manipravaalifier.py'),\n"
            "    '--data-dir', str(BATCH),\n"
            "    '--codec-spec', str(BATCH / 'codec_spec.json'),\n"
            "    '--out-dir', str(OUT),\n"
            f"    '--epochs', '{epochs}',\n"
            f"    '--batch-size', '{batch_size}',\n"
            "    '--d-model', '256',\n"
            "    '--n-layers', '8',\n"
            "    '--n-heads', '8',\n"
            "    '--d-ff', '1024',\n"
            "    '--lr', '8e-4',\n"
            "    '--max-train-minutes', '74',\n"
            "]\n"
            "print('Running:', ' '.join(cmd), flush=True)\n"
            "env = os.environ.copy()\n"
            "env['PYTHONUNBUFFERED'] = '1'\n"
            "env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n"
            "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)\n"
            "for line in proc.stdout: print(line, end='', flush=True)\n"
            "rc = proc.wait()\n"
            "assert rc == 0, f'Training failed with rc={rc}'\n"
        ),
        make_cell(
            f"#@title 6. Save {RESULTS_ZIP_NAME} (Drive if mounted + browser download)\n"
            "import shutil, time, zipfile\n"
            "from pathlib import Path\n"
            "OUT = Path('/content/manipravaalifier_out')\n"
            f"ARCHIVE = Path('/content/{RESULTS_ZIP_NAME}')\n"
            "KEEP = ['manipravaalifier_slp1.onnx', 'manipravaalifier_slp1.onnx.data', 'manipravaalifier_slp1_int8.onnx', 'config.json', 'train_report.json']\n"
            "with zipfile.ZipFile(ARCHIVE, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n"
            "    for name in KEEP:\n"
            "        p = OUT / name\n"
            "        if p.is_file(): zf.write(p, name)\n"
            "print('Packaged:', ARCHIVE, f'({ARCHIVE.stat().st_size / 1e6:.2f} MB)', flush=True)\n"
            "if Path('/content/drive/MyDrive').is_dir():\n"
            "    dest_dir = Path('/content/drive/MyDrive/remote_jobs/manipravaalifier')\n"
            "    dest_dir.mkdir(parents=True, exist_ok=True)\n"
            "    shutil.copy(ARCHIVE, dest_dir / ARCHIVE.name)\n"
            "    print('Saved to Drive:', dest_dir / ARCHIVE.name, flush=True)\n"
            "from google.colab import files\n"
            "files.download(str(ARCHIVE))\n"
            "print('Triggered browser download; waiting 240s for transfer...', flush=True)\n"
            "time.sleep(240)\n"
            "print('Done!', flush=True)\n"
        ),
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote notebook: {nb_path}")


def upload_to_drive(files: list[tuple[Path, str]]):
    from curation_utils.google.drive import DriveClient

    client = DriveClient(google_key=DEFAULT_OAUTH_KEY, folder_key=DEFAULT_FOLDER_KEY)
    ids = {}
    for p, mime in files:
        fid = client.upload(str(p), mime=mime)
        ids[p.name] = fid
        print(f"Uploaded {p.name} -> Drive ID: {fid}")
    return ids


def download_results_from_drive(out_models_dir: Path):
    """Download manipravaalifier_models.zip from Drive using OAuth credentials."""
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
    import io

    # Load token cached alongside ocr_app_oauth.json (check common token paths)
    oauth_path = Path(DEFAULT_OAUTH_KEY)
    token_cands = [
        oauth_path.with_name("ocr_app_token.json"),
        oauth_path.with_name("token.json"),
        Path.home() / ".config/curation_utils/drive_token.json",
        oauth_path.parent / "drive_token.json",
    ]
    # Also scan parent dir for any json containing refresh_token
    for p in sorted(oauth_path.parent.glob("*.json")):
        if p not in token_cands:
            token_cands.append(p)

    creds = None
    for tp in token_cands:
        if tp.is_file():
            try:
                data = json.loads(tp.read_text(encoding="utf-8"))
                if "refresh_token" in data:
                    creds = Credentials.from_authorized_user_info(data)
                    print(f"Using OAuth token: {tp}")
                    break
            except Exception:
                pass
    if creds is None:
        raise RuntimeError(f"Could not find Drive OAuth token near {oauth_path}")

    service = build("drive", "v3", credentials=creds)
    resp = (
        service.files()
        .list(
            q=f"name = '{RESULTS_ZIP_NAME}' and trashed = false",
            orderBy="modifiedTime desc",
            pageSize=5,
            fields="files(id, name, modifiedTime, size)",
        )
        .execute()
    )
    files = resp.get("files", [])
    if not files:
        raise RuntimeError(f"{RESULTS_ZIP_NAME} not found in Google Drive yet!")
    f0 = files[0]
    print(f"Found in Drive: {f0}")

    out_models_dir.mkdir(parents=True, exist_ok=True)
    zip_dst = out_models_dir / RESULTS_ZIP_NAME
    request = service.files().get_media(fileId=f0["id"])
    with open(zip_dst, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            status, done = downloader.next_chunk()
            if status:
                print(f"  Download {int(status.progress() * 100)}%", flush=True)

    with zipfile.ZipFile(zip_dst) as zf:
        zf.extractall(out_models_dir)
    zip_dst.unlink()
    print(f"Extracted models into {out_models_dir}: {[p.name for p in sorted(out_models_dir.iterdir())]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--fetch-results", action="store_true")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    data_dir = repo / "data_staged"
    work_dir = repo / "work" / "colab_stage"
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.stage:
        pack_jsonl_to_npz(data_dir / "train.jsonl", work_dir / "train_packed.npz")
        pack_jsonl_to_npz(data_dir / "val.jsonl", work_dir / "val_packed.npz")
        zip_path = work_dir / BATCH_ZIP_NAME
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(work_dir / "train_packed.npz", "train_packed.npz")
            zf.write(work_dir / "val_packed.npz", "val_packed.npz")
            zf.write(repo / "training" / "codec_spec.json", "codec_spec.json")
            zf.write(repo / "training" / "train_manipravaalifier.py", "train_manipravaalifier.py")
        print(f"Built batch zip: {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")
        nb_path = work_dir / NOTEBOOK_NAME
        build_notebook(nb_path, epochs=args.epochs, batch_size=args.batch_size)

        if args.upload:
            ids = upload_to_drive([
                (zip_path, "application/zip"),
                (nb_path, "application/vnd.google.colaboratory"),
            ])
            (work_dir / "drive_ids.json").write_text(json.dumps(ids, indent=2), encoding="utf-8")

    if args.fetch_results:
        download_results_from_drive(repo / "models")


if __name__ == "__main__":
    main()
