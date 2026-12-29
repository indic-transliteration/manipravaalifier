#!/usr/bin/env python3
"""Automated Kaggle GPU v2 training runner (triggered after weekly GPU quota refresh).

1. Verifies Kaggle GPU remaining quota >= 2.0h.
2. Pushes `vishvasvasuki/manipravaalifier-slp1-conformer-train` on 2×T4 GPU
   (16 epochs, batch_size=64, max_train_minutes=85) using the 114,409-sequence
   dictionary-enriched dataset `vishvasvasuki/manipravaalifier-slp1-data`.
3. Pulls outputs into `work/v2_models/`, evaluates on `eval/gold_benchmark.toml`,
   and compares v2 word-edit F1 against v1 (`eval/eval_report.json`).
4. If v2 strictly improves F1 (and maintains 0/56 pure Tamil FP), promotes into
   `models/`, commits & pushes metadata, and creates GitHub Release `v0.2.0`.
5. Sends an unread self-email summary via `curation_utils.google.gmail`.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


REPO = Path("/home/vvasuki/gitland/indic-transliteration/manipravaalifier")
VENV_PY = os.path.expanduser("~/gitland/python_venv/bin/python")
KAGGLE_BIN = os.path.expanduser("~/.local/bin/kaggle")
SENTINEL = REPO / "work" / "v2_refresh_done.json"


def send_self_email(subject: str, body: str):
    cmd = [
        VENV_PY,
        "-m",
        "curation_utils.google.gmail",
        "--no-interactive",
        "send",
        "--to",
        "self",
        "--subject",
        subject,
        "--body-file",
        "-",
        "--mark-unread",
    ]
    subprocess.run(cmd, input=body, text=True, check=False)


def get_gpu_remaining_hours() -> float:
    out = subprocess.check_output([KAGGLE_BIN, "quota", "--format", "json"], text=True)
    # Strip warning lines before JSON
    j_start = out.find("[")
    if j_start == -1:
        j_start = out.find("{")
    data = json.loads(out[j_start:])
    items = data if isinstance(data, list) else data.get("quotas", [data])
    for item in items:
        res = str(item.get("resource", "")).upper()
        if "GPU" in res:
            rem = str(item.get("remaining", "0")).replace("h", "").strip()
            return float(rem)
    return 0.0


def best_f1_from_report(report_path: Path) -> tuple[float, float, int]:
    rows = json.loads(report_path.read_text(encoding="utf-8"))
    for row in rows:
        if "FST (1-pass)" in row.get("engine", ""):
            ov = row["overall"]
            tam_fp = row.get("by_category", {}).get("pure_tamil", {}).get("false_positive_words", 0)
            return float(ov["word_edit_f1_pct"]), float(ov["cer_pct"]), int(tam_fp)
    return 0.0, 100.0, 999


def main():
    os.chdir(REPO)
    if SENTINEL.is_file():
        print("Already completed v2 run:", SENTINEL)
        return

    rem_h = get_gpu_remaining_hours()
    print(f"Kaggle GPU remaining: {rem_h:.2f}h", flush=True)
    if rem_h < 2.0:
        msg = f"Skipped manipravaalifier v2 training: Kaggle GPU remaining is {rem_h:.2f}h (< 2.0h)."
        print(msg)
        send_self_email("[manipravaalifier] v2 training skipped (low Kaggle GPU quota)", msg)
        sys.exit(1)

    v1_f1, v1_cer, v1_fp = best_f1_from_report(REPO / "eval" / "eval_report.json")

    # Push 16-epoch GPU training kernel (2×T4) and wait up to ~105 minutes
    v2_dir = REPO / "work" / "v2_models"
    v2_dir.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [
            VENV_PY,
            str(REPO / "training" / "kaggle_stage.py"),
            "--push-kernel-only",
            "--epochs",
            "16",
            "--batch-size",
            "64",
            "--max-train-minutes",
            "85.0",
        ]
    )

    import time

    slug = "vishvasvasuki/manipravaalifier-slp1-conformer-train"
    status = ""
    for i in range(180):
        time.sleep(40)
        st = subprocess.run([KAGGLE_BIN, "kernels", "status", slug], text=True, capture_output=True)
        status = (st.stdout + st.stderr).strip()
        print(f"[{i+1}] {status}", flush=True)
        low = status.lower()
        if "complete" in low or "error" in low or "fail" in low or "cancel" in low:
            break

    subprocess.check_call([KAGGLE_BIN, "kernels", "output", slug, "-p", str(v2_dir)])
    if not (v2_dir / "manipravaalifier_slp1.onnx").is_file():
        msg = f"Kaggle v2 training finished with status:\n{status}\nNo ONNX model found in {v2_dir}."
        send_self_email("[manipravaalifier] v2 training FAILED", msg)
        sys.exit(1)

    # Evaluate v2 on gold_benchmark.toml
    bin_path = REPO / "target" / "release" / "manipravaalifier"
    v2_eval_json = v2_dir / "eval_report.json"
    eval_out = subprocess.check_output(
        [
            str(bin_path),
            "eval",
            "--suite",
            str(REPO / "eval" / "gold_benchmark.toml"),
            "--model-dir",
            str(v2_dir),
            "--json-out",
            str(v2_eval_json),
        ],
        text=True,
    )
    v2_f1, v2_cer, v2_fp = best_f1_from_report(v2_eval_json)

    promoted = v2_f1 > v1_f1 and v2_fp <= v1_fp
    if promoted:
        for fname in [
            "manipravaalifier_slp1.onnx",
            "manipravaalifier_slp1.onnx.data",
            "manipravaalifier_slp1_int8.onnx",
            "config.json",
            "train_report.json",
        ]:
            src = v2_dir / fname
            dst = REPO / "models" / fname
            if src.is_file():
                shutil.copy2(src, dst)
            elif fname.endswith(".onnx.data") and dst.is_file():
                dst.unlink()
        shutil.copy2(v2_eval_json, REPO / "eval" / "eval_report.json")
        subprocess.run(
            ["git", "commit", "--only", "models/config.json", "models/train_report.json", "eval/eval_report.json", "-m", f"Promote v2 16-epoch model (F1 {v1_f1:.2f}% -> {v2_f1:.2f}%, CER {v1_cer:.2f}% -> {v2_cer:.2f}%)"],
            check=False,
        )
        subprocess.run(["git", "push", "origin", "main"], check=False)
        assets = [
            str(p)
            for p in [
                REPO / "models/manipravaalifier_slp1.onnx",
                REPO / "models/manipravaalifier_slp1.onnx.data",
                REPO / "models/manipravaalifier_slp1_int8.onnx",
                REPO / "models/config.json",
                REPO / "data/sanskrit.fst",
                REPO / "data/tamil_native.fst",
            ]
            if p.is_file()
        ]
        subprocess.run(
            [
                "gh",
                "release",
                "create",
                "v0.2.0",
                *assets,
                "--title",
                f"v0.2.0 — 16-Epoch Dictionary-Enriched Conformer ONNX (F1 {v2_f1:.2f}%)",
                "--notes",
                f"Trained 16 epochs on 114,409 dictionary-enriched sequences. Unseen gold benchmark: F1 {v1_f1:.2f}% -> {v2_f1:.2f}%, CER {v1_cer:.2f}% -> {v2_cer:.2f}%, Pure Tamil FP {v2_fp}/56.",
            ],
            check=False,
        )

        # Mirror v2 to Hugging Face (`sanskrit-coders/manipravaalifier-slp1`)
        subprocess.run([VENV_PY, str(REPO / "training" / "publish_hf.py")], check=False)

        # Apply v2 across mangled Maṇipravāḷa corpora (leaving diffs uncommitted for review)
        corpus_logs = []
        vishvasa = Path.home() / "gitland/vishvAsa"
        details_targets = [
            (
                vishvasa / "kalpAntaram/content/dharmaH/nibandhaH/strI-dharmaH/tryambakaH_strI-dharma-paddhatiH/sarva-prastutiH",
                "द्राविडम्",
            ),
            (
                vishvasa / "rAmAnujIyam/content/tattvam/lokAchArya-shAkhA/lokAchAryaH/shrI-vachana-bhUShaNam/sarva-prastutiH",
                "मूलम्,सौम्य-जामाता,विळक्कम्",
            ),
            (
                vishvasa / "rAmAnujIyam/content/tattvam/venkaTa-nAtha-shAkhA/venkaTanAthaH/rahasya-traya-sAraH/sarva-prastutiH",
                "उत्तमूर्-वीरराघवः",
            ),
        ]
        for tpath, keys in details_targets:
            if tpath.is_dir():
                r = subprocess.run(
                    ["nice", "-n", "19", "ionice", "-c3", str(bin_path), "process-details", "--path", str(tpath), "--keys", keys],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                last_line = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
                corpus_logs.append(f"process-details {tpath.name} ({keys}): {last_line}")

        # Plain-Markdown Maṇipravāḷa corpora (AchArya-hRdayam, mumuxup-paDi — excluding en/hi/te files)
        plain_dirs = [
            vishvasa / "rAmAnujIyam/content/tattvam/lokAchArya-shAkhA/aLHagiya-manavALa-nAyanAr/AchArya-hRdayam",
            vishvasa / "rAmAnujIyam/content/tattvam/lokAchArya-shAkhA/lokAchAryaH/mumuxup-paDi",
        ]
        for pdir in plain_dirs:
            if not pdir.is_dir():
                continue
            changed = 0
            for md in sorted(pdir.rglob("*.md")):
                rel = str(md.relative_to(pdir))
                if (
                    md.name == "_index.md"
                    or rel.startswith(("en_", "hi.", "shiva-prasAda-dvivedI_hi"))
                    or rel.endswith(("_te.md", "_hi.md", "_en.md"))
                ):
                    continue
                raw = md.read_text(encoding="utf-8", errors="ignore")
                r = subprocess.run(
                    ["nice", "-n", "19", "ionice", "-c3", str(bin_path), "run", "--markdown"],
                    input=raw,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if r.returncode == 0 and r.stdout and r.stdout != raw:
                    md.write_text(r.stdout, encoding="utf-8")
                    changed += 1
            corpus_logs.append(f"run --markdown {pdir.name}: {changed} files updated")

        corpus_summary = "\n".join(corpus_logs)
    else:
        corpus_summary = "(v2 not promoted; corpora untouched)"

    summary = (
        f"manipravaalifier v2 (16-epoch dictionary-enriched) run completed!\n\n"
        f"v1: F1={v1_f1:.2f}%, CER={v1_cer:.2f}%, TamFP={v1_fp}/56\n"
        f"v2: F1={v2_f1:.2f}%, CER={v2_cer:.2f}%, TamFP={v2_fp}/56\n"
        f"Promoted, released v0.2.0, and mirrored to HF: {promoted}\n\n"
        f"Corpus updates (uncommitted for review):\n{corpus_summary}\n\n"
        f"{eval_out}\n"
    )
    SENTINEL.write_text(json.dumps({"v1_f1": v1_f1, "v2_f1": v2_f1, "promoted": promoted}, indent=2), encoding="utf-8")
    send_self_email(
        f"[manipravaalifier] v2 done: F1 {v1_f1:.2f}% -> {v2_f1:.2f}% ({'PROMOTED' if promoted else 'not promoted'})",
        summary,
    )
    print(summary)


if __name__ == "__main__":
    main()
