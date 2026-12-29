#!/usr/bin/env python3
"""Train the Extended-SLP1 Bidirectional Conformer Maṇipravāḷifier on GPU (Colab / Kaggle)
and export opset-17 FP32 + INT8 ONNX weights for pure-Rust `ort` CPU inference.

Never run this on local CPU! Launch on Google Colab T4 GPU (or Kaggle GPU/TPU).
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PackedManipravalaDataset(Dataset):
    """Memory-compact int16/uint8 dataset for fast GPU training (supports .npz or .jsonl)."""

    def __init__(self, data_dir: Path, split: str, max_len: int = 512):
        npz_path = data_dir / f"{split}_packed.npz"
        jsonl_path = data_dir / f"{split}.jsonl"
        if npz_path.is_file():
            z = np.load(npz_path)
            self._mode = "flat"
            self.flat_ids = z["ids"]
            self.flat_cats = z["cats"]
            self.flat_ops = z["ops"]
            self.flat_skt = z["skt"]
            self.offsets = z["offsets"]
            self.is_pure_tamil = z["is_tam"]
            self.n = len(self.is_pure_tamil)
            self.max_len = max_len
            return

        self._mode = "list"
        self.ids = []
        self.cats = []
        self.ops = []
        self.skt = []
        self.is_pure_tamil = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                ids = d["ids"][:max_len]
                if not ids:
                    continue
                self.ids.append(np.asarray(ids, dtype=np.int16))
                self.cats.append(np.asarray(d["cats"][:max_len], dtype=np.uint8))
                self.ops.append(np.asarray(d["ops"][:max_len], dtype=np.int16))
                self.skt.append(np.asarray(d["skt"][:max_len], dtype=np.uint8))
                self.is_pure_tamil.append(1 if d.get("source", "").startswith(("pure_tamil", "val_pure_tamil")) else 0)
        self.n = len(self.ids)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        if self._mode == "flat":
            s = int(self.offsets[idx])
            e = min(int(self.offsets[idx + 1]), s + self.max_len)
            return (
                self.flat_ids[s:e],
                self.flat_cats[s:e],
                self.flat_ops[s:e],
                self.flat_skt[s:e],
                int(self.is_pure_tamil[idx]),
            )
        return (
            self.ids[idx],
            self.cats[idx],
            self.ops[idx],
            self.skt[idx],
            self.is_pure_tamil[idx],
        )


class BucketBatchSampler:
    """Groups sequences of similar length into batches to minimize wasted padding (~2x faster)."""

    def __init__(self, lengths, batch_size: int, shuffle: bool = True, bucket_mult: int = 32, drop_last: bool = False):
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.bucket_size = batch_size * bucket_mult
        self.drop_last = drop_last

    def __iter__(self):
        n = len(self.lengths)
        idxs = np.random.permutation(n) if self.shuffle else np.arange(n)
        batches = []
        for start in range(0, n, self.bucket_size):
            chunk = idxs[start : start + self.bucket_size]
            order = np.argsort(self.lengths[chunk])
            chunk = chunk[order]
            for b in range(0, len(chunk), self.batch_size):
                grp = chunk[b : b + self.batch_size].tolist()
                if self.drop_last and len(grp) < self.batch_size:
                    continue
                batches.append(grp)
        if self.shuffle:
            random.shuffle(batches)
        yield from batches

    def __len__(self):
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def collate_batch(batch, fixed_buckets=None):
    raw_max_l = max(len(x[0]) for x in batch)
    if fixed_buckets:
        max_l = next((b for b in fixed_buckets if b >= raw_max_l), fixed_buckets[-1])
    else:
        max_l = raw_max_l
    bsz = len(batch)
    ids = torch.zeros((bsz, max_l), dtype=torch.long)
    cats = torch.zeros((bsz, max_l), dtype=torch.long)
    ops = torch.full((bsz, max_l), -100, dtype=torch.long)
    skt = torch.full((bsz, max_l), 2, dtype=torch.long)
    mask = torch.zeros((bsz, max_l), dtype=torch.float32)
    is_tam = torch.zeros((bsz,), dtype=torch.float32)

    for i, (id_a, cat_a, op_a, skt_a, tam_flag) in enumerate(batch):
        l = min(len(id_a), max_l)
        ids[i, :l] = torch.from_numpy(id_a[:l].astype(np.int64))
        cats[i, :l] = torch.from_numpy(cat_a[:l].astype(np.int64))
        ops[i, :l] = torch.from_numpy(op_a[:l].astype(np.int64))
        skt[i, :l] = torch.from_numpy(skt_a[:l].astype(np.int64))
        mask[i, :l] = 1.0
        is_tam[i] = float(tam_flag)

    return ids, cats, ops, skt, mask, is_tam


class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class ManualMHSA(nn.Module):
    """Explicit Q/K/V multi-head attention (exports cleanly to ONNX opset-17 without SDPA quirks)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, L, D)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # attn_mask: (B, L) with 1.0 for valid, 0.0 for pad
        key_bias = (1.0 - attn_mask).unsqueeze(1).unsqueeze(2) * (-1e4)
        scores = scores + key_bias
        probs = F.softmax(scores, dim=-1)
        probs = self.drop(probs)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.out_proj(ctx)


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.gn = nn.GroupNorm(8, d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D), attn_mask: (B, L)
        h = self.ln(x)
        h = h.transpose(1, 2)  # (B, D, L)
        h = self.pw1(h)
        h1, h2 = torch.chunk(h, 2, dim=1)
        h = h1 * torch.sigmoid(h2)  # GLU
        h = h * attn_mask.unsqueeze(1)
        h = self.dw(h)
        h = self.gn(h)
        h = F.silu(h)
        h = self.pw2(h)
        h = h.transpose(1, 2)
        return self.drop(h)


class ConformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, kernel_size: int = 7, dropout: float = 0.1):
        super().__init__()
        self.ff1_ln = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.attn_ln = nn.LayerNorm(d_model)
        self.attn = ManualMHSA(d_model, n_heads, dropout=dropout)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = ConformerConvModule(d_model, kernel_size=kernel_size, dropout=dropout)
        self.ff2_ln = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.final_ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ff1_ln(x))
        x = x + self.attn_drop(self.attn(self.attn_ln(x), attn_mask))
        x = x + self.conv(x, attn_mask)
        x = x + 0.5 * self.ff2(self.ff2_ln(x))
        return self.final_ln(x)


class ManipravaalifierNet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_phon_cats: int,
        num_edit_ops: int,
        d_model: int = 320,
        n_layers: int = 10,
        n_heads: int = 8,
        d_ff: int = 1280,
        kernel_size: int = 7,
        dropout: float = 0.1,
        max_len: int = 512,
    ):
        super().__init__()
        self.char_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.phon_emb = nn.Embedding(num_phon_cats, d_model)
        self.pe = SinusoidalPE(d_model, max_len=max_len)
        self.in_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [ConformerBlock(d_model, n_heads, d_ff, kernel_size, dropout) for _ in range(n_layers)]
        )
        self.edit_head = nn.Linear(d_model, num_edit_ops)
        self.skt_head = nn.Linear(d_model, 1)

    def forward(self, char_ids: torch.Tensor, phon_cats: torch.Tensor, attn_mask: torch.Tensor):
        x = self.char_emb(char_ids) + self.phon_emb(phon_cats)
        x = self.in_drop(self.pe(x))
        for layer in self.layers:
            x = layer(x, attn_mask)
        edit_logits = self.edit_head(x)
        skt_logits = self.skt_head(x).squeeze(-1)
        return edit_logits, skt_logits


@torch.no_grad()
def evaluate(model, loader, legal_mask_table: torch.Tensor, device: torch.device):
    model.eval()
    tp = fp = fn = 0
    tam_fp = tam_total = 0
    total_loss = 0.0
    n_batches = 0

    for ids, cats, ops, skt, mask, is_tam in loader:
        ids = ids.to(device)
        cats = cats.to(device)
        ops = ops.to(device)
        mask = mask.to(device)
        is_tam = is_tam.to(device)

        edit_logits, _ = model(ids, cats, mask)
        leg = legal_mask_table[ids]  # (B, L, C) bool
        masked_logits = edit_logits.masked_fill(~leg, -1e4)

        loss = F.cross_entropy(
            masked_logits.view(-1, masked_logits.size(-1)),
            ops.view(-1),
            ignore_index=-100,
        )
        total_loss += float(loss.item())
        n_batches += 1

        preds = masked_logits.argmax(dim=-1)
        valid = ops != -100
        gold_nonkeep = valid & (ops != 0)
        pred_nonkeep = valid & (preds != 0)
        exact_edit = gold_nonkeep & (preds == ops)

        tp += int(exact_edit.sum().item())
        fn += int((gold_nonkeep & (preds != ops)).sum().item())
        fp += int((pred_nonkeep & (preds != ops)).sum().item())

        tam_mask = valid & (is_tam.unsqueeze(1) > 0.5)
        tam_total += int(tam_mask.sum().item())
        tam_fp += int((tam_mask & (preds != 0)).sum().item())

    prec = 100.0 * tp / max(1, tp + fp)
    rec = 100.0 * tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-6, prec + rec)
    tam_fpr = 100.0 * tam_fp / max(1, tam_total)
    return {
        "val_loss": round(total_loss / max(1, n_batches), 4),
        "edit_prec": round(prec, 2),
        "edit_rec": round(rec, 2),
        "edit_f1": round(f1, 2),
        "tam_fpr": round(tam_fpr, 4),
        "tam_fp_chars": tam_fp,
    }


def export_onnx(model: nn.Module, out_dir: Path, vocab_size: int, num_phon_cats: int):
    model.eval()
    model_cpu = model.to("cpu")
    fp32_path = out_dir / "manipravaalifier_slp1.onnx"
    int8_path = out_dir / "manipravaalifier_slp1_int8.onnx"

    dummy_ids = torch.randint(2, vocab_size, (1, 64), dtype=torch.long)
    dummy_cats = torch.randint(0, num_phon_cats, (1, 64), dtype=torch.long)
    dummy_mask = torch.ones((1, 64), dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        (dummy_ids, dummy_cats, dummy_mask),
        str(fp32_path),
        input_names=["char_ids", "phon_cats", "attn_mask"],
        output_names=["edit_logits", "skt_logits"],
        dynamic_axes={
            "char_ids": {0: "batch", 1: "seq"},
            "phon_cats": {0: "batch", 1: "seq"},
            "attn_mask": {0: "batch", 1: "seq"},
            "edit_logits": {0: "batch", 1: "seq"},
            "skt_logits": {0: "batch", 1: "seq"},
        },
        opset_version=18,
        do_constant_folding=True,
    )
    # Merge any external .onnx.data into a single self-contained .onnx file
    try:
        import onnx

        ext_data = fp32_path.with_suffix(".onnx.data")
        if ext_data.is_file():
            m = onnx.load(str(fp32_path), load_external_data=True)
            onnx.save_model(m, str(fp32_path), save_as_external_data=False)
            ext_data.unlink(missing_ok=True)
            print(f"Merged external weights into single-file ONNX: {fp32_path}")
    except Exception as e:
        print(f"Note: keeping external ONNX data: {e}")
    print(f"Exported FP32 ONNX: {fp32_path} ({fp32_path.stat().st_size / 1e6:.2f} MB)")

    # Verify numerical parity with onnxruntime
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_edit, pt_skt = model_cpu(dummy_ids, dummy_cats, dummy_mask)
        ort_edit, ort_skt = sess.run(
            None,
            {
                "char_ids": dummy_ids.numpy(),
                "phon_cats": dummy_cats.numpy(),
                "attn_mask": dummy_mask.numpy(),
            },
        )
        diff = float(np.max(np.abs(pt_edit.numpy() - ort_edit)))
        print(f"ONNX FP32 parity check max_abs_diff = {diff:.6e}")
    except Exception as e:
        print(f"Warning: ONNX parity check skipped: {e}")

    # Export dynamic INT8 quantized ONNX
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            str(fp32_path),
            str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        print(f"Exported INT8 ONNX: {int8_path} ({int8_path.stat().st_size / 1e6:.2f} MB)")
    except Exception as e:
        print(f"Warning: INT8 quantization skipped: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--codec-spec", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--d-model", type=int, default=288)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1152)
    ap.add_argument("--kernel-size", type=int, default=7)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--edit-weight", type=float, default=2.2)
    ap.add_argument("--max-train-minutes", type=float, default=14.0)
    ap.add_argument("--tpu", action="store_true", help="Train on Kaggle TPU via torch_xla")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_t0 = time.time()

    spec = json.loads(args.codec_spec.read_text(encoding="utf-8"))
    vocab_size = spec["vocab_size"]
    num_phon_cats = spec["num_phon_cats"]
    num_edit_ops = spec["num_edit_ops"]
    legal_masks_np = np.asarray(spec["legal_masks"], dtype=np.bool_)

    use_tpu = False
    xm = None
    if args.tpu or (not torch.cuda.is_available()):
        try:
            os.environ.setdefault("PJRT_DEVICE", "TPU")
            import torch_xla
            import torch_xla.core.xla_model as xm_mod

            xm = xm_mod
            device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
            hw = xm.xla_device_hw(device) if hasattr(xm, "xla_device_hw") else "UNKNOWN"
            print(f"XLA device={device}, hw={hw}, PJRT_DEVICE={os.environ.get('PJRT_DEVICE')}", flush=True)
            if args.tpu and str(hw).upper() == "CPU":
                raise RuntimeError("XLA fell back to CPU instead of TPU — aborting fast!")
            use_tpu = True
            n_gpus = 0
        except Exception as e:
            if args.tpu:
                raise RuntimeError(f"Requested --tpu but torch_xla failed: {e}") from e
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    else:
        device = torch.device("cuda")
        n_gpus = torch.cuda.device_count()

    print(
        f"Device: {device} (tpu={use_tpu}, gpus={n_gpus}) | vocab={vocab_size} cats={num_phon_cats} ops={num_edit_ops}",
        flush=True,
    )
    if (not use_tpu) and device.type != "cuda":
        raise RuntimeError("Refusing to train on CPU! Please run on Colab/Kaggle GPU or TPU.")

    legal_mask_table = torch.from_numpy(legal_masks_np).to(device)

    t0 = time.time()
    train_ds = PackedManipravalaDataset(args.data_dir, "train")
    val_ds = PackedManipravalaDataset(args.data_dir, "val")
    print(f"Loaded train={len(train_ds)} val={len(val_ds)} in {time.time() - t0:.1f}s", flush=True)

    train_lens = np.diff(train_ds.offsets) if train_ds._mode == "flat" else [len(x) for x in train_ds.ids]
    val_lens = np.diff(val_ds.offsets) if val_ds._mode == "flat" else [len(x) for x in val_ds.ids]

    fixed_buckets = (128, 256, 384, 512) if use_tpu else None
    collate_fn = (lambda b: collate_batch(b, fixed_buckets=fixed_buckets)) if fixed_buckets else collate_batch

    train_loader = DataLoader(
        train_ds,
        batch_sampler=BucketBatchSampler(train_lens, args.batch_size, shuffle=True, drop_last=use_tpu),
        num_workers=2,
        pin_memory=(not use_tpu),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=BucketBatchSampler(val_lens, args.batch_size, shuffle=False),
        num_workers=2,
        pin_memory=(not use_tpu),
        collate_fn=collate_fn,
    )

    base_model = ManipravaalifierNet(
        vocab_size=vocab_size,
        num_phon_cats=num_phon_cats,
        num_edit_ops=num_edit_ops,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in base_model.parameters())
    print(f"Model parameters: {n_params:,}", flush=True)
    model = nn.DataParallel(base_model) if ((not use_tpu) and n_gpus > 1) else base_model

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(100, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = None if use_tpu else torch.amp.GradScaler("cuda")

    best_f1 = -1.0
    best_path = args.out_dir / "best.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        tr_loss = 0.0
        for step, (ids, cats, ops, skt, mask, is_tam) in enumerate(train_loader, 1):
            ids = ids.to(device, non_blocking=(not use_tpu))
            cats = cats.to(device, non_blocking=(not use_tpu))
            ops = ops.to(device, non_blocking=(not use_tpu))
            skt = skt.to(device, non_blocking=(not use_tpu))
            mask = mask.to(device, non_blocking=(not use_tpu))
            is_tam = is_tam.to(device, non_blocking=(not use_tpu))

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.amp.autocast("xla", dtype=torch.bfloat16)
                if use_tpu
                else torch.amp.autocast("cuda", dtype=torch.float16)
            )
            with amp_ctx:
                edit_logits, skt_logits = model(ids, cats, mask)
                leg = legal_mask_table[ids]
                masked_logits = edit_logits.masked_fill(~leg, -1e4)

                # Per-token weighted edit CE loss
                ce = F.cross_entropy(
                    masked_logits.view(-1, num_edit_ops),
                    ops.view(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view_as(ops)
                valid = (ops != -100).float()
                nonkeep = (ops > 0).float()
                tam_boost = is_tam.unsqueeze(1) * 0.6
                tok_w = valid * (1.0 + (args.edit_weight - 1.0) * nonkeep + tam_boost)
                edit_loss = (ce * tok_w).sum() / tok_w.sum().clamp(min=1.0)

                # Auxiliary Sanskrit-vs-Tamil binary head (ignoring label == 2)
                skt_valid = ((skt == 0) | (skt == 1)) & (ops != -100)
                if skt_valid.any():
                    skt_loss = F.binary_cross_entropy_with_logits(
                        skt_logits[skt_valid],
                        skt[skt_valid].float(),
                    )
                else:
                    skt_loss = torch.tensor(0.0, device=device)

                loss = edit_loss + 0.25 * skt_loss

            if use_tpu:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                xm.optimizer_step(optimizer)
                xm.mark_step()
                scheduler.step()
            else:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
            tr_loss += float(loss.item())

        metrics = evaluate(model, val_loader, legal_mask_table, device)
        if use_tpu:
            xm.mark_step()
        ep_s = time.time() - ep_t0
        metrics["epoch"] = epoch
        metrics["train_loss"] = round(tr_loss / max(1, len(train_loader)), 4)
        metrics["secs"] = round(ep_s, 1)
        history.append(metrics)
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({ep_s:5.1f}s) | "
            f"tr={metrics['train_loss']:.4f} val={metrics['val_loss']:.4f} | "
            f"P={metrics['edit_prec']:.2f}% R={metrics['edit_rec']:.2f}% F1={metrics['edit_f1']:.2f}% | "
            f"TamFPR={metrics['tam_fpr']:.4f}% ({metrics['tam_fp_chars']} ch)",
            flush=True,
        )
        if metrics["edit_f1"] > best_f1:
            best_f1 = metrics["edit_f1"]
            if use_tpu:
                xm.save(base_model.state_dict(), str(best_path))
            else:
                torch.save(base_model.state_dict(), best_path)

        elapsed_min = (time.time() - run_t0) / 60.0
        if args.max_train_minutes > 0 and elapsed_min >= args.max_train_minutes:
            print(f"Reached max_train_minutes={args.max_train_minutes:.1f}m at epoch {epoch}; stopping cleanly to export ONNX.", flush=True)
            break

    # Reload best weights & export ONNX on CPU
    base_model_cpu = ManipravaalifierNet(
        vocab_size=vocab_size,
        num_phon_cats=num_phon_cats,
        num_edit_ops=num_edit_ops,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
    )
    base_model_cpu.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    export_onnx(base_model_cpu, args.out_dir, vocab_size, num_phon_cats)

    config = {
        "architecture": "ConformerEditTagger",
        "vocab_size": vocab_size,
        "num_phon_cats": num_phon_cats,
        "num_edit_ops": num_edit_ops,
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "d_ff": args.d_ff,
        "kernel_size": args.kernel_size,
        "n_params": n_params,
        "best_val_edit_f1": best_f1,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
    }
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.out_dir / "train_report.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Done! Best val Edit F1 = {best_f1:.2f}%. Outputs saved to {args.out_dir}")


if __name__ == "__main__":
    main()
