#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smartmol.benchmark_data import (
    BenchmarkBatchCollator,
    BenchmarkFeatureStore,
    RowDataset,
    move_benchmark_inputs,
)
from smartmol.benchmark_models import (
    BenchmarkActivityClassifier,
    BenchmarkInteractionEncoder,
    BenchmarkModelConfig,
    MODEL_SPECS,
)
from smartmol.data import CompactArrays
from smartmol.train_utils import sqrt_inverse_frequency_weights
from smartmol.utils import device_from_arg, save_json, seed_everything

CLASS_NAMES = ("ACTIVATOR", "INHIBITOR")
MODEL_ID = "B3"


class DirectAffinityRegressor(nn.Module):
    """B3 encoder followed by the direct affinity regression head used in v7."""

    def __init__(self, cfg: BenchmarkModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = BenchmarkInteractionEncoder(cfg)
        h = cfg.hidden_dim
        mid = max(h // 2, 64)
        self.head = nn.Sequential(
            nn.Linear(h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(h, mid),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(mid, 1),
        )

    def forward(self, **inputs):
        z, _ = self.encoder(**inputs)
        return self.head(z).squeeze(-1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Train final B3 models on all eligible activity-direction and affinity data. "
            "The classifier uses a fixed temperature (default 1.0). Classification epochs "
            "can come from completed CV; affinity epochs must be explicit until affinity CV is complete."
        )
    )
    p.add_argument("--arrays-dir", type=Path, default=Path("cache/training_arrays_gine"))
    p.add_argument("--graph-dir", type=Path, default=Path("cache/molecular_graphs"))
    p.add_argument("--esm-segment-dir", type=Path, default=Path("cache/esm2_segments_650m"))
    p.add_argument(
        "--classification-cv-dir",
        type=Path,
        default=Path("runs/five_encoder_model_comparison/protein_cold/B3"),
    )
    p.add_argument(
        "--affinity-cv-dir",
        type=Path,
        default=Path("runs/five_encoder_affinity_comparison/protein_cold/B3"),
    )
    p.add_argument("--outdir", type=Path, default=Path("models/b3_final"))
    p.add_argument("--task", choices=["both", "classification", "affinity"], default="both")
    p.add_argument("--classification-epochs", type=int)
    p.add_argument("--affinity-epochs", type=int)
    p.add_argument(
        "--classification-temperature",
        type=float,
        default=1.0,
        help="Fixed inference temperature stored in the final classifier checkpoint (default: 1.0).",
    )
    p.add_argument(
        "--classification-epoch-fallback",
        type=int,
        default=10,
        help="Used only when classification CV metrics are unavailable and --classification-epochs is omitted.",
    )
    p.add_argument(
        "--use-partial-affinity-cv",
        action="store_true",
        help="Allow median best_epoch from currently completed affinity CV folds. Prefer waiting for all folds.",
    )
    p.add_argument(
        "--expected-cv-folds",
        type=int,
        default=10,
        help="Expected number of CV folds when checking whether affinity CV is complete.",
    )
    p.add_argument("--classification-batch-size", type=int, default=512)
    p.add_argument("--affinity-batch-size", type=int, default=1024)
    p.add_argument("--classification-lr", type=float, default=2e-4)
    p.add_argument("--affinity-lr", type=float, default=2e-4)
    p.add_argument("--classification-weight-decay", type=float, default=1e-3)
    p.add_argument("--affinity-weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.03)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def _median_cv_value(cv_dir: Path, column: str, required: bool = True) -> float | None:
    path = cv_dir / "cv_metrics.csv"
    if not path.exists():
        if required:
            raise FileNotFoundError(
                f"Missing {path}. Supply an explicit epoch value or point to the completed B3 CV directory."
            )
        return None
    df = pd.read_csv(path)
    if column not in df.columns:
        if required:
            raise KeyError(f"Column {column!r} is absent from {path}")
        return None
    values = pd.to_numeric(df[column], errors="coerce").dropna().to_numpy(float)
    if not len(values):
        if required:
            raise ValueError(f"No finite {column} values in {path}")
        return None
    return float(np.median(values))


def _completed_cv_rows(cv_dir: Path, column: str) -> tuple[int, pd.DataFrame | None]:
    path = cv_dir / "cv_metrics.csv"
    if not path.exists():
        return 0, None
    df = pd.read_csv(path)
    if column not in df.columns:
        return 0, df
    valid = pd.to_numeric(df[column], errors="coerce").notna()
    if "fold" in df.columns:
        n = int(df.loc[valid, "fold"].nunique())
    else:
        n = int(valid.sum())
    return n, df


def _load_cv_config(cv_dir: Path, fallback_hidden: int, fallback_dropout: float) -> dict:
    path = cv_dir / "run_config.json"
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        cfg = payload.get("config", payload.get("model_config", {}))
        if isinstance(cfg, dict) and cfg:
            return cfg
    return {
        "model_id": MODEL_ID,
        "hidden_dim": fallback_hidden,
        "graph_layers": 5,
        "protein_layers": 2,
        "protein_heads": 4 if fallback_hidden <= 128 else 8,
        "attention_glimpses": 2,
        "attention_dim": 32 if fallback_hidden <= 128 else 64,
        "cross_attention_heads": 4 if fallback_hidden <= 128 else 8,
        "dropout": fallback_dropout,
        "n_classes": 2,
    }


def _make_config(features: BenchmarkFeatureStore, raw: dict, *, n_classes: int = 2) -> BenchmarkModelConfig:
    valid_names = {f.name for f in fields(BenchmarkModelConfig)}
    clean = {k: v for k, v in raw.items() if k in valid_names}
    clean["model_id"] = MODEL_ID
    clean["atom_cardinalities"] = tuple(features.graph.atom_cardinalities)
    clean["edge_cardinalities"] = tuple(features.graph.edge_cardinalities)
    clean["protein_dim"] = int(features.protein.embedding_dim)
    clean["max_segments"] = int(features.protein.max_segments)
    clean["n_classes"] = int(n_classes)
    return BenchmarkModelConfig(**clean)


def _make_loader(
    rows: np.ndarray,
    arrays: CompactArrays,
    features: BenchmarkFeatureStore,
    task: str,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        RowDataset(rows),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        collate_fn=BenchmarkBatchCollator(arrays, features, task=task),
        drop_last=False,
    )


def _train_classification(args, arrays, features, device) -> dict:
    output = args.outdir / "b3_activity_classifier_final.pt"
    if output.exists() and not args.force:
        print(f"SKIP existing final classifier: {output}", flush=True)
        return {"checkpoint": str(output), "skipped": True}

    labels = np.asarray(arrays["activity_label"])
    eligible = np.flatnonzero((np.asarray(arrays["activity_mask"]) == 1) & (labels < 2))
    if len(eligible) == 0:
        raise ValueError("No eligible ACTIVATOR/INHIBITOR rows")

    if args.classification_epochs is not None:
        epochs = int(args.classification_epochs)
        epoch_source = "command_line"
    else:
        cv_epoch = _median_cv_value(args.classification_cv_dir, "best_epoch", required=False)
        if cv_epoch is None:
            epochs = max(1, int(args.classification_epoch_fallback))
            epoch_source = "classification_epoch_fallback"
        else:
            epochs = max(1, int(round(cv_epoch)))
            epoch_source = str(args.classification_cv_dir / "cv_metrics.csv")

    temperature = float(args.classification_temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("--classification-temperature must be finite and > 0")
    cfg = _make_config(
        features,
        _load_cv_config(args.classification_cv_dir, fallback_hidden=128, fallback_dropout=0.25),
        n_classes=2,
    )
    model = BenchmarkActivityClassifier(cfg).to(device)
    counts, weights_np = sqrt_inverse_frequency_weights(labels[eligible].astype(int), 2)
    weights = torch.tensor(weights_np, dtype=torch.float32, device=device)
    loader = _make_loader(
        eligible,
        arrays,
        features,
        "classification",
        args.classification_batch_size,
        args.num_workers,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.classification_lr, weight_decay=args.classification_weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        losses = []
        correct = total = 0
        for batch in loader:
            y = batch["y"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(**move_benchmark_inputs(batch, device))
                loss = nn.functional.cross_entropy(
                    logits, y, weight=weights, label_smoothing=args.label_smoothing
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
            correct += int((logits.detach().argmax(1) == y).sum().item())
            total += int(y.numel())
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_accuracy": correct / max(total, 1),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "epoch_seconds": float(time.time() - epoch_start),
        }
        history.append(row)
        print(
            f"B3 final classification epoch={epoch}/{epochs} "
            f"loss={row['train_loss']:.5f} acc={row['train_accuracy']:.4f}",
            flush=True,
        )

    pd.DataFrame(history).to_csv(args.outdir / "b3_activity_training_history.csv", index=False)
    metadata = {
        "task": "activity_direction_classification",
        "model_id": MODEL_ID,
        "model_description": MODEL_SPECS[MODEL_ID],
        "n_training_rows": int(len(eligible)),
        "class_names": list(CLASS_NAMES),
        "class_counts": counts.astype(int).tolist(),
        "class_weights": weights_np.tolist(),
        "epochs": int(epochs),
        "epoch_source": epoch_source,
        "temperature": float(temperature),
        "temperature_source": "fixed_command_line_or_default",
        "parameter_count": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "training_seconds": float(time.time() - start),
    }
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": cfg.to_dict(),
            "temperature": float(temperature),
            "class_names": list(CLASS_NAMES),
            "metadata": metadata,
        },
        output,
    )
    save_json(metadata, args.outdir / "b3_activity_classifier_final.json")
    return {"checkpoint": str(output), **metadata}


def _train_affinity(args, arrays, features, device) -> dict:
    output = args.outdir / "b3_affinity_regressor_final.pt"
    if output.exists() and not args.force:
        print(f"SKIP existing final affinity regressor: {output}", flush=True)
        return {"checkpoint": str(output), "skipped": True}

    affinity = np.asarray(arrays["affinity"])
    eligible = np.flatnonzero(
        (np.asarray(arrays["affinity_mask"]) == 1)
        & (np.asarray(arrays["affinity_conflict"]) == 0)
        & np.isfinite(affinity)
    )
    if len(eligible) == 0:
        raise ValueError("No eligible non-conflicting affinity rows")

    if args.affinity_epochs is not None:
        epochs = int(args.affinity_epochs)
        epoch_source = "command_line"
    else:
        completed_folds, _ = _completed_cv_rows(args.affinity_cv_dir, "best_epoch")
        if completed_folds >= int(args.expected_cv_folds):
            epochs = max(1, int(round(_median_cv_value(args.affinity_cv_dir, "best_epoch"))))
            epoch_source = str(args.affinity_cv_dir / "cv_metrics.csv")
        elif args.use_partial_affinity_cv and completed_folds > 0:
            epochs = max(1, int(round(_median_cv_value(args.affinity_cv_dir, "best_epoch"))))
            epoch_source = (
                f"partial_cv_median:{args.affinity_cv_dir / 'cv_metrics.csv'}"
                f" ({completed_folds}/{args.expected_cv_folds} folds)"
            )
            print(
                f"WARNING: using partial affinity CV median from "
                f"{completed_folds}/{args.expected_cv_folds} completed folds: epochs={epochs}",
                flush=True,
            )
        else:
            raise RuntimeError(
                "Affinity CV is not complete and --affinity-epochs was not supplied. "
                f"Detected {completed_folds}/{args.expected_cv_folds} completed folds in "
                f"{args.affinity_cv_dir}. Run classification now with '--task classification', "
                "or supply '--affinity-epochs N'. To deliberately use the currently available "
                "folds, add '--use-partial-affinity-cv'."
            )

    cfg = _make_config(
        features,
        _load_cv_config(args.affinity_cv_dir, fallback_hidden=256, fallback_dropout=0.20),
        n_classes=2,
    )
    model = DirectAffinityRegressor(cfg).to(device)
    targets = affinity[eligible].astype(np.float64)
    target_mean = float(targets.mean())
    target_std = max(float(targets.std(ddof=0)), 1e-6)
    loader = _make_loader(
        eligible,
        arrays,
        features,
        "regression",
        args.affinity_batch_size,
        args.num_workers,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.affinity_lr, weight_decay=args.affinity_weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        losses = []
        sum_abs = 0.0
        n_obs = 0
        for batch in loader:
            y = batch["y"].to(device, non_blocking=True)
            target_norm = (y - target_mean) / target_std
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                pred_norm = model(**move_benchmark_inputs(batch, device))
                loss = nn.functional.huber_loss(pred_norm, target_norm, delta=1.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
            pred = pred_norm.detach().float() * target_std + target_mean
            sum_abs += float(torch.abs(pred - y).sum().cpu())
            n_obs += int(y.numel())
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_huber_loss": float(np.mean(losses)),
            "train_mae": sum_abs / max(n_obs, 1),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "epoch_seconds": float(time.time() - epoch_start),
        }
        history.append(row)
        print(
            f"B3 final affinity epoch={epoch}/{epochs} "
            f"loss={row['train_huber_loss']:.5f} mae={row['train_mae']:.5f}",
            flush=True,
        )

    pd.DataFrame(history).to_csv(args.outdir / "b3_affinity_training_history.csv", index=False)
    metadata = {
        "task": "direct_affinity_regression",
        "model_id": MODEL_ID,
        "model_description": MODEL_SPECS[MODEL_ID],
        "n_training_rows": int(len(eligible)),
        "target_mean": target_mean,
        "target_std": target_std,
        "epochs": int(epochs),
        "epoch_source": epoch_source,
        "parameter_count": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "training_seconds": float(time.time() - start),
        "uses_classifier_soft_labels": False,
    }
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": cfg.to_dict(),
            "target_mean": target_mean,
            "target_std": target_std,
            "metadata": metadata,
        },
        output,
    )
    save_json(metadata, args.outdir / "b3_affinity_regressor_final.json")
    return {"checkpoint": str(output), **metadata}


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = device_from_arg(args.device)
    arrays = CompactArrays(args.arrays_dir)
    features = BenchmarkFeatureStore(
        args.graph_dir, args.esm_segment_dir, MODEL_ID, morgan_dir=None
    )

    manifest = {
        "model_id": MODEL_ID,
        "device": str(device),
        "arrays_dir": str(args.arrays_dir),
        "graph_dir": str(args.graph_dir),
        "esm_segment_dir": str(args.esm_segment_dir),
    }
    if args.task in {"both", "classification"}:
        manifest["classification"] = _train_classification(args, arrays, features, device)
        del features
        if device.type == "cuda":
            torch.cuda.empty_cache()
        features = BenchmarkFeatureStore(
            args.graph_dir, args.esm_segment_dir, MODEL_ID, morgan_dir=None
        )
    if args.task in {"both", "affinity"}:
        manifest["affinity"] = _train_affinity(args, arrays, features, device)

    save_json(manifest, args.outdir / "b3_final_training_manifest.json")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
