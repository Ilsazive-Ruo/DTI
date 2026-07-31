#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smartmol.benchmark_models import (
    BenchmarkActivityClassifier,
    BenchmarkInteractionEncoder,
    BenchmarkModelConfig,
)
from smartmol.data import GraphFeatureStore, SegmentFeatureStore
from smartmol.utils import device_from_arg, save_json, seed_everything

MODEL_ID = "B3"
CLASS_NAMES = ("ACTIVATOR", "INHIBITOR")
VALID_AA = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")


class DirectAffinityRegressor(nn.Module):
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


class PairRows(Dataset):
    def __init__(self, rows: np.ndarray):
        self.rows = np.asarray(rows, dtype=np.int64)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return int(self.rows[index])


class ScreeningCollator:
    def __init__(
        self,
        structure_rows: np.ndarray,
        target_rows: np.ndarray,
        graph_store: GraphFeatureStore,
        protein_store: SegmentFeatureStore,
    ):
        self.structure_rows = np.asarray(structure_rows, dtype=np.int64)
        self.target_rows = np.asarray(target_rows, dtype=np.int64)
        self.graph = graph_store
        self.protein = protein_store

    def __call__(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        srows = self.structure_rows[rows]
        trows = self.target_rows[rows]
        atom_list, edge_index_list, edge_feature_list = [], [], []
        node_ptr = [0]
        offset = 0
        for structure_row in srows:
            atom, edge_index, edge_feature = self.graph.get_graph(int(structure_row))
            atom_list.append(atom)
            edge_index_list.append(edge_index + offset)
            edge_feature_list.append(edge_feature)
            offset += atom.shape[0]
            node_ptr.append(offset)
        atom_features = np.concatenate(atom_list, axis=0)
        edge_index = (
            np.concatenate(edge_index_list, axis=1)
            if edge_index_list
            else np.empty((2, 0), dtype=np.int64)
        )
        edge_features = (
            np.concatenate(edge_feature_list, axis=0)
            if edge_feature_list
            else np.empty((0, len(self.graph.edge_cardinalities)), dtype=np.int64)
        )
        return {
            "screen_row": torch.from_numpy(rows.copy()),
            "atom_features": torch.from_numpy(atom_features),
            "edge_index": torch.from_numpy(edge_index),
            "edge_features": torch.from_numpy(edge_features),
            "node_ptr": torch.tensor(node_ptr, dtype=torch.long),
            "protein_segments": torch.from_numpy(
                np.asarray(self.protein.embeddings[trows], dtype=np.float32)
            ),
            "protein_mask": torch.from_numpy(
                np.asarray(self.protein.mask[trows], dtype=np.bool_)
            ),
            "protein_segment_lengths": torch.from_numpy(
                np.asarray(self.protein.lengths[trows], dtype=np.float32)
            ),
        }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Predict activity direction and affinity for candidate compound-protein pairs "
            "using independently trained final B3 models."
        )
    )
    p.add_argument("--input", required=True, type=Path, help="CSV/TSV with one compound-protein pair per row")
    p.add_argument("--output", required=True, type=Path, help="All predictions CSV")
    p.add_argument("--screened-output", type=Path, help="Filtered/ranked predictions CSV")
    p.add_argument("--smiles-column", default="smiles")
    p.add_argument("--sequence-column", default="protein_sequence")
    p.add_argument("--classification-checkpoint", type=Path, default=Path("models/b3_final/b3_activity_classifier_final.pt"))
    p.add_argument("--affinity-checkpoint", type=Path, default=Path("models/b3_final/b3_affinity_regressor_final.pt"))
    p.add_argument("--esm-model", default="models/esm2_t33_650M_UR50D")
    p.add_argument("--feature-cache-dir", type=Path)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--esm-batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--desired-direction", choices=["activator", "inhibitor", "either"], default="either")
    p.add_argument("--min-direction-prob", type=float, default=0.0)
    p.add_argument("--min-affinity", type=float)
    p.add_argument("--affinity-order", choices=["desc", "asc"], default="desc")
    p.add_argument("--top-k", type=int, default=0, help="0 keeps all passing rows")
    p.add_argument("--max-pairs", type=int, default=5_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force-features", action="store_true")
    p.add_argument("--quiet-rdkit", action="store_true")
    return p.parse_args()


def _read_table(path: Path) -> pd.DataFrame:
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    return pd.read_csv(path, sep=sep, low_memory=False)


def _canonical_parent_smiles(value: object) -> tuple[str | None, str | None]:
    text = "" if pd.isna(value) else str(value).strip()
    if not text:
        return None, "EMPTY_SMILES"
    mol = Chem.MolFromSmiles(text, sanitize=True)
    if mol is None:
        return None, "INVALID_SMILES"
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        mol = rdMolStandardize.FragmentParent(mol)
    except Exception:
        fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if fragments:
            mol = max(fragments, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms()))
    try:
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), None
    except Exception:
        return None, "SMILES_STANDARDIZATION_FAILED"


def _clean_sequence(value: object) -> tuple[str | None, str | None]:
    text = "" if pd.isna(value) else "".join(str(value).split()).upper().replace("*", "")
    if not text:
        return None, "EMPTY_SEQUENCE"
    cleaned = "".join(char if char in VALID_AA else "X" for char in text)
    return cleaned, None


def _short_hash(prefix: str, text: str) -> str:
    return f"{prefix}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:20]}"


def _feature_signature(valid_df: pd.DataFrame, esm_model: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(str(esm_model).encode())
    for text in sorted(valid_df["_canonical_smiles"].unique()):
        hasher.update(b"S\0" + text.encode())
    for text in sorted(valid_df["_clean_sequence"].unique()):
        hasher.update(b"T\0" + text.encode())
    return hasher.hexdigest()


def _run(command: list[str]) -> None:
    print(">>> " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def _prepare_features(valid_df: pd.DataFrame, cache_dir: Path, args) -> tuple[Path, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    graph_dir = cache_dir / "graphs"
    esm_dir = cache_dir / "esm_segments"
    joint_path = cache_dir / "screening_joint.csv"
    manifest_path = cache_dir / "feature_manifest.json"
    signature = _feature_signature(valid_df, args.esm_model)

    reuse = False
    if manifest_path.exists() and not args.force_features:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            reuse = (
                manifest.get("signature") == signature
                and (graph_dir / "graph_meta.json").exists()
                and (esm_dir / "esm_segment_meta.json").exists()
            )
        except Exception:
            reuse = False
    if reuse:
        print(f"Reusing screening feature cache: {cache_dir}", flush=True)
        return graph_dir, esm_dir

    for directory in (graph_dir, esm_dir):
        if directory.exists():
            shutil.rmtree(directory)
    unique_joint = valid_df[
        ["_structure_id", "_canonical_smiles", "_target_sequence_id", "_clean_sequence"]
    ].drop_duplicates().rename(
        columns={
            "_structure_id": "structure_id",
            "_canonical_smiles": "smiles_canonical_parent",
            "_target_sequence_id": "target_sequence_id",
            "_clean_sequence": "protein_sequence_model",
        }
    )
    unique_joint.to_csv(joint_path, index=False)

    graph_cmd = [
        sys.executable,
        str(ROOT / "scripts/01_cache_molecular_graphs.py"),
        "--joint",
        str(joint_path),
        "--outdir",
        str(graph_dir),
        "--quiet-rdkit",
    ]
    _run(graph_cmd)
    esm_cmd = [
        sys.executable,
        str(ROOT / "scripts/02_cache_esm2_segments.py"),
        "--joint",
        str(joint_path),
        "--outdir",
        str(esm_dir),
        "--model-name",
        str(args.esm_model),
        "--batch-size",
        str(args.esm_batch_size),
        "--device",
        str(args.device),
        "--dtype",
        "float16",
    ]
    _run(esm_cmd)
    save_json(
        {
            "signature": signature,
            "esm_model": str(args.esm_model),
            "n_pairs": int(len(valid_df)),
            "n_structures": int(valid_df["_structure_id"].nunique()),
            "n_targets": int(valid_df["_target_sequence_id"].nunique()),
        },
        manifest_path,
    )
    return graph_dir, esm_dir


def _load_torch(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _config_from_checkpoint(payload: dict) -> BenchmarkModelConfig:
    raw = dict(payload["model_config"])
    raw["model_id"] = MODEL_ID
    valid = {field.name for field in fields(BenchmarkModelConfig)}
    raw = {k: v for k, v in raw.items() if k in valid}
    for key in ("atom_cardinalities", "edge_cardinalities"):
        if key in raw:
            raw[key] = tuple(raw[key])
    return BenchmarkModelConfig(**raw)


def _move_inputs(batch: dict, device: torch.device) -> dict:
    names = (
        "atom_features",
        "edge_index",
        "edge_features",
        "node_ptr",
        "protein_segments",
        "protein_mask",
        "protein_segment_lengths",
    )
    return {name: batch[name].to(device, non_blocking=True) for name in names}


def main() -> None:
    args = parse_args()
    if args.quiet_rdkit:
        RDLogger.DisableLog("rdApp.*")
    seed_everything(args.seed)
    device = device_from_arg(args.device)

    df = _read_table(args.input)
    if len(df) > args.max_pairs:
        raise ValueError(f"Input has {len(df):,} pairs, exceeding --max-pairs={args.max_pairs:,}")
    for column in (args.smiles_column, args.sequence_column):
        if column not in df.columns:
            raise KeyError(f"Required column {column!r} not found in {args.input}")

    canonical, sequences, statuses = [], [], []
    for smiles, sequence in zip(df[args.smiles_column], df[args.sequence_column]):
        smi, smi_error = _canonical_parent_smiles(smiles)
        seq, seq_error = _clean_sequence(sequence)
        canonical.append(smi)
        sequences.append(seq)
        statuses.append(smi_error or seq_error or "VALID")
    df = df.copy()
    df["_screen_row"] = np.arange(len(df), dtype=np.int64)
    df["_canonical_smiles"] = canonical
    df["_clean_sequence"] = sequences
    df["screen_status"] = statuses
    valid_mask = df["screen_status"].eq("VALID")
    valid_df = df.loc[valid_mask].copy()
    if valid_df.empty:
        df.to_csv(args.output, index=False)
        raise ValueError("No valid compound-protein pair remains after input validation")

    valid_df["_structure_id"] = valid_df["_canonical_smiles"].map(lambda x: _short_hash("S", x))
    valid_df["_target_sequence_id"] = valid_df["_clean_sequence"].map(lambda x: _short_hash("T", x))
    cache_dir = args.feature_cache_dir or args.output.parent / f"{args.output.stem}_feature_cache"
    graph_dir, esm_dir = _prepare_features(valid_df, cache_dir, args)

    graph_map = pd.read_csv(graph_dir / "structure_map.csv.gz")
    target_map = pd.read_csv(esm_dir / "target_map.csv.gz")
    structure_lookup = dict(
        zip(
            graph_map.loc[graph_map["graph_valid"].eq(1), "structure_id"].astype(str),
            graph_map.loc[graph_map["graph_valid"].eq(1), "row_index"].astype(int),
        )
    )
    target_lookup = dict(zip(target_map["target_sequence_id"].astype(str), target_map["row_index"].astype(int)))
    valid_df["_structure_row"] = valid_df["_structure_id"].map(structure_lookup)
    valid_df["_target_row"] = valid_df["_target_sequence_id"].map(target_lookup)
    missing = valid_df["_structure_row"].isna() | valid_df["_target_row"].isna()
    if missing.any():
        failed_rows = valid_df.loc[missing, "_screen_row"].to_numpy(int)
        df.loc[df["_screen_row"].isin(failed_rows), "screen_status"] = "FEATURE_BUILD_FAILED"
        valid_df = valid_df.loc[~missing].copy()
    if valid_df.empty:
        df.to_csv(args.output, index=False)
        raise ValueError("Feature generation failed for all valid input rows")

    cls_payload = _load_torch(args.classification_checkpoint, device)
    aff_payload = _load_torch(args.affinity_checkpoint, device)
    cls_cfg = _config_from_checkpoint(cls_payload)
    aff_cfg = _config_from_checkpoint(aff_payload)
    if cls_cfg.model_id != MODEL_ID or aff_cfg.model_id != MODEL_ID:
        raise ValueError("Both checkpoints must be B3 models")
    classifier = BenchmarkActivityClassifier(cls_cfg).to(device)
    classifier.load_state_dict(cls_payload["model_state"])
    classifier.eval()
    regressor = DirectAffinityRegressor(aff_cfg).to(device)
    regressor.load_state_dict(aff_payload["model_state"])
    regressor.eval()
    temperature = float(cls_payload.get("temperature", cls_payload.get("metadata", {}).get("temperature", 1.0)))
    target_mean = float(aff_payload.get("target_mean", aff_payload.get("metadata", {}).get("target_mean")))
    target_std = float(aff_payload.get("target_std", aff_payload.get("metadata", {}).get("target_std")))

    graph_store = GraphFeatureStore(graph_dir)
    protein_store = SegmentFeatureStore(esm_dir)
    structure_rows = valid_df["_structure_row"].to_numpy(np.int64)
    target_rows = valid_df["_target_row"].to_numpy(np.int64)
    local_rows = np.arange(len(valid_df), dtype=np.int64)
    loader = DataLoader(
        PairRows(local_rows),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        collate_fn=ScreeningCollator(structure_rows, target_rows, graph_store, protein_store),
        drop_last=False,
    )

    prob_act = np.full(len(valid_df), np.nan, dtype=np.float32)
    prob_inh = np.full(len(valid_df), np.nan, dtype=np.float32)
    affinity_pred = np.full(len(valid_df), np.nan, dtype=np.float32)
    with torch.inference_mode():
        for batch in loader:
            local = batch["screen_row"].numpy()
            inputs = _move_inputs(batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = classifier(**inputs)
                pred_norm = regressor(**inputs)
            probability = torch.softmax(logits.float() / temperature, dim=1).cpu().numpy()
            affinity = (pred_norm.float().cpu().numpy() * target_std + target_mean)
            prob_act[local] = probability[:, 0]
            prob_inh[local] = probability[:, 1]
            affinity_pred[local] = affinity

    result_rows = valid_df["_screen_row"].to_numpy(np.int64)
    df["canonical_smiles_model"] = df["_canonical_smiles"]
    df["protein_sequence_length_model"] = df["_clean_sequence"].map(
        lambda x: len(x) if isinstance(x, str) else np.nan
    )
    df["p_activator"] = np.nan
    df["p_inhibitor"] = np.nan
    df["predicted_direction"] = pd.NA
    df["direction_confidence"] = np.nan
    df["direction_margin"] = np.nan
    df["predicted_affinity"] = np.nan
    df.loc[result_rows, "p_activator"] = prob_act
    df.loc[result_rows, "p_inhibitor"] = prob_inh
    df.loc[result_rows, "predicted_affinity"] = affinity_pred
    predicted_class = np.where(prob_act >= prob_inh, "ACTIVATOR", "INHIBITOR")
    confidence = np.maximum(prob_act, prob_inh)
    margin = np.abs(prob_act - prob_inh)
    df.loc[result_rows, "predicted_direction"] = predicted_class
    df.loc[result_rows, "direction_confidence"] = confidence
    df.loc[result_rows, "direction_margin"] = margin

    if args.desired_direction == "activator":
        df["desired_direction_probability"] = df["p_activator"]
    elif args.desired_direction == "inhibitor":
        df["desired_direction_probability"] = df["p_inhibitor"]
    else:
        df["desired_direction_probability"] = df[["p_activator", "p_inhibitor"]].max(axis=1)

    internal = ["_screen_row", "_canonical_smiles", "_clean_sequence"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=[c for c in internal if c in df.columns]).to_csv(args.output, index=False)

    selected = df.loc[df["screen_status"].eq("VALID")].copy()
    selected = selected.loc[selected["desired_direction_probability"] >= args.min_direction_prob]
    if args.min_affinity is not None:
        if args.affinity_order == "desc":
            selected = selected.loc[selected["predicted_affinity"] >= args.min_affinity]
        else:
            selected = selected.loc[selected["predicted_affinity"] <= args.min_affinity]
    selected = selected.sort_values(
        ["predicted_affinity", "desired_direction_probability"],
        ascending=[args.affinity_order == "asc", False],
        kind="stable",
    )
    if args.top_k > 0:
        selected = selected.head(args.top_k)
    selected.insert(0, "screening_rank", np.arange(1, len(selected) + 1, dtype=np.int64))
    screened_output = args.screened_output or args.output.with_name(args.output.stem + "_screened.csv")
    selected.drop(columns=[c for c in internal if c in selected.columns]).to_csv(screened_output, index=False)

    summary = {
        "input": str(args.input),
        "all_predictions": str(args.output),
        "screened_predictions": str(screened_output),
        "n_input": int(len(df)),
        "n_valid_predicted": int(df["screen_status"].eq("VALID").sum()),
        "n_screened": int(len(selected)),
        "desired_direction": args.desired_direction,
        "min_direction_prob": args.min_direction_prob,
        "min_affinity": args.min_affinity,
        "affinity_order": args.affinity_order,
        "classification_checkpoint": str(args.classification_checkpoint),
        "affinity_checkpoint": str(args.affinity_checkpoint),
        "temperature": temperature,
        "affinity_target_mean": target_mean,
        "affinity_target_std": target_std,
        "feature_cache_dir": str(cache_dir),
    }
    save_json(summary, args.output.with_suffix(".summary.json"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
