from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import CompactArrays, GraphFeatureStore, SegmentFeatureStore


MODEL_REQUIREMENTS = {
    'B0': {'graph': False, 'morgan': True},
    'B1': {'graph': True, 'morgan': False},
    'B2': {'graph': True, 'morgan': False},
    'B3': {'graph': True, 'morgan': False},
    'B4': {'graph': True, 'morgan': False},
}


class MorganFeatureStore:
    """Packed Morgan fingerprints indexed by structure_row."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        with open(self.root / 'morgan_meta.json', encoding='utf-8') as f:
            self.meta = json.load(f)
        self.n_bits = int(self.meta['n_bits'])
        self.packed = np.load(self.root / 'morgan_packed.npy', mmap_mode='r')
        self.valid = np.load(self.root / 'morgan_valid.npy', mmap_mode='r')
        expected_bytes = (self.n_bits + 7) // 8
        if self.packed.ndim != 2 or self.packed.shape[1] != expected_bytes:
            raise ValueError('Unexpected packed Morgan fingerprint shape')

    def get_batch(self, structure_rows: np.ndarray) -> np.ndarray:
        structure_rows = np.asarray(structure_rows, dtype=np.int64)
        if np.any(np.asarray(self.valid[structure_rows]) != 1):
            bad = structure_rows[np.asarray(self.valid[structure_rows]) != 1][:5]
            raise ValueError(f'Invalid Morgan fingerprint rows: {bad.tolist()}')
        packed = np.asarray(self.packed[structure_rows], dtype=np.uint8)
        bits = np.unpackbits(packed, axis=1, bitorder='little')[:, :self.n_bits]
        return bits.astype(np.float32, copy=False)


class BenchmarkFeatureStore:
    def __init__(
        self,
        graph_dir: str | Path,
        esm_segment_dir: str | Path,
        model_id: str,
        morgan_dir: Optional[str | Path] = None,
    ):
        if model_id not in MODEL_REQUIREMENTS:
            raise ValueError(f'Unknown model_id: {model_id}')
        req = MODEL_REQUIREMENTS[model_id]
        self.model_id = model_id
        self.graph = GraphFeatureStore(graph_dir) if req['graph'] else None
        self.protein = SegmentFeatureStore(esm_segment_dir)
        if req['morgan']:
            if morgan_dir is None:
                raise ValueError(f'{model_id} requires --morgan-dir')
            self.morgan = MorganFeatureStore(morgan_dir)
        else:
            self.morgan = None


class RowDataset(Dataset):
    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype=np.int64)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return int(self.rows[idx])


class BenchmarkBatchCollator:
    def __init__(
        self,
        arrays: CompactArrays,
        features: BenchmarkFeatureStore,
        task: str,
        confidence_features: Optional[np.ndarray] = None,
    ):
        self.a = arrays
        self.f = features
        self.task = task
        self.confidence_features = confidence_features
        self.req = MODEL_REQUIREMENTS[features.model_id]

    def _graph_batch(self, structure_rows: np.ndarray):
        atom_list, edge_index_list, edge_feature_list = [], [], []
        node_ptr = [0]
        node_offset = 0
        for structure_row in structure_rows:
            atom, edge_index, edge_feature = self.f.graph.get_graph(int(structure_row))
            atom_list.append(atom)
            edge_index_list.append(edge_index + node_offset)
            edge_feature_list.append(edge_feature)
            node_offset += atom.shape[0]
            node_ptr.append(node_offset)
        atom_features = np.concatenate(atom_list, axis=0)
        edge_index = np.concatenate(edge_index_list, axis=1) if edge_index_list else np.empty((2, 0), dtype=np.int64)
        edge_features = np.concatenate(edge_feature_list, axis=0) if edge_feature_list else np.empty((0, len(self.f.graph.edge_cardinalities)), dtype=np.int64)
        return {
            'atom_features': torch.from_numpy(atom_features),
            'edge_index': torch.from_numpy(edge_index),
            'edge_features': torch.from_numpy(edge_features),
            'node_ptr': torch.tensor(node_ptr, dtype=torch.long),
        }

    def __call__(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        structure_rows = np.asarray(self.a['structure_row'][rows], dtype=np.int64)
        target_rows = np.asarray(self.a['target_row'][rows], dtype=np.int64)
        batch = {
            'row_id': torch.from_numpy(rows.copy()),
            'protein_segments': torch.from_numpy(np.asarray(self.f.protein.embeddings[target_rows], dtype=np.float32)),
            'protein_mask': torch.from_numpy(np.asarray(self.f.protein.mask[target_rows], dtype=np.bool_)),
            'protein_segment_lengths': torch.from_numpy(np.asarray(self.f.protein.lengths[target_rows], dtype=np.float32)),
        }
        if self.req['graph']:
            batch.update(self._graph_batch(structure_rows))
        if self.req['morgan']:
            batch['morgan_fp'] = torch.from_numpy(self.f.morgan.get_batch(structure_rows))

        if self.task == 'classification':
            batch['y'] = torch.from_numpy(np.asarray(self.a['activity_label'][rows], dtype=np.int64))
        elif self.task == 'regression':
            batch['y'] = torch.from_numpy(np.asarray(self.a['affinity'][rows], dtype=np.float32))
            if self.confidence_features is not None:
                batch['confidence_features'] = torch.from_numpy(np.asarray(self.confidence_features[rows], dtype=np.float32))
        else:
            raise ValueError(f'Unknown task: {self.task}')
        return batch


def move_benchmark_inputs(batch, device):
    names = [
        'atom_features', 'edge_index', 'edge_features', 'node_ptr',
        'morgan_fp', 'protein_segments', 'protein_mask', 'protein_segment_lengths',
    ]
    return {
        name: batch[name].to(device, non_blocking=True)
        for name in names if name in batch
    }
