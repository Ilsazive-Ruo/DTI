from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class CompactArrays:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        with open(self.root / 'meta.json', encoding='utf-8') as f:
            self.meta = json.load(f)
        self.arrays = {
            name: np.load(self.root / f'{name}.npy', mmap_mode='r')
            for name in self.meta['arrays']
        }
        self.n = int(self.meta['n_pairs'])

    def __getitem__(self, name):
        return self.arrays[name]


class GraphFeatureStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        with open(self.root / 'graph_meta.json', encoding='utf-8') as f:
            self.meta = json.load(f)
        self.atom_features = np.load(self.root / 'atom_features.npy', mmap_mode='r')
        self.edge_index = np.load(self.root / 'edge_index.npy', mmap_mode='r')
        self.edge_features = np.load(self.root / 'edge_features.npy', mmap_mode='r')
        self.atom_offsets = np.load(self.root / 'atom_offsets.npy', mmap_mode='r')
        self.edge_offsets = np.load(self.root / 'edge_offsets.npy', mmap_mode='r')
        self.graph_valid = np.load(self.root / 'graph_valid.npy', mmap_mode='r')
        self.atom_cardinalities = list(self.meta['atom_feature_cardinalities'])
        self.edge_cardinalities = list(self.meta['edge_feature_cardinalities'])

    def get_graph(self, row: int):
        if int(self.graph_valid[row]) != 1:
            raise ValueError(f'Invalid graph row: {row}')
        a0, a1 = int(self.atom_offsets[row]), int(self.atom_offsets[row + 1])
        e0, e1 = int(self.edge_offsets[row]), int(self.edge_offsets[row + 1])
        return (
            np.asarray(self.atom_features[a0:a1], dtype=np.int64),
            np.asarray(self.edge_index[:, e0:e1], dtype=np.int64),
            np.asarray(self.edge_features[e0:e1], dtype=np.int64),
        )


class SegmentFeatureStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        with open(self.root / 'esm_segment_meta.json', encoding='utf-8') as f:
            self.meta = json.load(f)
        self.embeddings = np.load(self.root / 'segment_embeddings.npy', mmap_mode='r')
        self.mask = np.load(self.root / 'segment_mask.npy', mmap_mode='r')
        self.lengths = np.load(self.root / 'segment_lengths.npy', mmap_mode='r')
        self.embedding_dim = int(self.meta['embedding_dim'])
        self.max_segments = int(self.meta['max_segments'])


class FeatureStore:
    def __init__(self, graph_dir: str | Path, esm_segment_dir: str | Path):
        self.graph = GraphFeatureStore(graph_dir)
        self.protein = SegmentFeatureStore(esm_segment_dir)


class RowDataset(Dataset):
    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype=np.int64)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return int(self.rows[idx])


class GraphSegmentBatchCollator:
    def __init__(
        self,
        arrays: CompactArrays,
        features: FeatureStore,
        task: str,
        confidence_features: Optional[np.ndarray] = None,
        source_flag: bool = False,
    ):
        self.a = arrays
        self.f = features
        self.task = task
        self.confidence_features = confidence_features
        self.source_flag = source_flag

    def __call__(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        structure_rows = np.asarray(self.a['structure_row'][rows], dtype=np.int64)
        target_rows = np.asarray(self.a['target_row'][rows], dtype=np.int64)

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
        edge_index = (
            np.concatenate(edge_index_list, axis=1)
            if edge_index_list else np.empty((2, 0), dtype=np.int64)
        )
        edge_features = (
            np.concatenate(edge_feature_list, axis=0)
            if edge_feature_list else np.empty((0, len(self.f.graph.edge_cardinalities)), dtype=np.int64)
        )
        segments = np.asarray(self.f.protein.embeddings[target_rows], dtype=np.float32)
        segment_mask = np.asarray(self.f.protein.mask[target_rows], dtype=np.bool_)
        segment_lengths = np.asarray(self.f.protein.lengths[target_rows], dtype=np.float32)

        batch = {
            'row_id': torch.from_numpy(rows.copy()),
            'atom_features': torch.from_numpy(atom_features),
            'edge_index': torch.from_numpy(edge_index),
            'edge_features': torch.from_numpy(edge_features),
            'node_ptr': torch.tensor(node_ptr, dtype=torch.long),
            'protein_segments': torch.from_numpy(segments),
            'protein_mask': torch.from_numpy(segment_mask),
            'protein_segment_lengths': torch.from_numpy(segment_lengths),
        }
        if self.task == 'classification':
            batch['y'] = torch.from_numpy(
                np.asarray(self.a['activity_label'][rows], dtype=np.int64)
            )
        elif self.task == 'regression':
            batch['y'] = torch.from_numpy(
                np.asarray(self.a['affinity'][rows], dtype=np.float32)
            )
            if self.confidence_features is not None:
                batch['confidence_features'] = torch.from_numpy(
                    np.asarray(self.confidence_features[rows], dtype=np.float32)
                )
            elif self.source_flag:
                batch['confidence_features'] = torch.from_numpy(
                    np.asarray(self.a['has_ctd_evidence'][rows], dtype=np.float32)[:, None]
                )
        return batch
