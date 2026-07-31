#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger


ATOM_FEATURE_NAMES = [
    'atomic_num', 'degree', 'formal_charge', 'chirality',
    'total_h', 'hybridization', 'aromatic', 'in_ring',
]
EDGE_FEATURE_NAMES = [
    'bond_type', 'stereo', 'conjugated', 'in_ring', 'bond_dir',
]

HYBRIDIZATION_MAP = {
    Chem.rdchem.HybridizationType.UNSPECIFIED: 0,
    Chem.rdchem.HybridizationType.S: 1,
    Chem.rdchem.HybridizationType.SP: 2,
    Chem.rdchem.HybridizationType.SP2: 3,
    Chem.rdchem.HybridizationType.SP3: 4,
    Chem.rdchem.HybridizationType.SP3D: 5,
    Chem.rdchem.HybridizationType.SP3D2: 6,
    Chem.rdchem.HybridizationType.OTHER: 7,
}
BOND_TYPE_MAP = {
    Chem.rdchem.BondType.SINGLE: 0,
    Chem.rdchem.BondType.DOUBLE: 1,
    Chem.rdchem.BondType.TRIPLE: 2,
    Chem.rdchem.BondType.AROMATIC: 3,
}


def atom_features(atom: Chem.Atom) -> list[int]:
    return [
        min(max(int(atom.GetAtomicNum()), 0), 118),
        min(max(int(atom.GetDegree()), 0), 10),
        min(max(int(atom.GetFormalCharge()) + 5, 0), 10),
        min(max(int(atom.GetChiralTag()), 0), 8),
        min(max(int(atom.GetTotalNumHs()), 0), 8),
        HYBRIDIZATION_MAP.get(atom.GetHybridization(), 7),
        int(atom.GetIsAromatic()),
        int(atom.IsInRing()),
    ]


def edge_features(bond: Chem.Bond) -> list[int]:
    return [
        BOND_TYPE_MAP.get(bond.GetBondType(), 4),
        min(max(int(bond.GetStereo()), 0), 8),
        int(bond.GetIsConjugated()),
        int(bond.IsInRing()),
        min(max(int(bond.GetBondDir()), 0), 8),
    ]


def mol_to_graph(smiles: str):
    mol = Chem.MolFromSmiles(str(smiles), sanitize=True)
    if mol is None:
        raise ValueError('RDKIT_PARSE_FAILED')
    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol)
    atoms = np.asarray([atom_features(a) for a in mol.GetAtoms()], dtype=np.int16)
    src, dst, eattr = [], [], []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ef = edge_features(bond)
        src.extend([u, v]); dst.extend([v, u]); eattr.extend([ef, ef])
    if src:
        edge_index = np.asarray([src, dst], dtype=np.int32)
        edge_attr = np.asarray(eattr, dtype=np.int16)
    else:
        edge_index = np.empty((2, 0), dtype=np.int32)
        edge_attr = np.empty((0, len(EDGE_FEATURE_NAMES)), dtype=np.int16)
    return atoms, edge_index, edge_attr


def parse_args():
    p = argparse.ArgumentParser(description='Cache all unique molecules as compact GINE graph arrays.')
    p.add_argument('--joint', required=True, type=Path)
    p.add_argument('--outdir', required=True, type=Path)
    p.add_argument('--quiet-rdkit', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.quiet_rdkit:
        RDLogger.DisableLog('rdApp.*')

    df = pd.read_csv(
        args.joint,
        usecols=['structure_id', 'smiles_canonical_parent'],
        low_memory=False,
    ).drop_duplicates('structure_id').reset_index(drop=True)

    atom_counts = np.zeros(len(df), dtype=np.int32)
    edge_counts = np.zeros(len(df), dtype=np.int32)
    valid = np.zeros(len(df), dtype=np.uint8)
    errors = []

    # Pass 1: determine exact storage sizes.
    for i, row in df.iterrows():
        try:
            atoms, edge_index, _ = mol_to_graph(row['smiles_canonical_parent'])
            atom_counts[i] = atoms.shape[0]
            edge_counts[i] = edge_index.shape[1]
            valid[i] = 1
        except Exception as exc:
            errors.append({'row_index': int(i), 'structure_id': str(row['structure_id']), 'error': str(exc)})
        if (i + 1) % 100000 == 0:
            print(f'pass1 {i+1:,}/{len(df):,}')

    atom_offsets = np.zeros(len(df) + 1, dtype=np.int64)
    edge_offsets = np.zeros(len(df) + 1, dtype=np.int64)
    atom_offsets[1:] = np.cumsum(atom_counts, dtype=np.int64)
    edge_offsets[1:] = np.cumsum(edge_counts, dtype=np.int64)

    atoms_mm = np.lib.format.open_memmap(
        args.outdir / 'atom_features.npy', mode='w+', dtype=np.int16,
        shape=(int(atom_offsets[-1]), len(ATOM_FEATURE_NAMES)),
    )
    edge_index_mm = np.lib.format.open_memmap(
        args.outdir / 'edge_index.npy', mode='w+', dtype=np.int32,
        shape=(2, int(edge_offsets[-1])),
    )
    edge_attr_mm = np.lib.format.open_memmap(
        args.outdir / 'edge_features.npy', mode='w+', dtype=np.int16,
        shape=(int(edge_offsets[-1]), len(EDGE_FEATURE_NAMES)),
    )

    # Pass 2: write graph arrays.
    for i, row in df.iterrows():
        if valid[i] == 0:
            continue
        atoms, edge_index, edge_attr = mol_to_graph(row['smiles_canonical_parent'])
        a0, a1 = int(atom_offsets[i]), int(atom_offsets[i + 1])
        e0, e1 = int(edge_offsets[i]), int(edge_offsets[i + 1])
        atoms_mm[a0:a1] = atoms
        edge_index_mm[:, e0:e1] = edge_index
        edge_attr_mm[e0:e1] = edge_attr
        if (i + 1) % 100000 == 0:
            print(f'pass2 {i+1:,}/{len(df):,}')

    atoms_mm.flush(); edge_index_mm.flush(); edge_attr_mm.flush()
    np.save(args.outdir / 'atom_offsets.npy', atom_offsets)
    np.save(args.outdir / 'edge_offsets.npy', edge_offsets)
    np.save(args.outdir / 'graph_valid.npy', valid)

    map_df = pd.DataFrame({
        'row_index': np.arange(len(df), dtype=np.int64),
        'structure_id': df['structure_id'].astype(str),
        'smiles_canonical_parent': df['smiles_canonical_parent'].astype(str),
        'n_atoms': atom_counts,
        'n_directed_edges': edge_counts,
        'graph_valid': valid,
    })
    map_df.to_csv(args.outdir / 'structure_map.csv.gz', index=False, compression='gzip')
    pd.DataFrame(errors).to_csv(args.outdir / 'graph_errors.csv', index=False)

    meta = {
        'n_structures': int(len(df)),
        'n_valid_graphs': int(valid.sum()),
        'n_invalid_graphs': int((valid == 0).sum()),
        'total_atoms': int(atom_offsets[-1]),
        'total_directed_edges': int(edge_offsets[-1]),
        'atom_feature_names': ATOM_FEATURE_NAMES,
        'edge_feature_names': EDGE_FEATURE_NAMES,
        'atom_feature_cardinalities': [119, 11, 11, 9, 9, 8, 2, 2],
        'edge_feature_cardinalities': [5, 9, 2, 2, 9],
        'dtype': {'atom_features': 'int16', 'edge_index': 'int32', 'edge_features': 'int16'},
    }
    with open(args.outdir / 'graph_meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
