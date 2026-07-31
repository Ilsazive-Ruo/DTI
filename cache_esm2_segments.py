#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


def partition_sequence(seq: str, target_segment_residues: int, max_segments: int):
    length = len(seq)
    n_segments = min(max_segments, max(1, math.ceil(length / target_segment_residues)))
    boundaries = np.linspace(0, length, n_segments + 1, dtype=int)
    return [(seq[boundaries[i]:boundaries[i + 1]], boundaries[i], boundaries[i + 1]) for i in range(n_segments)]


def split_region(region: str, max_model_residues: int):
    return [region[i:i + max_model_residues] for i in range(0, len(region), max_model_residues)] or ['X']


def parse_args():
    p = argparse.ArgumentParser(description='Cache fixed-size segment-level ESM-2 protein representations.')
    p.add_argument('--joint', required=True, type=Path)
    p.add_argument('--outdir', required=True, type=Path)
    p.add_argument('--model-name', default='facebook/esm2_t33_650M_UR50D')
    p.add_argument('--target-segment-residues', type=int, default=256)
    p.add_argument('--max-segments', type=int, default=16)
    p.add_argument('--max-model-residues', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--device', default='auto')
    p.add_argument('--dtype', choices=['float16', 'float32'], default='float16')
    return p.parse_args()


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(
        args.joint,
        usecols=['target_sequence_id', 'protein_sequence_model'],
        low_memory=False,
    ).drop_duplicates('target_sequence_id').reset_index(drop=True)

    device = torch.device(
        ('cuda' if torch.cuda.is_available() else 'cpu')
        if args.device == 'auto' else args.device
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(device).eval()
    hidden = int(model.config.hidden_size)

    out_dtype = np.float16 if args.dtype == 'float16' else np.float32
    embeddings = np.lib.format.open_memmap(
        args.outdir / 'segment_embeddings.npy', mode='w+', dtype=out_dtype,
        shape=(len(df), args.max_segments, hidden),
    )
    embeddings[:] = 0
    segment_mask = np.zeros((len(df), args.max_segments), dtype=np.uint8)
    segment_lengths = np.zeros((len(df), args.max_segments), dtype=np.int32)
    n_segments_arr = np.zeros(len(df), dtype=np.int16)
    sequence_lengths = df['protein_sequence_model'].astype(str).str.len().to_numpy(np.int32)

    queue_seq: list[str] = []
    queue_keys: list[tuple[int, int]] = []
    queue_weights: list[float] = []
    pending: dict[tuple[int, int], dict] = {}
    processed_chunks = 0

    @torch.no_grad()
    def flush():
        nonlocal queue_seq, queue_keys, queue_weights, processed_chunks
        if not queue_seq:
            return
        toks = tokenizer(queue_seq, return_tensors='pt', padding=True, truncation=False)
        toks = {k: v.to(device) for k, v in toks.items()}
        amp_enabled = device.type == 'cuda'
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            h = model(**toks).last_hidden_state
        mask = toks['attention_mask'].bool()
        # Remove beginning/end special tokens from pooling.
        mask[:, 0] = False
        last = toks['attention_mask'].sum(dim=1) - 1
        mask[torch.arange(mask.shape[0], device=device), last] = False
        denom = mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
        pooled = ((h * mask.unsqueeze(-1)).sum(dim=1) / denom).float().cpu().numpy()

        for key, vec, weight in zip(queue_keys, pooled, queue_weights):
            item = pending[key]
            item['sum'] += vec * weight
            item['weight'] += weight
            item['remaining'] -= 1
            if item['remaining'] == 0:
                seq_idx, seg_idx = key
                embeddings[seq_idx, seg_idx] = (item['sum'] / max(item['weight'], 1.0)).astype(out_dtype)
                segment_mask[seq_idx, seg_idx] = 1
                del pending[key]
        processed_chunks += len(queue_seq)
        queue_seq, queue_keys, queue_weights = [], [], []

    for seq_idx, seq in enumerate(df['protein_sequence_model'].fillna('').astype(str)):
        seq = ''.join(seq.split()).upper() or 'X'
        regions = partition_sequence(seq, args.target_segment_residues, args.max_segments)
        n_segments_arr[seq_idx] = len(regions)
        for seg_idx, (region, start, end) in enumerate(regions):
            chunks = split_region(region, args.max_model_residues)
            segment_lengths[seq_idx, seg_idx] = end - start
            key = (seq_idx, seg_idx)
            pending[key] = {
                'sum': np.zeros(hidden, dtype=np.float32),
                'weight': 0.0,
                'remaining': len(chunks),
            }
            for chunk in chunks:
                queue_seq.append(chunk)
                queue_keys.append(key)
                queue_weights.append(float(len(chunk)))
                if len(queue_seq) >= args.batch_size:
                    flush()
        if (seq_idx + 1) % 250 == 0:
            flush()
            print(f'{seq_idx+1:,}/{len(df):,} sequences; {processed_chunks:,} chunks')
    flush()
    if pending:
        raise RuntimeError(f'Unfinished segment accumulators: {len(pending)}')

    embeddings.flush()
    np.save(args.outdir / 'segment_mask.npy', segment_mask)
    np.save(args.outdir / 'segment_lengths.npy', segment_lengths)
    np.save(args.outdir / 'n_segments.npy', n_segments_arr)
    np.save(args.outdir / 'sequence_lengths.npy', sequence_lengths)
    pd.DataFrame({
        'row_index': np.arange(len(df), dtype=np.int64),
        'target_sequence_id': df['target_sequence_id'].astype(str),
        'protein_length': sequence_lengths,
        'n_segments': n_segments_arr,
    }).to_csv(args.outdir / 'target_map.csv.gz', index=False, compression='gzip')

    meta = {
        'model_name': args.model_name,
        'n_sequences': int(len(df)),
        'embedding_dim': hidden,
        'max_segments': args.max_segments,
        'target_segment_residues': args.target_segment_residues,
        'max_model_residues': args.max_model_residues,
        'output_dtype': args.dtype,
        'device': str(device),
        'n_processed_chunks': int(processed_chunks),
        'representation': 'Each token is the length-weighted mean ESM-2 embedding of one contiguous protein segment.',
    }
    with open(args.outdir / 'esm_segment_meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
