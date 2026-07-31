from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def move_model_inputs(batch, device):
    return {
        'atom_features': batch['atom_features'].to(device, non_blocking=True),
        'edge_index': batch['edge_index'].to(device, non_blocking=True),
        'edge_features': batch['edge_features'].to(device, non_blocking=True),
        'node_ptr': batch['node_ptr'].to(device, non_blocking=True),
        'protein_segments': batch['protein_segments'].to(device, non_blocking=True),
        'protein_mask': batch['protein_mask'].to(device, non_blocking=True),
    }


def sqrt_inverse_frequency_weights(labels, n_classes):
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    raw = np.sqrt(counts.sum() / np.maximum(n_classes * counts, 1.0))
    raw = raw / max(raw.mean(), 1e-12)
    return counts, raw.astype(np.float32)


def supervised_contrastive_loss(embeddings, labels, temperature=0.1):
    """Supervised contrastive loss for one embedding view per sample.

    Returns zero when the current mini-batch does not contain at least one
    positive pair. This keeps training stable for small or imbalanced batches.
    """
    if embeddings.ndim != 2:
        raise ValueError('embeddings must be [batch, dim]')
    z = F.normalize(embeddings.float(), dim=1)
    labels = labels.view(-1, 1)
    batch_size = z.shape[0]
    if batch_size < 2:
        return z.new_zeros(())

    logits = (z @ z.t()) / float(temperature)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(batch_size, dtype=torch.bool, device=z.device)
    positive_mask = labels.eq(labels.t()) & ~self_mask
    denominator_mask = ~self_mask

    if not positive_mask.any():
        return z.new_zeros(())

    exp_logits = torch.exp(logits) * denominator_mask.float()
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    positives_per_anchor = positive_mask.sum(dim=1)
    valid_anchor = positives_per_anchor > 0
    mean_log_prob_pos = (positive_mask.float() * log_prob).sum(dim=1) / positives_per_anchor.clamp_min(1)
    return -mean_log_prob_pos[valid_anchor].mean()


@torch.no_grad()
def predict_classifier(model, loader, device, temperature=1.0):
    model.eval()
    rows, ys = [], []
    logits_all = []
    attention_entropy, attention_max = [], []
    prototype_logits_all = []

    for batch in loader:
        inputs = move_model_inputs(batch, device)
        output, aux = model(**inputs, return_aux=True)
        rows.append(batch['row_id'].numpy())
        ys.append(batch['y'].numpy())
        logits_all.append(output.float().cpu().numpy())
        attention_entropy.append(aux['attention_entropy'].float().cpu().numpy())
        attention_max.append(aux['attention_max'].float().cpu().numpy())
        if 'prototype_logits' in aux:
            prototype_logits_all.append(aux['prototype_logits'].float().cpu().numpy())

    rows = np.concatenate(rows)
    ys = np.concatenate(ys)
    logits = np.concatenate(logits_all)
    prob = torch.softmax(torch.from_numpy(logits) / float(temperature), dim=1).numpy()
    aux = {
        'attention_entropy': np.concatenate(attention_entropy),
        'attention_max': np.concatenate(attention_max),
    }
    if prototype_logits_all:
        aux['prototype_logits'] = np.concatenate(prototype_logits_all)
    return rows, ys, logits, prob, aux


@torch.no_grad()
def predict_regressor(model, loader, device, mean, std):
    model.eval()
    rows, ys, preds = [], [], []
    aux_all = {
        'base_prediction': [],
        'mechanism_delta': [],
        'learned_gate': [],
        'gate_prior': [],
        'final_gate': [],
        'attention_entropy': [],
        'attention_max': [],
    }
    for batch in loader:
        inputs = move_model_inputs(batch, device)
        confidence = batch.get('confidence_features')
        if confidence is not None:
            confidence = confidence.to(device, non_blocking=True)
        pred, aux = model(**inputs, confidence_features=confidence, return_aux=True)
        rows.append(batch['row_id'].numpy())
        ys.append(batch['y'].numpy())
        preds.append(pred.float().cpu().numpy() * std + mean)
        for name in aux_all:
            value = aux[name].float().cpu().numpy()
            if name in {'base_prediction', 'mechanism_delta'}:
                value = value * std + (mean if name == 'base_prediction' else 0.0)
            aux_all[name].append(value)
    return (
        np.concatenate(rows),
        np.concatenate(ys),
        np.concatenate(preds),
        {name: np.concatenate(parts) for name, parts in aux_all.items()},
    )


def fit_temperature(logits, labels, device):
    logits = torch.as_tensor(logits, dtype=torch.float32, device=device)
    labels = torch.as_tensor(labels, dtype=torch.long, device=device)
    log_t = torch.nn.Parameter(torch.zeros((), device=device))
    optimizer = torch.optim.LBFGS(
        [log_t], lr=0.1, max_iter=100, line_search_fn='strong_wolfe'
    )

    def closure():
        optimizer.zero_grad()
        t = log_t.exp().clamp(0.05, 20.0)
        loss = F.cross_entropy(logits / t, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().clamp(0.05, 20.0).detach().cpu())
