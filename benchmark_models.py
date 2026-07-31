from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


MODEL_SPECS = {
    'B0': 'Morgan fingerprint + global ESM + concatenation',
    'B1': 'Tsubaki-style neural fingerprint GNN + global ESM + concatenation',
    'B2': 'TransformerCPI-inspired GCN + segment ESM + bidirectional cross-attention',
    'B3': 'Gilmer-style edge-conditioned MPNN + global ESM + concatenation',
    'B4': 'GINE + global ESM + concatenation (current C1)',
}


@dataclass
class BenchmarkModelConfig:
    model_id: str = 'B4'
    atom_cardinalities: tuple = (119, 11, 11, 9, 9, 8, 2, 2)
    edge_cardinalities: tuple = (5, 9, 2, 2, 9)
    protein_dim: int = 1280
    max_segments: int = 16
    morgan_bits: int = 2048
    hidden_dim: int = 128
    graph_layers: int = 5
    protein_layers: int = 2
    protein_heads: int = 4
    attention_glimpses: int = 2
    attention_dim: int = 32
    cross_attention_heads: int = 4
    dropout: float = 0.25
    n_classes: int = 2
    confidence_dim: int = 0
    regressor_variant: str = 'baseline'

    def to_dict(self):
        d = asdict(self)
        d['atom_cardinalities'] = list(self.atom_cardinalities)
        d['edge_cardinalities'] = list(self.edge_cardinalities)
        return d


class CategoricalFeatureEncoder(nn.Module):
    def __init__(self, cardinalities, hidden_dim):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(int(c), hidden_dim) for c in cardinalities])
        self.scale = 1.0 / math.sqrt(len(cardinalities))

    def forward(self, x):
        out = 0
        for i, emb in enumerate(self.embeddings):
            out = out + emb(x[:, i].clamp(0, emb.num_embeddings - 1))
        return out * self.scale




def scatter_sum(messages, index, dim_size):
    """AMP-safe sum aggregation over destination indices.

    ``index_add_`` requires the destination and source tensors to have the
    same dtype. Under autocast, message MLPs may emit fp16/bf16 while node
    embeddings from categorical embeddings remain fp32. Build the temporary
    aggregation buffer from ``messages`` and cast back only after reduction.
    """
    out = messages.new_zeros((int(dim_size),) + tuple(messages.shape[1:]))
    if messages.numel():
        out.index_add_(0, index, messages)
    return out

class GINELayer(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(()))
        self.message_norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_embedding):
        if edge_index.numel() == 0:
            aggregated = torch.zeros_like(x)
        else:
            src, dst = edge_index[0], edge_index[1]
            message = F.silu(self.message_norm(x[src] + edge_embedding))
            aggregated = scatter_sum(message, dst, x.shape[0]).to(dtype=x.dtype)
        update = self.mlp((1.0 + self.eps) * x + aggregated)
        return self.out_norm(x + self.dropout(update))




class GCNLayer(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        if edge_index.numel() == 0:
            aggregated = torch.zeros_like(x)
            degree = x.new_ones((x.shape[0], 1))
        else:
            src, dst = edge_index[0], edge_index[1]
            aggregated = scatter_sum(x[src], dst, x.shape[0]).to(dtype=x.dtype)
            degree = x.new_zeros((x.shape[0], 1))
            degree.index_add_(0, dst, x.new_ones((src.shape[0], 1)))
            degree = degree.clamp_min(1.0)
        update = self.self_linear(x) + self.neighbor_linear(aggregated / degree)
        return self.norm(x + self.dropout(F.gelu(update)))


class GCNGraphEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.atom_encoder = CategoricalFeatureEncoder(cfg.atom_cardinalities, cfg.hidden_dim)
        self.layers = nn.ModuleList([GCNLayer(cfg.hidden_dim, cfg.dropout) for _ in range(cfg.graph_layers)])

    def forward(self, atom_features, edge_index, edge_features):
        x = self.atom_encoder(atom_features)
        for layer in self.layers:
            x = layer(x, edge_index)
        return x


class TsubakiFingerprintLayer(nn.Module):
    """Neural fingerprint/radius-subgraph update inspired by Tsubaki et al.

    This is an adapted differentiable implementation over the common cached
    atom/bond features; it is not a byte-for-byte reproduction of the original
    Weisfeiler-Lehman preprocessing pipeline.
    """
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(2 * hidden_dim, 2 * hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(2 * hidden_dim, 2 * hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, edge_embedding):
        if edge_index.numel() == 0:
            aggregated = torch.zeros_like(x)
        else:
            src, dst = edge_index[0], edge_index[1]
            msg = self.message(torch.cat([x[src], edge_embedding], dim=-1))
            aggregated = scatter_sum(msg, dst, x.shape[0]).to(dtype=x.dtype)
        return self.norm(x + self.update(torch.cat([x, aggregated], dim=-1)))


class TsubakiGraphEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.atom_encoder = CategoricalFeatureEncoder(cfg.atom_cardinalities, cfg.hidden_dim)
        self.edge_encoder = CategoricalFeatureEncoder(cfg.edge_cardinalities, cfg.hidden_dim)
        self.layers = nn.ModuleList([TsubakiFingerprintLayer(cfg.hidden_dim, cfg.dropout) for _ in range(cfg.graph_layers)])

    def forward(self, atom_features, edge_index, edge_features):
        x = self.atom_encoder(atom_features)
        e = self.edge_encoder(edge_features) if edge_features.numel() else x.new_empty((0, x.shape[-1]))
        for layer in self.layers:
            x = layer(x, edge_index, e)
        return x


class GilmerMPNNLayer(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.edge_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * hidden_dim),
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, edge_embedding):
        if edge_index.numel() == 0:
            aggregated = torch.zeros_like(x)
        else:
            src, dst = edge_index[0], edge_index[1]
            matrices = self.edge_network(edge_embedding).view(-1, x.shape[-1], x.shape[-1])
            msg = torch.bmm(matrices, x[src].unsqueeze(-1)).squeeze(-1) / math.sqrt(x.shape[-1])
            aggregated = scatter_sum(msg, dst, x.shape[0]).to(dtype=x.dtype)
        return self.norm(self.gru(aggregated, x))


class GilmerMPNNGraphEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.atom_encoder = CategoricalFeatureEncoder(cfg.atom_cardinalities, cfg.hidden_dim)
        self.edge_encoder = CategoricalFeatureEncoder(cfg.edge_cardinalities, cfg.hidden_dim)
        self.layers = nn.ModuleList([GilmerMPNNLayer(cfg.hidden_dim, cfg.dropout) for _ in range(cfg.graph_layers)])

    def forward(self, atom_features, edge_index, edge_features):
        x = self.atom_encoder(atom_features)
        e = self.edge_encoder(edge_features) if edge_features.numel() else x.new_empty((0, x.shape[-1]))
        for layer in self.layers:
            x = layer(x, edge_index, e)
        return x


class GINEGraphEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.atom_encoder = CategoricalFeatureEncoder(cfg.atom_cardinalities, cfg.hidden_dim)
        self.edge_encoder = CategoricalFeatureEncoder(cfg.edge_cardinalities, cfg.hidden_dim)
        self.layers = nn.ModuleList([GINELayer(cfg.hidden_dim, cfg.dropout) for _ in range(cfg.graph_layers)])

    def forward(self, atom_features, edge_index, edge_features):
        x = self.atom_encoder(atom_features)
        edge_embedding = self.edge_encoder(edge_features) if edge_features.numel() else x.new_empty((0, x.shape[-1]))
        for layer in self.layers:
            x = layer(x, edge_index, edge_embedding)
        return x


def pack_nodes(node_embeddings, node_ptr):
    batch_size = node_ptr.numel() - 1
    counts = node_ptr[1:] - node_ptr[:-1]
    max_nodes = int(counts.max().item())
    hidden = node_embeddings.shape[-1]
    dense = node_embeddings.new_zeros((batch_size, max_nodes, hidden))
    mask = torch.zeros((batch_size, max_nodes), dtype=torch.bool, device=node_embeddings.device)
    for i in range(batch_size):
        start, end = int(node_ptr[i]), int(node_ptr[i + 1])
        n = end - start
        dense[i, :n] = node_embeddings[start:end]
        mask[i, :n] = True
    return dense, mask


def masked_mean(x, mask, weights=None):
    if weights is None:
        weights = mask.float()
    else:
        weights = weights.float() * mask.float()
    return (x * weights.unsqueeze(-1)).sum(1) / weights.sum(1).clamp_min(1e-8).unsqueeze(-1)


class MorganEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.hidden_dim
        self.net = nn.Sequential(
            nn.Linear(cfg.morgan_bits, 2 * h), nn.LayerNorm(2 * h), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(2 * h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(cfg.dropout),
        )

    def forward(self, fp):
        return self.net(fp)


class GlobalProteinEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.protein_dim, cfg.hidden_dim), nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(), nn.Dropout(cfg.dropout),
        )

    def forward(self, segments, mask, lengths):
        pooled = masked_mean(segments, mask, lengths)
        return self.net(pooled)


class ProteinSegmentEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(cfg.protein_dim, cfg.hidden_dim), nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(), nn.Dropout(cfg.dropout),
        )
        self.position = nn.Parameter(torch.zeros(1, cfg.max_segments, cfg.hidden_dim))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim, nhead=cfg.protein_heads,
            dim_feedforward=4 * cfg.hidden_dim, dropout=cfg.dropout,
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=cfg.protein_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.hidden_dim)

    def forward(self, segments, mask):
        x = self.input(segments) + self.position[:, :segments.shape[1]]
        x = self.transformer(x, src_key_padding_mask=~mask)
        return self.norm(x) * mask.unsqueeze(-1)


class ConcatFusion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.hidden_dim
        self.net = nn.Sequential(
            nn.Linear(2 * h, 2 * h), nn.LayerNorm(2 * h), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(2 * h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(cfg.dropout),
        )

    def forward(self, drug, protein):
        z = self.net(torch.cat([drug, protein], dim=-1))
        zeros = z.new_zeros(z.shape[0])
        return z, {'attention_entropy': zeros, 'attention_max': zeros}


class BilinearAttentionFusion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, g, d = cfg.hidden_dim, cfg.attention_glimpses, cfg.attention_dim
        self.glimpses, self.attention_dim = g, d
        self.drug_query = nn.Linear(h, g * d, bias=False)
        self.protein_key = nn.Linear(h, g * d, bias=False)
        self.glimpse_fusion = nn.Sequential(
            nn.Linear(4 * h, 2 * h), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(2 * h, h),
        )
        self.output = nn.Sequential(
            nn.Linear(g * h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(cfg.dropout),
        )

    def forward(self, atom_dense, atom_mask, protein_tokens, protein_mask):
        b, a, h = atom_dense.shape
        s = protein_tokens.shape[1]
        q = self.drug_query(atom_dense).view(b, a, self.glimpses, self.attention_dim)
        k = self.protein_key(protein_tokens).view(b, s, self.glimpses, self.attention_dim)
        scores = torch.einsum('bagd,bsgd->bgas', q, k) / math.sqrt(self.attention_dim)
        valid = atom_mask[:, None, :, None] & protein_mask[:, None, None, :]
        scores = scores.masked_fill(~valid, -1e4)
        attention = torch.softmax(scores.flatten(2), dim=-1).view_as(scores)
        attention = attention * valid
        attention = attention / attention.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)
        atom_marginal = attention.sum(dim=3)
        protein_marginal = attention.sum(dim=2)
        drug_context = torch.einsum('bga,bah->bgh', atom_marginal, atom_dense)
        protein_context = torch.einsum('bgs,bsh->bgh', protein_marginal, protein_tokens)
        pair = torch.cat([drug_context, protein_context, drug_context * protein_context, torch.abs(drug_context - protein_context)], dim=-1)
        z = self.output(self.glimpse_fusion(pair).reshape(b, self.glimpses * h))
        flat = attention.flatten(2).clamp_min(1e-12)
        entropy = -(flat * flat.log()).sum(dim=-1)
        valid_pairs = (atom_mask.sum(1) * protein_mask.sum(1)).clamp_min(2).float()
        entropy_norm = entropy / valid_pairs.log()[:, None]
        return z, {
            'attention_entropy': entropy_norm.mean(dim=1),
            'attention_max': flat.max(dim=-1).values.mean(dim=1),
        }


class CrossAttentionFusion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.hidden_dim
        heads = cfg.cross_attention_heads if h % cfg.cross_attention_heads == 0 else 1
        self.atom_to_protein = nn.MultiheadAttention(h, heads, dropout=cfg.dropout, batch_first=True)
        self.protein_to_atom = nn.MultiheadAttention(h, heads, dropout=cfg.dropout, batch_first=True)
        self.atom_norm1, self.atom_norm2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.protein_norm1, self.protein_norm2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.atom_ffn = nn.Sequential(nn.Linear(h, 4 * h), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(4 * h, h))
        self.protein_ffn = nn.Sequential(nn.Linear(h, 4 * h), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(4 * h, h))
        self.output = nn.Sequential(
            nn.Linear(4 * h, 2 * h), nn.LayerNorm(2 * h), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(2 * h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(cfg.dropout),
        )

    @staticmethod
    def _summary(weights, query_mask, key_mask):
        valid = query_mask[:, None, :, None] & key_mask[:, None, None, :]
        w = weights.clamp_min(1e-12) * valid
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        entropy = -(w * w.clamp_min(1e-12).log()).sum(dim=-1)
        entropy = entropy / key_mask.sum(1).clamp_min(2).float().log()[:, None, None]
        q = query_mask[:, None, :].float()
        denom = q.sum(dim=-1).clamp_min(1.0)
        return ((entropy * q).sum(dim=-1) / denom).mean(1), ((w.max(dim=-1).values * q).sum(dim=-1) / denom).mean(1)

    def forward(self, atoms, atom_mask, proteins, protein_mask):
        a_ctx, a2p = self.atom_to_protein(atoms, proteins, proteins, key_padding_mask=~protein_mask, need_weights=True, average_attn_weights=False)
        p_ctx, p2a = self.protein_to_atom(proteins, atoms, atoms, key_padding_mask=~atom_mask, need_weights=True, average_attn_weights=False)
        atoms = self.atom_norm1(atoms + a_ctx)
        atoms = self.atom_norm2(atoms + self.atom_ffn(atoms)) * atom_mask.unsqueeze(-1)
        proteins = self.protein_norm1(proteins + p_ctx)
        proteins = self.protein_norm2(proteins + self.protein_ffn(proteins)) * protein_mask.unsqueeze(-1)
        d = masked_mean(atoms, atom_mask)
        p = masked_mean(proteins, protein_mask)
        z = self.output(torch.cat([d, p, d * p, torch.abs(d - p)], dim=-1))
        e1, m1 = self._summary(a2p, atom_mask, protein_mask)
        e2, m2 = self._summary(p2a, protein_mask, atom_mask)
        return z, {'attention_entropy': 0.5 * (e1 + e2), 'attention_max': 0.5 * (m1 + m2)}


class BenchmarkInteractionEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.model_id not in MODEL_SPECS:
            raise ValueError(f'Unknown model_id: {cfg.model_id}')
        self.cfg = cfg
        if cfg.model_id == 'B0':
            self.morgan = MorganEncoder(cfg)
            self.global_protein = GlobalProteinEncoder(cfg)
            self.concat = ConcatFusion(cfg)
        elif cfg.model_id == 'B1':
            self.graph = TsubakiGraphEncoder(cfg)
            self.global_protein = GlobalProteinEncoder(cfg)
            self.concat = ConcatFusion(cfg)
        elif cfg.model_id == 'B2':
            self.graph = GCNGraphEncoder(cfg)
            self.segment_protein = ProteinSegmentEncoder(cfg)
            self.fusion = CrossAttentionFusion(cfg)
        elif cfg.model_id == 'B3':
            self.graph = GilmerMPNNGraphEncoder(cfg)
            self.global_protein = GlobalProteinEncoder(cfg)
            self.concat = ConcatFusion(cfg)
        elif cfg.model_id == 'B4':
            self.graph = GINEGraphEncoder(cfg)
            self.global_protein = GlobalProteinEncoder(cfg)
            self.concat = ConcatFusion(cfg)

    def forward(
        self,
        protein_segments, protein_mask, protein_segment_lengths,
        atom_features=None, edge_index=None, edge_features=None, node_ptr=None,
        morgan_fp=None,
    ):
        mid = self.cfg.model_id
        if mid == 'B0':
            drug = self.morgan(morgan_fp)
            protein = self.global_protein(protein_segments, protein_mask, protein_segment_lengths)
            return self.concat(drug, protein)

        atom_nodes = self.graph(atom_features, edge_index, edge_features)
        atom_dense, atom_mask = pack_nodes(atom_nodes, node_ptr)
        if mid == 'B2':
            protein_tokens = self.segment_protein(protein_segments, protein_mask)
            return self.fusion(atom_dense, atom_mask, protein_tokens, protein_mask)

        drug = masked_mean(atom_dense, atom_mask)
        protein = self.global_protein(protein_segments, protein_mask, protein_segment_lengths)
        return self.concat(drug, protein)


class BenchmarkActivityClassifier(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = BenchmarkInteractionEncoder(cfg)
        h = cfg.hidden_dim
        self.head = nn.Sequential(
            nn.Linear(h, h), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(h, cfg.n_classes),
        )

    def forward(self, return_aux=False, **inputs):
        z, aux = self.encoder(**inputs)
        logits = self.head(z)
        return (logits, aux) if return_aux else logits


class BenchmarkAffinityRegressor(nn.Module):
    """C3 affinity encoder with five transfer variants.

    baseline: no mechanism input
    soft_concat: direct concatenation of calibrated [p_act, p_inh]
    gated_soft / shuffled_soft / c0_gated: confidence-gated residual
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        if cfg.model_id not in {'C3', 'C4'}:
            raise ValueError('Affinity base encoder must be C3 or C4')
        self.encoder = BenchmarkInteractionEncoder(cfg)
        h = cfg.hidden_dim
        self.base_head = nn.Sequential(
            nn.Linear(h, h), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(h, max(h // 2, 64)), nn.GELU(), nn.Linear(max(h // 2, 64), 1),
        )
        variant = cfg.regressor_variant
        if variant == 'soft_concat':
            self.soft_head = nn.Sequential(
                nn.Linear(h + cfg.confidence_dim, h), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(h, max(h // 2, 64)), nn.GELU(), nn.Linear(max(h // 2, 64), 1),
            )
        elif variant != 'baseline':
            if cfg.confidence_dim <= 0:
                raise ValueError('confidence_dim must be positive')
            d = h + cfg.confidence_dim
            self.delta_head = nn.Sequential(
                nn.Linear(d, h), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(h, max(h // 2, 64)), nn.GELU(), nn.Linear(max(h // 2, 64), 1),
            )
            self.gate_head = nn.Sequential(
                nn.Linear(d, max(h // 2, 64)), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(max(h // 2, 64), 1),
            )

    def forward(self, confidence_features=None, return_aux=False, **inputs):
        z, interaction_aux = self.encoder(**inputs)
        base = self.base_head(z).squeeze(-1)
        variant = self.cfg.regressor_variant
        zeros = torch.zeros_like(base)
        if variant == 'baseline':
            prediction = base
            delta = learned_gate = gate_prior = final_gate = zeros
        elif variant == 'soft_concat':
            if confidence_features is None:
                raise ValueError('soft_concat requires confidence_features')
            prediction = self.soft_head(torch.cat([z, confidence_features], dim=-1)).squeeze(-1)
            delta = prediction - base
            learned_gate = gate_prior = final_gate = torch.ones_like(base)
        else:
            if confidence_features is None:
                raise ValueError(f'{variant} requires confidence_features')
            joint = torch.cat([z, confidence_features], dim=-1)
            delta = self.delta_head(joint).squeeze(-1)
            learned_gate = torch.sigmoid(self.gate_head(joint).squeeze(-1))
            gate_prior = confidence_features[:, -1].clamp(0, 1)
            final_gate = learned_gate * gate_prior
            prediction = base + final_gate * delta
        aux = {
            **interaction_aux,
            'base_prediction': base,
            'mechanism_delta': delta,
            'learned_gate': learned_gate,
            'gate_prior': gate_prior,
            'final_gate': final_gate,
        }
        return (prediction, aux) if return_aux else prediction
