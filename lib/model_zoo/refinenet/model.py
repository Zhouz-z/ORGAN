import math
import warnings
import numpy as np
import torch
import torch.nn as tnn
import torch.nn.functional as F
from pathlib import Path
from typing import Dict
from utils.utils_pytorch import SimCalculaor
from utils.evaluator_aligned_tracks import _build_components as _build_evaluator_components
EPS = 1e-09
NODE_META_DIM = 23
PAPER_POSITION_DIM = 3
DEFAULT_CATEGORIES = ['BG', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'S1', 'T13']

def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if hasattr(cfg, 'get'):
        return cfg.get(key, default)
    return getattr(cfg, key, default)

def _float_list(value, *, length, default=0.0):
    """Parse a scalar/list config into one non-negative weight per GNN layer."""
    if isinstance(value, str):
        values = [float(item.strip()) for item in value.split(',') if item.strip()]
    elif isinstance(value, (list, tuple)):
        values = [float(item) for item in value]
    elif value is None:
        values = []
    else:
        values = [float(value)]
    if not values:
        values = [float(default)]
    if len(values) == 1:
        values = values * int(length)
    if len(values) != int(length):
        raise ValueError(f'expected one assignment-prior weight per layer ({length}), got {values}')
    if min(values) < 0:
        raise ValueError('assignment-prior layer weights must be non-negative')
    return values

def _normalise_categories(categories):
    if categories is None:
        categories = DEFAULT_CATEGORIES
    if isinstance(categories, dict):
        if all((isinstance(v, (int, np.integer)) for v in categories.values())):
            label2class = [None] * (max((int(v) for v in categories.values())) + 1)
            for name, idx in categories.items():
                label2class[int(idx)] = name
            label2class = [str(i) if name is None else name for i, name in enumerate(label2class)]
            return (label2class, {name: idx for idx, name in enumerate(label2class)})

        def sort_key(item):
            key, _ = item
            try:
                return (0, int(key))
            except (TypeError, ValueError):
                return (1, str(key))
        items = sorted(categories.items(), key=sort_key)
        label2class = [name for _, name in items]
        return (label2class, {name: idx for idx, name in enumerate(label2class)})
    label2class = list(categories)
    return (label2class, {name: idx for idx, name in enumerate(label2class)})

class PositionEmbedding(tnn.Module):
    """Three-dimensional sinusoidal position embedding."""

    def __init__(self, pe_dim=64, device=None):
        super().__init__()
        self.pe_dim = pe_dim
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dim_per_coord = max(1, (self.pe_dim - 3) // 6 + 1)
        div_term = torch.exp(torch.arange(0, self.dim_per_coord) * (-math.log(10000.0) / self.dim_per_coord))
        self.register_buffer('div_term', div_term)
        self.hash_levels = 8
        self.hash_table_size = 2 ** 16
        self.hash_feature_dim = self.pe_dim // self.hash_levels
        self.hash_table = tnn.Parameter(torch.randn(self.hash_table_size, self.hash_feature_dim) * 0.01)
        self.register_buffer('resolutions', 2.0 ** torch.linspace(1.0, 8.0, self.hash_levels))

    def forward(self, position, mode='sincos', group_ids=None, normalize=True):
        N = position.size(0)
        if not normalize:
            if mode == 'sincos':
                return self.sine_cosine_encoding(position)
            if mode == 'learn':
                return self.hash_encoding(position)
            raise ValueError(f'未知的位置编码模式: {mode}')
        if group_ids is None:
            if N <= 1:
                mean = torch.zeros_like(position)
                std = torch.ones_like(position) * 1e-06
            else:
                mean = position.mean(dim=0, keepdim=True)
                std = position.std(dim=0, keepdim=True).clamp(min=1e-06)
        else:
            group_ids = group_ids.to(device=position.device).reshape(-1)
            if group_ids.numel() != N:
                raise ValueError('group_ids must contain one id per position')
            mean = torch.zeros_like(position)
            std = torch.ones_like(position)
            for group_id in torch.unique(group_ids):
                mask = group_ids.eq(group_id)
                group_position = position[mask]
                if group_position.shape[0] <= 1:
                    mean[mask] = 0.0
                    std[mask] = 1e-06
                else:
                    mean[mask] = group_position.mean(dim=0, keepdim=True)
                    std[mask] = group_position.std(dim=0, keepdim=True).clamp(min=1e-06)
        position_norm = (position - mean) / std
        if mode == 'sincos':
            return self.sine_cosine_encoding(position_norm)
        elif mode == 'learn':
            return self.hash_encoding(position_norm)
        else:
            raise ValueError(f'未知的位置编码模式: {mode}')

    def sine_cosine_encoding(self, coords):
        coords_expanded = coords.unsqueeze(-1)
        coords_freq = coords_expanded * self.div_term.unsqueeze(0).unsqueeze(0)
        sin_enc = torch.sin(coords_freq * math.pi)
        cos_enc = torch.cos(coords_freq * math.pi)
        encodings = torch.cat([sin_enc, cos_enc], dim=-1).reshape(coords.shape[0], -1)
        final_enc = torch.cat([coords, encodings], dim=1)
        return final_enc[:, :self.pe_dim]

    def hash_encoding(self, coords):
        N = coords.shape[0]
        coords_expanded = coords.unsqueeze(-1)
        grid_coords = (coords_expanded * self.resolutions.unsqueeze(0).unsqueeze(0)).long()
        x, y, z = (grid_coords[:, 0, :], grid_coords[:, 1, :], grid_coords[:, 2, :])
        hash_val = x * 73856093 ^ y * 19349663 ^ z * 83492791
        hash_idx = hash_val % self.hash_table_size
        hash_feat = self.hash_table[hash_idx].reshape(N, -1)
        if hash_feat.shape[1] < self.pe_dim:
            pad = torch.zeros(N, self.pe_dim - hash_feat.shape[1], device=self.device)
            hash_feat = torch.cat([hash_feat, pad], dim=1)
        return hash_feat[:, :self.pe_dim]

class KANLinear(tnn.Module):

    def __init__(self, in_features, out_features, grid_size=3, spline_order=4, scale_noise=0.01, scale_base=1.0, scale_spline=0.1, enable_standalone_scale_spline=False, base_activation=tnn.SiLU, grid_eps=0.05, grid_range=[-1, 1]):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.grid_range = grid_range
        self.spline_order = spline_order
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0]).expand(in_features, -1).contiguous()
        self.register_buffer('grid', grid)
        self.base_weight = tnn.Parameter(torch.randn(out_features, in_features, device=self.grid.device) * 0.01)
        self.spline_weight = tnn.Parameter(torch.randn(out_features, in_features, grid_size + spline_order, device=self.grid.device) * 0.01)
        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps
        self.register_buffer('last_out_of_grid_fraction', torch.zeros(()), persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        tnn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        tnn.init.normal_(self.spline_weight, std=self.scale_spline * 0.01)

    def b_splines(self, x: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features
        if x.size(0) == 0:
            return x.new_zeros(0, self.in_features, self.grid_size + self.spline_order)
        grid: torch.Tensor = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (x - grid[:, :-(k + 1)]) / (grid[:, k:-1] - grid[:, :-(k + 1)] + 1e-08) * bases[:, :, :-1] + (grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:-k] + 1e-08) * bases[:, :, 1:]
        assert bases.size() == (x.size(0), self.in_features, self.grid_size + self.spline_order)
        return bases.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (self.spline_scaler.unsqueeze(-1) if self.enable_standalone_scale_spline else 1.0)

    def forward(self, x: torch.Tensor):
        assert x.size(-1) == self.in_features
        if x.numel() == 0:
            return x.new_zeros(*x.shape[:-1], self.out_features)
        if not torch.isfinite(x).all():
            raise FloatingPointError('KANLinear received NaN or Inf input')
        original_shape = x.shape
        x = x.reshape(-1, self.in_features)
        with torch.no_grad():
            outside = (x < self.grid_range[0]) | (x > self.grid_range[1])
            self.last_out_of_grid_fraction.copy_(outside.float().mean().to(self.last_out_of_grid_fraction.device))
        base_output = F.linear(self.base_activation(x), self.base_weight * self.scale_base)
        spline_output = F.linear(self.b_splines(x).view(x.size(0), -1), self.spline_weight.view(self.out_features, -1) * self.scale_spline)
        output = base_output + spline_output
        output = output.reshape(*original_shape[:-1], self.out_features)
        return output

class KANEdgeWeight(tnn.Module):
    """
    KAN relation kernel.

    The sender-feature mode uses the sender feature as the message value.
    dominant_factor projects the same bounded pair representation used by the
    score kernel into a relation-specific message factor.
    """
    VALID_MESSAGE_MODES = {'legacy', 'dominant_factor', 'shared_dominant_factor'}
    VALID_FACTOR_PROJECTIONS = {'mlp', 'paper_linear'}

    def __init__(self, in_dim=256, grid_size=3, spline_order=4, use_kan=True, message_mode='legacy', dominant_factor_projection='mlp'):
        super().__init__()
        self.in_dim = in_dim
        self.geom_dim = 3
        self.message_mode = str(message_mode).lower()
        self.dominant_factor_projection = str(dominant_factor_projection).lower()
        if self.message_mode not in self.VALID_MESSAGE_MODES:
            raise ValueError(f'message_mode must be one of {sorted(self.VALID_MESSAGE_MODES)}, got {message_mode!r}')
        if self.dominant_factor_projection not in self.VALID_FACTOR_PROJECTIONS:
            raise ValueError(f'dominant_factor_projection must be one of {sorted(self.VALID_FACTOR_PROJECTIONS)}, got {dominant_factor_projection!r}')
        pair_dim = 2 * in_dim + self.geom_dim
        score_dim = in_dim if self.message_mode == 'shared_dominant_factor' else pair_dim
        self.kan = KANLinear(score_dim, 1, grid_size=grid_size, spline_order=spline_order)
        if self.message_mode in {'dominant_factor', 'shared_dominant_factor'}:
            if self.dominant_factor_projection == 'paper_linear':
                self.factor_proj = tnn.Linear(pair_dim, in_dim, bias=False)
            else:
                self.factor_proj = tnn.Sequential(tnn.Linear(pair_dim, in_dim), tnn.SiLU(), tnn.Linear(in_dim, in_dim))
        else:
            self.factor_proj = None

    def forward(self, feat_a, feat_b, pos_delta):
        """Return pre-softmax score and the value carried by this relation."""
        if pos_delta.dim() == 1:
            pos_delta = pos_delta.unsqueeze(-1)
        if pos_delta.shape[-1] == 1:
            pos_delta = torch.cat([pos_delta, pos_delta.new_zeros(*pos_delta.shape[:-1], self.geom_dim - 1)], dim=-1)
        if pos_delta.shape[-1] != self.geom_dim:
            raise ValueError(f'pos_delta should have last dim {self.geom_dim}, got {pos_delta.shape[-1]}')
        if self.dominant_factor_projection == 'paper_linear':
            pair_feat = torch.cat([feat_a, feat_b, pos_delta], dim=-1)
        else:
            pair_feat = torch.cat([torch.tanh(feat_a), torch.tanh(feat_b), torch.tanh(pos_delta)], dim=-1)
        dominant_factor = None if self.factor_proj is None else self.factor_proj(pair_feat)
        score_input = dominant_factor if self.message_mode == 'shared_dominant_factor' else pair_feat
        edge_score = self.kan(score_input).squeeze(-1)
        message_value = feat_a if dominant_factor is None else dominant_factor
        return (edge_score, message_value)

def normalize_node_edge_attention(edge_scores, dst, num_nodes, edge_type=None, separate_edge_types=False):
    """Softmax incoming edges jointly, or within intra/inter-slice groups.

    Separate normalization gives each available relation type equal total
    mass. A receiver with only one type still gets total mass one.
    """
    if separate_edge_types and edge_type is not None:
        relation = edge_type.long()
        if bool(((relation != 0) & (relation != 1)).any()):
            raise ValueError('edge_type must be 0 (intra) or 1 (inter)')
        bucket = dst * 2 + relation
        max_scores = edge_scores.new_full((num_nodes * 2,), -torch.inf)
        max_scores.scatter_reduce_(0, bucket, edge_scores, reduce='amax', include_self=False)
        max_scores = torch.where(torch.isfinite(max_scores), max_scores, torch.zeros_like(max_scores))
        exp_scores = torch.exp(edge_scores - max_scores[bucket])
        sum_exp = edge_scores.new_zeros(num_nodes * 2)
        sum_exp.scatter_add_(0, bucket, exp_scores)
        present = sum_exp.reshape(num_nodes, 2).gt(0).sum(dim=1)
        return exp_scores / sum_exp[bucket].clamp_min(EPS) / present[dst].clamp_min(1)
    max_scores = edge_scores.new_full((num_nodes,), -torch.inf)
    max_scores.scatter_reduce_(0, dst, edge_scores, reduce='amax', include_self=False)
    max_scores = torch.where(torch.isfinite(max_scores), max_scores, torch.zeros_like(max_scores))
    exp_scores = torch.exp(edge_scores - max_scores[dst])
    sum_exp = edge_scores.new_zeros(num_nodes)
    sum_exp.scatter_add_(0, dst, exp_scores)
    return exp_scores / sum_exp[dst].clamp_min(EPS)

class CCHGCBlock(tnn.Module):
    """
    Cross-hierarchy graph block with directionally distinct assignments.

    Node-to-proxy aggregation, node membership, and proxy-to-node attention are
    intentionally separate tensors. Proxy positions are recomputed after every
    node-to-proxy update instead of being frozen at initialization.
    """

    def __init__(self, dim=256, num_heads=4, use_kan=True, spline_order=4, message_mode='legacy', dominant_factor_projection='mlp', proxy_coordinate_update_mode='evidence_fallback', proxy_assignment_source='independent', assignment_prior_weight=0.0, separate_edge_type_normalization=False, proxy_communication_top_k=0):
        super().__init__()
        self.message_mode = str(message_mode).lower()
        self.proxy_assignment_source = str(proxy_assignment_source).lower()
        self.proxy_communication_top_k = int(proxy_communication_top_k)
        if self.proxy_communication_top_k < 0:
            raise ValueError('proxy_communication_top_k must be non-negative')
        self.assignment_prior_weight = float(assignment_prior_weight)
        self.separate_edge_type_normalization = bool(separate_edge_type_normalization)
        self.proxy_coordinate_update_mode = str(proxy_coordinate_update_mode).lower()
        if self.proxy_coordinate_update_mode not in {'evidence_fallback', 'paper_eq1'}:
            raise ValueError("proxy_coordinate_update_mode must be 'evidence_fallback' or 'paper_eq1'")
        if self.proxy_assignment_source not in {'independent', 'shared_kasew'}:
            raise ValueError("proxy_assignment_source must be 'independent' or 'shared_kasew'")
        if self.assignment_prior_weight < 0:
            raise ValueError('assignment_prior_weight must be non-negative')
        self.last_proxy_communication_mask = None
        kernel_kwargs = {'in_dim': dim, 'spline_order': spline_order, 'use_kan': use_kan, 'message_mode': self.message_mode, 'dominant_factor_projection': dominant_factor_projection}
        self.edge_net = KANEdgeWeight(**kernel_kwargs)
        self.edge_net_inter = KANEdgeWeight(**kernel_kwargs) if self.message_mode in {'dominant_factor', 'shared_dominant_factor'} else None
        self.proxy_edge_net = KANEdgeWeight(**kernel_kwargs)
        self.proxy_to_node_edge_net = KANEdgeWeight(**kernel_kwargs)
        self.membership_node_norm = tnn.LayerNorm(dim)
        self.membership_proxy_norm = tnn.LayerNorm(dim)
        self.membership_node_proj = tnn.Linear(dim, dim, bias=False)
        self.membership_proxy_proj = tnn.Linear(dim, dim, bias=False)
        membership_pos_dim = max(dim // 4, 8)
        self.membership_pos_score = tnn.Sequential(tnn.Linear(3, membership_pos_dim), tnn.SiLU(), tnn.Linear(membership_pos_dim, 1))
        self.null_membership_head = tnn.Sequential(tnn.LayerNorm(dim), tnn.Linear(dim, 1))
        self.norm = tnn.LayerNorm(dim)
        self.proxy_norm = tnn.LayerNorm(dim)
        self.proxy_pair_chunk_size = 2048

    def _proxy_edge_outputs(self, kernel, feat_a, feat_b, pos_delta):
        return kernel(feat_a, feat_b, pos_delta)

    @staticmethod
    def _masked_softmax(scores, mask, dim):
        if mask is None:
            return F.softmax(scores, dim=dim)
        mask = mask.to(device=scores.device, dtype=torch.bool)
        masked = scores.masked_fill(~mask, -10000.0)
        weights = F.softmax(masked, dim=dim) * mask.to(scores.dtype)
        mass = weights.sum(dim=dim, keepdim=True)
        return torch.where(mass > EPS, weights / mass.clamp_min(EPS), torch.zeros_like(weights))

    @staticmethod
    def _topk_communication_mask(membership, legal_mask, top_k):
        """Hard routing only; continuous pi/attention weights stay in autograd.

        Real proxies only (the null probability is a separate tensor). A node
        chooses up to k legal proxies from its own patient. The resulting mask
        is shared by both message directions and by coordinate pooling.
        """
        legal = torch.ones_like(membership, dtype=torch.bool) if legal_mask is None else legal_mask.to(device=membership.device, dtype=torch.bool)
        if membership.shape[1] == 0:
            return legal
        with torch.no_grad():
            scores = membership.detach().masked_fill(~legal, float('-inf'))
            indices = scores.topk(min(top_k, membership.shape[1]), dim=1).indices
            selected = torch.zeros_like(legal)
            selected.scatter_(1, indices, True)
        return selected & legal

    def _node_edge_outputs(self, src_feat, dst_feat, pos_delta, edge_type):
        if self.edge_net_inter is None or edge_type is None:
            return self._proxy_edge_outputs(self.edge_net, src_feat, dst_feat, pos_delta)
        scores = src_feat.new_empty(src_feat.shape[0])
        values = src_feat.new_empty(src_feat.shape)
        inter = edge_type.to(device=src_feat.device).long().eq(1)
        for mask, kernel in ((~inter, self.edge_net), (inter, self.edge_net_inter)):
            if bool(mask.any()):
                relation_scores, relation_values = self._proxy_edge_outputs(kernel, src_feat[mask], dst_feat[mask], pos_delta[mask])
                scores[mask] = relation_scores.to(dtype=scores.dtype)
                values[mask] = relation_values.to(dtype=values.dtype)
        return (scores, values)

    def _class_aligned_membership(self, node_feat, node_pos, proxy_feat, proxy_pos, proxy_node_mask):
        """Return null probability and real class-proxy membership.

        The null column is always valid. Real proxy columns are masked by
        patient so a batched node can only select the anatomical slots of its
        own scan.
        """
        num_nodes = node_feat.shape[0]
        num_proxies = proxy_feat.shape[0]
        if num_proxies == 0:
            return (node_feat.new_empty(num_nodes, 0), node_feat.new_ones(num_nodes))
        node_query = self.membership_node_proj(self.membership_node_norm(node_feat))
        proxy_key = self.membership_proxy_proj(self.membership_proxy_norm(proxy_feat))
        scores = node_query @ proxy_key.transpose(0, 1)
        scores = scores / math.sqrt(float(node_feat.shape[-1]))
        position_delta = node_pos.unsqueeze(1) - proxy_pos.unsqueeze(0)
        scores = scores + self.membership_pos_score(torch.tanh(position_delta)).squeeze(-1)
        if proxy_node_mask is None:
            real_mask = torch.ones_like(scores, dtype=torch.bool)
        else:
            real_mask = proxy_node_mask.to(device=scores.device, dtype=torch.bool)
        null_score = self.null_membership_head(node_feat).squeeze(-1)
        full_scores = torch.cat([null_score.unsqueeze(-1), scores], dim=-1)
        full_mask = torch.cat([torch.ones(num_nodes, 1, dtype=torch.bool, device=scores.device), real_mask], dim=-1)
        full_membership = self._masked_softmax(full_scores, full_mask, dim=-1)
        return (full_membership[:, 1:], full_membership[:, 0])

    def forward(self, node_feat, node_pos, proxy_feat, proxy_pos, membership_prior, edge_index, proxy_node_mask=None, edge_type=None, node_slice_ids=None, null_membership_prior=None):
        """
        membership_prior is used only to initialize the input proxy states.
        Each layer recomputes class-aligned membership independently, without
        recursively adding log(previous_membership), so early mistakes remain
        correctable.
        """
        num_nodes, channels = node_feat.shape
        num_proxies = proxy_feat.shape[0]
        self.last_proxy_communication_mask = None
        src, dst = edge_index
        if proxy_node_mask is not None:
            proxy_node_mask = proxy_node_mask.to(device=node_feat.device, dtype=torch.bool)
        if src.numel() > 0:
            edge_scores, edge_values = self._node_edge_outputs(node_feat[src], node_feat[dst], node_pos[src] - node_pos[dst], edge_type)
            edge_scores = edge_scores.float()
            edge_attention = normalize_node_edge_attention(edge_scores, dst, num_nodes, edge_type, self.separate_edge_type_normalization)
            msg_n2n = node_feat.new_zeros(num_nodes, channels)
            msg_n2n.index_add_(0, dst, edge_attention.unsqueeze(-1) * edge_values)
        else:
            edge_scores = node_feat.new_empty(0)
            msg_n2n = node_feat.new_zeros(num_nodes, channels)
        if num_proxies > 0:
            if proxy_node_mask is None:
                pair_node = torch.arange(num_nodes, device=node_feat.device).repeat_interleave(num_proxies)
                pair_proxy = torch.arange(num_proxies, device=node_feat.device).repeat(num_nodes)
            else:
                pair_node, pair_proxy = torch.where(proxy_node_mask)
            n2p_pair_scores, n2p_pair_values = self._proxy_edge_outputs(self.proxy_edge_net, node_feat[pair_node], proxy_feat[pair_proxy], node_pos[pair_node] - proxy_pos[pair_proxy])
            n2p_scores = node_feat.new_zeros(num_nodes, num_proxies)
            n2p_scores[pair_node, pair_proxy] = n2p_pair_scores.to(dtype=n2p_scores.dtype)
            effective_n2p_scores = n2p_scores
            if self.proxy_assignment_source == 'shared_kasew' and self.assignment_prior_weight > 0 and (membership_prior is not None) and (membership_prior.shape == n2p_scores.shape):
                effective_n2p_scores = n2p_scores + self.assignment_prior_weight * membership_prior.clamp_min(EPS).log()
            if self.proxy_assignment_source == 'shared_kasew':
                null_score = self.null_membership_head(node_feat).squeeze(-1)
                if self.assignment_prior_weight > 0 and null_membership_prior is not None and (null_membership_prior.shape == null_score.shape):
                    null_score = null_score + self.assignment_prior_weight * null_membership_prior.clamp_min(EPS).log()
                real_mask = torch.ones_like(effective_n2p_scores, dtype=torch.bool) if proxy_node_mask is None else proxy_node_mask.to(device=effective_n2p_scores.device, dtype=torch.bool)
                full_scores = torch.cat([null_score.unsqueeze(-1), effective_n2p_scores], dim=-1)
                full_mask = torch.cat([torch.ones(num_nodes, 1, dtype=torch.bool, device=effective_n2p_scores.device), real_mask], dim=-1)
                full_membership = self._masked_softmax(full_scores, full_mask, dim=-1)
                membership = full_membership[:, 1:]
                null_membership = full_membership[:, 0]
            else:
                membership, null_membership = self._class_aligned_membership(node_feat, node_pos, proxy_feat, proxy_pos, proxy_node_mask)
            communication_mask = proxy_node_mask
            position_membership = membership
            if self.proxy_communication_top_k > 0:
                communication_mask = self._topk_communication_mask(membership, proxy_node_mask, self.proxy_communication_top_k)
                self.last_proxy_communication_mask = communication_mask
                position_membership = membership * communication_mask.to(membership.dtype)
                selected_pairs = communication_mask[pair_node, pair_proxy]
                pair_node = pair_node[selected_pairs]
                pair_proxy = pair_proxy[selected_pairs]
                n2p_pair_values = n2p_pair_values[selected_pairs]
            assignment_scores = effective_n2p_scores if self.proxy_assignment_source == 'shared_kasew' else n2p_scores
            aggregation_attention = self._masked_softmax(assignment_scores, communication_mask, dim=0)
            gated_aggregation = aggregation_attention * membership
            proxy_message = node_feat.new_zeros(num_proxies, channels)
            proxy_message.index_add_(0, pair_proxy, gated_aggregation[pair_node, pair_proxy].unsqueeze(-1) * n2p_pair_values)
            new_proxy_feat = self.proxy_norm(proxy_feat + proxy_message)
            if self.proxy_coordinate_update_mode == 'paper_eq1':
                position_mass = position_membership.sum(dim=0).unsqueeze(-1)
                new_proxy_pos = position_membership.transpose(0, 1) @ node_pos / position_mass.clamp_min(EPS)
            else:
                position_mass = gated_aggregation.sum(dim=0).unsqueeze(-1)
                pooled_proxy_pos = gated_aggregation.transpose(0, 1) @ node_pos / position_mass.clamp_min(EPS)
                proxy_evidence = position_membership.amax(dim=0).unsqueeze(-1)
                new_proxy_pos = proxy_evidence * pooled_proxy_pos + (1.0 - proxy_evidence) * proxy_pos
            if self.proxy_communication_top_k > 0:
                has_incoming = communication_mask.any(dim=0).unsqueeze(-1)
                new_proxy_feat = torch.where(has_incoming, new_proxy_feat, proxy_feat)
                new_proxy_pos = torch.where(position_mass > EPS, new_proxy_pos, proxy_pos)
            p2n_pair_scores, p2n_pair_values = self._proxy_edge_outputs(self.proxy_to_node_edge_net, new_proxy_feat[pair_proxy], node_feat[pair_node], new_proxy_pos[pair_proxy] - node_pos[pair_node])
            p2n_scores = node_feat.new_zeros(num_nodes, num_proxies)
            p2n_scores[pair_node, pair_proxy] = p2n_pair_scores.to(dtype=p2n_scores.dtype)
            proxy_to_node_attention = self._masked_softmax(p2n_scores, communication_mask, dim=-1)
            msg_p2n = node_feat.new_zeros(num_nodes, channels)
            msg_p2n.index_add_(0, pair_node, (proxy_to_node_attention[pair_node, pair_proxy] * membership[pair_node, pair_proxy]).unsqueeze(-1) * p2n_pair_values)
        else:
            new_proxy_feat = proxy_feat
            new_proxy_pos = proxy_pos
            membership = node_feat.new_empty(num_nodes, 0)
            null_membership = node_feat.new_ones(num_nodes)
            proxy_to_node_attention = node_feat.new_empty(num_nodes, 0)
            aggregation_attention = node_feat.new_empty(num_nodes, 0)
            msg_p2n = torch.zeros_like(node_feat)
        out = self.norm(node_feat + msg_n2n + msg_p2n)
        return (out, new_proxy_feat, new_proxy_pos, membership, null_membership, proxy_to_node_attention, edge_scores, aggregation_attention)

class CCKAGNN(tnn.Module):
    """Multi-layer CCKAGNN with explicit membership semantics."""

    def __init__(self, dim=256, num_layers=2, use_cchgc=True, use_kan=True, use_pe=True, spline_order=4, message_mode='legacy', node_init_mode='sincos_pe', dominant_factor_projection='mlp', proxy_coordinate_update_mode='evidence_fallback', proxy_assignment_source='independent', assignment_prior_layer_weights=None, separate_edge_type_normalization=False, proxy_communication_top_k=0):
        super().__init__()
        self.use_cchgc = use_cchgc
        self.use_pe = use_pe
        self.message_mode = str(message_mode).lower()
        self.node_init_mode = str(node_init_mode).lower()
        if self.node_init_mode not in {'sincos_pe', 'paper_concat'}:
            raise ValueError("node_init_mode must be 'sincos_pe' or 'paper_concat'")
        self.proxy_assignment_source = str(proxy_assignment_source).lower()
        self.proxy_communication_top_k = int(proxy_communication_top_k)
        if self.proxy_communication_top_k < 0:
            raise ValueError('proxy_communication_top_k must be non-negative')
        self.input_feature_dim = int(dim)
        self.graph_dim = dim + 3 if self.node_init_mode == 'paper_concat' else dim
        if self.node_init_mode == 'paper_concat':
            self.pe = None
            self.proj = tnn.Identity()
        else:
            self.pe = PositionEmbedding(pe_dim=dim)
            self.proj = tnn.Linear(dim * 2, dim)
        self.num_layers = num_layers
        self.assignment_prior_layer_weights = _float_list(assignment_prior_layer_weights, length=num_layers, default=0.0)
        self.cchgc_layers = tnn.ModuleList([CCHGCBlock(dim=self.graph_dim, use_kan=use_kan, spline_order=spline_order, message_mode=self.message_mode, dominant_factor_projection=dominant_factor_projection, proxy_coordinate_update_mode=proxy_coordinate_update_mode, proxy_assignment_source=self.proxy_assignment_source, assignment_prior_weight=self.assignment_prior_layer_weights[layer_index], separate_edge_type_normalization=separate_edge_type_normalization, proxy_communication_top_k=self.proxy_communication_top_k) for layer_index in range(num_layers)])

    def forward(self, roi_feats, rois, edge_index, edge_weight, proxy_feat, proxy_pos, membership, null_membership, node_gold_label=None, proxy_node_mask=None, node_group_ids=None, node_slice_ids=None):
        """
        Real class-proxy membership plus null membership sum to one per node.
        Both are recomputed at every hierarchical layer.
        """
        if self.node_init_mode == 'paper_concat':
            feat = torch.cat([roi_feats, rois], dim=-1).float()
            proxy_feat = torch.cat([proxy_feat, proxy_pos], dim=-1).float()
        else:
            pe = self.pe(rois, group_ids=node_group_ids, normalize=False)
            feat = self.proj(torch.cat([roi_feats, pe], dim=-1)).float()
        aggregation_attention = None
        proxy_to_node_attention = None
        edge_type = edge_weight[:, 2] if edge_weight.numel() > 0 else None
        for layer_index, layer in enumerate(self.cchgc_layers):
            feat, proxy_feat, proxy_pos, membership, null_membership, proxy_to_node_attention, edge_scores, aggregation_attention = layer(feat, rois, proxy_feat, proxy_pos, membership, edge_index, proxy_node_mask, edge_type, node_slice_ids, null_membership_prior=null_membership)
        self.last_proxy_membership = membership
        self.last_null_membership = null_membership
        self.last_alpha_node_to_proxy = aggregation_attention
        self.last_alpha_proxy_to_node = proxy_to_node_attention
        self.last_proxy_pos = proxy_pos
        loss_ord = feat.new_zeros(())
        return (feat, proxy_feat, membership, null_membership, loss_ord)

class MainModel(tnn.Module):

    def __init__(self, cfg, model_ckpt=None, model_yaml=None, verbose=True, model=None):
        super().__init__()
        if model_ckpt is None:
            model_ckpt = model
        self.cfg = cfg
        self.device = torch.device(_cfg_get(cfg, 'DEVICE', 'cuda:0' if torch.cuda.is_available() else 'cpu'))
        self.plots = _cfg_get(cfg, 'PLOTS', True)
        data_cfg = _cfg_get(self.cfg, 'DATA_CFG', None) or _cfg_get(self.cfg, 'DATA', {})
        self.kpt_shape = _cfg_get(data_cfg, 'KPT_SHAPE', [6, 2])
        self.label2class, self.class2label = _normalise_categories(_cfg_get(data_cfg, 'CATEGORIES', DEFAULT_CATEGORIES))
        self.num_classes = len(self.label2class)
        self.detector_label2class, self.detector_class2label = _normalise_categories(_cfg_get(data_cfg, 'DETECTOR_CATEGORIES', self.label2class))
        missing_detector_categories = [name for name in self.label2class if name not in self.detector_class2label]
        if missing_detector_categories:
            raise ValueError(f'Detector categories do not cover model categories: {missing_detector_categories}')
        self.detector_projection_indices = [int(self.detector_class2label[name]) for name in self.label2class]
        self.bg_label = int(self.class2label.get('BG', 0))
        self.register_buffer('proxy_label_ids', torch.tensor([index for index in range(self.num_classes) if index != self.bg_label], dtype=torch.long))
        self.l6_t13 = _cfg_get(data_cfg, 'L6T13', 'DEFAULT') or 'DEFAULT'
        self.l6_t13 = str(self.l6_t13).upper()
        if self.l6_t13 not in {'L6', 'T13', 'DEFAULT'}:
            self.l6_t13 = 'DEFAULT'
        order_names = {'DEFAULT': ['S1', 'L5', 'L4', 'L3', 'L2', 'L1', 'T12', 'T11', 'T10', 'T9', 'T8', 'T7', 'T6', 'T5', 'T4', 'T3', 'T2', 'T1', 'C7', 'C6', 'C5', 'C4', 'C3', 'C2', 'C1', 'BG']}
        if 'L6' in self.class2label:
            order_names['L6'] = ['S1', 'L6', 'L5', 'L4', 'L3', 'L2', 'L1', 'T12', 'T11', 'T10', 'T9', 'T8', 'T7', 'T6', 'T5', 'T4', 'T3', 'T2', 'T1', 'C7', 'C6', 'C5', 'C4', 'C3', 'C2', 'C1', 'BG']
        if 'T13' in self.class2label:
            order_names['T13'] = ['S1', 'L5', 'L4', 'L3', 'L2', 'L1', 'T13', 'T12', 'T11', 'T10', 'T9', 'T8', 'T7', 'T6', 'T5', 'T4', 'T3', 'T2', 'T1', 'C7', 'C6', 'C5', 'C4', 'C3', 'C2', 'C1', 'BG']
        self.index_dict = {variant: torch.tensor([self.class2label[name] for name in names]) for variant, names in order_names.items()}
        if self.l6_t13 not in self.index_dict:
            self.l6_t13 = 'DEFAULT'
        self.class2order = self.index_dict[self.l6_t13].to(self.device)
        self.order_weights = tnn.Parameter(torch.ones(self.num_classes, device=self.device), requires_grad=True)
        self.label2order = torch.full((self.num_classes,), int(self.class2order.shape[0] - 1), dtype=torch.long, device=self.device)
        for rank, label in enumerate(self.class2order):
            self.label2order[label] = rank
        model_cfg = _cfg_get(self.cfg, 'MODEL_CFG', {}) or {}
        refine_cfg = _cfg_get(self.cfg, 'REFINE_CFG', {}) or {}
        model_refine_cfg = _cfg_get(model_cfg, 'refine', {}) or {}
        self.dynamic_variant_order = True
        self.identity_residual = False
        self.detach_proxy_assignment = False
        self.learned_component_decoder = False
        self.independent_node_classifier = False
        self.independent_fg_gate = False
        self.explicit_error_gate = False
        self.safe_refine_gate = False
        self.base_logit_temperature = 1.0
        self.excluded_variant_categories = set()
        self.dilation_scales = _cfg_get(model_refine_cfg, 'dilation_scales', _cfg_get(refine_cfg, 'DILATION_SCALES', [1, 2, 3]))
        self.cost_threshold = _cfg_get(model_refine_cfg, 'cost_threshold', _cfg_get(refine_cfg, 'COST_THRESHOLD', 0.7))
        self.score_threshold = _cfg_get(model_refine_cfg, 'score_threshold', _cfg_get(refine_cfg, 'SCORE_THRESHOLD', 0.1))
        self.dist_threshold = _cfg_get(model_refine_cfg, 'dist_threshold', _cfg_get(refine_cfg, 'DIST_THRESHOLD', [10, 50]))
        self.cchgc_d0 = float(_cfg_get(model_refine_cfg, 'd0', _cfg_get(model_refine_cfg, 'cchgc_d0', _cfg_get(refine_cfg, 'CCHGC_D0', _cfg_get(refine_cfg, 'D0', 1.8)))))
        self.edge_direction = str(_cfg_get(model_refine_cfg, 'edge_direction', _cfg_get(refine_cfg, 'EDGE_DIRECTION', 'receiver'))).lower()
        if self.edge_direction not in {'receiver', 'paper', 'neighbor_to_center', 'legacy_source', 'source', 'center_to_neighbor'}:
            self.edge_direction = 'receiver'
        self.message_mode = str(_cfg_get(model_refine_cfg, 'message_mode', _cfg_get(refine_cfg, 'MESSAGE_MODE', 'legacy'))).lower()
        self.share_dominant_factor = bool(_cfg_get(model_refine_cfg, 'share_dominant_factor', _cfg_get(refine_cfg, 'SHARE_DOMINANT_FACTOR', False)))
        if self.share_dominant_factor:
            self.message_mode = 'shared_dominant_factor'
        if self.message_mode not in KANEdgeWeight.VALID_MESSAGE_MODES:
            raise ValueError(f'Unsupported MESSAGE_MODE={self.message_mode!r}')
        self.node_init_mode = str(_cfg_get(model_refine_cfg, 'node_init_mode', _cfg_get(refine_cfg, 'NODE_INIT_MODE', 'sincos_pe'))).lower()
        if self.node_init_mode not in {'sincos_pe', 'paper_concat'}:
            raise ValueError("NODE_INIT_MODE must be 'sincos_pe' or 'paper_concat'")
        self.dominant_factor_projection = str(_cfg_get(model_refine_cfg, 'dominant_factor_projection', _cfg_get(refine_cfg, 'DOMINANT_FACTOR_PROJECTION', 'mlp'))).lower()
        if self.dominant_factor_projection not in KANEdgeWeight.VALID_FACTOR_PROJECTIONS:
            raise ValueError("DOMINANT_FACTOR_PROJECTION must be 'mlp' or 'paper_linear'")
        self.use_proxy_pred = True
        self.proxy_init_mode = str(_cfg_get(model_refine_cfg, 'proxy_init_mode', _cfg_get(refine_cfg, 'PROXY_INIT_MODE', 'class_aligned'))).lower()
        self.structure_evolution_mode = str(_cfg_get(model_refine_cfg, 'structure_evolution_mode', _cfg_get(refine_cfg, 'STRUCTURE_EVOLUTION_MODE', 'soft_class_aligned'))).lower()
        valid_proxy_paths = {('class_aligned', 'soft_class_aligned')}
        if (self.proxy_init_mode, self.structure_evolution_mode) not in valid_proxy_paths:
            raise ValueError(f'unsupported proxy path: {self.proxy_init_mode}/{self.structure_evolution_mode}')
        self.proxy_coordinate_update_mode = str(_cfg_get(model_refine_cfg, 'proxy_coordinate_update_mode', _cfg_get(refine_cfg, 'PROXY_COORDINATE_UPDATE_MODE', 'auto'))).lower()
        if self.proxy_coordinate_update_mode == 'auto':
            self.proxy_coordinate_update_mode = 'evidence_fallback'
        if self.proxy_coordinate_update_mode not in {'evidence_fallback', 'paper_eq1'}:
            raise ValueError('unsupported PROXY_COORDINATE_UPDATE_MODE')
        self.proxy_communication_top_k = int(_cfg_get(model_refine_cfg, 'proxy_communication_top_k', _cfg_get(refine_cfg, 'PROXY_COMMUNICATION_TOP_K', 0)))
        if self.proxy_communication_top_k < 0:
            raise ValueError('PROXY_COMMUNICATION_TOP_K must be non-negative')
        self.proxy_assignment_source = str(_cfg_get(model_refine_cfg, 'proxy_assignment_source', _cfg_get(refine_cfg, 'PROXY_ASSIGNMENT_SOURCE', 'shared_kasew'))).lower()
        if self.proxy_assignment_source not in {'independent', 'shared_kasew'}:
            raise ValueError("proxy_assignment_source must be 'independent' or 'shared_kasew'")
        self.prior_guided_proxy_init = bool(_cfg_get(model_refine_cfg, 'prior_guided_proxy_init', _cfg_get(refine_cfg, 'PRIOR_GUIDED_PROXY_INIT', True)))
        self.proxy_feature_init = str(_cfg_get(model_refine_cfg, 'proxy_feature_init', _cfg_get(refine_cfg, 'PROXY_FEATURE_INIT', 'evidence_fallback_pooled'))).lower()
        if self.proxy_feature_init not in {'current', 'evidence_fallback_pooled'}:
            raise ValueError("proxy_feature_init must be 'current' or 'evidence_fallback_pooled'")
        self.proxy_class_prior_weight = float(_cfg_get(model_refine_cfg, 'proxy_class_prior_weight', _cfg_get(refine_cfg, 'PROXY_CLASS_PRIOR_WEIGHT', 0.1)))
        self.proxy_position_prior_weight = float(_cfg_get(model_refine_cfg, 'proxy_position_prior_weight', _cfg_get(refine_cfg, 'PROXY_POSITION_PRIOR_WEIGHT', 0.1)))
        self.proxy_position_prior_temperature = float(_cfg_get(model_refine_cfg, 'proxy_position_prior_temperature', _cfg_get(refine_cfg, 'PROXY_POSITION_PRIOR_TEMPERATURE', 1.0)))
        if min(self.proxy_class_prior_weight, self.proxy_position_prior_weight) < 0:
            raise ValueError('proxy class/position prior weights must be non-negative')
        if self.proxy_position_prior_temperature <= 0:
            raise ValueError('proxy position prior temperature must be positive')
        self.use_ccr = self.use_proxy = self.use_cchgc = self.use_kan = self.use_pe = True
        self.num_cckag_layers = _cfg_get(model_cfg, 'num_cckag_layers', _cfg_get(refine_cfg, 'NUM_LAYERS', 2))
        self.assignment_prior_layer_weights = _float_list(_cfg_get(model_refine_cfg, 'assignment_prior_layer_weights', _cfg_get(refine_cfg, 'ASSIGNMENT_PRIOR_LAYER_WEIGHTS', [0.0])), length=self.num_cckag_layers, default=0.0)
        self.separate_edge_type_normalization = bool(_cfg_get(model_refine_cfg, 'separate_edge_type_normalization', _cfg_get(refine_cfg, 'SEPARATE_EDGE_TYPE_NORMALIZATION', False)))
        self.spline_order = int(_cfg_get(model_refine_cfg, 'spline_order', _cfg_get(refine_cfg, 'SPLINE_ORDER', 4)))
        if self.spline_order < 1:
            raise ValueError('spline_order must be >= 1')
        self.use_proxy_pred = True
        self.simcalculator = SimCalculaor()
        self.backbone = None
        self.hidden_dim = int(_cfg_get(model_refine_cfg, 'semantic_feature_dim', _cfg_get(refine_cfg, 'SEMANTIC_FEATURE_DIM', 256)))
        if self.hidden_dim < 1:
            raise ValueError('SEMANTIC_FEATURE_DIM must be positive')
        self.graph_dim = self.hidden_dim + 3 if self.node_init_mode == 'paper_concat' else self.hidden_dim
        self.proxy_label_prior_weight = float(_cfg_get(model_refine_cfg, 'proxy_label_prior_weight', _cfg_get(refine_cfg, 'PROXY_LABEL_PRIOR_WEIGHT', 0.0)))
        self.num_proxy_classes = int(self.proxy_label_ids.numel())
        self.proxy_class_embedding = tnn.Parameter(torch.empty(self.num_proxy_classes, self.hidden_dim))
        tnn.init.normal_(self.proxy_class_embedding, mean=0.0, std=0.02)
        self.proxy_assign_projector = tnn.Sequential(tnn.LayerNorm(self.hidden_dim), tnn.Linear(self.hidden_dim, self.hidden_dim), tnn.SiLU())
        self.proxy_assign_bias = tnn.Parameter(torch.zeros(self.num_proxy_classes))
        self.proxy_null_head = tnn.Sequential(tnn.LayerNorm(self.hidden_dim), tnn.Linear(self.hidden_dim, 1))
        self.register_buffer('_regularizer_step', torch.zeros((), dtype=torch.long))
        self.cckagnn = CCKAGNN(dim=self.hidden_dim, num_layers=self.num_cckag_layers, use_cchgc=self.use_cchgc, use_kan=self.use_kan, use_pe=self.use_pe, spline_order=self.spline_order, message_mode=self.message_mode, node_init_mode=self.node_init_mode, dominant_factor_projection=self.dominant_factor_projection, proxy_coordinate_update_mode=self.proxy_coordinate_update_mode, proxy_assignment_source=self.proxy_assignment_source, assignment_prior_layer_weights=self.assignment_prior_layer_weights, separate_edge_type_normalization=self.separate_edge_type_normalization, proxy_communication_top_k=self.proxy_communication_top_k)
        self.to(self.device)

    def forward(self, batch, backbone_results=None, *args, **kwargs):
        return self.forward_refine_results(backbone_results if backbone_results is not None else batch)

    def forward_refine_results(self, backbone_results):
        """Run ORGAN on detector results without ground truth."""
        if self.training:
            raise RuntimeError('Call eval() before ORGAN inference.')
        return self._forward_refine_results(backbone_results)

    def _forward_refine_results(self, backbone_results, total_loss=None, plot_images=None):
        if total_loss is None:
            total_loss = torch.tensor(0.0, device=self.device)
        if not isinstance(backbone_results, dict):
            raise TypeError("Expected backbone_results as {case_id: {image_spacing: ..., detect_data: ...}}.")
        nodes, edge_index, edge_weight, proxy_feat, proxy_pos, alpha, null_membership, proxy_node_mask = self.build_refine_graph(backbone_results)
        if nodes.shape[0] == 0:
            empty_out = torch.empty(0, self.num_classes, device=self.device)
            return ((empty_out, nodes), total_loss)
        paper_positions = nodes[:, NODE_META_DIM:NODE_META_DIM + PAPER_POSITION_DIM]
        semantic_start = NODE_META_DIM + PAPER_POSITION_DIM
        semantic_features = nodes[:, semantic_start:semantic_start + self.hidden_dim]
        base_features = nodes[:, semantic_start + self.hidden_dim:semantic_start + self.hidden_dim + self.num_classes]
        node_feat_out, proxy_feat_out, alpha_out, null_out, loss_ord = self.cckagnn(semantic_features, paper_positions, edge_index, edge_weight, proxy_feat, proxy_pos, alpha, null_membership, None, proxy_node_mask, nodes[:, 0].long(), nodes[:, 3].long())
        self.last_proxy_node_mask = proxy_node_mask
        proxy_logits = None
        node_logits, proxy_logits, _ = self._decode_class_aligned_predictions(alpha_out, null_out)
        node_logits = self._apply_identity_residual(node_logits, base_features, nodes=nodes)
        self.last_node_logits = node_logits
        self._record_patient_variants(nodes, node_logits.argmax(dim=-1))
        return ((node_logits, nodes), total_loss)

    def _decode_class_aligned_predictions(self, membership, null_membership):
        """Decode permanent anatomical proxy membership directly as classes."""
        if membership.dim() != 2:
            raise ValueError('class-aligned membership must be a [N, K] tensor')
        if null_membership.shape != membership.shape[:1]:
            raise ValueError('null membership must contain one probability per node')
        proxy_labels = getattr(self, 'last_proxy_label_ids', None)
        if proxy_labels is None or proxy_labels.numel() != membership.shape[1]:
            raise ValueError('proxy label mapping does not match membership columns')
        class_membership = membership.new_zeros(membership.shape[0], self.num_classes)
        class_membership[:, self.bg_label] = null_membership
        if membership.shape[1] > 0:
            class_membership.index_add_(1, proxy_labels.to(device=membership.device, dtype=torch.long), membership)
        class_membership = class_membership / class_membership.sum(dim=-1, keepdim=True).clamp_min(EPS)
        node_logits = class_membership.clamp_min(EPS).log()
        predicted_label = class_membership.argmax(dim=-1)
        proxy_id = torch.where(predicted_label.eq(self.bg_label), torch.full_like(predicted_label, -1), predicted_label)
        hard_membership = F.one_hot(predicted_label, num_classes=self.num_classes).to(class_membership.dtype)
        self.last_class_membership = class_membership
        self.last_proxy_logits = None
        self.last_proxy_id = proxy_id
        self.last_proxy_membership = membership
        self.last_null_membership = null_membership
        self.last_hard_proxy_membership = hard_membership
        self.last_alpha = membership
        self.last_alpha_node_to_proxy = getattr(self.cckagnn, 'last_alpha_node_to_proxy', None)
        self.last_alpha_proxy_to_node = getattr(self.cckagnn, 'last_alpha_proxy_to_node', None)
        return (node_logits, None, proxy_id)

    def _base_logits(self, base_features):
        if base_features.dim() == 1:
            base_features = base_features.unsqueeze(0)
        if base_features.shape[-1] < self.num_classes:
            base_logits = F.pad(base_features, (0, self.num_classes - base_features.shape[-1]))
        else:
            base_logits = base_features[:, :self.num_classes]
        return base_logits / max(float(getattr(self, 'base_logit_temperature', 1.0)), 1e-06)

    def _apply_identity_residual(self, refine_delta, base_features, nodes=None):
        self.last_refine_gate = None
        self.last_applied_refine_gate = None
        self.last_error_gate_logits = None
        return refine_delta

    def _ensure_tensor(self, data, dtype=None):
        if torch.is_tensor(data):
            tensor = data.to(dtype=dtype) if dtype is not None else data
        elif isinstance(data, np.ndarray):
            tensor = torch.from_numpy(data)
            tensor = tensor.to(dtype=dtype) if dtype is not None else tensor
        elif isinstance(data, (list, tuple)):
            tensor = torch.tensor(data, dtype=dtype)
        else:
            raise ValueError(f'Unsupported input type: {type(data)!r}')
        return tensor.to(self.device)

    def _match_feature_dim(self, features):
        if features.dim() == 1:
            features = features.unsqueeze(0)
        if features.shape[-1] == self.hidden_dim:
            return features
        if features.shape[-1] < self.hidden_dim:
            return F.pad(features, (0, self.hidden_dim - features.shape[-1]))
        return features[:, :self.hidden_dim]

    def _paper_positions(self, positions, spacing=None, coordinate_space_size=None, image_size=None, slice_index_origin=None, num_slices=None):
        """
        Build the paper's single canonical position p=(x, y, gamma*z)/D.

        Detector boxes/keypoints stay in their raw evaluation coordinate space.
        Only graph geometry, PE, KAN deltas, and proxy positions use p.
        """
        positions = positions.float()
        if positions.numel() == 0:
            return positions.clone()
        spacing_tensor = torch.as_tensor(spacing if spacing is not None else [1.0, 1.0, 1.0], dtype=positions.dtype, device=positions.device).flatten()
        spacing_tensor = F.pad(spacing_tensor, (0, max(0, 3 - spacing_tensor.numel())), value=1.0)[:3]
        spacing_tensor = torch.where(torch.isfinite(spacing_tensor) & spacing_tensor.gt(EPS), spacing_tensor, torch.ones_like(spacing_tensor))
        sx, sy, sz = spacing_tensor.unbind()
        gamma = sz / ((sx + sy) * 0.5).clamp_min(EPS)
        x_extent = y_extent = z_extent = None
        if isinstance(coordinate_space_size, dict):
            x_extent = coordinate_space_size.get('x')
            y_extent = coordinate_space_size.get('y')
            z_extent = coordinate_space_size.get('z')
        elif coordinate_space_size is not None:
            size = torch.as_tensor(coordinate_space_size).flatten().tolist()
            if len(size) >= 2:
                x_extent, y_extent = size[:2]
            if len(size) >= 3:
                z_extent = size[2]
        if x_extent is None or y_extent is None:
            if image_size is not None:
                legacy_size = torch.as_tensor(image_size).flatten()
                if legacy_size.numel() >= 2:
                    x_extent = float(legacy_size[1].item()) / float(sx.item())
                    y_extent = float(legacy_size[0].item()) / float(sy.item())
            if x_extent is None:
                x_extent = float(positions[:, 0].max().item()) + 1.0
            if y_extent is None:
                y_extent = float(positions[:, 1].max().item()) + 1.0
        z_origin = float(slice_index_origin) if slice_index_origin is not None else float(positions[:, 2].min().item())
        if num_slices is not None:
            z_extent = num_slices
        if z_extent is None:
            z_extent = float(positions[:, 2].max().item()) - z_origin + 1.0
        x_span = positions.new_tensor(max(float(x_extent) - 1.0, 1.0))
        y_span = positions.new_tensor(max(float(y_extent) - 1.0, 1.0))
        z_span = positions.new_tensor(max(float(z_extent) - 1.0, 0.0))
        denominator = torch.sqrt(x_span.square() + y_span.square() + gamma.square() * z_span.square()).clamp_min(EPS)
        local = positions.clone()
        local[:, 2] = local[:, 2] - z_origin
        paper_pos = torch.stack([local[:, 0], local[:, 1], gamma * local[:, 2]], dim=-1) / denominator
        if not torch.isfinite(paper_pos).all():
            raise FloatingPointError('Canonical paper coordinates contain NaN or Inf')
        self.last_coordinate_diagnostics = {'x_extent': float(x_extent), 'y_extent': float(y_extent), 'z_extent': float(z_extent), 'z_origin': z_origin, 'gamma': float(gamma.item()), 'denominator': float(denominator.item())}
        return paper_pos

    def build_refine_graph(self, backbone_results):
        num_node = 0
        node_list = []
        edge_list = []
        weight_list = []
        all_proxy_feats = []
        all_proxy_pos = []
        all_alpha = []
        all_null_membership = []
        all_component_ids = []
        component_offset = 0
        patient_node_counts = []
        self.last_slice_ids = []
        for i, (ilename, result) in enumerate(backbone_results.items()):
            current_spacing = result.get('image_spacing', [1.0, 1.0, 1.0])
            pred_data = result.get('detect_data', {})
            sub_nodes, sub_edges, sub_weights = self.build_refine_subgraph({}, pred_data, num_node, current_spacing, i, result.get('image_size', result.get('ori_shape', result.get('img_size', None))), result.get('coordinate_space_size'), result.get('slice_index_origin'), result.get('num_slices'))
            num_nodes_this = len(sub_nodes)
            if num_nodes_this == 0:
                continue
            component_ids, component_offset = self._component_ids_for_predictions(pred_data, component_offset, self._last_subgraph_source_node_ids)
            if component_ids.shape[0] != num_nodes_this:
                raise RuntimeError(f'component/node mismatch: components={component_ids.shape[0]} nodes={num_nodes_this}')
            all_component_ids.append(component_ids)
            node_pos = sub_nodes[:, NODE_META_DIM:NODE_META_DIM + PAPER_POSITION_DIM]
            semantic_start = NODE_META_DIM + PAPER_POSITION_DIM
            node_feat = sub_nodes[:, semantic_start:semantic_start + self.hidden_dim]
            class_logits = sub_nodes[:, semantic_start + self.hidden_dim:semantic_start + self.hidden_dim + self.num_classes]
            pred_class = sub_nodes[:, 5].long()
            proxy_feat, proxy_pos, alpha, null_membership = self._build_proxy_nodes(node_pos, node_feat, pred_class, class_logits)
            all_proxy_feats.append(proxy_feat)
            all_proxy_pos.append(proxy_pos)
            all_null_membership.append(null_membership)
            all_alpha.append(alpha)
            patient_node_counts.append(num_nodes_this)
            num_node += num_nodes_this
            node_list.append(sub_nodes)
            edge_list.append(sub_edges)
            weight_list.append(sub_weights)
        if not node_list:
            nodes = torch.empty(0, NODE_META_DIM + PAPER_POSITION_DIM + self.hidden_dim + self.num_classes, device=self.device)
            edge_index = torch.empty(2, 0, dtype=torch.long, device=self.device)
            edge_weight = torch.empty(0, 4, dtype=torch.float32, device=self.device)
            proxy_feat = torch.empty(0, self.hidden_dim, device=self.device)
            proxy_pos = torch.empty(0, 3, device=self.device)
            alpha = torch.empty(0, 0, device=self.device)
            null_membership = torch.empty(0, device=self.device)
            proxy_node_mask = torch.empty(0, 0, dtype=torch.bool, device=self.device)
            self.last_component_ids = torch.empty(0, dtype=torch.long, device=self.device)
            self.last_proxy_label_ids = torch.empty(0, dtype=torch.long, device=self.device)
            return (nodes, edge_index, edge_weight, proxy_feat, proxy_pos, alpha, null_membership, proxy_node_mask)
        nodes = torch.cat(node_list, dim=0)
        self.last_component_ids = torch.cat(all_component_ids, dim=0).to(self.device)
        edge_index = torch.cat(edge_list, dim=-1)
        edge_weight = torch.cat(weight_list, dim=0)
        if all_proxy_feats:
            proxy_feat = torch.cat(all_proxy_feats, dim=0)
            proxy_pos = torch.cat(all_proxy_pos, dim=0)
            alphas = []
            masks = []
            for i, alpha_p in enumerate(all_alpha):
                N_p = patient_node_counts[i]
                K_prev = sum([p.shape[0] for p in all_proxy_feats[:i]])
                K_curr = alpha_p.shape[1]
                full_alpha = torch.zeros(N_p, proxy_feat.shape[0], device=nodes.device)
                full_mask = torch.zeros(N_p, proxy_feat.shape[0], dtype=torch.bool, device=nodes.device)
                full_alpha[:, K_prev:K_prev + K_curr] = alpha_p
                full_mask[:, K_prev:K_prev + K_curr] = True
                alphas.append(full_alpha)
                masks.append(full_mask)
            null_membership = torch.cat(all_null_membership, dim=0)
            self.last_proxy_label_ids = torch.cat([self.proxy_label_ids for _ in all_proxy_feats], dim=0)
            alpha = torch.cat(alphas, dim=0)
            proxy_node_mask = torch.cat(masks, dim=0)
        else:
            proxy_feat = torch.empty(0, self.hidden_dim, device=self.device)
            proxy_pos = torch.empty(0, 3, device=self.device)
            alpha = torch.empty(nodes.shape[0], 0, device=self.device)
            null_membership = torch.ones(nodes.shape[0], device=self.device)
            proxy_node_mask = torch.empty(nodes.shape[0], 0, dtype=torch.bool, device=self.device)
            self.last_proxy_label_ids = torch.empty(0, dtype=torch.long, device=self.device)
        return (nodes, edge_index, edge_weight, proxy_feat, proxy_pos, alpha, null_membership, proxy_node_mask)

    def _component_ids_for_predictions(self, preds, component_offset=0, node_ids=None):
        """Return evaluator-component IDs in the exact node construction order."""
        components = _build_evaluator_components(preds, list(self.label2class))
        node_to_component = {}
        next_component = int(component_offset)
        for label_components in components.values():
            for component in label_components:
                for node in component['nodes']:
                    node_to_component[node['node_id']] = next_component
                next_component += 1
        ordered = []
        if node_ids is None:
            node_ids = [(str(slice_key), index) for slice_key, detections in preds.items() if isinstance(detections, list) for index in range(len(detections))]
        for node_id in node_ids:
            ordered.append(node_to_component.get((str(node_id[0]), int(node_id[1])), -1))
        return (torch.as_tensor(ordered, dtype=torch.long, device=self.device), next_component)

    def _variant_from_prediction_labels(self, pred_labels):
        """Infer the anatomical variant from detector predictions only."""
        label_ids = set(torch.as_tensor(pred_labels).detach().cpu().long().tolist())
        t13_label = self.class2label.get('T13')
        l6_label = self.class2label.get('L6')
        if t13_label is not None and t13_label in label_ids:
            return 'T13'
        if l6_label is not None and l6_label in label_ids:
            return 'L6'
        return 'DEFAULT'

    def _label2order_for_prediction_labels(self, pred_labels):
        if not self.dynamic_variant_order:
            return (self.label2order, self.l6_t13)
        variant = self._variant_from_prediction_labels(pred_labels)
        class_order = self.index_dict[variant].to(self.device)
        bg_rank = int(class_order.shape[0] - 1)
        label2order = torch.full((self.num_classes,), bg_rank, dtype=torch.long, device=self.device)
        for rank, label in enumerate(class_order):
            label2order[label] = rank
        return (label2order, variant)

    def _record_patient_variants(self, nodes, labels):
        if nodes.shape[0] != labels.shape[0]:
            raise ValueError('patient variant labels must align with graph nodes')
        variants = {}
        patient_ids = nodes[:, 0].long()
        for patient_id in torch.unique(patient_ids):
            mask = patient_ids.eq(patient_id)
            variants[int(patient_id.item())] = self._variant_from_prediction_labels(labels[mask])
        self.last_patient_variants = variants

    def build_refine_subgraph(self, golds: Dict, preds: Dict, global_idx=0, spacing=None, pid=0, image_size=None, coordinate_space_size=None, slice_index_origin=None, num_slices=None):
        """
        Construct one patient graph.

        Node layout:
          [23 raw/evaluation metadata | 3 canonical paper coordinates |
           semantic_feature | detector class_logits]
        """
        metadata_rows = []
        raw_positions = []
        semantic_rows = []
        logit_rows = []
        slice_ids = []
        self._last_subgraph_filter_counts = {'variant_nodes': 0, 'duplicate_bg_nodes': 0}
        self._last_subgraph_source_node_ids = []
        for slice_idx, pred_list in preds.items():
            if len(pred_list) == 0:
                continue
            source_indices = torch.arange(len(pred_list), dtype=torch.long)
            pred_box, pred_score, pred_cls, pred_keypoint, pred_semantic, pred_logits = self.list2tensor(pred_list, is_gold=False)
            cx = (pred_box[:, 0] + pred_box[:, 2]) / 2
            cy = (pred_box[:, 1] + pred_box[:, 3]) / 2
            sid = int(slice_idx.split('_')[-1])
            z = torch.full((len(cx),), sid)
            pids = torch.full((len(cx),), pid).unsqueeze(-1)
            raw_position = torch.stack([cx, cy, z], dim=-1)
            reserved_metadata = torch.zeros_like(pred_cls, dtype=torch.long)
            self._last_subgraph_source_node_ids.extend(((str(slice_idx), int(index)) for index in source_indices.tolist()))
            metadata_rows.append(torch.cat([pids, raw_position, reserved_metadata, pred_cls, pred_score, pred_box, pred_keypoint], dim=-1))
            raw_positions.append(raw_position)
            semantic_rows.append(pred_semantic)
            logit_rows.append(pred_logits)
            slice_ids.extend([sid] * len(raw_position))
        node_width = NODE_META_DIM + PAPER_POSITION_DIM + self.hidden_dim + self.num_classes
        if not metadata_rows:
            return (torch.empty(0, node_width, device=self.device), torch.empty(2, 0, dtype=torch.long, device=self.device), torch.empty(0, 4, device=self.device))
        metadata = torch.cat(metadata_rows, dim=0).float().to(self.device)
        raw_positions = torch.cat(raw_positions, dim=0).float().to(self.device)
        semantic_features = torch.cat(semantic_rows, dim=0).float().to(self.device)
        detector_logits = torch.cat(logit_rows, dim=0).float().to(self.device)
        slice_ids = torch.tensor(slice_ids, device=self.device)
        paper_positions = self._paper_positions(raw_positions, spacing=spacing, coordinate_space_size=coordinate_space_size, image_size=image_size, slice_index_origin=slice_index_origin, num_slices=num_slices)
        all_nodes = torch.cat([metadata, paper_positions, semantic_features, detector_logits], dim=-1)
        self.last_paper_positions = paper_positions
        node_pred_label = metadata[:, 5].long()
        topology_label = node_pred_label
        patient_label2order, _ = self._label2order_for_prediction_labels(topology_label)
        self.last_topology_label = topology_label
        node_order = patient_label2order[topology_label]
        num_nodes = len(all_nodes)
        spatial_dists = torch.cdist(paper_positions, paper_positions)
        feat_dists = (1 - F.cosine_similarity(semantic_features.unsqueeze(1), semantic_features.unsqueeze(0), dim=-1)) / 2
        dist_mat = spatial_dists + feat_dists
        num_scales = 3
        neighbours_per_scale = 2
        local_edges = []
        edges_type = []
        paper_receiver_direction = self.edge_direction in {'receiver', 'paper', 'neighbor_to_center'}

        def append_center_neighbor_edge(center_idx, neighbor_idx, edge_meta):
            center_idx = int(center_idx)
            neighbor_idx = int(neighbor_idx.item()) if torch.is_tensor(neighbor_idx) else int(neighbor_idx)
            if paper_receiver_direction:
                local_edges.append((neighbor_idx, center_idx))
            else:
                local_edges.append((center_idx, neighbor_idx))
            edges_type.append(edge_meta)
        for center in range(num_nodes):
            same_slice = slice_ids == slice_ids[center]
            not_self = torch.arange(num_nodes, device=self.device) != center
            intra = same_slice & not_self
            inter = ~same_slice & not_self
            if intra.any():
                candidates = torch.where(intra)[0]
                candidates = candidates[dist_mat[center, candidates] <= self.cchgc_d0]
                if candidates.numel() > 0:
                    order = dist_mat[center, candidates].argsort()
                    for scale in range(num_scales):
                        start = scale * neighbours_per_scale
                        end = min((scale + 1) * neighbours_per_scale, len(candidates))
                        if start >= len(candidates):
                            break
                        for neighbour in candidates[order[start:end]]:
                            importance = int(torch.abs(node_order[center] - node_order[neighbour]) == 1)
                            append_center_neighbor_edge(center, neighbour, (scale, 0, importance))
            if inter.any():
                candidates = torch.where(inter)[0]
                candidates = candidates[dist_mat[center, candidates] <= self.cchgc_d0]
                if candidates.numel() > 0:
                    order = dist_mat[center, candidates].argsort()
                    for scale in range(num_scales):
                        start = scale * neighbours_per_scale
                        end = min((scale + 1) * neighbours_per_scale, len(candidates))
                        if start >= len(candidates):
                            break
                        for neighbour in candidates[order[start:end]]:
                            same_track_label = topology_label[center] == topology_label[neighbour] and topology_label[center] > 0
                            append_center_neighbor_edge(center, neighbour, (scale, 1, int(same_track_label)))
        if not local_edges:
            return (all_nodes, torch.empty(2, 0, device=self.device, dtype=torch.long), torch.empty(0, 4, device=self.device))
        local_src = torch.tensor([edge[0] for edge in local_edges], device=self.device)
        local_dst = torch.tensor([edge[1] for edge in local_edges], device=self.device)
        edge_weight = torch.cat((torch.exp(-dist_mat[local_src, local_dst]).unsqueeze(-1), torch.tensor(edges_type, device=self.device)), dim=-1)
        edge_index = torch.stack([local_src + global_idx, local_dst + global_idx], dim=0)
        return (all_nodes, edge_index, edge_weight)

    @staticmethod
    def _fit_vector_dim(vector, size):
        vector = vector.flatten().float()
        if vector.numel() < size:
            vector = F.pad(vector, (0, size - vector.numel()))
        elif vector.numel() > size:
            vector = vector[:size]
        return vector

    def list2tensor(self, list_data, *, is_gold=False):
        boxes = []
        scores = []
        classes = []
        keypoints = []
        semantic_features = []
        class_logits = []
        for data in list_data:
            category = data.get('category', 'BG')
            det_score = float(data.get('score', 1.0))
            boxes.append(torch.tensor(data.get('bbox', [0, 0, 0, 0]), dtype=torch.float32))
            scores.append(det_score)
            keypoints.append(torch.tensor(data.get('keypoint', np.zeros((6, 2))), dtype=torch.float32).flatten())
            raw_logits = data.get('class_logits', data.get('detector_logits', data.get('feature', [])))
            logits = torch.as_tensor(raw_logits, dtype=torch.float32).flatten()
            if logits.numel() == len(self.detector_label2class):
                logits = logits[self.detector_projection_indices]
            else:
                logits = self._fit_vector_dim(logits, self.num_classes)
            if logits.numel() == 0:
                logits = torch.zeros(self.num_classes, dtype=torch.float32)
            if is_gold:
                if category not in self.class2label:
                    raise ValueError(f'Gold category {category!r} is excluded from this model')
                label = self.class2label[category]
            elif logits.numel() > 0:
                label = int(logits.argmax().item())
            else:
                label = self.class2label.get(category, self.bg_label)
            if not torch.any(logits) and 0 <= label < self.num_classes:
                logits[label] = det_score
            classes.append(label)
            class_logits.append(logits)
            raw_semantic = data.get('semantic_feature')
            if raw_semantic is None:
                raw_semantic = data.get('feature', [])
            semantic = torch.as_tensor(raw_semantic, dtype=torch.float32).flatten()
            if semantic.numel() == 0:
                semantic = torch.zeros(self.hidden_dim, dtype=torch.float32)
            semantic_features.append(self._fit_vector_dim(semantic, self.hidden_dim))
        return (torch.stack(boxes, 0), torch.tensor(scores).unsqueeze(-1), torch.tensor(classes).unsqueeze(-1), torch.stack(keypoints, 0), torch.stack(semantic_features, 0), torch.stack(class_logits, 0))

    def _build_proxy_nodes(self, node_pos, node_feat, pred_class, class_logits):
        """
        Build one permanent proxy for every non-background vertebra class.

        Assignment includes a dedicated null/background state so absent
        classes need not absorb node mass. The pooled contribution is
        evidence-gated so tiny diffuse mass cannot create a full proxy feature.
        The detector prior remains optional and weak.
        """
        num_nodes = node_pos.shape[0]
        num_proxies = int(self.proxy_label_ids.numel())
        if num_nodes == 0 or not self.use_proxy:
            return (torch.empty(0, node_feat.shape[-1], device=self.device), torch.empty(0, 3, device=self.device), torch.empty(num_nodes, 0, device=self.device), torch.ones(num_nodes, device=self.device))
        node_feat = node_feat.float()
        node_pos = node_pos.float()
        class_logits = class_logits.float()
        assign_query = self.proxy_assign_projector(node_feat)
        real_logits = assign_query @ self.proxy_class_embedding.transpose(0, 1) / math.sqrt(float(self.hidden_dim))
        real_logits = real_logits + self.proxy_assign_bias
        null_logits = self.proxy_null_head(node_feat).squeeze(-1)
        full_logits = node_feat.new_empty(num_nodes, self.num_classes)
        full_logits[:, self.bg_label] = null_logits
        full_logits[:, self.proxy_label_ids] = real_logits
        if bool(getattr(self, 'prior_guided_proxy_init', False)):
            detector_probs = F.softmax(self._base_logits(class_logits), dim=-1)
            real_detector_probs = detector_probs[:, self.proxy_label_ids]
            class_prior = real_detector_probs.clamp_min(EPS).log()
            detector_mass = real_detector_probs.sum(dim=0).unsqueeze(-1)
            detector_anchor = real_detector_probs.transpose(0, 1) @ node_pos / detector_mass.clamp_min(EPS)
            detector_evidence = real_detector_probs.amax(dim=0).unsqueeze(-1)
            scan_center = node_pos.mean(dim=0, keepdim=True)
            detector_anchor = detector_evidence * detector_anchor + (1.0 - detector_evidence) * scan_center
            scan_scale = (node_pos - scan_center).square().sum(dim=-1).mean().sqrt().clamp_min(0.001)
            position_distance2 = (node_pos.unsqueeze(1) - detector_anchor.unsqueeze(0)).square().sum(dim=-1) / scan_scale.square()
            position_prior = -0.5 * position_distance2 / self.proxy_position_prior_temperature ** 2
            position_prior = position_prior * detector_evidence.squeeze(-1).unsqueeze(0)
            full_logits[:, self.proxy_label_ids] = full_logits[:, self.proxy_label_ids] + self.proxy_class_prior_weight * class_prior + self.proxy_position_prior_weight * position_prior
            full_logits[:, self.bg_label] = full_logits[:, self.bg_label] + self.proxy_class_prior_weight * detector_probs[:, self.bg_label].clamp_min(EPS).log()
        if self.proxy_label_prior_weight != 0:
            detector_log_prior = F.log_softmax(self._base_logits(class_logits), dim=-1)
            full_logits = full_logits + self.proxy_label_prior_weight * detector_log_prior
        full_membership = F.softmax(full_logits, dim=-1)
        membership = full_membership[:, self.proxy_label_ids]
        null_membership = full_membership[:, self.bg_label]
        proxy_mass = membership.sum(dim=0).unsqueeze(-1)
        pooled_feat = membership.transpose(0, 1) @ node_feat / proxy_mass.clamp_min(EPS)
        pooled_pos = membership.transpose(0, 1) @ node_pos / proxy_mass.clamp_min(EPS)
        evidence = membership.amax(dim=0).unsqueeze(-1)
        scan_center = node_pos.mean(dim=0, keepdim=True)
        if getattr(self, 'proxy_feature_init', 'current') == 'evidence_fallback_pooled':
            proxy_feat = evidence * pooled_feat + (1.0 - evidence) * self.proxy_class_embedding
        else:
            proxy_feat = self.proxy_class_embedding + evidence * pooled_feat
        proxy_pos = evidence * pooled_pos + (1.0 - evidence) * scan_center
        conditional_membership = membership / membership.sum(dim=1, keepdim=True).clamp_min(EPS)
        top1 = conditional_membership.amax(dim=1)
        entropy = -(conditional_membership * conditional_membership.clamp_min(EPS).log()).sum(dim=1) / max(math.log(max(num_proxies, 2)), 1.0)
        proxy_soft_mass = conditional_membership.sum(dim=0)
        if num_proxies > 1:
            normalized_proxy_feat = F.normalize(proxy_feat, dim=-1)
            feat_similarity = normalized_proxy_feat @ normalized_proxy_feat.transpose(0, 1)
            upper = torch.triu_indices(num_proxies, num_proxies, offset=1, device=node_feat.device)
            feature_cosine = feat_similarity[upper[0], upper[1]]
            position_distance = torch.pdist(proxy_pos)
        else:
            feature_cosine = proxy_feat.new_empty(0)
            position_distance = proxy_pos.new_empty(0)
        self.last_initial_proxy_diagnostics = {'node_count': int(num_nodes), 'top1_sum': float(top1.detach().sum().item()), 'entropy_sum': float(entropy.detach().sum().item()), 'proxy_mass_sum': float(proxy_soft_mass.detach().sum().item()), 'proxy_mass_sq_sum': float(proxy_soft_mass.detach().square().sum().item()), 'proxy_count': int(num_proxies), 'feature_cosine_sum': float(feature_cosine.detach().sum().item()), 'feature_cosine_count': int(feature_cosine.numel()), 'position_distance_sum': float(position_distance.detach().sum().item()), 'position_distance_count': int(position_distance.numel())}
        self.last_initial_class_membership = full_membership
        self.last_initial_proxy_evidence = evidence.squeeze(-1)
        self.last_initial_proxy_label_ids = self.proxy_label_ids
        return (proxy_feat, proxy_pos, membership, null_membership)
RefineModel = MainModel
