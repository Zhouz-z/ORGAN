import copy
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from tqdm import tqdm
DEFAULT_CATEGORIES = ['BG', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'S1', 'T13']

def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if hasattr(cfg, 'get'):
        return cfg.get(key, default)
    return getattr(cfg, key, default)

def _normalise_categories(categories):
    if categories is None:
        categories = DEFAULT_CATEGORIES
    if isinstance(categories, dict):
        if all((isinstance(v, int) for v in categories.values())):
            label2class = [None] * (max((int(v) for v in categories.values())) + 1)
            for (name, idx) in categories.items():
                label2class[int(idx)] = name
            label2class = [str(i) if name is None else name for (i, name) in enumerate(label2class)]
            return (label2class, {name: idx for (idx, name) in enumerate(label2class)})

        def sort_key(item):
            (key, _) = item
            try:
                return (0, int(key))
            except (TypeError, ValueError):
                return (1, str(key))
        items = sorted(categories.items(), key=sort_key)
        label2class = [name for (_, name) in items]
        return (label2class, {name: idx for (idx, name) in enumerate(label2class)})
    label2class = list(categories)
    return (label2class, {name: idx for (idx, name) in enumerate(label2class)})

class Predictor:
    """Run the detector-result graph and decode vertebral predictions."""

    def __init__(self, cfg, model_file=None):
        self.cfg = cfg
        self.model_file = model_file
        inference_cfg = _cfg_get(cfg, 'INFERENCE', {}) or {}
        data_cfg = _cfg_get(cfg, 'DATA', {}) or {}
        refine_cfg = _cfg_get(cfg, 'REFINE_CFG', {}) or {}
        self.batch_size = int(_cfg_get(inference_cfg, 'BATCH_SIZE', 8) or 8)
        self.proxy_alpha_threshold = float(_cfg_get(refine_cfg, 'PROXY_ALPHA_THRESHOLD', 0.0))
        self.proxy_score_with_alpha = bool(_cfg_get(refine_cfg, 'PROXY_SCORE_WITH_ALPHA', False))
        self.proxy_keep_bg = bool(_cfg_get(refine_cfg, 'PROXY_KEEP_BG', False))
        self.proxy_output_mode = str(_cfg_get(refine_cfg, 'PROXY_OUTPUT_MODE', 'proxy_object_hard_threshold')).lower()
        valid_proxy_output_modes = {'proxy_object_hard_threshold', 'proxy_node_hard_keepall', 'proxy_node_soft_keepall'}
        if self.proxy_output_mode not in valid_proxy_output_modes:
            raise ValueError(f'Unsupported PROXY_OUTPUT_MODE={self.proxy_output_mode!r}; expected one of {sorted(valid_proxy_output_modes)}')
        (self.label2class, self.class2label) = _normalise_categories(_cfg_get(data_cfg, 'CATEGORIES', DEFAULT_CATEGORIES))
        self.bg_label = self.class2label.get('BG', 0)
        if hasattr(model_file, 'forward_refine_results'):
            self.model = model_file
        else:
            raise TypeError('Pass a strictly loaded MainModel instance.')
        self.model.eval()

    def __call__(self, base_data=None, image_filelist=None, basenet_onnx_file=None):
        if base_data is None:
            base_data = {}
        if not isinstance(base_data, dict) and '.json' in str(base_data):
            path = Path(base_data)
            if not path.exists():
                raise FileNotFoundError(f'{path} is not exists')
            with path.open('r', encoding='utf-8') as f:
                base_data = json.load(f)
        if not base_data:
            return {}
        results = {}
        key_list = list(base_data.keys())
        epochs = math.ceil(len(key_list) / self.batch_size)
        for epoch in tqdm(range(epochs), desc='ORGAN inference'):
            start = epoch * self.batch_size
            end = min(len(key_list), start + self.batch_size)
            batch_data = {key: base_data[key] for key in key_list[start:end]}
            if not batch_data:
                continue
            with torch.no_grad():
                ((logits, nodes), _) = self.model.forward_refine_results(batch_data)
            results.update(self.postprocess(batch_data, logits, nodes))
        return results

    def postprocess(self, batch_data, logits, nodes):
        refine_results = {}
        patient_names = list(batch_data.keys())
        for (image_name, image_data) in batch_data.items():
            output = copy.deepcopy(image_data)
            output['refine_data'] = {}
            for slice_key in image_data.get('detect_data', {}).keys():
                output['refine_data'][slice_key] = []
            refine_results[image_name] = output
        if logits is None or nodes is None or len(nodes) == 0:
            return refine_results
        self._validate_postprocess_tensors(batch_data, logits, nodes)
        decoded = self._decode_proxy_outputs(logits, nodes)
        probs = decoded['probs']
        labels = decoded['labels']
        scores = decoded['scores']
        alpha_scores = decoded['alpha_scores']
        proxy_ids = decoded['proxy_ids']
        use_proxy_decode = decoded['use_proxy_decode']
        nodes_cpu = nodes.detach().cpu()
        component_ids = getattr(self.model, 'last_component_ids', None)
        component_logits = getattr(self.model, 'last_node_component_keep_logits', None)
        if component_ids is not None:
            component_ids = component_ids.detach().cpu()
        if component_logits is not None:
            component_logits = component_logits.detach().cpu()
        slice_maps = {idx: self._build_slice_key_map(batch_data[name].get('detect_data', {})) for (idx, name) in enumerate(patient_names)}
        if use_proxy_decode:
            self._append_proxy_object_results(refine_results, patient_names, slice_maps, nodes_cpu, probs, labels, scores, alpha_scores, proxy_ids)
        else:
            for node_idx in range(nodes_cpu.shape[0]):
                extra = {}
                if component_ids is not None and component_ids.shape[0] == nodes_cpu.shape[0]:
                    extra['refine_component_id'] = int(component_ids[node_idx].item())
                if component_logits is not None and component_logits.shape[0] == nodes_cpu.shape[0]:
                    extra['component_keep_logit'] = float(component_logits[node_idx].item())
                    extra['component_keep_score'] = float(torch.sigmoid(component_logits[node_idx]).item())
                proxy_id = int(proxy_ids[node_idx].item())
                proxy_alpha = float(alpha_scores[node_idx].item())
                if proxy_id >= 0 and proxy_alpha >= self.proxy_alpha_threshold:
                    extra.update({'proxy_id': proxy_id, 'proxy_alpha': proxy_alpha})
                self._append_node_result(refine_results, patient_names, slice_maps, nodes_cpu, probs, labels, scores, node_idx=node_idx, extra=extra or None)
        self._sort_refine_results(refine_results)
        return refine_results

    def _validate_postprocess_tensors(self, batch_data, logits, nodes):
        if not torch.is_tensor(logits) or not torch.is_tensor(nodes):
            raise TypeError('predictor expects tensor logits and nodes')
        if logits.dim() != 2 or nodes.dim() != 2:
            raise ValueError(f'predictor expects rank-2 logits/nodes, got {logits.shape}/{nodes.shape}')
        if logits.shape[0] != nodes.shape[0]:
            raise ValueError(f'logit/node row mismatch: {logits.shape[0]} != {nodes.shape[0]}')
        if nodes.shape[1] < 23:
            raise ValueError(f'node metadata width must be at least 23, got {nodes.shape[1]}')
        expected_classes = len(self.label2class)
        if expected_classes and logits.shape[1] != expected_classes:
            raise ValueError(f'logit class width {logits.shape[1]} != category count {expected_classes}')
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError('non-finite predictor logits')
        metadata = nodes[:, :23]
        if not bool(torch.isfinite(metadata).all()):
            raise FloatingPointError('non-finite predictor node metadata')
        for (column, name) in ((0, 'patient'), (3, 'slice')):
            values = metadata[:, column]
            rounded = values.round()
            if not bool(torch.allclose(values, rounded, atol=0.0001, rtol=0.0)):
                raise ValueError(f'non-integral {name} ids in predictor nodes')
            if column == 0 and bool(((rounded < 0) | (rounded >= len(batch_data))).any()):
                raise ValueError('predictor patient id is outside the current batch')

    def _sort_refine_results(self, refine_results):
        for output in refine_results.values():
            for records in output.get('refine_data', {}).values():
                records.sort(key=lambda item: (self.class2label.get(item.get('category', 'BG'), len(self.label2class)), -float(item.get('score', 0.0)), item.get('bbox', [])))

    def _append_proxy_object_results(self, refine_results, patient_names, slice_maps, nodes_cpu, probs, labels, scores, alpha_scores, proxy_ids):
        groups = {}
        for node_idx in range(nodes_cpu.shape[0]):
            node = nodes_cpu[node_idx]
            pid = int(round(float(node[0].item())))
            if pid < 0 or pid >= len(patient_names):
                raise ValueError(f'proxy node patient id {pid} is outside batch size {len(patient_names)}')
            label = int(labels[node_idx].item())
            proxy_id = int(proxy_ids[node_idx].item())
            if proxy_id < 0:
                continue
            if float(alpha_scores[node_idx].item()) < self.proxy_alpha_threshold:
                continue
            if label == self.bg_label and (not self.proxy_keep_bg):
                continue
            groups.setdefault((pid, proxy_id), []).append(node_idx)
        for ((pid, proxy_id), member_indices) in groups.items():
            by_slice = {}
            for node_idx in member_indices:
                slice_id = int(round(float(nodes_cpu[node_idx][3].item())))
                by_slice.setdefault(slice_id, []).append(node_idx)
            group_score = max((float(scores[idx].item()) for idx in member_indices))
            group_alpha = max((float(alpha_scores[idx].item()) for idx in member_indices))
            member_count = len(member_indices)
            for (slice_id, slice_indices) in by_slice.items():
                best_idx = max(slice_indices, key=lambda idx: (float(scores[idx].item()), float(alpha_scores[idx].item()), float(nodes_cpu[idx][6].item()), tuple((-float(value) for value in nodes_cpu[idx][7:11]))))
                extra = {'proxy_id': int(proxy_id), 'proxy_alpha': float(alpha_scores[best_idx].item()), 'proxy_object_score': float(group_score), 'proxy_object_alpha': float(group_alpha), 'proxy_member_count': int(member_count)}
                self._append_node_result(refine_results, patient_names, slice_maps, nodes_cpu, probs, labels, scores, node_idx=best_idx, extra=extra)

    def _append_node_result(self, refine_results, patient_names, slice_maps, nodes_cpu, probs, labels, scores, node_idx, extra=None):
        node = nodes_cpu[node_idx]
        pid = int(round(float(node[0].item())))
        if pid < 0 or pid >= len(patient_names):
            raise ValueError(f'node patient id {pid} is outside batch size {len(patient_names)}')
        image_name = patient_names[pid]
        slice_id = int(round(float(node[3].item())))
        slice_key = slice_maps.get(pid, {}).get(slice_id, f'slice_{slice_id}')
        refine_data = refine_results[image_name].setdefault('refine_data', {})
        refine_data.setdefault(slice_key, [])
        label = int(labels[node_idx].item())
        score = float(scores[node_idx].item())
        if not 0 <= label < len(self.label2class):
            raise ValueError(f'predicted class id {label} is outside {len(self.label2class)} categories')
        if label == self.bg_label and (not self.proxy_keep_bg):
            return
        category = self.label2class[label]
        item = {'annot_type': 'polygon', 'category': category, 'visible': True, 'keypoint': node[11:23].reshape(-1, 2).tolist(), 'bbox': node[7:11].tolist(), 'bbox_mode': 'xyxy', 'score': score, 'feature': probs[node_idx].tolist()}
        if extra:
            item.update(extra)
        refine_data[slice_key].append(item)

    def _decode_proxy_outputs(self, logits, nodes):
        if logits.dim() != 2 or nodes.dim() != 2:
            raise ValueError(f'decoder expects rank-2 logits/nodes, got {logits.shape}/{nodes.shape}')
        num_nodes = int(nodes.shape[0])
        if logits.shape[0] != num_nodes:
            raise ValueError(f'decoder logit/node row mismatch: {logits.shape[0]} != {num_nodes}')
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError('non-finite logits in predictor decoder')
        fallback_probs = F.softmax(logits.detach(), dim=-1).cpu()
        expected_num_classes = len(getattr(self, 'label2class', []))
        if expected_num_classes == 0:
            expected_num_classes = int(logits.shape[-1])
        elif logits.shape[-1] != expected_num_classes:
            raise ValueError(f'decoder class width {logits.shape[-1]} != {expected_num_classes}')
        bg_label = int(getattr(self, 'bg_label', 0))
        fallback_labels = fallback_probs.argmax(dim=-1)
        fallback_scores = fallback_probs.max(dim=-1).values
        fallback_alpha = torch.ones(num_nodes, dtype=torch.float32)
        fallback_proxy_ids = torch.full((num_nodes,), -1, dtype=torch.long)
        if bool(getattr(self.model, 'independent_node_classifier', False)):
            return {'probs': fallback_probs, 'labels': fallback_labels, 'scores': fallback_scores, 'alpha_scores': fallback_alpha, 'proxy_ids': fallback_proxy_ids, 'use_proxy_decode': False}
        if bool(getattr(self.model, 'independent_fg_gate', False)):
            joint = getattr(self.model, 'last_class_membership', None)
            conditional = getattr(self.model, 'last_fg_conditional_probs', None)
            if joint is None or conditional is None or joint.shape != logits.shape:
                raise ValueError('independent gate decoder state does not match nodes')
            joint = joint.detach()
            conditional = conditional.detach()
            labels = logits.detach().argmax(dim=-1)
            selected = joint.gather(1, labels.unsqueeze(-1)).squeeze(-1)
            foreground_label = labels.ne(bg_label)
            proxy_ids = torch.where(foreground_label, labels, torch.full_like(labels, -1))
            conditional_alpha = conditional.max(dim=-1).values
            scores = selected * conditional_alpha if self.proxy_score_with_alpha else selected
            return {'probs': joint.cpu(), 'labels': labels.cpu(), 'scores': scores.cpu(), 'alpha_scores': conditional_alpha.cpu(), 'proxy_ids': proxy_ids.cpu(), 'use_proxy_decode': getattr(self, 'proxy_output_mode', 'proxy_object_hard_threshold') == 'proxy_object_hard_threshold'}
        if getattr(self.model, 'proxy_init_mode', 'class_aligned') == 'latent_potential':
            alpha = getattr(self.model, 'last_proxy_membership', None)
            if alpha is not None and alpha.dim() == 2 and (alpha.shape[0] == num_nodes) and (alpha.shape[1] > 0):
                alpha = alpha.detach()
                proxy_ids = alpha.argmax(dim=1)
                alpha_scores = alpha[torch.arange(num_nodes, device=alpha.device), proxy_ids]
                proxy_ids = torch.where(fallback_labels.to(proxy_ids.device).eq(bg_label), torch.full_like(proxy_ids, -1), proxy_ids)
                return {'probs': fallback_probs, 'labels': fallback_labels, 'scores': fallback_scores, 'alpha_scores': alpha_scores.cpu(), 'proxy_ids': proxy_ids.cpu(), 'use_proxy_decode': getattr(self, 'proxy_output_mode', 'proxy_object_hard_threshold') == 'proxy_object_hard_threshold'}
        class_membership = getattr(self.model, 'last_class_membership', None)
        valid_class_membership = class_membership is not None and class_membership.dim() == 2 and (class_membership.shape[0] == num_nodes) and (class_membership.shape[1] == expected_num_classes)
        if class_membership is not None and (not valid_class_membership):
            raise ValueError('class membership shape does not align with predictor nodes/categories')
        if valid_class_membership:
            class_membership = class_membership.detach()
            if not bool(torch.isfinite(class_membership).all()):
                raise FloatingPointError('non-finite class membership in predictor')
            if bool((class_membership < 0).any()):
                raise ValueError('negative class membership in predictor')
            (class_scores, class_labels) = class_membership.max(dim=-1)
            if bool(getattr(self.model, 'identity_residual', False)):
                gather_labels = fallback_labels.to(class_membership.device)
                alpha_scores = class_membership.gather(1, gather_labels.unsqueeze(1)).squeeze(1).cpu()
                proxy_ids = torch.where(fallback_labels.eq(self.bg_label), torch.full_like(fallback_labels, -1), fallback_labels)
                return {'probs': fallback_probs, 'labels': fallback_labels, 'scores': fallback_scores, 'alpha_scores': alpha_scores, 'proxy_ids': proxy_ids, 'use_proxy_decode': False}
            proxy_ids = torch.where(class_labels.eq(self.bg_label), torch.full_like(class_labels, -1), class_labels)
            scores = class_scores * class_scores if self.proxy_score_with_alpha else class_scores
            use_proxy_decode = getattr(self, 'proxy_output_mode', 'proxy_object_hard_threshold') == 'proxy_object_hard_threshold'
            return {'probs': class_membership.cpu(), 'labels': class_labels.cpu(), 'scores': scores.cpu(), 'alpha_scores': class_scores.cpu(), 'proxy_ids': proxy_ids.cpu(), 'use_proxy_decode': use_proxy_decode}
        proxy_logits = getattr(self.model, 'last_proxy_logits', None)
        alpha = getattr(self.model, 'last_proxy_membership', None)
        if alpha is None:
            alpha = getattr(self.model, 'last_alpha', None)
        if alpha is None:
            alpha = getattr(self.model, 'last_alpha_proxy_to_node', None)
        valid_alpha = alpha is not None and alpha.dim() == 2 and (alpha.shape[0] == num_nodes) and (alpha.shape[1] > 0)
        if bool(getattr(self.model, 'identity_residual', False)):
            if valid_alpha:
                alpha = alpha.detach()
                proxy_ids = alpha.argmax(dim=1)
                alpha_scores = alpha[torch.arange(num_nodes, device=alpha.device), proxy_ids]
                proxy_ids = proxy_ids.cpu()
                alpha_scores = alpha_scores.cpu()
            else:
                proxy_ids = fallback_proxy_ids
                alpha_scores = fallback_alpha
            return {'probs': fallback_probs, 'labels': fallback_labels, 'scores': fallback_scores, 'alpha_scores': alpha_scores, 'proxy_ids': proxy_ids, 'use_proxy_decode': False}
        if proxy_logits is None or alpha is None:
            return {'probs': fallback_probs, 'labels': fallback_labels, 'scores': fallback_scores, 'alpha_scores': fallback_alpha, 'proxy_ids': fallback_proxy_ids, 'use_proxy_decode': False}
        proxy_logits = proxy_logits.detach()
        alpha = alpha.detach()
        if alpha.dim() != 2 or proxy_logits.dim() != 2 or alpha.shape[0] != num_nodes or (alpha.shape[1] == 0):
            return {'probs': fallback_probs, 'labels': fallback_labels, 'scores': fallback_scores, 'alpha_scores': fallback_alpha, 'proxy_ids': fallback_proxy_ids, 'use_proxy_decode': False}
        proxy_ids = alpha.argmax(dim=1)
        alpha_scores = alpha[torch.arange(num_nodes, device=alpha.device), proxy_ids]
        proxy_probs = F.softmax(proxy_logits, dim=-1)
        if getattr(self, 'proxy_output_mode', 'proxy_object_hard_threshold') == 'proxy_node_soft_keepall':
            node_logits = alpha @ proxy_logits
            node_probs = F.softmax(node_logits, dim=-1)
        else:
            node_probs = proxy_probs[proxy_ids]
        labels = node_probs.argmax(dim=-1)
        proxy_scores = node_probs.max(dim=-1).values
        scores = proxy_scores * alpha_scores if self.proxy_score_with_alpha else proxy_scores
        use_proxy_decode = getattr(self, 'proxy_output_mode', 'proxy_object_hard_threshold') == 'proxy_object_hard_threshold'
        return {'probs': node_probs.cpu(), 'labels': labels.cpu(), 'scores': scores.cpu(), 'alpha_scores': alpha_scores.cpu(), 'proxy_ids': proxy_ids.cpu(), 'use_proxy_decode': use_proxy_decode}

    @staticmethod
    def _build_slice_key_map(detect_data):
        slice_map = {}
        for (fallback_idx, slice_key) in enumerate(detect_data.keys()):
            try:
                slice_idx = int(str(slice_key).split('_')[-1])
            except (TypeError, ValueError):
                slice_idx = fallback_idx
            slice_map[slice_idx] = slice_key
        return slice_map
