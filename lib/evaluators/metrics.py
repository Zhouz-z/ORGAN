import os
import logging
import importlib
import re
import json
import torch
import numpy as np
from pathlib import Path
from yacs.config import CfgNode
from typing import Dict, List, Optional, Union, Any
from utils.utils_pytorch import Vertebrae

class Evaluater:
    """评估检测结果（支持切片级和患者级）"""
    def __init__(self, cfg):
        self.cfg = cfg
        self.iouThrs = torch.linspace(0.5, 0.95, 10)  # [0.5, 0.55, ..., 0.95]
        self.recThrs = torch.linspace(0.0, 1.0, 101)  # 101 个 recall 点
        self.goldThrs = 20    #20mm or 6mm or 0
        eval_cfg = cfg.get("EVAL", {}) if hasattr(cfg, "get") else getattr(cfg, "EVAL", {})
        self.sda_le_threshold = float(eval_cfg.get("SDA_LE_THRESHOLD", 6.0)) if hasattr(eval_cfg, "get") else 6.0
        self.patient_aggregation_mode = str(eval_cfg.get("PATIENT_AGGREGATION_MODE", "containment")) if hasattr(eval_cfg, "get") else "containment"
        self.prediction_geometry_mode = str(eval_cfg.get("PREDICTION_GEOMETRY_MODE", "convex_hull")) if hasattr(eval_cfg, "get") else "convex_hull"
        if self.prediction_geometry_mode not in {"convex_hull", "mean"}:
            raise ValueError(f"Unsupported prediction geometry mode: {self.prediction_geometry_mode}")
        self.aggregation_max_slice_gap = int(eval_cfg.get("AGGREGATION_MAX_SLICE_GAP", 2)) if hasattr(eval_cfg, "get") else 2
        self.aggregation_max_center_distance_mm = float(eval_cfg.get("AGGREGATION_MAX_CENTER_DISTANCE_MM", 30.0)) if hasattr(eval_cfg, "get") else 30.0
        if self.patient_aggregation_mode not in {"containment", "gap_distance"}:
            raise ValueError(f"Unsupported patient aggregation mode: {self.patient_aggregation_mode}")
        self.categories = cfg["DATA"].get("CATEGORIES", ['BG', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'S1', 'T13'])
        self.num_classes = len(self.categories)

        # self.filename = ""
        # self.golds = None
        # self.preds = None

    def evaluate(self, detect_result, plots=False):
        """
        评估检测结果，返回各指标的字典。
        detect_result: 可以是 JSON 文件路径或已加载的字典。
        """
        if isinstance(detect_result, str) and os.path.exists(detect_result):
            with open(detect_result, "r", encoding="utf-8") as f:
                detect_data = json.load(f)
        elif isinstance(detect_result, dict):
            detect_data = detect_result
        else:
            raise ValueError("detect_result 必须是文件路径或字典")

        failure_images = {}
        eval_results = {}
        for pred_key in ["detect_data", "refine_data"]:
            # 初始化各统计量（切片级和患者级）
            slice_gt_matchs, slice_dt_matchs, slice_ira, slice_le = [], [], [], []
            all_gt_matchs, all_dt_matchs, all_ira, all_le = [], [], [], []

            # Metric values must not depend on JSON insertion order.
            for image_name in sorted(detect_data):
                image_data = detect_data[image_name]
                if pred_key not in image_data.keys():
                    continue
                spacing = torch.tensor(image_data["image_spacing"], dtype=torch.float32)  # [x, y, z]
                #load data
                gold_data = image_data["gold_data"]
                pred_data = image_data[pred_key]

                # 构建 3D 椎体（合并各切片）
                gold_3d, pred_3d = self._build_3d_targets(gold_data, pred_data, spacing)

                                # 切片级评估
                for slice_id in sorted(gold_data):
                    slice_gold = gold_data[slice_id]
                    slice_pred = pred_data.get(slice_id, [])
                    gold_list = [Vertebrae(self.categories.index(g["category"]),
                                            keypoints=g["keypoint"],
                                            visible=g["visible"])
                                 for g in slice_gold if g["category"] in self.categories]
                    pred_list = [Vertebrae(self.categories.index(p["category"]),
                                           keypoints=p["keypoint"],
                                           score=p.get("score", 1.0),
                                           visible=p.get("visible", True))
                                 for p in slice_pred
                                 if p.get("category") != "BG" and p.get("category") in self.categories]
                    if gold_list:
                        gtm, dtm, ira, le = self._match_vertebrae(gold_list, pred_list, spacing)
                        slice_gt_matchs.append(gtm)
                        slice_dt_matchs.append(dtm)
                        slice_ira.append(ira)
                        slice_le.append(le)

                # 患者级评估。只要存在金标准就必须累计该病例；空预测应当作为
                # 全漏检进入 IDR/SDA 分母，而不是被静默跳过。
                if gold_3d:
                    gtm, dtm, ira, le = self._match_vertebrae(gold_3d, pred_3d, spacing)
                    all_gt_matchs.append(gtm)
                    all_dt_matchs.append(dtm)
                    all_ira.append(ira)
                    all_le.append(le)

                    # 记录精炼模型识别失败的类别
                    if pred_key == "refine_data" and (ira == 0).any():
                        fail_mask = (ira == 0).squeeze().cpu().numpy()
                        failure_images[image_name] = {
                            "GoldLabels": [g.label for g in gold_3d],
                            "FailLabels": [self.categories[i] for i in np.where(fail_mask)[0]]
                        }

            # 计算切片级 AP
            if slice_gt_matchs:
                slice_gt = torch.cat(slice_gt_matchs, dim=1)
                slice_dt = torch.cat(slice_dt_matchs, dim=1)
                slice_ira = torch.cat(slice_ira, dim=1)
                slice_le = torch.cat(slice_le, dim=1)
                eval_results[f"{pred_key}_slice"] = self._compute_ap(slice_gt, slice_dt, slice_ira, slice_le)

            # 计算患者级 AP
            if all_gt_matchs:
                all_gt = torch.cat(all_gt_matchs, dim=1)
                all_dt = torch.cat(all_dt_matchs, dim=1)
                all_ira = torch.cat(all_ira, dim=1)
                all_le = torch.cat(all_le, dim=1)
                eval_results[f"{pred_key}_all"] = self._compute_ap(all_gt, all_dt, all_ira, all_le)

            if plots and f"{pred_key}_all" in eval_results:
                self._plot_metrics(eval_results[f"{pred_key}_all"], dataname=pred_key)

        return eval_results, failure_images

    def _build_3d_targets(self, gold_data: Dict, pred_data: Dict, spacing: torch.Tensor) -> tuple:
        """
        将各切片的标注合并为 3D 椎体列表
        返回: (gold_3d_list, pred_3d_list)
        """
        gold_dict = {}  # {category: list of keypoints}
        pred_dict = {}  # {category: list of Vertebrae}

        for slice_id in sorted(gold_data):
            for g in gold_data[slice_id]:
                cat = g.get("category")
                if cat in self.categories:
                    gold_dict.setdefault(cat, []).append(
                        torch.as_tensor(g["keypoint"], dtype=torch.float32).reshape(-1, 2)
                    )

        for slice_id in sorted(pred_data):
            for p in pred_data[slice_id]:
                cat = p.get("category")
                if cat != "BG" and cat in self.categories:
                    pred_dict.setdefault(cat, []).append(
                        Vertebrae(
                            self.categories.index(cat),
                            keypoints=p["keypoint"],
                            score=float(p.get("score", 1.0)),
                            visible=bool(p.get("visible", True)),
                        )
                    )
                    pred_dict[cat][-1]._slice_index = self._slice_number(slice_id)

        gold_3d = []
        for cat in sorted(gold_dict, key=self.categories.index):
            keypoints = sorted(gold_dict[cat], key=self._keypoint_sort_key)
            self._validate_keypoint_shapes(keypoints, cat, "gold")
            gold_3d.append(
                Vertebrae(
                    self.categories.index(cat),
                    keypoints=torch.stack(keypoints).mean(dim=0),
                    visible=True,
                )
            )

        pred_3d = []
        for cat in sorted(pred_dict, key=self.categories.index):
            candidates = sorted(pred_dict[cat], key=self._vertebra_sort_key)
            for component in self._prediction_components(candidates, spacing):
                keypoints = [vb.keypoints.float() for vb in component]
                self._validate_keypoint_shapes(keypoints, cat, "prediction")
                pred_3d.append(
                    Vertebrae(
                        self.categories.index(cat),
                        keypoints=self._aggregate_prediction_keypoints(keypoints),
                        score=max(float(vb.score) for vb in component),
                        visible=any(bool(vb.visible) for vb in component),
                    )
                )

        pred_3d.sort(key=self._vertebra_sort_key)
        return gold_3d, pred_3d

    def _aggregate_prediction_keypoints(self, keypoints: List[torch.Tensor]) -> torch.Tensor:
        """Envelope of one prediction component; GT and slice geometry stay unchanged.

        The convex hull encloses every member polygon. Its vertices are used
        only for patient-level bbox/centroid evaluation, not as six anatomical
        landmarks. Set EVAL.PREDICTION_GEOMETRY_MODE=mean for historical replay.
        """
        if self.prediction_geometry_mode == "mean":
            return torch.stack(keypoints).mean(dim=0)
        points = torch.cat(keypoints, dim=0)
        if not bool(torch.isfinite(points).all()):
            raise ValueError("Cannot build prediction envelope from non-finite keypoints")
        # Monotone-chain hull: deterministic under member/vertex permutations,
        # with duplicate and collinear points handled without a Qhull dependency.
        ordered = sorted(set(map(tuple, points.detach().cpu().tolist())))
        if len(ordered) <= 2:
            return points.new_tensor(ordered)

        def cross(origin, left, right):
            return ((left[0] - origin[0]) * (right[1] - origin[1])
                    - (left[1] - origin[1]) * (right[0] - origin[0]))

        lower, upper = [], []
        for point in ordered:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
                lower.pop()
            lower.append(point)
        for point in reversed(ordered):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
                upper.pop()
            upper.append(point)
        return points.new_tensor(lower[:-1] + upper[:-1])

    @staticmethod
    def _keypoint_sort_key(keypoints: torch.Tensor) -> tuple:
        return tuple(float(value) for value in keypoints.detach().cpu().reshape(-1))

    @classmethod
    def _vertebra_sort_key(cls, vertebra: Vertebrae) -> tuple:
        return (-float(vertebra.score), int(vertebra.label), cls._keypoint_sort_key(vertebra.keypoints))

    @staticmethod
    def _validate_keypoint_shapes(keypoints: List[torch.Tensor], category: str, source: str) -> None:
        shapes = {tuple(item.shape) for item in keypoints}
        if len(shapes) > 1:
            raise ValueError(
                f"Cannot aggregate {source} category {category!r} with inconsistent "
                f"keypoint shapes: {sorted(shapes)}"
            )

    @staticmethod
    def _slice_number(slice_id: object) -> int:
        match = re.search(r"(\d+)", str(slice_id))
        return int(match.group(1)) if match else 0

    def _prediction_components(self, candidates: List[Vertebrae], spacing: torch.Tensor) -> List[List[Vertebrae]]:
        """Order-invariant connected components for one predicted class."""
        parents = list(range(len(candidates)))
        centroids = [candidate.centroid for candidate in candidates]
        slice_indices = [int(getattr(candidate, "_slice_index", 0)) for candidate in candidates]
        centroid_xy = [(float(point[0]), float(point[1])) for point in centroids]
        bbox_xy = [tuple(float(value) for value in candidate.bbox) for candidate in candidates]

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(left: int, right: int) -> None:
            left_root, right_root = find(left), find(right)
            if left_root != right_root:
                parents[max(left_root, right_root)] = min(left_root, right_root)

        for left in range(len(candidates)):
            for right in range(left + 1, len(candidates)):
                a, b = candidates[left], candidates[right]
                right_x, right_y = centroid_xy[right]
                left_x, left_y = centroid_xy[left]
                a_box, b_box = bbox_xy[left], bbox_xy[right]
                linked = (
                    a_box[0] <= right_x <= a_box[2] and a_box[1] <= right_y <= a_box[3]
                    and a.Contains(centroids[right])
                ) or (
                    b_box[0] <= left_x <= b_box[2] and b_box[1] <= left_y <= b_box[3]
                    and b.Contains(centroids[left])
                )
                if not linked and self.patient_aggregation_mode == "gap_distance":
                    slice_gap = abs(slice_indices[left] - slice_indices[right])
                    if 0 < slice_gap <= self.aggregation_max_slice_gap:
                        distance = torch.norm((centroids[left][:2] - centroids[right][:2]) * spacing[:2], p=2).item()
                        linked = distance <= self.aggregation_max_center_distance_mm
                if linked:
                    union(left, right)

        grouped = {}
        for index, candidate in enumerate(candidates):
            grouped.setdefault(find(index), []).append(candidate)
        components = list(grouped.values())
        components.sort(key=lambda group: Evaluater._vertebra_sort_key(group[0]))
        return components

    def _match_vertebrae(self, gold_list: List[Vertebrae], pred_list: List[Vertebrae],
                         spacing: torch.Tensor) -> tuple:
        """
        对单个图像（或切片）的金标准和检测结果进行匹配。
        返回: (gt_match, dt_match, ira, le)
            gt_match: [num_classes, num_golds]  值为检测索引+1 或 0（未匹配）
            dt_match: [num_classes, num_dets]   值为金标准索引+1 或 0（未匹配）
            ira: [num_classes, 1]  每个类别是否有正确识别（1: 至少一个正确, 0: 有金标准但未识别, -1: 无金标准）
            le: [num_classes, 1]   每个类别的定位误差（取匹配上的最大距离）
        """
        K = self.num_classes
        gold_list = sorted(gold_list, key=self._vertebra_sort_key)
        pred_list = sorted(pred_list, key=self._vertebra_sort_key)
        G = len(gold_list)
        D = len(pred_list)

        gt_match = torch.full((K, G), -1, dtype=torch.long)
        dt_match = torch.full((K, D), -1, dtype=torch.long)
        ira = torch.full((K, 1), -1, dtype=torch.long)
        le = torch.full((K, 1), -1, dtype=torch.float)

        # Every observed class starts as a scan-level failure. Successful
        # one-to-one matching promotes a gold class to 1; a prediction for a
        # class absent from gold therefore remains a false-positive 0.
        for i, gt in enumerate(gold_list):
            gt_match[gt.label, i] = 0
            ira[gt.label] = 0
        for j, dt in enumerate(pred_list):
            dt_match[dt.label, j] = 0

        gold_by_label = {}
        for index, gold in enumerate(gold_list):
            gold_by_label.setdefault(gold.label, []).append(index)
        pred_by_label = {}
        for index, pred in enumerate(pred_list):
            pred_by_label.setdefault(pred.label, []).append(index)

        for label in sorted(set(gold_by_label) | set(pred_by_label)):
            unmatched_gold = set(gold_by_label.get(label, []))
            matched_distances = []
            unmatched_predictions = 0
            # Predictions are confidence-sorted. Match each one to the closest
            # eligible unmatched gold of the same class.
            for det_index in pred_by_label.get(label, []):
                det = pred_list[det_index]
                eligible = []
                for gold_index in sorted(unmatched_gold):
                    gold = gold_list[gold_index]
                    gt_xy = gold.centroid[:2] * spacing[:2]
                    dt_xy = det.centroid[:2] * spacing[:2]
                    distance = float(torch.norm(gt_xy - dt_xy, p=2).item())
                    if self.goldThrs == 0:
                        condition = gold.Contains(det.centroid) or det.Contains(gold.centroid)
                    elif self.goldThrs < 1:
                        condition = bool(gold.iou(det.bbox) >= self.goldThrs)
                    else:
                        condition = distance <= self.goldThrs
                    if condition:
                        eligible.append((distance, gold_index))
                if not eligible:
                    unmatched_predictions += 1
                    continue
                distance, gold_index = min(eligible)
                unmatched_gold.remove(gold_index)
                gt_match[label, gold_index] = det_index + 1
                dt_match[label, det_index] = gold_index + 1
                matched_distances.append(distance)

            # SDA is a strict scan-level metric: a prediction-only class, or
            # an extra/duplicate prediction that could not be matched
            # one-to-one, must fail the class even if another prediction of
            # that class matched successfully. Previously IRA stayed -1 for
            # prediction-only classes, and overall SDA filtered those entries
            # out with ``ira >= 0``; this silently ignored false positives.
            if matched_distances:
                le[label] = max(matched_distances)
            if unmatched_predictions:
                ira[label] = 0
            elif matched_distances:
                ira[label] = 1

        return gt_match, dt_match, ira, le

    def _compute_ap(self, gt_match: torch.Tensor, dt_match: torch.Tensor,
                    ira: torch.Tensor, le: torch.Tensor) -> Dict:
        """
        根据匹配结果计算每个类别的 AP、Recall、F1、IDR、mLE 等。
        gt_match: [K, num_golds]
        dt_match: [K, num_dets]
        ira: [K, num_images]  每个图像每个类别的识别正确性
        le: [K, num_images]   每个图像每个类别的定位误差
        """
        K = self.num_classes
        R = len(self.recThrs)

        # 初始化结果数组
        precision = torch.full((R, K+1), -1.0, dtype=torch.float)
        recall = torch.full((K+1,), -1.0, dtype=torch.float)
        f1score = torch.full((K+1,), -1.0, dtype=torch.float)
        ap = torch.full((K+1,), -1.0, dtype=torch.float)
        idr = torch.full((K+1,), -1.0, dtype=torch.float)
        mle = torch.full((K+1,), 0.0, dtype=torch.float)
        mstd = torch.full((K+1,), 0.0, dtype=torch.float)
        mira = torch.full((K+1,), 0.0, dtype=torch.float)
        sda = torch.full((K+1,), -1.0, dtype=torch.float)

        dt_all, gt_all = [], []  # 收集所有类别的匹配信息用于总体

        for k in range(K+1):
            if k < K:
                # 当前类别的检测和金标准
                dt_k = dt_match[k, :]
                dt_k = dt_k[dt_k >= 0]  # 所有检测（TP+FP），值>0为TP，0为FP
                gt_k = gt_match[k, :]
                gt_k = gt_k[gt_k >= 0]  # 所有金标准（TP+FN），值>0为TP，0为FN

                dt_all.append(dt_k)
                gt_all.append(gt_k)

                # IRA 和 LE
                ira_k = ira[k, :]
                ira_k = ira_k[ira_k >= 0]
                mira[k] = (ira_k == 1).float().mean().item() if len(ira_k) > 0 else 0.0
                sda[k] = mira[k]

                le_k = le[k, :]
                le_k = le_k[le_k >= 0]
                if len(le_k) > 0:
                    mle[k] = le_k.mean().item()
                    mstd[k] = le_k.std(unbiased=False).item()
            else:
                # 总体类别：合并所有非背景类
                dt_k = torch.cat(dt_all) if dt_all else torch.tensor([])
                gt_k = torch.cat(gt_all) if gt_all else torch.tensor([])
                # IRA：统计每个图像中是否有识别失败的类别（即 ira 为 0 的类别数）
                ira_nonbg = ira[1:, :]  # 忽略背景
                num_fail_per_img = (ira_nonbg == 0).sum(dim=0)
                total_imgs = ira_nonbg.shape[1]
                mira[k] = (num_fail_per_img == 0).float().mean().item() if total_imgs > 0 else 0.0
                scan_success = []
                for col in range(total_imgs):
                    present = ira_nonbg[:, col] >= 0
                    if not present.any():
                        continue
                    all_correct = (ira_nonbg[present, col] == 1).all().item()
                    le_col = le[1:, col][present]
                    le_col = le_col[le_col >= 0]
                    mean_le_ok = le_col.numel() > 0 and le_col.mean().item() < self.sda_le_threshold
                    scan_success.append(all_correct and mean_le_ok)
                sda[k] = torch.tensor(scan_success, dtype=torch.float).mean().item() if scan_success else 0.0
                # LE：所有非背景类的 LE 平均值
                le_nonbg = le[1:, :]
                le_vals = le_nonbg[le_nonbg >= 0]
                if len(le_vals) > 0:
                    mle[k] = le_vals.mean().item()
                    mstd[k] = le_vals.std(unbiased=False).item()

            num_gt = len(gt_k)
            num_dt = len(dt_k)

            if num_gt == 0 and num_dt == 0:
                continue

            # 计算 TP/FP 累积
            tp = (dt_k > 0).float()
            fp = (dt_k == 0).float()
            tp_cum = torch.cumsum(tp, dim=0)
            fp_cum = torch.cumsum(fp, dim=0)

            # 计算 recall 和 precision 序列
            rec = tp_cum / (num_gt + 1e-10)
            prec = tp_cum / (tp_cum + fp_cum + 1e-10)
            f1 = 2 * prec * rec / (prec + rec + 1e-10)

            if num_dt > 0:
                recall[k] = rec[-1].item()
                f1score[k] = f1[-1].item()
                idr[k] = (tp_cum[-1] / (num_gt + fp_cum[-1] + 1e-10)).item()  # 识别率
            else:
                recall[k] = 0.0
                f1score[k] = 0.0
                idr[k] = 0.0

            # 将 precision 曲线平滑（按照 VOC 2010 方法，取每个 recall 点右侧的最大 precision）
            prec_smooth = torch.zeros_like(prec)
            max_prec = 0.0
            for i in range(len(prec)-1, -1, -1):
                max_prec = max(max_prec, prec[i].item())
                prec_smooth[i] = max_prec

            # 插值到指定的 recall 点
            for ri, r_thr in enumerate(self.recThrs):
                # 找到第一个 recall >= r_thr 的位置
                idx = torch.searchsorted(rec, r_thr, side='left')
                if idx < len(prec_smooth):
                    precision[ri, k] = prec_smooth[idx].item()
                elif len(prec_smooth) > 0:
                    precision[ri, k] = prec_smooth[-1].item()

            ap[k] = precision[:, k][precision[:, k] >= 0].mean().item()

        return {
            'precision': precision.tolist(),   # [101, K+1]
            'recall': recall.tolist(),          # [K+1]
            'f1score': f1score.tolist(),        # [K+1]
            'ap': ap.tolist(),                   # [K+1]
            'idr': idr.tolist(),                  # [K+1]
            'mLE': mle.tolist(),                  # [K+1]
            'mSTD': mstd.tolist(),                # [K+1]
            'ira': mira.tolist(),                  # [K+1], legacy name for scan detection accuracy
            'sda': sda.tolist(),                   # [K+1], scan detection accuracy (overall uses mean LE threshold)
            'SDA': sda.tolist(),                   # [K+1], alias for paper metric name
            'IDR': idr.tolist(),                   # [K+1], alias for paper metric name
            'LE': mle.tolist(),                    # [K+1], localization error
        }

    def _plot_metrics(self, eval_results: Dict, class_id: Optional[int] = None,
                      dataname: str = ""):
        """绘制 PR 曲线（需要 matplotlib）"""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib 未安装，无法绘图")
            return
        precision = torch.tensor(eval_results['precision'])  # [101, K+1]
        recall_vals = torch.tensor(eval_results['recall'])
        ap_vals = torch.tensor(eval_results['ap'])
        f1_vals = torch.tensor(eval_results['f1score'])

        x = torch.linspace(0, 1, 101).numpy()

        if class_id is None:
            start, end = 1, self.num_classes  # 只画非背景类
        else:
            start, end = class_id, class_id+1

        plt.figure(figsize=(12, 5))
        # 子图1：总体
        plt.subplot(1, 2, 1)
        plt.title(f"Overall PR Curve - {dataname}")
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.xlim(0, 1.01)
        plt.ylim(0, 1.01)
        plt.grid(True)
        plt.plot(x, precision[:, -1].numpy(),
                 label=f'All (mAP={ap_vals[-1]:.4f}, mAR={recall_vals[-1]:.4f}, mF1={f1_vals[-1]:.4f})')
        plt.legend(loc='lower left')

        # 子图2：各类别
        plt.subplot(1, 2, 2)
        plt.title("Per-class PR Curves")
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.xlim(0, 1.01)
        plt.ylim(0, 1.01)
        plt.grid(True)
        for k in range(start, end):
            if precision[:, k].min() >= 0:  # 有效类别
                plt.plot(x, precision[:, k].numpy(),
                         label=f'{self.categories[k]} (AP={ap_vals[k]:.4f})')
        plt.legend(loc='lower left')
        plt.tight_layout()
        plt.show()
