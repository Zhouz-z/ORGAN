from __future__ import annotations
from typing import Any, Mapping
from .utils import Vertebrae

def _node_vertebra(det: Mapping[str, Any], category_index: int) -> Vertebrae:
    return Vertebrae(
        label=category_index,
        keypoints=det["keypoint"],
        score=float(det.get("score", 0.0)),
        visible=det.get("visible", True),
        feature=det.get("feature", []),
    )

def _build_components(
    prediction_data: Mapping[str, Any],
    categories: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Replay Evaluater's order-sensitive containment aggregation."""
    category_index = {label: index for index, label in enumerate(categories)}
    components: dict[str, list[dict[str, Any]]] = {}
    for slice_key, detections in prediction_data.items():
        if not isinstance(detections, list):
            continue
        for index, det in enumerate(detections):
            if not isinstance(det, Mapping):
                continue
            category = str(det.get("category", "BG"))
            if category == "BG" or category not in category_index or "keypoint" not in det:
                continue
            node = {
                "node_id": (str(slice_key), index),
                "slice_key": str(slice_key),
                "det": det,
            }
            vertebra = _node_vertebra(det, category_index[category])
            label_components = components.setdefault(category, [])
            matched = None
            for component in label_components:
                prototype = component["prototype"]
                if vertebra.Contains(prototype.centroid) or prototype.Contains(vertebra.centroid):
                    matched = component
                    break
            if matched is None:
                label_components.append({"category": category, "prototype": vertebra, "nodes": [node]})
                continue
            prototype = matched["prototype"]
            prototype.feature += vertebra.feature
            prototype.keypoints = (prototype.keypoints + vertebra.keypoints) / 2
            matched["nodes"].append(node)
    return components
