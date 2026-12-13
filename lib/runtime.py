"""Shared raw-scan inference for the inference and evaluation entry points."""
from pathlib import Path
import argparse
import json
import random
import numpy as np
import torch
import yaml
from yacs.config import CfgNode
from lib.datasets.dataset import scan_paths
from lib.utils.checkpoint import load_organ, load_detector

ROOT = Path(__file__).resolve().parents[1]

def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/organ.yaml")
    return parser.parse_args()

def resolve_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

def read_config(path):
    cfg = CfgNode(yaml.safe_load(Path(path).read_text()), new_allowed=True)
    cfg.PLOTS = False
    if cfg.INFERENCE.BATCH_SIZE < 1:
        raise ValueError("INFERENCE.BATCH_SIZE must be positive.")
    return cfg

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

def prediction_rows(predictions):
    from utils.utils_pytorch import Vertebrae
    rows = []
    for case_id, case in predictions.items():
        spacing = np.asarray(case["image_spacing"])
        for slice_key, items in case.get("refine_data", {}).items():
            sid = int(slice_key.rsplit("_", 1)[-1])
            for item in items:
                center = Vertebrae(keypoints=item["keypoint"]).centroid.numpy()
                rows.append({"case_id": case_id, "category": item["category"],
                             "slice_id": sid, "keypoints_xy_voxel": item["keypoint"],
                             "center_xyz_voxel": [*center.tolist(), sid],
                             "center_xyz_mm_from_pir_origin": (np.asarray([*center, sid]) * spacing).tolist(),
                             "score": item["score"], "proxy_id": item.get("proxy_id"),
                             "proxy_alpha": item.get("proxy_alpha")})
    return rows

def run_inference(cfg):
    from model_zoo.refinenet.model import MainModel
    from model_zoo.refinenet.predictor import Predictor
    from model_zoo.YOLOV8.models.yolo.pose.predict import PosePredictor
    import SimpleITK as sitk
    torch.set_num_threads(int(cfg.INFERENCE.CPU_THREADS))
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(cfg.INFERENCE.CPU_THREADS))
    random.seed(cfg.INFERENCE.SEED)
    np.random.seed(cfg.INFERENCE.SEED)
    torch.manual_seed(cfg.INFERENCE.SEED)
    paths = scan_paths(cfg, ROOT)
    output = resolve_path(cfg.OUTPUT_DIR)
    detector = load_detector(resolve_path(cfg.CHECKPOINTS.DETECTOR), cfg.DEVICE)
    names = [detector.names[i] for i in range(len(detector.names))]
    if names != list(cfg.DATA.CATEGORIES):
        raise ValueError("Detector category order must exactly match DATA.CATEGORIES.")
    organ = load_organ(MainModel(cfg), resolve_path(cfg.CHECKPOINTS.ORGAN))
    predictor = PosePredictor(overrides={
        "task": "pose", "mode": "predict", "imgsz": cfg.DETECTOR.IMGSZ,
        "conf": cfg.DETECTOR.CONF, "iou": cfg.DETECTOR.IOU,
        "agnostic_nms": cfg.DETECTOR.AGNOSTIC_NMS, "max_det": cfg.DETECTOR.MAX_DET,
        "device": cfg.DEVICE, "half": False, "save": False, "save_txt": False,
        "verbose": False, "project": str(output), "name": "detector", "exist_ok": True,
    })
    # Preserve list order and graph batch composition: position encoding uses the batch.
    with torch.no_grad():
        base = {}
        for path in paths:
            detected = predictor(source=[str(path)], model=detector, stream=True)
            if not isinstance(detected, dict) or path.name not in detected:
                raise RuntimeError(f"Detector returned no case record: {path.name}")
            base[path.name] = detected[path.name]
    if not isinstance(base, dict):
        raise TypeError("Expected medical detector dictionary output.")
    ordered = {}
    for path in paths:
        case = base.get(path.name)
        if case is None:
            raise RuntimeError(f"Detector returned no case record: {path.name}")
        case.pop("gold_data", None)
        ordered[path.name] = case
    with torch.no_grad():
        predictions = Predictor(cfg, model_file=organ)(base_data=ordered)
    for path in paths:
        if path.name not in predictions:
            raise RuntimeError(f"ORGAN returned no case record: {path.name}")
        predictions[path.name].setdefault("refine_data", {})
    write_json(output / "predictions.json", predictions)
    write_json(output / "vertebrae.json", {"coordinate_frame": "PIR; original XY voxel spacing; zero-based slice index; millimetres relative to oriented image origin, not scanner world coordinates", "cases": [path.name for path in paths], "predictions": prediction_rows(predictions)})
    if cfg.INFERENCE.VISUALIZE:
        from lib.utils.visualization import save_visualizations
        save_visualizations(predictions, paths, output / "visualizations")
    return predictions, paths, output
