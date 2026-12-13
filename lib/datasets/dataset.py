"""Ordered raw-scan input and evaluation annotation interfaces."""
from pathlib import Path
import json
import numpy as np

SUPPORTED = (".dcm", ".dicom", ".nii", ".nii.gz", ".nrrd", ".mnc", ".img", ".hdr")

def medical_stem(path):
    path = Path(path)
    return path.name[:-7] if path.name.lower().endswith(".nii.gz") else path.stem

def scan_paths(config, root):
    data = config["INPUT"]
    base = Path(data["ROOT"])
    base = base if base.is_absolute() else root / base
    if data.get("LIST"):
        file = Path(data["LIST"])
        file = file if file.is_absolute() else root / file
        names = [line.strip() for line in file.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
    else:
        names = list(data.get("SCANS", []))
    if not names:
        raise ValueError("Set INPUT.LIST or INPUT.SCANS to raw scans, in the required evaluation order.")
    paths = [(Path(name) if Path(name).is_absolute() else base / name).resolve() for name in names]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        if not path.name.lower().endswith(SUPPORTED):
            raise ValueError(f"Unsupported scan type: {path.name}")
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("Case basenames must be unique; duplicate cases are not allowed.")
    return paths

def attach_annotations(predictions, paths, annotation_dir, categories):
    # This is called only after all model inference has completed.
    evaluation = {}
    for path in paths:
        file = annotation_dir / (medical_stem(path) + ".json")
        if not file.is_file():
            raise FileNotFoundError(f"Missing ground truth for {path.name}: {file}")
        annotation = json.loads(file.read_text())
        gold = annotation.get("gold_data")
        if not isinstance(gold, dict) or not any(gold.values()):
            raise ValueError(f"Empty or invalid gold_data: {file}")
        for records in gold.values():
            for record in records:
                if record.get("category") not in categories:
                    raise ValueError(f"Unknown annotation category in {file}: {record.get('category')}")
                if "keypoint" not in record or "visible" not in record:
                    raise ValueError(f"Annotation requires keypoint and visible: {file}")
        # Match the original medical loader: visible non-BG labels, float32 geometry.
        prepared = {}
        for slice_key, records in gold.items():
            converted = []
            for record in records:
                if record["visible"] and record["category"] != "BG":
                    converted.append({"annot_type": "polygon", "category": record["category"],
                                      "visible": True, "keypoint": np.asarray(record["keypoint"], dtype=np.float32).tolist(),
                                      "bbox": np.asarray(record.get("bbox", [0, 0, 0, 0]), dtype=np.float32).tolist(),
                                      "bbox_mode": "xyxy", "score": 1.0})
            if converted:
                prepared[slice_key] = converted
        if not prepared:
            raise ValueError(f"No visible non-background ground truth: {file}")
        evaluation[path.name] = {**predictions[path.name], "gold_data": prepared}
    return evaluation
