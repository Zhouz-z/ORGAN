"""Checkpoint loading with exact parameter and buffer validation."""
from pathlib import Path
import torch

def load_organ(model, path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"ORGAN checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict"):
            if key in state:
                state = state[key]
                break
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise TypeError("Expected a tensor state_dict or a state_dict/model_state_dict wrapper.")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

def load_detector(path, device):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Trained detector checkpoint not found: {path}")
    from model_zoo.YOLOV8.nn.tasks import attempt_load_one_weight
    # Original detector checkpoints contain serialized nn.Module objects.
    model, _ = attempt_load_one_weight(str(path), device=torch.device(device), fuse=False)
    if list(getattr(model, "kpt_shape", [])) != [6, 2]:
        raise ValueError("Expected a six-keypoint, 2-D pose detector.")
    model.eval()
    return model
