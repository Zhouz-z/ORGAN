"""Read trusted detector objects while discarding serialized training criteria."""
import pickle
from types import SimpleNamespace
from pathlib import Path
import torch


class _TrainingStatePlaceholder(torch.nn.Module):
    """Deserialization-only storage; no training implementation is provided."""
    def forward(self, *args, **kwargs):
        raise RuntimeError("Serialized training state is unavailable in the inference release.")


class _InferenceUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module.startswith("model_zoo.YOLOV8.utils.loss") or
                (module == "model_zoo.YOLOV8.utils.tal" and name in {"TaskAlignedAssigner", "RotatedTaskAlignedAssigner"})):
            return _TrainingStatePlaceholder
        return super().find_class(module, name)


_PICKLE = SimpleNamespace(__name__="organ_inference_pickle", Unpickler=_InferenceUnpickler,
                          load=pickle.load, loads=pickle.loads,
                          dump=pickle.dump, dumps=pickle.dumps)


def load_detector_checkpoint(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_PICKLE)
    if not isinstance(checkpoint, dict):
        checkpoint = {"model": checkpoint}
    for field in ("model", "ema"):
        model = checkpoint.get(field)
        if model is not None:
            for module in model.modules():
                if hasattr(module, "criterion"):
                    delattr(module, "criterion")
    return checkpoint, str(path)
