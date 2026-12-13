"""Prediction overlays in the same PIR / original-voxel XY frame."""
from pathlib import Path
import numpy as np

def save_visualizations(predictions, paths, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from model_zoo.YOLOV8.data.file_utils import ReadImage
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        _, volume, info = ReadImage(path, new_direction="PIR", new_spacing=[1, 1])
        scale = np.asarray(info["image_scale"][:2])
        case = predictions[path.name]
        for slice_key, records in case["refine_data"].items():
            if not records:
                continue
            sid = int(slice_key.rsplit("_", 1)[-1])
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.imshow(volume[sid], cmap="gray")
            for item in records:
                kpts = np.asarray(item["keypoint"]) * scale
                polygon = np.concatenate([kpts, kpts[:1]], axis=0)
                ax.plot(polygon[:, 0], polygon[:, 1], linewidth=1)
                ax.text(kpts[0, 0], kpts[0, 1], f"{item['category']} {item['score']:.3f}", color="yellow")
            ax.set_axis_off()
            fig.savefig(output_dir / f"{path.name}_{sid}.png", bbox_inches="tight", dpi=120)
            plt.close(fig)
