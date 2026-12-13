# ORGAN

ORGAN identifies and localizes vertebrae using a YOLOv8 pose detector and a KAN-based graph network. This repository provides pretrained inference and evaluation code.

## Environment Setup

Tested with Python 3.10, PyTorch 2.9.1 and torchvision 0.24.1 (CUDA 12.8). CPU inference is also supported.

```bash
conda create -n organ python=3.10
conda activate organ
pip install -r requirements.txt
```

The customized detector implementation is included in `lib/`.

## Data and Model Preparation

Download the following release assets:

- [Pretrained weights (ORGAN_checkpoints.zip)](https://github.com/Zhouz-z/ORGAN/releases/download/v1.0.0/ORGAN_checkpoints.zip)
- [42-case MRSpineSeg test subset (ORGAN_test.zip)](https://github.com/Zhouz-z/ORGAN/releases/download/v1.0.0/ORGAN_test.zip)

Save both ZIP files in the project root (the directory containing `README.md` and `test.py`), then extract them there:

```bash
unzip ORGAN_checkpoints.zip -d .
unzip ORGAN_test.zip -d .
```

The archives already contain the `checkpoints/` and `data/` directories. The resulting structure should be:

```text
checkpoints/
  detector.pt
  organ.pth
data/
  images/
    Case6.nii.gz
    ...
  annots/
    Case6.json
    ...
  test_scans.txt
```

`test_scans.txt` contains one image filename per line. Use the matching annotation JSON files from the test-data package for evaluation. The test subset is from [MRSpineSeg](https://github.com/pangshumao/SpineParseNet).

## Configuration

The default settings in `configs/organ.yaml` are ready to run with the directory layout above. Set `DEVICE` to `cpu` or `cuda:0`, and adjust input and output paths if needed.

## Evaluation

Run from the project root:

```bash
python test.py --config configs/organ.yaml
```

SDA, IDR and LE, along with predictions and evaluation summaries, are saved under `OUTPUT_DIR` (default: `outputs/run/`).

## Inference

For scans without annotations:

```bash
python inference.py --config configs/organ.yaml
```

Predictions are saved to `predictions.json` and `vertebrae.json`. Set `INFERENCE.VISUALIZE: true` to save prediction overlays.

## Citation

Publication and BibTeX information will be added when finalized.

## Acknowledgements

This project uses code from Ultralytics YOLO and efficient-kan. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for acknowledgements and component licenses.
