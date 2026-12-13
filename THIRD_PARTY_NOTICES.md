# Third-party Notices

The detector inference code in `lib/model_zoo/YOLOV8/` is derived from Ultralytics YOLO 8.2.31 and retains its original copyright and AGPL-3.0 notices. The license text is provided in `third_party/ULTRALYTICS_LICENSE`. Upstream: https://github.com/ultralytics/ultralytics/tree/v8.2.31 . The included subset removes training, export, telemetry and other unused entry points; the medical-image loader and pose postprocessor provide this project's detector interface.

`KANLinear` in `lib/model_zoo/refinenet/model.py` contains an adapted B-spline linear layer based on efficient-kan. Its MIT copyright notice and license are provided in `third_party/EFFICIENT_KAN_LICENSE`. Upstream: https://github.com/Blealtan/efficient-kan . The layer retains checkpoint parameters, grids and inference equations; training grid adaptation and regularization helpers are omitted.

PyTorch, torchvision, NumPy, SciPy, SimpleITK, OpenCV, PyYAML, yacs, Matplotlib, pandas, Pillow, tqdm, requests, psutil and packaging are external dependencies with their own licenses. They are not redistributed in this source archive.

No project-wide license is selected here. These component notices do not grant additional rights over the remaining ORGAN project code.
