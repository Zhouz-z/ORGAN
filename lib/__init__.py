"""Local inference modules, including serialized checkpoint namespaces."""
import os
import sys
from pathlib import Path
_LOCAL_LIB = Path(__file__).resolve().parent
if str(_LOCAL_LIB) not in sys.path:
    sys.path.insert(0, str(_LOCAL_LIB))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", str(_LOCAL_LIB.parent / "outputs" / ".yolo"))
