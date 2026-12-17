from pathlib import Path
import sys


def resource_path(relative_path):
    """Resolve a project asset in source runs and PyInstaller bundles."""
    base_path = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return str(base_path / relative_path)


deepcreampy_bar_model = resource_path("models/deepcreampy/bar.onnx")
deepcreampy_mosaic_model = resource_path("models/deepcreampy/mosaic.onnx")
mrcnn_model = resource_path("models/mrcnn/weights.onnx")
esrgan_model = resource_path("models/esrgan/4x-Fatal-Pixels.onnx")
