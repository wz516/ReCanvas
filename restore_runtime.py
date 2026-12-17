"""GPU sessions for detection/enhancement; legacy bar stays on CPU."""
from restore_i18n import tr
import json
import os
from pathlib import Path
import threading
import sysconfig
import ctypes
import sys
import onnxruntime as ort

_lock = threading.Lock()
_prepared = False
_handles = []
_devices = {}
_note = ""


def prepare():
    global _prepared, _note
    with _lock:
        if _prepared:
            return
        _prepared = True
        ort.set_default_logger_severity(3)
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            _note = tr("CPU 推理环境")
            return
        # Optional local runtime location, kept separate from portable source config.
        settings = Path(__file__).with_name("runtime.local.json")
        location = os.environ.get("LENS_CUDA_DIR")
        if settings.exists() and not location:
            location = json.loads(settings.read_text(encoding="utf-8")).get("cuda_directory")
        try:
            frozen_gpu = Path(getattr(sys, "_MEIPASS", "")) / "gpu"
            if getattr(sys, "frozen", False) and not location and frozen_gpu.is_dir():
                location = str(frozen_gpu)
            bundled = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
            if not getattr(sys, "frozen", False) and (bundled / "cudnn" / "bin").is_dir() and not os.environ.get("LENS_CUDA_DIR"):
                location = ""
                if hasattr(os, "add_dll_directory"):
                    for directory in bundled.glob("*/bin"):
                        _handles.append(os.add_dll_directory(str(directory)))
                    # cuDNN loads NVRTC by basename with legacy LoadLibrary.
                    # Preload absolute paths without changing the system PATH.
                    for pattern in ("nvrtc-builtins*.dll", "nvrtc64_*.dll"):
                        for library in (bundled / "cuda_nvrtc" / "bin").glob(pattern):
                            _handles.append(ctypes.WinDLL(str(library)))
            if location:
                location = str(Path(location).resolve(strict=True))
                if hasattr(os, "add_dll_directory"):
                    _handles.append(os.add_dll_directory(location))
                    for pattern in ("nvrtc-builtins*.dll", "nvrtc64_*.dll"):
                        for library in Path(location).glob(pattern):
                            _handles.append(ctypes.WinDLL(str(library)))
            if getattr(sys, "frozen", False) and location:
                # Avoid preloading optional training/RNN libraries absent from this inference build.
                for dll in ("cublasLt64_12", "cublas64_12", "cufft64_11", "cudart64_12",
                            "cudnn_graph64_9", "cudnn_ops64_9", "cudnn_heuristic64_9",
                            "cudnn_engines_precompiled64_9", "cudnn_engines_runtime_compiled64_9",
                            "cudnn_cnn64_9", "cudnn64_9"):
                    _handles.append(ctypes.WinDLL(str(Path(location) / (dll + ".dll"))))
            else:
                ort.preload_dlls(directory=location)
        except Exception as exc:
            _note = tr("GPU 运行库加载失败，将尝试 CPU：{}", exc)


def create_session(model):
    global _note
    prepare()
    legacy = Path(model).name == "bar.onnx"
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    if not legacy and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, ("CUDAExecutionProvider", {"gpu_mem_limit": 4 * 1024**3,
                                                     "cudnn_conv_algo_search": "DEFAULT",
                                                     "cudnn_conv_use_max_workspace": "0",
                                                     "arena_extend_strategy": "kSameAsRequested"}))
    try:
        session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
    except Exception as exc:
        if len(providers) == 1:
            raise
        _note = tr("GPU 初始化失败，已切回 CPU：{}", exc)
        session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    active = session.get_providers()
    if not legacy and len(providers)>1 and "CUDAExecutionProvider" not in active:
        _note = tr("GPU 会话未启用，已回退 CPU；请检查 CUDA 12 / cuDNN 9 运行库与 GPU 版依赖。")
    _devices[Path(model).name] = "GPU" if "CUDAExecutionProvider" in active else "CPU"
    session.disable_fallback()
    return ManagedSession(session, model, options)


class ManagedSession:
    """Make execution-time fallback explicit and keep reported devices truthful."""
    def __init__(self, session, model, options):
        self.session, self.model, self.options = session, str(model), options

    def __getattr__(self, name):
        return getattr(self.session, name)

    def run(self, *args, **kwargs):
        global _note
        try:
            return self.session.run(*args, **kwargs)
        except Exception as exc:
            if "CUDAExecutionProvider" not in self.session.get_providers():
                raise
            _note = tr("GPU 执行失败，已切回 CPU：{}", exc)
            self.session = ort.InferenceSession(self.model, sess_options=self.options,
                                               providers=["CPUExecutionProvider"])
            _devices[Path(self.model).name] = "CPU"
            return self.session.run(*args, **kwargs)


def device_label():
    if _devices:
        labels = {"animevideov3.onnx": tr("动漫超分"), "weights.onnx": tr("检测"), "4x-Fatal-Pixels.onnx": tr("增强"),
                  "bar.onnx": tr("原版补全"), "mosaic.onnx": tr("马赛克"), "lama-manga.onnx": tr("LaMa补全")}
        parts = list(dict.fromkeys(f"{labels.get(name, name)} {device}" for name, device in _devices.items()))
        return " · ".join(parts)
    return tr("自动选择计算设备")


def diagnostics():
    return {"devices": dict(_devices), "note": _note, "available": ort.get_available_providers()}
