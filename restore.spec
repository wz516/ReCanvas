from pathlib import Path
import sysconfig
from PyInstaller.utils.hooks import collect_dynamic_libs

root = Path(SPECPATH)
site = Path(sysconfig.get_paths()['purelib'])
models = ('mrcnn/weights.onnx', 'deepcreampy/bar.onnx', 'deepcreampy/mosaic.onnx',
          'esrgan/4x-Fatal-Pixels.onnx', 'esrgan/4x-Fatal-Pixels.onnx.data',
          'lama/lama-manga.onnx', 'anime/animevideov3.onnx')
data = [(str(root / 'models' / name), 'models/' + name.split('/')[0]) for name in models]
data += [(str(p), 'models/' + folder) for folder in ('anime', 'lama')
         for p in (root / 'models' / folder).iterdir() if p.suffix in ('.txt', '.md', '.json')]
data += [(str(root / name), '.') for name in ('LICENSE', 'README_RESTORE.md', 'README_RESTORE.en.md')]
gpu = [(str(p), 'gpu') for p in (site / 'nvidia').rglob('*.dll')
       if p.name.startswith(('cublas', 'cudart', 'cufft64', 'cudnn', 'nvrtc'))
       and p.name not in ('cudnn_adv64_9.dll', 'nvrtc64_120_0.alt.dll')]
archive = [(str(root / 'tools/7zip' / name), 'tools/7zip') for name in ('7z.exe', '7z.dll')]
a = Analysis([str(root / 'restore_launcher.py')], pathex=[str(root)],
             binaries=gpu + archive + collect_dynamic_libs('onnxruntime'), datas=data,
             excludes=['torch', 'tensorflow', 'dearpygui', 'pytest'])
# PyInstaller discovers a second copy of CUDA DLLs through the provider dependency graph.
a.binaries = [entry for entry in a.binaries
              if not Path(entry[0]).as_posix().lower().startswith('nvidia/')
              and not Path(entry[0]).name.lower().startswith(('opencv_videoio_', 'onnxruntime_providers_tensorrt', 'onnxruntime.dll'))]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='ReCanvas',
          debug=False, strip=False, upx=False, console=False, icon=str(root / 'ico.ico'))
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='ReCanvas')

