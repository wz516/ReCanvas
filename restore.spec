from pathlib import Path
import sysconfig
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

root = Path(SPECPATH)
site = Path(sysconfig.get_paths()['purelib'])
datas = [(str(p), str(p.parent.relative_to(root))) for p in (root / 'models').rglob('*')
         if p.is_file() and (p.name.endswith('.onnx') or p.name.endswith('.onnx.data'))]
datas += [(str(root / 'LICENSE'), '.'), (str(root / 'README_RESTORE.md'), '.')]
datas += [(str(p), 'models/lama') for p in (root/'models/lama').glob('*')
          if p.is_file() and p.suffix in ('.md', '.txt', '.json')]
datas += [(str(p), "models/anime") for p in (root/"models/anime").glob("*") if p.suffix in (".txt",".md")]
gpu = [(str(p), 'gpu') for p in (site / 'nvidia').rglob('*.dll')]
archive = [(str(root / 'tools/7zip' / name), 'tools/7zip') for name in ('7z.exe', '7z.dll')]
a = Analysis([str(root / 'restore_launcher.py')], pathex=[str(root)],
             binaries=gpu + archive + collect_dynamic_libs('onnxruntime'), datas=datas,
             hiddenimports=collect_submodules('PIL') + ['mrcnn.config'],
             excludes=['torch', 'tensorflow', 'dearpygui', 'pytest'], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='ReCanvas',
          debug=False, strip=False, upx=False, console=False, icon=str(root / 'ico.ico'))
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='ReCanvas')
