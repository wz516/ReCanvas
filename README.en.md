# ReCanvas · 拾绘

[中文首页](README.md) · [Illustrated user guide in Chinese](README_RESTORE.md) · [Upstream](https://github.com/Cec1c/Aletheia-Lens)

ReCanvas is a Windows desktop tool for restoring illustrations and comics locally. Preview one page, correct the mask if needed, and export a single PNG or a chapter-preserving folder and CBZ. The interface is in Simplified Chinese.

![ReCanvas previewing a selection on a landscape illustration](docs/workspace.png)

## Windows x64 portable build

[Download ReCanvas v1.0.0 with GPU support](https://github.com/wz516/ReCanvas/releases/download/v1.0.0/ReCanvas-1.0.0-Win64-GPU.7z) · [Release notes and SHA-256](https://github.com/wz516/ReCanvas/releases/latest)

Extract the complete 7z archive. Open `ReCanvas.exe` and keep `_internal` beside it. Allow 6 GB of free space. The package includes Python, ONNX weights, 7-Zip components and NVIDIA runtime libraries. A compatible NVIDIA driver enables GPU inference. CPU fallback is available. The interface is in Chinese.

## Run from source

Use Windows x64 with Python 3.12 and Tk. Run these commands from PowerShell. For an NVIDIA GPU, replace `requirements-restore.txt` with `requirements-restore-gpu.txt` in a fresh environment. Install only one ONNX Runtime variant.

```powershell
git clone https://github.com/wz516/ReCanvas.git
cd ReCanvas
py -3.12 -m venv .restore-venv
.\.restore-venv\Scripts\python.exe -m pip install --upgrade pip
.\.restore-venv\Scripts\python.exe -m pip install -r requirements-restore.txt
.\.restore-venv\Scripts\python.exe tools\prepare_models.py
.\.restore-venv\Scripts\python.exe restore_app.py
```

Model setup downloads missing weights from GitHub and Hugging Face and verifies SHA-256. Subsequent runs work offline via `start_restore.cmd`. For RAR/CBR, copy `7z.exe` and `7z.dll` from the same [7-Zip](https://www.7-zip.org/) installation to `tools/7zip/`.

## First repair

1. Press Ctrl+O and open [the included sample](docs/demo-source.png). Use **打开文件夹** to open a folder.
2. Choose **黑块／色条** for solid bars or **马赛克** for pixelation. Click **自动修复 · 试修当前页**.
3. Compare **原图** (input), **检测区域** (mask) and **修复结果** (output). Purple marks selected pixels. Orange marks candidates for review. Use the brush and eraser under **辅助调整** and apply **按当前选区重新修复**.
4. Press Ctrl+S to export a new PNG. For comics, preview with your final settings, then choose **处理全部并导出** and select an output location outside the source folder.

Current-page color and sharpness controls do not apply to batch jobs. A batch writes PNGs and `report.json`. It only publishes `comic.cbz` after all pages succeed and archive checks pass. Stop after a page and resume within the same session.

Supports PNG, JPEG, BMP, single-frame TIFF and WebP, folders, ZIP/CBZ, RAR/CBR and 7Z. Limits are 16 million pixels per image, 20,000 archive entries and 20 GiB unpacked. Encrypted, multi-volume and nested archives, PDF and animations are unsupported.

Reconstruction can invent details, particularly faces, text and line art. Keep your originals.

ReCanvas derives from Aletheia-Lens under [GPL-3.0](LICENSE). Third-party software, fonts and model weights retain their own terms. See [model sources](README_RESTORE.md#模型与依赖).
