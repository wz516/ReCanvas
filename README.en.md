# ReCanvas · 拾绘

[21-second video (MP4)](https://raw.githubusercontent.com/wz516/ReCanvas/main/docs/demo.mp4) · [Coastal train sample](docs/seaside.png)

[中文首页](README.md) · [English user guide](README_RESTORE.en.md) · [Upstream](https://github.com/Cec1c/Aletheia-Lens)

ReCanvas is a Windows desktop tool for restoring illustrations and comics locally. Preview one page, correct the mask if needed, and export a single PNG or a chapter-preserving folder and CBZ. Use **English** or **简体中文** at the top right to switch languages. ReCanvas remembers your choice.

## Windows x64 portable build

[Download ReCanvas v1.1.0 with GPU support](https://github.com/wz516/ReCanvas/releases/latest/download/ReCanvas-Win64-GPU.7z) · [Release notes and SHA-256](https://github.com/wz516/ReCanvas/releases/latest)

Extract the complete 7z archive. Open `ReCanvas.exe` and keep `_internal` beside it. Allow 6 GB of free space. The package includes Python, ONNX weights, 7-Zip components and NVIDIA runtime libraries. CPU fallback is available. Use a compatible NVIDIA driver for GPU acceleration. The original bar model runs on CPU.

| Input | Actual LaMa result |
| --- | --- |
| ![Bar across the sun](docs/demo-source.png) | ![Inpainted sunset](docs/demo-result.png) |

Try the input above using the default settings. Inspect the sun’s edge, the mountain contour and the small birds for missed or unwanted edits.

![ReCanvas showing an automatically detected bar on a landscape illustration](docs/workspace-en.png)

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

1. Press Ctrl+O and open [the included sample](docs/demo-source.png). Use **Open folder** to open a folder.
2. Choose **Solid blocks / bars** for solid bars or **Pixelation** for pixelation. Click **Auto repair · Preview page**.
3. Compare **Original**, **Mask** and **Result**. Purple marks selected pixels. Orange marks candidates for review. Use the brush and eraser under **Mask tools** and apply **Repair with current mask**.
4. Press Ctrl+S to export a new PNG. For comics, preview with your final settings, then choose **Repair all & export** and select an output location outside the source folder.

Current-page color and sharpness controls do not apply to batch jobs. A batch writes PNGs and `report.json`. It only publishes `comic.cbz` after all pages succeed and archive checks pass. Stop after a page and resume within the same session.

Supports PNG, JPEG, BMP, single-frame TIFF and WebP, folders, ZIP/CBZ, RAR/CBR and 7Z. Limits are 16 million pixels per image, 20,000 archive entries and 20 GiB unpacked. Encrypted, multi-volume and nested archives, PDF and animations are unsupported.

Reconstruction can invent details, particularly faces, text and line art. Keep your originals.

[Read the full guide](README_RESTORE.en.md) for settings, keyboard shortcuts and troubleshooting.

## Feedback

[Browse issues](https://github.com/wz516/ReCanvas/issues) · [Report a bug or suggest a feature](https://github.com/wz516/ReCanvas/issues/new)

English and Chinese are welcome. For bugs, include the version, repair mode, CPU or GPU and steps to reproduce. Remove personal paths from logs and use the [sample image](docs/demo-source.png) where possible.

## Credits and license

[wz516](https://github.com/wz516) maintains ReCanvas independently. It builds on [Aletheia-Lens](https://github.com/Cec1c/Aletheia-Lens/tree/94871aad41290fa9210852906a0dce3e909c7c59) by [Cecic (@Cec1c)](https://github.com/Cec1c) and retains the [GPL-3.0 license](LICENSE). Third-party software, fonts and model weights retain their own terms. See [model sources](README_RESTORE.md#模型与依赖).
