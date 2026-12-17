# ReCanvas user guide

[English home](README.en.md) · [简体中文](README_RESTORE.md) · [Download for Windows](https://github.com/wz516/ReCanvas/releases/latest)

## First launch

Extract the entire 7z archive to a writable location. Keep `ReCanvas.exe` and `_internal` together. Double-click the executable. The Windows x64 package includes Python, models, GPU libraries and the 7-Zip components. Allow 6 GB of free space for the download and extraction, plus room for your images.

ReCanvas uses Chinese on Chinese-language Windows and English otherwise. Click **English** or **简体中文** in the top right while idle. Switching keeps your open page, mask, settings and preview. The preference is saved in `%LOCALAPPDATA%\ReCanvas\language.txt`. Native Windows dialogs follow system settings. Previous messages and exported reports keep the language used when they were created.

![ReCanvas showing the mask on a sample sunset illustration](docs/workspace-en.png)

## Repair one image

1. Open [the sample](docs/demo-source.png) with **Ctrl+O**. Choose **Solid blocks / bars** for the bar across the sun, or **Pixelation** for a mosaic. Each mode works independently.
2. Click **Auto repair · Preview page**. The first run loads the models. The footer reports which devices ran inference.
3. Compare **Original**, **Mask** and **Result**. Purple marks repairs. Orange marks candidates for review only. In the sample, check the birds as well as the sun. Scroll to zoom, drag with **Pan** and click **Fit** to reset the view.
4. To correct a selection, scroll down to **Mask tools → Show tools**. Switch to **Mask**. Add missing pixels with **Brush** or remove false positives with **Eraser**. Diameter is in source pixels. **Select dark areas by color** may select hair, outlines and shadows.
5. Choose **Repair with current mask** to keep your edits. Auto repair detects a new mask. Both operations start from the page input. If nothing is selected, local repair keeps the source unchanged.
6. Press **Ctrl+S** to save a new PNG. Existing files are protected. To apply both repair modes, reopen the exported PNG for the second pass. **Ctrl+Z** undoes the last edit.

### Choosing settings

| Goal | Try |
| --- | --- |
| Fill solid bars | **LaMa for anime & manga** uses 512 px inputs. Compare with **Original inpainting**. |
| Detect thin marks | **Small targets** checks up to eight additional crops. **Quick scan** uses the full image. |
| Avoid false positives | **Strict** uses a 0.95 threshold and leaves rule matches for review. **Standard** uses 0.85. Scores are model thresholds, not accuracy guarantees. |
| Preserve mosaic colors | **Faithful** matches average block colors when the grid is identifiable. |
| Reconstruct contours | **HD reconstruction** adds anime super-resolution. **Original model** is the baseline. |

Automatic masks expand by two source pixels and exclude fully transparent pixels. Reconstruction can invent details, especially faces, lettering and fine lines. Keep the originals.

## Detail and color

Under **Detail & color · This page**, choose **Entire page** or **Repair mask**. The latter needs a selection. At original size, masked adjustments preserve outside pixels. At 2× or 4× the whole canvas grows. Try original size and 35% clarity first. For color only, use original size and zero clarity.

Adjust brightness, contrast, saturation and temperature, then click **Preview detail & color**. Repeated previews use the same base. Use **Reset adjustments** to revert. These changes are for single-page export only. Clarity can improve mild blur but cannot recover lost detail reliably.

Both input and output are limited to 16 million pixels. A 1920 × 1080 image fits at 2× but exceeds the limit at 4×.

## Chapters and archives

- Open a folder with **Open folder** or an archive with **Ctrl+O**. PNG, JPEG, BMP, single-frame TIFF and WebP, ZIP/CBZ, RAR/CBR and 7Z are supported. Folders are scanned recursively. Chapter 2 precedes chapter 10.
- Encrypted, split and nested archives, PDF, animations and multi-page images are unsupported. Archives are limited to 20,000 members and 20 GiB unpacked. Extension and format must agree. Links and unsafe paths are rejected.
- Choose a page from the list, preview with your final settings, then select **Repair all & export**. Choose an existing destination outside the input folder. Only the previewed page reuses its local edits. Other pages are detected independently.
- **Stop after this page** retains completed output. **Resume / retry failed pages** works within the same open session. A failed page does not block later pages.
- The task folder contains `images/`, `report.json` and, on success, `comic.cbz`. Chapter paths are preserved. Files such as `2.jpg.restored.png` and `2.png.restored.png` stay distinct. Names inside the CBZ have padded order numbers at each level.
- Publication of the CBZ requires all pages to succeed without scan issues or a stop request. Member order and integrity are checked before publication. PNGs survive packaging errors. Check **View issues & results** and the report. Reports may include private local paths. Remove unsupported files from a copy before importing again.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No window | Extract the full package and check the Microsoft Visual C++ x64 runtime. See `%LOCALAPPDATA%\ReCanvas\startup-error.log`. |
| CPU shown | Check the NVIDIA driver. Original bar inpainting always uses CPU. For source installs use one ONNX Runtime variant and matching CUDA 12 and cuDNN 9 libraries. |
| Batch button disabled | Preview the current page again after changing settings or applying detail adjustments. |
| RAR fails | Check the archive type and encryption. Source installs need a matching 7-Zip executable and DLL. |
| No CBZ | Check scan issues, failed pages, disk space and the report's packaging error field. |
| Controls out of view | Scroll the left panel. The minimum window size is 1040 × 700. |

## Models, testing and builds

See [source installation](README.en.md#run-from-source). For RAR/CBR and the test suite, copy `7z.exe` and `7z.dll` from one [7-Zip](https://www.7-zip.org/) installation to `tools/7zip/`. The model setup tool verifies SHA-256. For offline setup, copy the complete prepared models directory to the destination.

```powershell
.\.restore-venv\Scripts\python.exe tools\prepare_models.py --check
.\.restore-venv\Scripts\python.exe -m unittest discover -s tests
.\.restore-venv\Scripts\python.exe tools\verify_restore.py
.\.restore-venv\Scripts\python.exe -m pip install pyinstaller
.\.restore-venv\Scripts\python.exe -m PyInstaller --distpath dist-recanvas restore.spec
```

The integration test and build require all model files. Keep the entire output folder. Check third-party terms before redistributing. See [model paths and upstream links](README_RESTORE.md#模型与依赖), [7-Zip license](https://www.7-zip.org/license.txt) and [GPL-3.0](LICENSE).
