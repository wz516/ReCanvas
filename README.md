<div align="center">

# 拾绘 ReCanvas

**在本机修复插画和漫画，按章节导出整本 CBZ。**

Restore illustrations and manga locally on Windows. Preview one page, then export the whole book as a CBZ.

[**下载 / Download for Windows x64**](https://github.com/wz516/ReCanvas/releases/latest/download/ReCanvas-Win64-GPU.7z)　·　[**English**](README.en.md)　·　[中文手册](README_RESTORE.md)　·　[User guide](README_RESTORE.en.md)

简体中文 / English　·　Offline　·　ONNX Runtime　·　CPU / NVIDIA GPU

[观看 21 秒双语演示 / Watch demo (MP4)](https://raw.githubusercontent.com/wz516/ReCanvas/main/docs/demo.mp4)　·　[列车测试图](docs/seaside.png)

</div>

| 修复前 · Before | 实际输出 · After |
| :---: | :---: |
| ![带黑条的示例图](docs/demo-source.png) | ![LaMa inpainting result](docs/demo-result.png) |

这是随仓库提供的合成测试页。打开左图，保持默认的「黑块／色条」「LaMa 动漫补全」「小区域加强」，点击「自动修复 · 试修当前页」。放大检查太阳下缘与山脊的交界，再切换到「检测区域」看看飞鸟有没有被误选。

> **修复结果是模型推测。** 大面积遮挡和重度马赛克会丢失原始信息。五官、文字、发丝、细线可能与原画不同。请保留原件，仅处理有权编辑的内容。

## 选哪种方式

![拾绘修复界面与检测选区](docs/workspace.png)

右上角点击 **English** 或 **简体中文**，可在空闲时切换语言。下次启动沿用上次选择。图片和漫画都在本机处理。

| 想完成的事 | 从这里开始 |
| --- | --- |
| 补全横条、纯色块 | 「黑块／色条」默认使用 LaMa，也可切换原版补全。 |
| 消除方格感 | 「马赛克」提供忠实还原、高清重建和原版恢复。重视颜色时先试忠实还原。 |
| 让修复区更清晰、降低色差 | 在「画质与颜色」选择「仅修复区域」，逐项预览。普通模糊图片可以直接调整整图。 |
| 整理一整套漫画 | 导入章节目录或压缩包，试修一页后批量输出 PNG、任务报告与通过校验的 CBZ。 |

## 快速开始

### 直接运行 Windows 版

1. 下载 [拾绘 ReCanvas v1.1.0 · GPU 版，约 1.49 GiB](https://github.com/wz516/ReCanvas/releases/latest/download/ReCanvas-Win64-GPU.7z)，或前往 [Releases](https://github.com/wz516/ReCanvas/releases/latest) 核对 SHA-256。`Source code` 是源码。
2. 用 [7-Zip](https://www.7-zip.org/) 或支持 7z 的解压工具，将整个压缩包解压到本地可写目录。请预留至少 6 GB 空间。
3. 打开 `ReCanvas` 文件夹并双击 `ReCanvas.exe`，保留旁边的 `_internal` 文件夹。内含运行环境、模型与解压工具，无需另装 Python 或 CUDA Toolkit。
4. 使用兼容 NVIDIA 驱动时自动尝试 GPU 推理，否则使用 CPU。原版黑条补全固定使用 CPU。首次加载稍慢，试修后可在状态栏确认设备。

### 从源码启动

使用 Windows 10/11 x64 和带 Tk 的 [Python 3.12](https://www.python.org/downloads/windows/)。可[下载源码 ZIP](https://github.com/wz516/ReCanvas/archive/refs/heads/main.zip) 并解压，在包含 `restore_app.py` 的目录打开 PowerShell，或先运行下面两条 Git 命令。

```powershell
git clone https://github.com/wz516/ReCanvas.git
cd ReCanvas
```

**CPU 版**可直接按以下顺序运行。使用 NVIDIA 显卡时，将第三行中的 `requirements-restore.txt` 替换为 `requirements-restore-gpu.txt`。两套依赖只选一套。

```powershell
py -3.12 -m venv .restore-venv
.\.restore-venv\Scripts\python.exe -m pip install --upgrade pip
.\.restore-venv\Scripts\python.exe -m pip install -r requirements-restore.txt
.\.restore-venv\Scripts\python.exe tools\prepare_models.py
.\.restore-venv\Scripts\python.exe restore_app.py
```

初次准备会从 GitHub 和 Hugging Face 下载约 509 MiB 的模型文件，并逐个校验 SHA-256。以后可双击 `start_restore.cmd`。读取 RAR / CBR 还需配置 [7-Zip](README_RESTORE.md#压缩包与章节)。如果电脑没有 `py` 命令，可在确认 `python --version` 为 3.12 后，改用 `python -m venv .restore-venv`。

## 输入与输出

- **图片**　PNG、JPG / JPEG、BMP、TIF / TIFF、静态 WebP。单页输入和放大后的输出均限 1,600 万像素。
- **章节**　递归读取目录，按路径逐层自然排序。第 2 章排在第 10 章前。
- **压缩包**　ZIP / CBZ、RAR / CBR、7Z。不展开嵌套包，不支持加密包、分卷包、PDF、动画或多页图片。
- **导出**　单图另存 PNG。批量保留章节层级，图片有问题时保留已完成页和报告，避免生成缺页的完整漫画包。

[阅读逐步操作、快捷键、停止和重试说明 →](README_RESTORE.md)

## 开发与项目范围

| 文件 | 用途 |
| --- | --- |
| `restore_app.py`、`restore_ui.py`、`restore_i18n.py` | 工作台、交互、异步任务与预览 |
| `restore_detection.py`、`restore_engine.py` | 自动检测、选区和局部修复 |
| `restore_lama.py`、`restore_mosaic.py`、`restore_runtime.py` | 模型推理、马赛克网格与设备管理 |
| `restore_archive.py`、`restore_collection.py` | 解压校验、排序、批量任务和 CBZ |
| `tests/test_restore_*.py` | 拾绘功能测试 |

## 反馈问题 / Feedback

[查看 Issues](https://github.com/wz516/ReCanvas/issues) · [提交问题或建议 / Open an issue](https://github.com/wz516/ReCanvas/issues/new)

欢迎使用中文或英文。报告问题时请附上版本、修复模式、CPU 或 GPU 及复现步骤。请先移除日志中的私人路径，尽量用[示例图片](docs/demo-source.png)复现问题。

## 来源与许可

拾绘 ReCanvas 由 [wz516](https://github.com/wz516) 独立维护，基于原作者 [Cecic（@Cec1c）](https://github.com/Cec1c) 的 [Aletheia-Lens](https://github.com/Cec1c/Aletheia-Lens/tree/94871aad41290fa9210852906a0dce3e909c7c59) 开发，沿用 [GPL-3.0](LICENSE)。感谢上游的检测、补全和模型转换工作，以及 [LaMa](https://github.com/advimman/lama)、[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) 与 [ONNX Runtime](https://github.com/microsoft/onnxruntime) 项目。

第三方模型、字体和工具各自保留原有许可。有关权重来源、校验与分发注意事项，请阅读[模型与依赖](README_RESTORE.md#模型与依赖)。
