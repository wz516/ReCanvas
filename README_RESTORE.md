# 拾绘 ReCanvas 使用手册

[返回项目首页](README.md) · [首次安装](README.md#快速开始) · [单页修复](#单页修复) · [压缩包与章节](#压缩包与章节) · [排查问题](#排查问题)

[English user guide](README_RESTORE.en.md)

## 第一次运行

**切换语言**　首次启动时，中文 Windows 默认使用简体中文，其他系统语言默认使用英文。空闲时点击右上角的 **English** 或 **简体中文** 即时切换，保留当前页、选区、预览和参数。偏好保存在 `%LOCALAPPDATA%\ReCanvas\language.txt`。Windows 原生对话框跟随系统语言，已有的记录和报告沿用生成时的语言。

**便携版**　从 [Releases](https://github.com/wz516/ReCanvas/releases/latest) 下载 Windows x64 压缩包，完整解压后双击 `ReCanvas.exe`。请保留 `_internal` 目录。便携版已带模型和 7-Zip 组件，可直接跳到「单页修复」。如遇缺失运行库，请先确保完整解压，并检查 Windows 的 Microsoft Visual C++ x64 运行库和 NVIDIA 驱动。

**源码版**　按首页安装 CPU 或 GPU 依赖，再运行 `tools/prepare_models.py`。从源码启动时，双击项目根目录的 `start_restore.cmd`。如果窗口一闪而过，打开 PowerShell 运行 `.\.restore-venv\Scripts\python.exe restore_app.py` 查看错误。

先用 [demo-source.png](docs/demo-source.png) 测试。顶栏用于导入和导出，左栏可以向下滚动，底部固定显示试修按钮。画布上方可以切换页面和视图。

![拾绘检测区域视图](docs/workspace.png)

## 单页修复

1. 点击 **导入图片 / 漫画**，选择一张图片。处理一套散图时点 **打开文件夹**。
2. 只选择一种局部修复方式。默认的 **黑块／色条** 使用 512 像素输入的 LaMa 动漫补全。也可选原版补全对照。**马赛克** 默认高清重建。
3. 点击 **自动修复 · 试修当前页**。首次加载模型可能较慢。底部会显示处理状态和实际使用的计算设备。
4. 切换 **原图 → 检测区域 → 修复结果**。紫色是选中的修复区，橙色是待检查区，不会自动补全。没有选中目标时，局部修复保留原图。滚轮缩放，选「平移」后拖动画布，点击「适应画布」复位。
5. 需要修正时，向下滚动左栏至 **辅助调整**，点击 **展开调整工具**。画笔补漏，橡皮去掉误选。笔刷直径按原图像素计算。「按颜色预选暗区」可能把头发、分镜线和阴影一起选中，使用前后请检查。
6. 点击 **按当前选区重新修复**，保留手动修改的区域。重新自动检测会重新生成选区。两种操作都从本页输入重算。
7. 点击 **导出当前页**，选择新文件名保存 PNG。软件拒绝覆盖已有文件。若同一页需要依次处理两种损伤，先保存第一轮结果，再将新 PNG 作为第二轮输入。

| 情况 | 建议 |
| --- | --- |
| 大图中只有一条很细的遮挡 | 使用默认的「小区域加强」，最多复检 8 处。仍有遗漏时用画笔。 |
| 黑色边框或规则方格被误选 | 切换「严格」，再检查待检查区。快速浏览时可选「整图快速」。 |
| 希望贴近原图色块 | 试「忠实还原」。能识别网格时会校正完整色块的平均颜色。 |
| 希望更清楚地看到轮廓 | 试「高清重建」。它增加动漫超分推理，也可能生成原画里没有的细节。 |
| 想了解基础模型的效果 | 用「原版恢复」对照。无法识别网格时会跳过网格约束。 |

标准和严格的检测评分阈值分别为 0.85 和 0.95，评分不能直接当作准确率。小区域加强还使用形状规则，严格模式下规则候选仅供检查。自动选区向外扩展 2 个原图像素，并排除完全透明的像素。

## 画质与颜色

局部修复默认保持原尺寸。打开 **画质与颜色 · 当前页**，在「整图」和「仅修复区域」间选择。先用原尺寸、清晰度 0.35 查看文字和线条，再按需调亮度、对比度、饱和度和冷暖。只调色时把清晰度设为 0 并保持原尺寸。

- 点击 **预览清晰度与颜色**。同一轮预览始终从调整前的图像生成。**还原画质调整** 回到调整前，**撤销上一步** 用于回退操作。
- 仅修复区域需要有效选区。原尺寸下区域外保持不变。选择 2× 或 4× 时整张画布都会放大，区域外随之缩放。
- 输出不能超过 16,000,000 像素。例如 1920 × 1080 可放大 2×，4× 会超限。3840 × 2160 建议原尺寸。
- 普通轻度模糊可直接尝试整图增强。严重失焦、完全被遮住的文字或五官无法保证真实复原。
- 画质与颜色只应用于当前页。调整完成请单独导出，再次试修会覆盖本页画质预览。

## 压缩包与章节

ZIP / CBZ 直接读取，7Z 使用 py7zr。RAR / CBR 建议安装 [7-Zip x64](https://www.7-zip.org/)，在项目根目录运行下面的命令，将同一安装版本中的两个文件放到工具目录。安装位置不同请修改第一行。

```powershell
$sevenZip = Join-Path $env:ProgramFiles '7-Zip'
New-Item -ItemType Directory -Force -Path .\tools\7zip
Copy-Item -LiteralPath "$sevenZip\7z.exe","$sevenZip\7z.dll" -Destination .\tools\7zip
```

输入文件夹可按章节嵌套。压缩包会校验实际格式、路径、链接、重名和空间。最多 20,000 个成员、20 GiB 解压体积。请留出解压、图片与最终 CBZ 的磁盘空间。

1. 导入文件夹或图包，在预览区上方选择有代表性的一页。核对总页数、章节顺序和待检查区。
2. 使用最终模式和参数试修。手动修正只属于这个试修页，其他页面会自动检测。参数变化、切页或画质预览可能使缓存失效，请重新试修。
3. 点击 **处理全部并导出**。选择输入文件夹以外的目录，例如输入 `D:\Comics\Volume1`，输出选 `D:\Restored`。程序为每次任务创建新目录。
4. 需要暂停时点击 **完成当前页后停止**。保持本次任务打开，可用 **继续 / 重试失败页** 处理尚未完成的页面。关闭软件后不支持断点续跑。
5. 点击 **查看问题与结果清单**。图片会逐页保存，单页失败不会中断后续页。问题清单可能包含本机路径，对外分享前请检查。

示例任务目录如下。

```text
Volume1_修复_日期时间_随机标识/
├─ images/
│  ├─ 第2章/
│  │  ├─ 2.jpg.restored.png
│  │  └─ 10.jpg.restored.png
│  └─ 第10章/
│     └─ 1.png.restored.png
├─ report.json
└─ comic.cbz
```

CBZ 内按层级添加零填充序号。只有所有页面完成、没有扫描问题且未请求停止时才会尝试打包。临时包通过成员顺序与完整性检查后才会发布。打包失败仍保留 PNG 和报告。若报告列出嵌套压缩包、PDF、损坏页或其他未处理文件，请在副本中整理后重新导入。`ComicInfo.xml`、`.DS_Store` 和 `Thumbs.db` 在扫描时会被跳过。

## 快捷键

| 操作 | 快捷键 |
| --- | --- |
| 导入图片或漫画包 | Ctrl + O |
| 导出当前页 | Ctrl + S |
| 撤销 | Ctrl + Z |
| 缩放画布 | 在预览区滚动鼠标滚轮 |

## 模型与依赖

应用启动后在本机推理。下载脚本使用 Python 标准库，已存在的文件会先校验，校验失败时保留原文件并报告错误。下表中的路径相对于项目根目录。

| 用途 | 本地位置 | 来源 |
| --- | --- | --- |
| 自动检测 | `models/mrcnn/weights.onnx` | [上游模型发布页](https://github.com/Cec1c/Aletheia-Lens/releases/tag/models-v1) |
| 传统补全 | `models/deepcreampy/bar.onnx`、`mosaic.onnx` | [上游仓库](https://github.com/Cec1c/Aletheia-Lens/tree/94871aad41290fa9210852906a0dce3e909c7c59/models/deepcreampy)，已随源码提供 |
| 清晰度增强 | `models/esrgan/4x-Fatal-Pixels.onnx` 与同名 `.onnx.data` | [上游模型发布页](https://github.com/Cec1c/Aletheia-Lens/releases/tag/models-v1) |
| 动漫补全 | `models/lama/lama-manga.onnx` | [ONNX](https://huggingface.co/mayocream/lama-manga-onnx/tree/b55497aadbfcb9740e1ed16f008268d71b4f3f79) · [原模型](https://huggingface.co/dreMaz/AnimeMangaInpainting) |
| 高清重建 | `models/anime/animevideov3.onnx` | [AnimeVideo-v3](https://huggingface.co/Tomoali/realesr-animevideov3-onnx/tree/903f497f80951d432ca187d50d4df7ccddf822bb) 的 `animevideov3_nchw_256x256_fp32.onnx`，下载后改为左侧名称 |

如需离线安装，可在能联网的机器上准备模型，再复制整个 `models` 目录。只检查本地文件时运行以下命令。

```powershell
.\.restore-venv\Scripts\python.exe tools\prepare_models.py --check
```

## 排查问题

| 现象 | 处理方法 |
| --- | --- |
| 找不到环境或 Tk | 确认项目根目录存在 `.restore-venv\Scripts\python.exe`。使用官方 Python 安装器启用 Tcl/Tk。 |
| 下载报错 | 查看脚本打印的来源地址和目标路径。将校验失败的文件移到其他目录，再重跑准备脚本。 |
| GPU 未启用 | 确认使用独立的 GPU 环境、兼容 NVIDIA 驱动与 CUDA 12 / cuDNN 9 运行库。CPU 与 GPU 两种 ONNX Runtime 包不要混装。以处理后的设备提示为准，原版黑条补全固定使用 CPU。 |
| 试修后批量按钮不可用 | 使用当前模式和参数重新试修，期间不要切页或做画质预览。 |
| RAR 读取失败 | 先检查 7-Zip 文件和版本，再检查压缩包是否加密、分卷或后缀错误。 |
| 没有生成 CBZ | 查阅 `report.json` 的 `issues`、失败页和 `package_error`，并检查是否主动停止。 |
| 画布放不下 | 窗口最小尺寸为 1040 × 700。可降低系统显示缩放，左侧栏支持滚动。 |

## 测试与本地构建

完整测试包含真实 RAR / CBR 解压用例。请先按[压缩包与章节](#压缩包与章节)配置 7-Zip，即使日常只处理 PNG。若提示 `rarfile.RarCannotExec: Cannot find working tool`，请确认两个文件都已复制到项目的 `tools/7zip/`。

```powershell
.\.restore-venv\Scripts\python.exe -m unittest discover -s tests -p "test_restore_*.py"
.\.restore-venv\Scripts\python.exe tools\verify_restore.py
```

第二条命令需要完整模型。需要自行构建 Windows 目录版时，先备齐模型和上述 7-Zip 文件，再在项目根目录运行以下命令。

```powershell
.\.restore-venv\Scripts\python.exe -m pip install pyinstaller
.\.restore-venv\Scripts\python.exe -m PyInstaller --distpath dist-recanvas restore.spec
```

构建后保留 `dist-recanvas\ReCanvas\` 整个文件夹，包括 `_internal`。目录版启动错误日志位于 `%LOCALAPPDATA%\ReCanvas\startup-error.log`。对外分发前请核对各组件对应的来源和许可，特别是模型、字体、[7-Zip](https://www.7-zip.org/license.txt) 和 GPU 运行库。
