# 修复实验记录

[返回首页](../README.md)

桌面工作台使用 ONNX。这里记录的对比脚本保留了开发过程，运行应用无需下载研究模型、样图或 PyTorch。

## 对比方法

从 13 张图片裁出 384 × 384 像素测试图。对中央 128 × 128 区域按 16 × 16 像素取平均并回填，每个区域只剩 8 × 8 个颜色观测值。重建时给定选区，评分时从四边各排除 8 像素。该实验只比较重建，不衡量自动检测。样本参与过参数选择，不能据此推断未见图片的表现。

| 方法 | 像素平均绝对误差 ↓ | 线条 F1 ↑ | 高频纹理相关 ↑ |
| --- | ---: | ---: | ---: |
| 扩散观测约束融合 | 18.009 | 0.386 | 0.079 |
| DeepMosaics ResNet-9 | 20.496 | 0.263 | 0.034 |
| BVDNet | 18.682 | 0.410 | 0.077 |
| Lada 1.2 | 18.016 | 0.276 | 0.090 |
| BVDNet 与 Lada 融合 | 17.966 | 0.371 | 0.105 |

线条匹配允许 2 像素偏差。高频相关性比较纹理明暗起伏的位置。BVDNet 以相同的静态图像重复输入，Lada 只使用单帧，没有相邻视频帧补充信息。咖啡杯边缘的彩色伪影减少了，但重建的人像嘴形出现偏差，砖缝也有丢失。这些结果尚不足以取代桌面默认模型。

## 代码与资源

- `tools/detail_bench.py`、`tools/detail_check.py` 处理纹理和高亮模拟损伤。
- `tools/structure_*.py`、`tools/observed_*.py` 探索结构引导、扩散与逐步色块约束。参见[实验环境和前置文件](../tools/observed_experiment.md)。
- `tools/specialist_models.py` 使用 [DeepMosaics](https://github.com/HypoX64/DeepMosaics/blob/master/docs/pre-trained_models_introduction.md) 的 `clean_youknow_resnet_9blocks.pth`、`clean_youknow_video.pth` 和 [Lada](https://huggingface.co/ladaapp/lada) 的 `lada_mosaic_restoration_model_generic_v1.2.pth`。脚本将它们分别命名为 `dm9.pth`、`dmvideo.pth` 和 `lada12.pth`，从 `.verification/` 加载并校验哈希。
- `tools/specialist_report.py` 对照之前的实验输出，比较四种裁剪尺度、模型直出和色块校正结果。

这些研究脚本依赖本地中间数据，有些还要求 CUDA。仓库不包含个人原图、实验图包、历史输出或额外研究权重。新的检出目录无法直接重现全部旧实验。需要验证桌面版时，请按[使用手册](../README_RESTORE.md#测试与本地构建)运行正式测试。
