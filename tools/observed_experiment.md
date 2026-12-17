# 重码观测约束实验

仅在项目根目录运行。输入为跨图纹理实验中 13 张固定裁剪的打码图和旧重建结果。输入损伤为居中 128 × 128 的矩形，包含 8 × 8 个边长 16 像素的色块。脚本不会自动定位选区。样本编号 0 和 1 是动漫。编号 7 的文件名虽为 anime.png，内容是人像。

## 复现

- 用 .diffusion-env 的 Python 依次运行 tools/observed_generate.py 和 tools/observed_generate.py --photo。复用本地模型与缓存。重做不同参数的生成实验前，请将旧观测约束实验文件夹另存，脚本会按已有 JSON 跳过完成项。
- 用 .restore-venv 的 Python 依次运行 tools/observed_fuse.py 和 tools/observed_report.py。只有报告读取参考图。入口为观测约束实验/index.html。
- 共享已有 VAE、文本编码器和 ControlNet。照片分支替换为[通用 SD 1.5 UNet](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/unet/diffusion_pytorch_model.fp16.safetensors)，文件存放于 .verification/diffusion/photo_unet.safetensors。脚本会核对 SHA256。
- 固定种子 173，强度 0.36，28 个调度步中实际执行 10 步。单张样本不同方法共用初始图与提示词。上轮融合还使用另外两个强度，参见 structure_generate.py 和 structure_fuse.py。

## 方法

plain 为分流后常规生成。observed 在每次 DDIM 更新中解码预测的清晰图，根据色块均值偏差计算校正前后的 VAE 编码差，再反馈到下一步。both 叠加独立几何线稿，线稿由损伤图的连续亮度场和边界线段配对预测，无单独训练的线稿模型。三个分支均执行原有最终均值修正。

faithful 将 observed 和 both 与上轮融合图按频段、方向一致性和变化幅度混合，再作相同目标的色块校正。projection 只在上轮结果上做这次的最终均值校正。评分取中心 112 × 112，色块均值误差取完整 128 × 128。每步 JSON trace 记录时间步、预测图校正前和校正后的块均值绝对误差以及潜变量增量绝对值均值。校正后误差在重新编码前计算。

本组图参与了线稿检查和融合权重选择，不能用来估计未见图片的泛化表现。
