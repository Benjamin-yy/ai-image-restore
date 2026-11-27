# AI 图像修复（浏览器本地运行）

在线使用：https://benjamin-yy.github.io/ai-image-restore/

上传模糊、有噪点或 JPEG 压缩痕迹的图片，网页在你的浏览器里直接修复并放大（2×/4×），图片不会上传到服务器。

- **高质量模式（默认）**：Real-ESRGAN x4plus（RRDBNet，16.7M 参数）
- **快速模式**：Real-ESRGAN General v3（SRVGGNetCompact，1.2M 参数，去噪强度 0.5）
- 推理：ONNX Runtime Web，优先 WebGPU（Chrome / Edge 最新版），否则 WebAssembly
- 分块推理 + 重叠拼接，大图不爆内存

微调自己的模型见 `train/README.md`。
