# 按需准备图片、语料和模型

[总目录](README.md) · [先装程序](deploy.md) · [无需下载的数字分类](23/02.md)

主教程里带有实际板端文件名。这里的命令是**新环境的补充操作**，不会随阅读或打开 HTML 自动执行。第三方权重、公开照片和摄像头画面不随仓库或学习包分发。下载前了解对应许可，仅使用可信来源。首次准备时用空目录，已有文件先核对，不要直接覆盖。下载和转换都在电脑根目录的 PowerShell 7 里完成。

```powershell
New-Item -ItemType Directory models
adb shell 'df -h /opt /tmp'
adb shell 'ls -ld /opt/opennpu-23 /opt/opennpu-31 /tmp/opennpu-a1'
```

如果只有 /opt/opennpu-23 缺失，运行 `adb shell 'mkdir /opt/opennpu-23'`。其他目录如何建立见[部署](deploy.md)。以下四组按需选择。每次传输后用相应实验的 wc 或 ls 对照。/tmp 可能在内存中，重启会丢失；空间紧张时改用持久目录，并替换对应路径。

## 照片检测与视频回放

先做[原图与权重](../yolo.md)和[公开行人素材](../video.md)的准备。这里给出 PowerShell 版本。curl.exe 的 -f 会对服务器错误返回失败，-L 允许跳转。下载失败请先停下，别拿错误页面当模型。

```powershell
python -m pip install pillow numpy
curl.exe -fL https://data.pjreddie.com/files/yolov3-tiny.weights -o models/yolo.weights
curl.exe -fL https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg -o models/dog.jpg
curl.exe -fL https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg -o models/bus.jpg
curl.exe -fL https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/zidane.jpg -o models/zidane.jpg
python tools/yolo.py models/dog.jpg
python tools/yolo.py models/bus.jpg
adb push models/yolo.weights /opt/opennpu-23/
adb push models/dog.rgb /opt/opennpu-23/
adb push models/bus.rgb /opt/opennpu-23/
```

做 [08-01](08/01.md) 的字节数检查。若要做第 22 阶段，用同一批公开照片生成带标注的固定回放。图片内容变化导致校验失败时请对照 tools/people.py 的来源与摘要。

```powershell
python tools/replay.py models
adb push models/people.yuyv /tmp/opennpu-a1/
adb push models/yolo.weights /tmp/opennpu-a1/
```

## Qwen 的原始权重与输入

请在独立模型转换环境按[Qwen 准备步骤](../qwen.md)安装 gguf、tokenizers 等依赖并获取指定的 Q8_0 GGUF 和 tokenizer.json，分别保存为 models/qwen.gguf 和 models/tokenizer.json。预留数 GB 磁盘和内存。下面的输出文件使用新路径。提示词是十进制编号，所以将结果保存为 ASCII。

```powershell
python tools/qwen.py pack models/qwen.gguf models/qwen.bin
python tools/qwen.py prompt models/tokenizer.json "中国的首都是哪里？" --chat | Set-Content -Encoding ascii models/zh.txt
python tools/qwen.py prompt models/tokenizer.json "What is the capital of France?" --chat | Set-Content -Encoding ascii models/prompt.txt
adb push models/zh.txt /opt/opennpu-23/
adb push models/prompt.txt /opt/opennpu-23/
adb push models/qwen.bin /tmp/opennpu-a1/
```

只想运行四位模型可以跳过最后一行的大文件传输。[09-02](09/02.md) 给出中文输入的实际编号。

## 四位模型与板端分词

先在电脑得到上节的 qwen.bin。打包器针对这份固定布局，换模型需要重新确认形状。完成后到 [16-01](16/01.md) 比较字节数，再到 [30-01](30/01.md) 检查分词。如果只上传了四位模型，可用 `adb shell 'wc -c /opt/opennpu-31/q4.bin'` 单独检查。

```powershell
python tools/q4.py models/qwen.bin models/q4.bin
python tools/bpe.py models/tokenizer.json models/qwen.bpe
adb push models/q4.bin /opt/opennpu-31/
adb push models/qwen.bpe /opt/opennpu-31/
adb shell 'ls /opt/opennpu-31/conversation.txt'
```

## YOLOv8n 与 YOLO11n

完成上面的三张照片准备。另建独立环境，按[检测模型导出](../yolo29.md)第 2 节安装依赖和取得两个指定权重，执行导出及两条 `python -m opennpu.compile`。检查 models 目录已经有以下四个文件，再逐个发送。这里的输入是 FP32，不能混用第八阶段的 .rgb。

```powershell
adb push models/yolov8n.a1.onnx /opt/opennpu-31/
adb push models/yolo11n.a1.onnx /opt/opennpu-31/
adb push models/bus.320.f32 /opt/opennpu-31/
adb push models/dog.320.f32 /opt/opennpu-31/
adb shell 'wc -c /opt/opennpu-31/*.320.f32'
```

每个输入应有 320×320×3×4=1228800 字节。接下来运行 [29-01](29/01.md)。记录中的历史三图对照还包括 zidane.320.f32。
