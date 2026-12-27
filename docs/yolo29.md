# 第二十九阶段 · YOLOv8n 与 YOLO11n 在 RK3576 上检测

[导出和预处理](../tools/heads.py) · [形状编译](../python/opennpu/compile.py) · [板上解码](../src/detect.h) · [板测](../tests/heads31.log) · [CPU 对照](../tests/heads-compare.log)

## 1. 板上直接操作

本次已部署两种 nano 检测模型、三张公开测试图对应的输入张量。板上无需 Python。示例输出目录必须是新目录。

```sh
cd /opt/opennpu-31
A1_DETECT=1 ./a1-onnx fp16 yolov8n.a1.onnx /tmp/v8-bus bus.320.f32
A1_DETECT=1 ./a1-onnx fp16 yolo11n.a1.onnx /tmp/y11-dog dog.320.f32
```

每个 DETECT 依次输出 COCO 类别编号、置信度、左上坐标和右下坐标，单位为补边后 320×320 画布上的像素。0 代表人，5 代表公交车，16 代表狗。程序还将三个检测头写入 0.f32、1.f32、2.f32。对非本课检测头的模型请不要开启 A1_DETECT。

本阶段验证范围是 YOLOv8n、YOLO11n 的 COCO 检测任务，batch=1，固定 320×320，FP16。通用检测器未接入相机实时循环，未验证分割、姿态、跟踪或其他尺寸。原来的 INT8 YOLOv3-tiny 路径仍保留。

## 2. 主机如何重建模型

采用 [Ultralytics 官方 v8.3.0 权重](https://github.com/ultralytics/assets/releases/tag/v8.3.0)，模型及相关软件请按各自许可使用。仓库不分发第三方权重。只加载可信检查点，导出脚本在加载前先校验固定哈希。详见[官方导出说明](https://docs.ultralytics.com/modes/export/)。本课用一个小包装器返回未解码的三个输出，避免模型内置解码和板端重复执行。

下面从项目根目录运行，假设已创建 models 目录。主机参考环境为 Python 3.9、PyTorch 2.0.1 CPU、torchvision 0.15.2、Ultralytics 8.3.40、ONNX 1.17.0、ONNX Runtime 1.19.2 和 NumPy 1.26.4。建议单独的虚拟环境。图片来源见[公开人物照片](video.md)和[狗图与检测](yolo.md)。

```sh
python -m pip install "./python[compiler]" numpy==1.26.4 torch==2.0.1 torchvision==0.15.2 ultralytics==8.3.40 ultralytics-thop==2.0.12 onnxruntime==1.19.2
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt -o models/yolov8n.pt
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o models/yolo11n.pt
python tools/heads.py --export models models/bus.jpg models/dog.jpg models/zidane.jpg
python -m opennpu.compile models/yolov8n.onnx models/yolov8n.a1.onnx
python -m opennpu.compile models/yolo11n.onnx models/yolo11n.a1.onnx
```

程序将图像转 RGB，保持宽高比，长边缩放到 320，空白位置填 114。按 NCHW 组织、除以 255，写出小端 FP32。自己的图片可用 `python tools/heads.py photo.jpg`。只需将编译后的 .a1.onnx 和 .320.f32 文件复制到板上。若要在原图画框，先扣去左右或上下补边，再除以各自实际缩放率，最后裁剪到原图边界。导出和图像转换需要电脑，之后的模型执行和检测后处理都在板上。

## 3. 理解检测头和 DFL

单张图片输出 [1,144,40,40]、[1,144,20,20]、[1,144,10,10]，步幅分别为 8、16、32，总计 2100 个候选位置。144 个通道中，前 64 个是四个方向各 16 个距离分箱，后 80 个是类别分数。这里没有额外的 objectness 通道。

1. 每个位置取最高类别 logit，再做 Sigmoid。低于 0.25 的候选被过滤。
2. 对左、上、右、下各自的 16 个分箱做减最大值的 Softmax。距离 d 为各分箱编号与对应概率的加权和。
3. 网格 (x,y) 的中心在 (x+0.5,y+0.5)。左上角减距离，右下角加距离，再乘步幅。
4. 候选按置信度排序，同类别执行阈值 0.45 的 NMS，最多保留 300 个框。重叠的不同类别可能同时保留。

卷积和注意力矩阵经 NPU 完成。板端 CPU 执行布局转换、池化的部分路径、DFL 和 NMS。编译后模型的分组优化见[第二十六阶段](compile26.md)。

## 4. 真机和参考结果

| 图片 | YOLOv8n 框数 | 与 CPU 的最低 IoU | YOLO11n 框数 | 与 CPU 的最低 IoU |
|---|---:|---:|---:|---:|
| bus | 5 | 0.999715 | 5 | 0.999389 |
| dog | 3 | 0.999610 | 4 | 0.999603 |
| zidane | 2 | 0.999760 | 3 | 0.998552 |

公交车图上两个模型均输出 4 个人和 1 辆公交车。IoU 比较同一模型在 NPU 和 ONNX Runtime CPU 两条路径上的几何一致性。它不是对人工标注的评测，不能当作 mAP。两种模型的所有三张图片与未优化 ONNX 相比，检测头相对 L2 误差均小于 0.00044。

在板端执行 `sh heads-run.sh heads-out > heads31.log 2>&1`。主机取回 heads-out 和日志后，运行 `python tests/heads-compare.py models heads-out --log heads31.log`。脚本对每个原始输出文件检查 SHA256，用 CPU 执行未经形状编译的 ONNX，独立解码、同类一对一匹配，检查置信度和几何误差。公交车图还会额外关闭融合与复用，合计 8 次推理。
