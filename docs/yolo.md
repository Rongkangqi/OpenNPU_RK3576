# 第八阶段 · 用真实照片跑 YOLOv3-tiny

> 本课保留原系统实验及数据准备步骤。使用独立驱动时，请接着阅读[第十三阶段的 DMA 映射与双核推理](fast.md)。

[板端 C 实现](../src/yolo.c) · [主机 FP32 对照](../tools/yolo.py) · [板测记录](../tests/yolo.log) · [对照结果](../tests/yolo-reference.txt)

这个例子从一张 JPEG 开始，输出类别、分数和检测框。使用 [Darknet 原作者发布的权重](https://pjreddie.com/darknet/yolo/) 和 [固定网络结构](https://github.com/pjreddie/darknet/blob/master/cfg/yolov3-tiny.cfg)，不使用 RKNN 转换器。图片和权重需另行下载，各自的权利与仓库代码分开。

## 复现

在电脑的独立工作目录执行。Windows 将 curl 换成 curl.exe。以下脚本以仓库根目录为当前目录，复现版本为 Python 3.9、Pillow 9.5、NumPy 1.24.3、PyTorch CPU 2.0.1。

```sh
curl -fL https://data.pjreddie.com/files/yolov3-tiny.weights -o yolo.weights
curl -fL https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg -o dog.jpg
python -m pip install Pillow==9.5.0 numpy==1.24.3 torch==2.0.1
python tools/yolo.py dog.jpg
```

用 README 的方法编译 a1。板上先用 mktemp -d 建立空目录，把 a1、yolo.weights、dog.rgb 放在一起。大文件建议用 adb push 或 U 盘传输。进入该目录后运行

```sh
chmod +x a1
(sha256sum yolo.weights dog.rgb && ./a1 yolo yolo.weights dog.rgb) > run.log 2>&1
cat run.log
```

把 run.log 取回电脑，用下列命令核对自己的结果。若想核对仓库中的实测，改用 tests/yolo.log。脚本先检查输入哈希，再按同类别最大交并比一一匹配，要求数量相同、分数差不超过 0.02、IoU 不低于 0.95。

```sh
python tools/yolo.py dog.jpg yolo.weights --log run.log
```

权重 SHA-256 为 `dccea06f59b781ec1234ddf8d1e94b9519a97f4245748a7d4db75d5b7080a42c`。原图为 `5a9522051c3cec2bbd2f6323fccba32e8fbf3ddcc2b3e2fd46b04c720bc6f866`。换图时可自行传入另一个 JPEG 文件名，将生成同名 .rgb 文件。只加载可信来源的固定格式权重。

## 跟踪一个特征点

1. 主机把原图直接双线性缩放成 416×416 的 RGB 字节流，不加黑边。板端除以 255，按 HWC 存储。返回的坐标依次是归一化的左、上、右、下，横坐标乘原宽，纵坐标乘原高即可还原。
2. 例如第一层，每个像素附近 3×3×3 的窗口展开成一行 27 个数，越界补 0。权重从 Darknet 的输出通道、输入通道、高、宽布局转为 27×16，一次点积得到一个输出通道。NPU 实际按 K=32、N=64 对齐，CPU 去掉填充。空间位置按行分块，输入通道多时 K 每段最多 768，CPU 累加各段 FP32 结果。
3. 13 层卷积全部经 [缓存计划](../src/plan.c) 发送到核心 0，计算用 FP16 输入、FP32 输出。这里 CPU 做窗口展开、BN、Leaky ReLU、池化、上采样、拼接与后处理。第六阶段的原生 INT8 算子另有形状和精度限制，没有接到这个模型。
4. 13×13 和 26×26 两个检测头各有三个锚框。每个锚框 85 个数，包含四个框参数、一个目标分数和 80 个类别分数。中心用 sigmoid 加网格坐标，宽高用指数乘锚框尺寸。每个候选只取最高分类别，两个 sigmoid 概率相乘，小于 0.25 丢弃。按分数从高到低，仅抑制同类 IoU 大于 0.45 的框。

## 如何解释实测

按 [COCO 类别顺序](https://github.com/pjreddie/darknet/blob/master/data/coco.names) 从 0 开始编号。下表的 IoU 衡量两份程序给出的框有多接近。

| 类别 | 板上分数 | 主机 FP32 分数 | 框 IoU |
|---|---:|---:|---:|
| 16 狗 | 0.781036 | 0.781231 | 0.999662 |
| 7 卡车 | 0.647936 | 0.649345 | 0.999477 |
| 2 汽车 | 0.645576 | 0.644589 | 0.999587 |
| 1 自行车 | 0.286428 | 0.286367 | 0.999723 |

卡车和汽车的框落在同一辆车附近，类别不同所以都会留下。四个候选不能理解为四个独立物体。此次核心 0 的共享中断计数增加 300，与程序统计的 300 次提交相符。板端一次记录为 1472.54 ms，含读取卷积权重、设立计划和后处理，不含 JPEG 预处理与传输。这里只测了一张图片的数值一致性，不能推出数据集精度、实时帧率或加速比。
