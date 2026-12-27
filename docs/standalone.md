# 第二十三阶段 · 在 DshanPi A1 上直接运行 ONNX

[模型读取](../src/onnx.c) · [Protobuf 字段](../src/onnx_wire.h) · [算子实现](../src/onnx_ops.h) · [串口演示](../tests/board-serial.log) · [完整日志](../tests/standalone.log)

后续版本加入[计算图编译与复用](compile26.md)、[归一化实验](norm27.md)和[检测图算子](yolo29.md)。复现本课未融合计划时设置 A1_RAW=1，当前构建的对照见[新日志](../tests/standalone31.log)。

## 1. 先看一遍完整推理

本课运行的是板上 ARM64 程序 `./a1-onnx`。模型、输入、计算图和所有中间数据都在开发板。使用电脑的时机是编译、复制文件、查看串口和事后复核。执行期间没有网络请求、ADB 子进程、主机计算或 Python 依赖。板端 CPU 负责读图、排布数据和一部分算子，矩阵与满足条件的空间算子提交到 `/dev/opennpu0`。

在本次实测的板上，实验目录是 `/opt/opennpu-23`。若是新部署，请改成自己的目录。使用 COM8 终端，1500000 波特、8N1、无流控。驱动已经加载时执行以下命令。

```sh
cd /opt/opennpu-23
./a1-open probe
sh digits-run.sh int8
```

`TOP1` 后会打印 100 个分类结果，预期为 0 到 9 重复 10 次。脚本用 mktemp 创建临时目录，结束时删除这次的临时输出。可以再把 int8 改成 fp16 或 int4。要保留所有浮点结果，直接调用程序，并给一个尚不存在的输出目录。

```sh
A1_TOP1=1 ./a1-onnx int8 digits.onnx result-01 digits.0.f32
wc -c result-01/0.f32
```

预期输出形状为 100×10，共 4000 字节。每行表示一张图的十个类别分数。TOP1 按行取最大值下标。这里的原始输出是 logits，不能把它们直接当作概率。

实验文件放在 eMMC 普通目录中，系统没有新增自启动项。重启后先确认仍在运行本项目禁用 RKNPU 的 Linux 6.1.75，参考[驱动手册](kernel-lab.md)检查硬件归属。只有在模块尚未加载、硬件空闲且内核构建匹配时才执行一次 `insmod ./opennpu_rk3576.ko`。不要在线解绑原厂驱动。更换系统后应针对目标内核重编模块。

## 2. 从干净仓库部署

在 Linux 交叉编译环境运行 `make open`。Windows 可运行 `./build.ps1 -Zig 路径/zig.exe`，本次使用 Zig 0.13.0。内核模块需按[实验手册](kernel-lab.md)单独构建并放入 bin。若使用打包好的同版应用和模块，可以跳过构建。

```sh
python tools/deploy.py --open
```

部署器在未加载 NPU 驱动的匹配系统上新建临时目录，校验 SHA256，打印板端命令。部署包含[小模型](../examples/digits.onnx)、[测试输入](../examples/digits.0.f32)和[演示脚本](../examples/digits-run.sh)。程序源码为 MIT，数字模型由[本仓库的七段数字权重](../src/models.h)导出。模型和输入的生成过程在 [digits()](../tests/onnx-board.py)。临时部署断电后会消失，想保留时可把同一套文件放到 eMMC 的专用目录。不要覆盖已有文件。

主机 Python 包也提供一个同名命令。板上使用带 `./` 的 ARM64 文件。两者的参数和实现不同。

| 入口 | 执行方式 | 适用范围 |
|---|---|---|
| 板上 `./a1-onnx` | 本机解析原始 ONNX，直接调用算子 | 本文支持的模型，运行时可以离开电脑 |
| 主机 `a1-onnx --compile` 与板上 `./a1-graph` | 预编译 .a1g 文件 | 静态二维图，详见[第二十阶段](onnx.md) |
| 主机 `OnnxSession` | Python 参考执行器配合板端矩阵程序 | 研究更广的 ONNX 普通算子，保留主机参与 |
| 板上 `./a1-open` | YOLO 和 Qwen 的专用 C 路径 | 已转换的权重及输入，独立测速见[第二十五阶段](speed.md) |

## 3. 模型从磁盘到 NPU 的过程

程序接口为 `./a1-onnx 精度 模型.onnx 新输出目录 输入0.f32 [输入1.f32 ...]`。输入按 GraphProto.input 顺序排列，输出按 GraphProto.output 顺序写入 0.f32、1.f32 等。所有 I/O 是小端连续 FP32，没有文件头。图像使用模型声明的布局和归一化规则，程序不负责 JPEG 解码、分词或图像归一化。

1. read_file 在读取前检查文件大小。ONNX 的 ModelProto 中字段 7 是 graph，字段 8 是 opset_import。读取器按 varint 解码字段号和 wire type，检查长度再推进游标。字段顺序可以改变。字段编号来自构建测试所用 ONNX 1.17.0 的 schema。
2. GraphProto 的字段 5 保存 initializer。TensorProto 的 dims、data_type 和 raw_data 决定权重形状、元素类型和字节排列。读取器也支持 float_data。INT64 数据仅作为短整型形状向量供 Reshape 使用。权重文件需自包含。
3. signature 检查模型的输入维度。以 [N,1,8,8] 为例，25600 字节对应 6400 个浮点数，故 N=100。每个输入允许一个未知维。重复出现的符号维必须一致。若长度不能整除其余维的乘积则拒绝执行。
4. 第一次遍历按拓扑顺序注册张量名，为每条输入引用加一。图输出额外保留一次引用。第二次遍历执行节点，释放最后一次使用的输入。分支网络中的跳连张量直到最后一个消费者完成才释放。
5. multiply 对大 M 和 K 按 2048 分块。内层根据 CBUF 及硬件布局继续拆分。K 分块的部分和由板端 FP32 累加，输入量化尺度按块独立计算。大 N 超过 2048 目前会被拒绝。节点日志里的 calls 统计调用次数，实际硬件任务以完成计数和中断为准。
6. 所有图输出通过有限值与形状检查后才新建目录，使用数字文件名写出结果。程序不会将模型的张量名用作文件路径。

观察 [INT8 串口记录](../tests/board-serial.log)。100 张 8×8 图经 3×3 有效卷积得到 3600 个窗口，4 个输出通道，一共 14400 个数。两次矩阵调用处理卷积，板端 CPU 负责 Relu 与 Flatten，最后一次 Gemm 输出分类结果。probe 中两核各增加 5 笔，说明 3 次上层调用拆成了 10 笔硬件任务。peak_tensor_bytes=195800 只统计程序跟踪的浮点张量和部分临时区，未统计原始模型、DMA 映射、空间算子缓冲和进程开销。

## 4. 支持范围

| 类别 | 已支持 | 边界 |
|---|---|---|
| 模型 | 标准域，IR 7–10，opset 13–21 | 这只是解析入口限制。板测为 IR 9、opset 17，未覆盖各版全部语义 |
| 张量 | FP32 输入、输出和权重，0 至 4 维 | 维度为正，每张量至多 2²⁴ 个元素，模型文件上限 256 MiB |
| 矩阵 | Gemm、MatMul | Gemm 支持转置、alpha、beta 和偏置，MatMul 支持 2 至 4 维批广播 |
| 空间 | Conv、MaxPool、AveragePool、GlobalAveragePool | NCHW 二维，卷积支持分组、空洞、步幅及非对称补边，池化不支持非零补边和 ceil_mode |
| 逐元素 | Add、Sub、Mul、Relu、Sigmoid、Softmax | Softmax 仅支持末轴，其余路径见[算子课](native.md) |
| 图整理 | Identity、Constant、Transpose、Flatten、Reshape | 单个节点一个输出，整个图最多 32 个输出，Reshape 支持 0 和单个 −1 |
| 资源 | 最多 512 个节点、1024 个命名张量 | 超限、外部权重、自定义域、控制流、无 NPU 计算、未知算子将报错 |

精度参数控制计算路径。INT4 对应 W4A16，INT8 采用 W8A8 或有条件的空间运算。文件本身仍是 FP32 模型。尚不支持任意 Q/DQ 图、QLinearConv、字符串输入或完整的 ONNX 规范。当前程序是教学执行器，只用于可信模型，未实现完整 Protobuf 和 ONNX 一致性校验。建议事先在主机执行 `onnx.checker.check_model`。

## 5. 独立复现实验

主机只需在准备样例和进行数值对照时安装依赖。以下使用 Python 3.9、NumPy 1.26.4、ONNX 1.17.0、ONNX Runtime 1.19.2。普通推理不需要下面的对照环境。

```sh
python -m pip install numpy==1.26.4 onnx==1.17.0 onnxruntime==1.19.2
python tests/standalone.py prepare standalone
adb push standalone tests/standalone-run.sh /tmp/opennpu-a1/
```

在装有程序及驱动的板端目录下运行。目录名按实际部署替换，第二个参数必须是新目录。串口可直接触发整批测试。测试脚本不回调电脑。

```sh
sh standalone-run.sh standalone trial-01 > trial-01.log 2>&1
tail -1 trial-01.log
```

在电脑上事后取回并对照。compare 使用生成器重建输入，需保持相同的文件版本和随机种子。

```sh
adb pull /tmp/opennpu-a1/trial-01 .
python tests/standalone.py compare trial-01
python tests/board-check.py
```

最后一条仅检查仓库的归档，使用 Python 标准库。新板引导和板测请按前几步执行。归档的 [21 组数值结果](../tests/standalone-compare.log)使用相对 L2 误差，比较所有输出拼接后的向量。FP16、INT8 和 INT4 阈值依次为 0.002、0.035 和 0.20，仅用于这些小模型的回归。

| 模型 | 主要覆盖点 | FP16 | INT8 | INT4 |
|---|---|---:|---:|---:|
| digits | 训练过的合成七段数字分类 | 0.000204 | 0.004830 | 0.055258 |
| mlp | 两层投影及 Softmax | 0.000242 | 0.008080 | 0.115137 |
| cnn | 分组卷积、空洞核、多种池化 | 0 | 0.004091 | <0.000001 |
| batch | 双输入、双输出、广播 | <0.000001 | <0.000001 | <0.000001 |
| wide | K=2112，分块求和 | 0 | 0 | <0.000001 |
| residual | 7 个中间与最终输出 | 0 | 0.000115 | 0.053618 |
| layout | 转置、形状常量、重排 | <0.000001 | <0.000001 | <0.000001 |

42 个输出文件全部通过。核心 0、1 分别完成 2550、2536 笔。额外检查了截断模型、错误长度编码、输入字节数错误、未支持算子和缺少输入文件，五项均以返回码 2 拒绝。数字分类三种精度均为 100/100，这组样本不代表手写数字或真实场景识别率。
