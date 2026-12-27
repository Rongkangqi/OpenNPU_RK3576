# 第二十阶段 · 在 RK3576 上导入 ONNX

[导入器](../python/opennpu/onnx_import.py) · [命令行](../python/opennpu/onnx_cli.py) · [板端执行器](../src/runner.c) · [真机对照](../tests/onnx-board.log)

**后续课程**　[第二十三阶段](standalone.md)已提供直接解析 .onnx 的 ARM64 程序，可在支持的算子范围内脱离电脑执行。本页说明第二十阶段的主机工具。

## 1. 怎么选执行方式

| 用法 | 适合的模型 | 主机工作 | 板端工作 |
|---|---|---|---|
| compile_onnx | 一个静态二维 FP32 输入和输出的矩阵图 | 校验和编译一次，生成 .a1g | 独立执行整个图，NPU 做矩阵运算，板端 CPU 做逐元素算子 |
| OnnxSession | 有 Conv2D、分组卷积、动态批次、多输入输出或广播矩阵乘的模型 | 运行 ONNX ReferenceEvaluator，整理卷积窗口，执行普通算子 | 对 Conv、MatMul、Gemm 的矩阵部分执行 FP16、INT8 或 W4A16 计算 |

第二种方式使用真实 ONNX 文件，允许图中的普通算子留在主机。运行过程仍依赖主机，适合验证模型和研究算子。常见的大型视觉模型可能产生很多次传输。现有 YOLOv3-tiny 和 Qwen 的高性能演示使用专有布局的开源 C 实现。不能把它们的速度套用到混合模式。

## 2. 十分钟完成一个实验

主机实测 Python 3.9.13，独立依赖目录中使用 NumPy 1.26.4、ONNX 1.17.0、ONNX Runtime 1.19.2。建议使用虚拟环境。ONNX Runtime 仅在对照测试中用作独立的 CPU 参考。

```sh
python -m pip install "./python[onnx]" "onnxruntime==1.19.2" "numpy==1.26.4"
python tests/onnx-board.py --out examples-onnx
```

测试工具用固定随机种子生成 5 份 .onnx 和同名 .npz。digits 来自[仓库中训练好的七段数字 CNN](../src/models.h)，其余是针对算子语义构造的网络。第一次命令不需要板卡。可以用 Netron 打开生成的文件观察节点、形状和常量。

按[驱动手册](kernel-lab.md)构建 Linux 6.1.75 模块和应用，在 RKNPU 禁用、模块尚未加载的干净启动状态用 `python tools/deploy.py --open` 部署。进入输出目录执行一次 `insmod ./opennpu_rk3576.ko` 和 `./a1-open probe`。不要在线解绑原厂驱动。下文使用本次测试目录，新部署请替换 --runner 的路径。

```sh
python tests/onnx-board.py --adb --runner /tmp/opennpu-a1/a1-graph
a1-onnx examples-onnx/digits.onnx --backend int4 --adb --input examples-onnx/digits.npz --output predictions.npz
python -c "import numpy as np; print(np.load('predictions.npz')['out'].argmax(1))"
```

CLI 默认的 ADB 程序路径是 /tmp/opennpu-a1/a1-graph，支持 --runner 和 --serial。未指定 --adb 时调用本机程序，适用于装有 Python 环境的 ARM64 板。输出文件需使用新路径。NPZ 中的键与 ONNX 的输入名逐个对应，数据类型和静态维须一致。程序不会在设备调用失败后静默改为纯 CPU 推理。

## 3. 独立编译一份可以离开电脑运行的模型

```sh
a1-onnx examples-onnx/mlp.onnx --backend int8 --compile mlp.a1g
python -c "import numpy as np; np.load('examples-onnx/mlp.npz')['x'].astype('<f4').tofile('x.f32')"
adb push mlp.a1g x.f32 /tmp/opennpu-a1/
adb shell "cd /tmp/opennpu-a1 && ./a1-graph mlp.a1g x.f32 > result.a1out"
adb pull /tmp/opennpu-a1/result.a1out .
```

在主机用以下代码读取标记、行列数和结果。结果文件包含 16 字节头。请在板端重定向或使用 Python API 传输二进制，避免终端把换行写进浮点流。

```python
import struct
import numpy as np
from pathlib import Path

data = Path("result.a1out").read_bytes()
magic, rows, cols = struct.unpack_from("<8sII", data)
assert magic == b"A1OUT001" and len(data) == 16 + 4*rows*cols
p = np.frombuffer(data, "<f4", offset=16).reshape(rows, cols)
print(p.shape, p.sum(1))
```

静态前端依次处理 Constant、Identity、Add、Mul、Relu、MatMul、Gemm 和末轴 Softmax。Gemm 对应 alpha×A×B + beta×C。若 B 是常量且 transB=1，编译期完成转置。alpha 和 beta 被转换为乘法，再交由[第十八阶段优化器](compiler.md)处理。每维不超过 2048，FP16 常量计划要求 M×向上补齐到 32 的 K 不超过 131072。动态维、transA 以及不支持的节点会报错。

## 4. 混合执行时怎样拆一层卷积

```python
import numpy as np
from opennpu.onnx_import import OnnxSession

model = OnnxSession("examples-onnx/cnn.onnx", "int8", adb=True)
with np.load("examples-onnx/cnn.npz", allow_pickle=False) as inputs:
    result = model.run(dict(inputs))
print(model.host_ops, model.stats)
print(result["out"].shape)
```

1. 读取标准域 opset ≥13 的自包含 ONNX 文件，用 checker 校验。示例网络用 opset 17、IR 9。按符号维约束检查动态输入，禁止同一符号在不同输入中取冲突值。
2. NCHW 特征图按 pads、strides、dilations 和 group 建立滑动窗口视图。每组的 K 等于组内输入通道数乘核高乘核宽，N 为组内输出通道数。每个输出像素是一行。
3. 合并批次，按最多 2048 个窗口提取矩阵，避免一次物化整张大图的 im2col。对长 K 分段计算部分和，对宽 N 分段拼接。FP16 进一步检查 CBUF 预算。
4. 每块用 Graph 构造 .a1g，经 ADB 或本地调用 a1-graph。第十九阶段的文件格式仍然适用。通用 INT8 和 INT4 在板上按块动态量化。显式 QLinearConv、QLinearMatMul 等预量化 ONNX 算子没有对应的专用 NPU 降级规则。
5. 把卷积结果还原到 NCHW。主机完成偏置、池化等其余运算。MatMul 支持向量、广播批次和多输入。按原模型的输出名返回字典。stats 中 board_calls 是程序调用次数，一次调用可能包含多笔硬件任务。

混合执行只接管支持的浮点 Conv2D、MatMul 和 Gemm。其余算子受本机 ONNX 参考实现限制。未覆盖所有控制流、外部权重文件、厂商私有域、3D 卷积或任意量化图。仅使用可信模型。没有实际 NPU 计算的图会被拒绝。

## 5. 怎样判断模型是不是在板上计算

先执行 `./a1-open probe` 记下 completed 的两个数字，确保没有其他程序同时使用 NPU。运行一轮模型后再次查询。检查 poisoned=0，比较两个计数的增量。OnnxSession 的 host_ops 会列出保留在主机的普通节点，stats 记录实际调用次数。小矩阵或尾块只产生一核增量属于正常情况。完整试验可以这样记录，在主机的同一终端按顺序执行。

```sh
adb shell "cd /tmp/opennpu-a1 && sha256sum a1-graph opennpu_rk3576.ko && ./a1-open probe" > local-onnx.log
python tests/onnx-board.py --adb >> local-onnx.log
adb shell "cd /tmp/opennpu-a1 && ./a1-open probe" >> local-onnx.log
```

对于 digits，一批 100 张输入的卷积有 100×6×6 = 3600 个窗口。按 2048 个窗口一批，需要两次卷积矩阵调用，后面 Gemm 再调用一次。逐张跑卷积再合并执行 Gemm 则是 101 次。减少的是进程启动和主机传输次数，硬件仍需按 SRAM 容量继续拆分。

常见问题可以按以下顺序排查。

| 现象 | 先检查 |
|---|---|
| standalone 编译提示不支持 Conv 或动态维 | 改用带 --input 和 --output 的混合方式 |
| 找不到 a1-graph | 新部署会使用随机目录，把 --runner 设置为实际绝对路径 |
| quant submit 失败 | 核对驱动版本、程序哈希和 probe 状态，旧模块没有配对 ioctl |
| 分类正确但 logits 偏差明显 | 用同一批样本比较 FP16、INT8 和 INT4 的误差，检查最大值是否被少数异常点主导 |

## 6. 怎样看误差

下表为相对 L2 误差，分子是板测结果与 ONNX Runtime CPU 结果之差的二范数，分母为参考结果的二范数。多输出共同计算分子和分母。

| 模型 | 验证重点 | FP16 | INT8 | INT4 |
|---|---|---:|---:|---:|
| digits | 100 张合成数字，Conv、Relu、Flatten、Gemm | 0.000204 | 0.004830 | 0.055258 |
| mlp | 独立编译，转置、缩放、广播、Softmax | 0.000242 | 0.008080 | 0.115137 |
| cnn | 动态批次、分组和空洞卷积、池化 | 0 | 0.003379 | <0.000001 |
| batch | 双输入、广播、双输出 | 0 | 0 | <0.000001 |
| wide | K=2112，跨块累加 | 0 | 0 | <0.000001 |

每个模型分别测试三种精度。15 组执行期间核心 0 和核心 1 分别完成 1961 和 1949 笔任务。100 个带噪声的合成数字，三种精度均为 100/100。后面三个模型特意使用容易表示的离散权重，接近零的误差只说明布局及广播符合预期。mlp 的 W4 误差约 11.5%，实际模型选精度时需要使用自己的验证集。
