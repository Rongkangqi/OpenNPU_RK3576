# 第十八、十九阶段 · 自己编译计算图并用 Python 调用 RK3576

[Python 编译器](../python/opennpu/__init__.py) · [板端执行程序](../src/runner.c) · [C 图引擎](../src/graph.c) · [实测对照](../tests/python-api.log)

## 一、从一个小网络开始

编译器接收本项目 Python API 描述的静态二维计算图，输出 A1GRAPH1 模型文件。当前支持一个输入、一个输出、最多 128 个节点，每维为 1 至 2048。常量总量上限 64 MiB。模型中没有可执行本机代码。板端由 C 引擎校验形状并调用算子，内核最终生成寄存器命令。第二十阶段在此基础上加入了 [ONNX 导入器](onnx.md)。尚不支持直接导入 PyTorch 和任意 GGUF，YOLO 和 Qwen 仍使用专用 C 实现。

主机需要 Python 3.9+、NumPy 和 ADB。按[部署说明](video.md)把 a1-graph 等程序传到开发板。板上使用同版本独立模块，运行 C 程序即可，不要求板上安装 Python。

```sh
python -m pip install ./python
python tests/python-api.py
python tests/python-api.py --adb --runner /tmp/opennpu-a1/a1-graph
```

第二条只检查编译，第三条实际执行。部署工具使用随机目录，请把 --runner 改为板上程序的绝对路径。多板时加 --serial。若在配有 Python、NumPy 的 ARM64 Linux 板上本地运行，可使用 `--runner ./a1-graph` 而省略 --adb。

```python
import numpy as np
from opennpu import Graph

x = np.eye(4, dtype=np.float32)
g = Graph(x.shape)
w = g.constant(np.eye(4, dtype=np.float32))
bias = g.constant([[0.0, 0.25, 0.0, 0.0]])
y = g.mm(g.input, w, backend="fp16", core=0)
z = g.unary("relu", g.binary("add", y, bias))
program = g.compile(g.unary("softmax", z))
print(program.ops, program.stats)
program.save("demo.a1g")
out = program.run(x, adb=True, runner="/tmp/opennpu-a1/a1-graph")
print(out, out.sum(axis=1))
```

每行的概率和应接近 1。run 会创建临时目录并传入模型和输入，再通过 adb exec-out 回收二进制输出，最后移除本次创建的文件。每次调用都有传输和启动开销。只想长时间重复执行同一图时，可用 [C API](graph.md) 在进程内持有 A1Graph。只加载自己信任的模型。

## 二、哪些算子运行在 NPU

| Python 方法 | 作用与限制 |
|---|---|
| Graph((m,k)) | 输入句柄为 0，形状固定 |
| constant(value) | 复制有限的二维 FP32 数据，保存常量字节 |
| mm(a,b,backend,core) | 支持 cpu、fp16、int8、int4。默认 fp16。权重为常量时 FP16 建立指定核心的常驻计划，要求 M×补齐后的 K 不超过 131072 |
| binary(op,a,b) | add、mul，支持二维广播，在 CPU 执行 |
| unary(op,x) | relu、silu、rmsnorm、softmax，沿最后一维计算，在 CPU 执行 |
| compile(output,optimize=True) | 返回带二进制数据、算子表和优化统计的 Program |
| run(value,adb=True) | 返回 NumPy 二维数组。默认 adb=False，表示本机执行 |

图中的 int8、int4 使用通用 a1_qmm，权重由 FP32 常量现场量化。这里只对 FP16 常量矩阵开放核心 1。第十五阶段专用的 YOLO INT8 和第十六阶段的分组 INT4 具备各自的打包格式。通用 softmax 与第十七阶段融合在 GQA 内的分母归约也有区别。

## 三、读懂图优化

打开 [python-api.py](../tests/python-api.py)。原图含两份相同的 64×64 权重、相同投影、常量偏置相加以及一个没接到输出的 SiLU。节点按创建顺序排列，算子只能引用之前的结果。

1. **常量折叠**。纯常量 add、mul、relu 在编译时按 FP32 执行。保留矩阵后端的量化和舍入语义。
2. **公共子表达式消除**。用算子类型、输入编号、形状、精度、核心及常量字节一起比较。重复投影只提交一次，后续节点共享结果。
3. **融合**。识别 ReLU(Add(a,b))，生成 ADD_RELU。C 执行端在一次行列循环内处理广播、加法和激活。若其他节点还要原始 Add，依赖关系会让它继续保留。
4. **消除无用节点**。从输出向前标记所有依赖，保留输入，按拓扑顺序重编号。优化后只剩 input、const、const、mm、add、add_relu、softmax。

真机对照从 13 个节点降到 7 个。关闭和开启优化各运行一次，两组 256 个结果逐元素相同，与 NumPy 最大绝对误差 0.00000001。另一组矩阵分别走 CPU、FP16、INT8、INT4，使用可控范围的权重和对应量化参考，各对拍 256 项。整组测试核心 0、1 分别完成 9、3 笔任务。额外测试截断文件、多余字节、节点数越界和错误标记，均被拒绝。

## 四、手工查看二进制模型

| 顺序 | 长度 | 内容 |
|---|---:|---|
| 文件开头 | 8 字节 | ASCII A1GRAPH1 |
| 节点数 | 4 字节 | 小端无符号整数 |
| 每个节点 | 28 字节 | kind、lhs、rhs、backend、core、rows、cols 七个小端整数 |
| 常量节点额外内容 | rows×cols×4 字节 | 紧跟节点头的行主序 FP32 权重 |

仅 input 和 const 写入行列，其他节点由 C 引擎推导。算子编号按 OPS 和 A1Kind 对应。输入文件只放小端 FP32 数据，输出为 A1OUT001、两个 32 位行列值和连续 FP32 数据。主机校验标记、维度、字节长度和数值有限性。

## 五、复核第十四至十九阶段

使用仓库自带日志时，第一组命令不需要硬件或模型。加 --bin bin 可以再核对实测时的二进制哈希，重新编译的产物可能因路径和工具链而不同。

```sh
python tests/extended-check.py
python tests/open-check.py tests/extended-legacy.log
python tests/pair-check.py tests/extended-pair.log
python tests/fast-check.py tests/extended-fast.log --dma tests/extended-dma.log
```

要另跑一次，在板上实验目录执行 `sh extended-run.sh > extended.log 2>&1`。若要实测摄像头且确认节点号，在脚本名后追加 /dev/video11。不要同时运行其他使用 NPU 的进程。拉回主机后运行 `python tests/extended-check.py extended.log --bin bin`。该脚本按本课固定输入核对量化结果和中断计数。公开照片和 Python API 另按本课第一节、[摄像头课](video.md)的步骤运行。自备提示词或不同量化参数需要重建参考。
