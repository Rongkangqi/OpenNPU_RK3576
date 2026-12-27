# 第三十一阶段 · 用 C、C++ 和 Python 编写推理应用

[公共 C 接口](../src/inference.h) · [C++ 包装](../src/inference.hpp) · [Python 设备客户端](../python/opennpu/device.py) · [构建](../build.ps1) · [整体验收](../tests/stages-check.py)

## 1. 选择接口

| 入口 | 用途 | 所需文件 |
|---|---|---|
| C 的 a1q_*、a1_normalize | 固定形状矩阵队列、末轴归一化 | inference.h 和 liba1-open.so |
| C 的 a1_infer_files | 使用完整板端 ONNX 执行器 | 同上，加 a1-onnx |
| C++ 的 opennpu::Queue、infer、normalize | 由对象生命周期管理队列，复用 C ABI | 再加 inference.hpp |
| Python 的 Device | 提交 NumPy 张量，返回多输出数组与 Future | 0.3.0 Python 包、板上 a1-onnx，远程需要 ADB |

C 与 C++ 的文件推理接口通过 posix_spawn 直接启动执行器并等待退出，参数按数组传递。Python 使用本地进程或 ADB 运行同一个执行器。每次模型请求都重新读取图和权重。持久化语义仅属于矩阵队列和 Qwen 专用对话进程。SDK 目前定位为教学和开发用途。

## 2. 构建和上板

Linux 主机安装 ARM64 交叉工具链及 g++ 后运行 `make open`。Windows 使用 `./build.ps1 -Zig 路径/zig.exe`，本次使用 Zig 0.13.0。模块仍需按[实验手册](kernel-lab.md)独立构建到 bin。程序适配 DshanPi A1 的 Linux 6.1.75、glibc、关闭原驱动的内核。勿在线解绑 RKNPU。

本次板上 eMMC 使用 `/opt/opennpu-31`。新部署用 `python tools/deploy.py --open` 创建临时目录。部署脚本只复制并校验，不会自动加载驱动。使用 `--models models` 时需要按之前课程准备五个基础文件，存在的 Qwen INT4、分词表及检测模型会一并传输。重启后如果内核匹配、RKNPU 已禁用、模块还未加载，才在部署目录执行一次 `insmod ./opennpu_rk3576.ko`。没有设置自动启动。

```sh
cd /opt/opennpu-31
./a1-open probe
LD_LIBRARY_PATH=. ./a1-cpp
LD_LIBRARY_PATH=. ./a1-cpp digits.onnx digits.0.f32 /tmp/cpp-prediction
LD_LIBRARY_PATH=. taskset c0 ./a1-sdk-test
```

第一项 C++ 测试使用单位矩阵核对 256 个输出，再验证 Softmax 行和。第二项将原始 ONNX、输入和新输出目录送入 C++ 文件接口。板测与命令行结果逐字节一致。完整示例见 [client.cpp](../examples/client.cpp)。

## 3. C 的最小调用

```c
#include "inference.h"
int main(void) {
    const char *inputs[] = {"digits.0.f32"};
    return a1_infer_files("./a1-onnx", 8, "digits.onnx", "/tmp/c-result", 1, inputs);
}
```

从项目根目录编译自己的 demo.c。

```sh
aarch64-linux-gnu-gcc -Isrc demo.c -Lbin -la1-open -lm -pthread -o demo
aarch64-linux-gnu-g++ -std=c++17 -Isrc examples/client.cpp -Lbin -la1-open -lm -pthread -o client
```

矩阵任务使用 `a1q_open(m,k,n,bits,depth,w)`。bits 取 4、8 或 16，深度 1 至 16，形状每维 1 至 2048。队列输入、权重、输出均为连续 FP32 数组。提交和取回时必须保证缓冲区容量正确。该接口按一个生产者、一个消费者设计，关闭前结束并发访问。[异步队列教程](queue28.md)有完整验证过程和返回码说明。

## 4. Python 同步与异步

在主机运行 `python -m pip install ./python`，或安装学习包中的 wheel。设备客户端只需 NumPy 和 ADB，不需要在开发板安装 Python。模型转换另装 `python -m pip install "./python[compiler]"`。

```python
import numpy as np
from opennpu.device import Device

x = np.fromfile("examples/digits.0.f32", "<f4").reshape(100, 1, 8, 8)
with Device(adb=True, runner="/opt/opennpu-31/a1-onnx", depth=3) as dev:
    jobs = [dev.submit("examples/digits.onnx", x, precision=p)
            for p in ("fp16", "int8", "int4")]
    for job in jobs:
        scores, = job.result()
        print(scores.shape, scores.argmax(1))
```

`dev.run(model, x, precision="int8")` 直接等待结果。多个输入按图声明顺序传递，返回值按图输出顺序排列。`norm=True` 启用实验 Softmax 归约。提交时复制输入数组，模型文件要保持不变直至任务完成。队列满时会抛出 BufferError。设备客户端使用一个后台线程按顺序执行模型，主线程可并行准备数据。每个请求在板上使用独立临时目录，结束后清理。板端本地 Python 环境可用 `Device(runner="./a1-onnx")`，本次真机实际验证的是主机 Python 经 ADB 的模式。

## 5. 重做本次测试

主机准备样例和参考依赖，按[检测课](yolo29.md)和[分词课](chat30.md)准备模型。在新部署目录里还需完整的 standalone 子目录。

```sh
python tests/standalone.py prepare standalone
adb push standalone /tmp/opennpu-a1/
```

在板上进入部署目录，确认没有其他 NPU 客户端后执行 `sh stages-run.sh run31`。脚本会在新的 run31 目录保留详细记录与输出。它运行 7 个模型的 21 组对照、矩阵队列、归一化、C++ 示例、检测和对话。若已存在 run31，请换新目录。用 ADB 取回后在主机运行以下命令，替换实际路径。

```sh
adb pull /tmp/opennpu-a1/run31 .
python tests/standalone.py compare run31/results
python tests/heads-compare.py models run31/heads --log run31/heads31.log
python tests/device.py --adb --runner /tmp/opennpu-a1/a1-onnx
python tests/tokens.py models/tokenizer.json --root /tmp/opennpu-a1
```

仅核对仓库归档无需开发板。下列三个命令可以再加 `--bin bin` 对照完全相同的二进制文件。不同构建或旧版存档的哈希不能混用。

```sh
python tests/stages-check.py
python tests/open-check.py tests/legacy31.log
python tests/extended-check.py tests/extended31.log
```

归档记录可核对完成计数、矩阵任务、算子误差、队列正确性、检测框一致性、分词与多轮回答。主机对照程序使用了独立的数值参考。只核验归档不能证明其他板卡上也能获得相同的性能。
