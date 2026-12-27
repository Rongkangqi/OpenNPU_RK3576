# 第二十七阶段 · Softmax、LayerNorm 和 RMSNorm 的 NPU 归约实验

[实现](../src/normalize.c) · [头文件](../src/inference.h) · [独立 CPU 对照](../tests/sdk.c) · [板测](../tests/sdk.log)

## 1. 哪些运算实际跑在硬件上

本阶段使用已验证的原生 FP16 矩阵乘法，结果以 FP32 累加。通过构造矩阵完成向量求和、点积和平方和。当前没有验证可直接执行通用 exp、倒数、平方根的寄存器组合。指数、开方、除法、极值、仿射变换仍由 CPU 完成。没有改动 Qwen 的默认归一化路径，也没有把这个实验当作纯 NPU 单指令或性能提升来报告。

接口 `a1_normalize(op, rows, cols, epsilon, x, gain, bias, y)` 接收连续 FP32 数组，最后一维为归一化轴。宽度 1 至 2048。epsilon 必须为正且有限。成功时返回实际矩阵调用次数。Softmax 要求 gain、bias 为 NULL。

## 2. 把公式拆成矩阵任务

### Softmax

先按行计算最大值 m，再在 CPU 得到 e[j]=exp(x[j]−m)。这样输入很大时可以避免指数溢出。NPU 计算 e 与全 1 列向量的乘积得到分母，CPU 输出 e[j]/sum(e)。例如 [1,2,3] 的指数先变成 [exp(−2),exp(−1),1]。由于送入矩阵单元的数经过 FP16 舍入，最终概率和可能与 1 略有差异。对 ONNX 末轴 Softmax，使用 `A1_NORM=1` 开启。默认保留原来的 CPU 实现。

### LayerNorm

大值上叠加微小变化时，先把每个元素减去该行的第一个值，再按最大绝对值缩放。求均值后恢复尺度得到中心化向量。这样可以避免在 FP16 中把本来不同的 1000.01 和 1000.02 都直接舍入成相同的值。中心化后的向量用下述 Gram 矩阵方法计算平方和。CPU 最后执行除法与 gain、bias。ONNX 入口支持 `LayerNormalization` 的末轴、一个输出和一维仿射参数，stash_type=1。

### RMSNorm

令一行的绝对峰值为 p，将其缩放到 u=x/p。全零行单独处理。最多取 16 行组成 U，NPU 计算 G=U×Uᵀ。对角线 G[i,i] 正好等于该行平方和。最终比例为 p / sqrt(p²×G[i,i]/K + epsilon)。该方式不需要先求均值。RMSNorm 目前从 C/C++ SDK 调用，尚未自动识别 ONNX 里的多节点 RMSNorm 子图。

批量对角线方式也会多算非对角元素。以 16 行为例，需要 256 个输出而只消费 16 个。对小行数、短序列或内存带宽受限的模型，CPU 有可能更合适。下一步要基于耗时和精度判断是否替换模型中的已有算子。

## 3. 在板上复测

```sh
cd /opt/opennpu-31
LD_LIBRARY_PATH=. taskset c0 ./a1-sdk-test
A1_NORM=1 ./a1-onnx fp16 standalone/mlp.onnx /tmp/mlp-norm standalone/mlp.0.f32
```

每个算子测试 7×65、19×896、32×1024，含全零、常数、带大偏移值和普通输入。CPU 用双精度计算参考值。三组中的最大绝对误差如下。

| 算子 | 最大绝对误差 | 每 16 行的矩阵调用 |
|---|---:|---:|
| Softmax | 0.00000087 | 1 |
| LayerNorm | 0.00017726 | 2 |
| RMSNorm | 0.00004861 | 1 |

另用 Python 构建 19×65 的 LayerNormalization → Softmax 并保留两个输出，与 ONNX Runtime CPU 对照。两个输出的最大绝对误差分别为 0.00045443、0.00004155。输入分布与上述三组不同。详见[设备对照](../tests/device.log)。
