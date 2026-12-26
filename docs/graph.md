# 第十阶段 · 用 C 计算图搭建自己的任务

[公开接口](../src/graph.h) · [执行器](../src/graph.c) · [独立应用](../examples/compute.c) · [板测](../tests/framework.log) · [驱动研究](driver.md)

## 调用图接口

先按仓库根目录的说明构建 liba1.so。下面的程序只有一个可变化的输入 X，固定权重 W，每次执行计算 ReLU(XW)。把它保存为 demo.c。

```c
#include "graph.h"
#include <stdio.h>
int main(void) {
    float w[] = {1, -1, 2, 1}, x[] = {3, 1}, y[2];
    A1Node nodes[] = {
        {.kind=A1_G_INPUT, .rows=1, .cols=2},
        {.kind=A1_G_CONST, .rows=2, .cols=2, .data=w, .capacity=4},
        {.kind=A1_G_MM, .lhs=0, .rhs=1, .backend=A1_FP16, .core=0},
        {.kind=A1_G_RELU, .lhs=2}
    };
    A1Graph *g = a1_graph_new(nodes, 4);
    if (!g) return 1;
    int rc = a1_graph_run(g, x, 2, y, 2);
    if (!rc) printf("%g %g\n", y[0], y[1]);
    a1_graph_free(g);
    return rc != 0;
}
```

在仓库根目录交叉编译。把 demo 和 liba1.so 复制到板上同一私有目录。给 demo 增加执行权限后，在该目录运行 `LD_LIBRARY_PATH=. ./demo`。预期先得到 [5, −2]，经过 ReLU 后输出 5 和 0。

```sh
zig cc -target aarch64-linux-gnu.2.28 -std=gnu11 -Isrc demo.c -Lbin -la1 -o bin/demo
```

## 编排规则

- 节点按依赖顺序排放，0 号是唯一输入，末节点为输出。节点数 1 到 128，二维矩阵每维 1 到 2048。先检查依赖、形状、容量和核心号，再为 FP16 常量投影分配计划。内存不足会失败。
- 输入、常量和输出均为行主序 FP32。长度以 float 的个数计。图拥有常量副本和中间缓冲，同一对象只允许一个调用者。先用 a1_graph_shape 查询末节点形状，处理完毕调用 a1_graph_free。
- MM 可选 A1_CPU、A1_FP16、A1_W8A8、A1_W4A16，日志中编号 0 至 3。FP16 右操作数为常量时复用计划，允许选择核心 0 或 1，行数乘补齐后的 K 最多为 131072。其它 NPU 路径使用核心 0。后端出错立即返回失败。
- ADD 与 MUL 支持二维广播。ReLU、SiLU、Softmax 和不带仿射权重的 RMSNorm 由 CPU 执行，后两项沿最后一维计算。该图按顺序执行，双核异步操作单独见[计划接口](dual.md)。四维视图见 [Tensor](tensor.md)，原生卷积、池化可直接从 [spatial.h](../src/spatial.h) 调用。
- 图按需组合矩阵和逐元素操作，尚无自动图优化、动态形状和 ONNX 导入。YOLO 与 Qwen 的执行程序直接使用更底层的计划或提交接口。

## 两个应用怎样验证

将 bin/compute 和 bin/liba1.so 复制到板上。运行 `LD_LIBRARY_PATH=. ./compute`。客户端只包含公开头文件，动态链接库。运行时依赖和计算应用分开构建。

**残差图**计算 Softmax(ReLU(XW+b)+X)。同一输入走投影分支和恒等分支，依赖在相加处汇合。测试布置正负 1 和对角权重，让量化后仍可精确表示，分别运行 CPU、FP16 双核各一次、W8A8 和 W4A16 五种配置。每种配置换三次输入，验证 768 项。额外覆盖循环依赖、常量过短、形状冲突、非法核心选择、输入和输出容量不足。量化误差研究另见[第四阶段](quant.md)。

**流式 FIR**把 2048 个采样值分成 32 个块，每次保留末尾 4 个值拼到下一块前面。每个窗口与 5×2 权重相乘，同时得到平滑值和一阶差分。用完整输入直接算参考值，CPU 与 FP16 路径各比较 4096 个输出，均完全一致。

[单独测试](../tests/framework.log)中，CPU 路径约 0.10 ms，NPU 路径约 1.58 ms。计时包含窗口整理、框架调用、输出复制和更新历史，排除建图及参考结果校验。每次只做 64×5×2 个乘加，FP16 硬件输入还要填充到 K=32、N=64。小块任务的固定开销值得关注，单次记录无法拆分提交、拷贝和乘加各自的成本。
