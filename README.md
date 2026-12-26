# OpenNPU_RK3576

在百问网 DshanPi A1 上学习瑞芯微 NPU。用一个 C 函数做矩阵乘法，再用这个函数搭出卷积分类器、微型语言模型和数字滤波器。

**已有实机结果** · RK3576 单核，FP16 输入、FP32 输出。板端直接调用开源的 Rockchip BSP `rknpu` 驱动，不链接 `librknnrt.so`，不需要 RKNN-Toolkit2、RKLLM 或 `.rknn` 模型。[串口原始记录](tests/serial.txt) · [从矩阵到寄存器的中文教程](docs/lesson-01.md)

本仓库是学习用的独立用户态实现。复用了 MIT 许可的 RK3576 指令编码，未移植整个 RK3588 项目。沿用板上内核和启动固件，尚未自研内核驱动。整机固件的开源性未经核验。

## 学习顺序

1. [第一课 · 一次矩阵乘法](docs/lesson-01.md)
2. [第二课 · 硬件架构和任务启动](docs/lesson-02.md) · [122 条实测指令逐条解释](docs/words.md) · [板端导出](tests/lesson02.log)

- [阶段四 · INT8 与 INT4 的原生点积和量化误差](docs/quant.md) · [真机数据](tests/quant.log)

- [阶段五 · Tensor、广播与算子接口](docs/tensor.md) · [真机数据](tests/tensor.log)

- [阶段六 · NPU 直接卷积、ReLU 和最大池化](docs/spatial.md) · [板测](tests/spatial.log)

- [阶段七 · 双核调度、异步任务、权重缓存](docs/dual.md) · [五轮实测](tests/dual.log)

- [阶段八 · YOLOv3-tiny 实拍照片检测](docs/yolo.md) · [板测](tests/yolo.log) · [PyTorch 对照](tests/yolo-reference.txt)

- [阶段九 · Qwen2.5、KV Cache 和增量解码](docs/qwen.md) · [中文实测](tests/qwen-zh.log) · [英文实测](tests/qwen.log)

在板上运行 `A1_DUMP=1 A1_TRACE=1 ./a1 smoke` 查看提交前命令字。在电脑上运行 `python tools/commands.py --archive` 复核第二课。旧版 tests/check.py 的哈希只对应第一课的可执行文件。

## 第一次实验

已测环境为 DshanPi A1，Buildroot 2024.02，Linux 6.1.75 aarch64，RKNPU v0.9.7，IOMMU 开启。板上无需编译器、Python 或网络。使用原系统即可，不用刷机。

1. 在电脑上克隆仓库并编译。Windows 实测使用 Zig 0.13.0 自带的 C 编译器。

```powershell
git clone https://github.com/Rongkangqi/OpenNPU_RK3576.git
cd OpenNPU_RK3576
.\build.ps1 -Zig C:\zig\zig.exe
```

Linux 可用同版本 Zig。也可以用 `make CC=aarch64-linux-gnu-gcc`，需保证交叉工具链的 glibc 与目标系统兼容。

```sh
mkdir -p bin
zig cc -target aarch64-linux-gnu.2.28 -std=gnu11 -Wall -Wextra -O2 -s src/a1.c src/bsp.c src/quant.c src/plan.c tests/dual.c src/spatial.c tests/spatial.c src/tensor.c tests/tensor.c src/main.c src/examples.c src/yolo.c src/qwen.c -lm -pthread -o bin/a1
```

2. 连接调试串口，1500000 波特、8N1、无流控。先确认板上已进入空闲的 `root@rk3576-buildroot:` 命令提示符，关闭占用串口的终端。在电脑上执行下面两行。脚本使用板上 BusyBox，在 `/tmp` 创建独立目录，传输 ELF 并校验 SHA-256。它不会执行该 ELF。

```powershell
python -m pip install pyserial
python tools/upload.py COM8
```

3. 重新打开串口，进入脚本打印的目录（把下面的 XXXXXX 替换成实际后缀）。先做内存测试，再提交一笔任务。板上重启后需要重新传输。

```sh
cd /tmp/a1npu.XXXXXX
./a1 probe
A1_TRACE=1 ./a1 smoke
./a1 test
./a1 digits
./a1 lm
./a1 fir
```

请使用空闲开发板。程序检查设备树、card1 对应驱动、驱动版本与 IOMMU。不支持直接在 RK3588、其他驱动版本或主线 rocket 上运行。若探测失败，请先检查系统环境。错误的底层指令可能导致 NPU 挂起，修改寄存器前请保存板上工作。

## 如何读结果

| 命令 | 实验 | 本板结果 |
|---|---|---|
| probe | 查询驱动，分配 GEM 缓冲并映射读写 | 通过，未提交计算 |
| smoke | 64×64 的两个矩阵相乘 | 4096 个元素与 CPU 完全一致，另连续跑通 100 次 |
| test | 64×64×64、1×768×768、13×37×19、173×768×80 | 四组最大绝对误差均为 0 |
| digits | 3×3 卷积转矩阵乘法，ReLU，全连接 | 100 张带噪合成七段数码管图像，正确 100 张 |
| lm | 单头因果注意力，逐词贪心生成 | 从首词复现全部 4 个训练短句 |
| fir | 5 抽头平滑与一阶差分 | 512 个输出和 CPU 一致 |

矩阵测试用了能用半精度精确表示的输入。实际浮点模型需要按误差容限比较。数字实验不代表真实相机准确率，语言实验只验证训练句复现。运行期间没有 CPU 矩阵乘法兜底。CPU 负责数据整理、激活、Softmax、采样和参考结果计算。尚未评估端到端加速比。

`python tests/check.py` 可检查已保存的实测记录。附加参数 `bin/a1` 可核对二进制和当次实测是否完全相同。编译器及路径差异可能改变哈希。实测时 IRQ 47 增加 199，IRQ 48 未变化。中断号以实际系统为准。

## 代码地图

| 文件 | 读代码时要解决的问题 |
|---|---|
| [src/main.c](src/main.c) | 怎样生成输入并逐个核对结果？ |
| [src/a1.h](src/a1.h) · [src/a1.c](src/a1.c) | 如何把行主序矩阵变成 NPU 任务？ |
| [src/encode.h](src/encode.h) | 122 个 64 位命令字装了什么？ |
| [src/examples.c](src/examples.c) | 卷积、注意力和滤波怎样共享同一算子？ |
| [tools/train.py](tools/train.py) · [src/models.h](src/models.h) | 如何在电脑上训练并把权重编进 C？ |

模型权重已随源码提供。可用 CPU PyTorch 2.0.1 运行 `python tools/train.py` 重新生成，无需下载数据集。训练会覆盖 `src/models.h`，之后需重新编译。

## 五个学习方向

| 方向 | 下一步可验证的目标 |
|---|---|
| A · 视觉 | 加入真实图像预处理，对照 CPU 验证卷积，再接目标检测及 NMS |
| B · 大模型 | 先加 KV Cache 并检查逐词 logits，再做量化权重常驻和真实模型加载 |
| C · 通用接口 | 为矩阵、缓存和任务建立独立对象，逐步扩展算子集 |
| D · 开源底层 | 跟读 BSP 中的内存管理和中断流程，增加可切换的 rocket 后端，独立验证双核 |
| E · 自定义计算 | 将 FIR 改为分块流式输入，保存跨块历史，比较 CPU 与 NPU 端到端耗时 |

## 开源来源

项目采用 [MIT](LICENSE)。保留了相关第三方版权及许可。仓库没有包含厂商二进制模型或运行库。

- [rocket-userspace 的 FP16 编码实现](https://github.com/gregordinary/rocket-userspace/blob/12254e48d965abe50b643109f14f9e0f318eeac6/src/npu_regcmd_rk3576.c#L4402-L4719) 提供寄存器表和形状公式，见 [MIT 声明](licenses/rocket-userspace.txt)。这里把编码与 BSP 任务提交组合使用。该上游说明了通过研究编译后程序得到寄存器规律的过程。
- [OpenNPU RK3588](https://github.com/poad42/opennpu_rk3588/blob/983282e3ebadad80c9a3c6062d7541c2c20bc112/src/opennpu/pjrt_c/cna_matmul.c) 提供任务组织参考，见 [MIT 声明](licenses/opennpu.txt)。
- [Rockchip 内核 ABI](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/include/rknpu_ioctl.h) 与 [任务提交](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_job.c) 是对照资料。仓库只定义所用接口，未分发内核。具体 BSP 源码应与板端版本核对。
- [DshanPi A1 串口说明](https://wiki.dshanpi.org/en/docs/DshanPi-A1/SystemDev/SerialTerminal/)。
