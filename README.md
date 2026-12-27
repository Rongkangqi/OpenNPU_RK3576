# OpenNPU_RK3576

**第一次使用？** 请从 [31 阶段图文实操手册](docs/start/README.md) 开始。99 个操作页分别提供可复制命令、实际输出、执行截图、逐项解释和排错。没有开发板也可以先做[电脑离线验收](docs/start/00/03.md)。

[安装与连接](docs/start/setup.md) · [部署板端程序](docs/start/deploy.md) · [第一次矩阵乘法](docs/start/01/02.md) · [独立运行数字识别](docs/start/23/02.md) · [准备外部模型](docs/start/assets.md)

在百问网 DshanPi A1 上学习如何直接驱动 RK3576 NPU。从第一笔矩阵乘法开始，拆开 122 个命令字，再读量化、卷积、双核调度、YOLO 检测和 Qwen 增量推理。可直接运行命令行实验，也能用 C 接口写自己的应用。

**第二十六至三十一阶段已在 DshanPi A1 真机验证。** 提供 ONNX 编译与融合、NPU 归约实验、异步矩阵队列、YOLOv8n/YOLO11n 检测和 Qwen 多轮对话。快速入门见 [C、C++、Python SDK](docs/sdk31.md)。在主机执行 `python tests/stages-check.py` 可以复核归档。

- [编译器](docs/compile26.md)把 YOLO11n 的 310 个板端节点合成 156 步。两种模型在三张图上与 ONNX Runtime CPU 的匹配框最低 IoU 为 0.998552，详见[检测实验](docs/yolo29.md)。
- [Qwen 板端聊天](docs/chat30.md)支持 UTF-8 分词、增量 KV 与重置。实测第二轮只需预填充 15 个新 token，完整重算需要 36 个，回答的 token 完全一致。
- [Softmax、LayerNorm、RMSNorm](docs/norm27.md)使用 NPU 进行归约，指数、开方和最终缩放等仍在 CPU。[异步队列](docs/queue28.md)深度 3 的矩阵实验相对深度 1 达到 1.093× 吞吐量。

**第二十三至二十五阶段已通过真机验证。** DshanPi A1 现在可以直接读取 ONNX，在板端 CPU 和双核 NPU 上执行，运行时无需电脑、Python 或 ONNX Runtime。支持的算子和形状见[板端教程](docs/standalone.md)。在已部署、模块已加载的板端目录执行 `sh digits-run.sh int8` 即可看到 100 张合成数字的预测。

- [板端独立 ONNX](docs/standalone.md) · 经串口启动 7 个模型 × 3 种精度，42 个输出文件与 CPU 参考对照通过。[模型](examples/digits.onnx)和[输入](examples/digits.0.f32)可直接使用。
- [NPU 算子映射](docs/native.md) · 用直接卷积实现受限的深度卷积、残差加减和平均池化，并接入原生 ReLU 和最大池化。
- [同为双核的新旧版对照](docs/speed.md) · 44 对实测中，三张图片的 INT8 YOLO 加速比 1.220–1.271×，INT4 Qwen 中文和英文分别为 1.108× 和 1.116×。此处使用专用 C 推理程序。
- 在电脑运行 `python tests/board-check.py`，无需连接开发板即可复核[板上执行记录](tests/standalone.log)、[参考误差](tests/standalone-compare.log)和[88 次计时](tests/board-speed.log)。

**第二十至二十二阶段已在 DshanPi A1 上完成真机测试。** 首次使用建议从 [ONNX 中文教程](docs/onnx.md) 的七段数字模型开始。板端需加载本次更新的独立驱动。主机可直接运行 `python tests/next-check.py` 复核[量化](tests/next.log)、[模型](tests/onnx-board.log)、[实时采集](tests/vision.log)和[回放](tests/replay.log)记录。

- [ONNX 导入](docs/onnx.md) · 支持二维静态图独立编译，或用 Python 执行混合图，把 Conv2D、Gemm 和 MatMul 的矩阵计算交给 NPU。5 个模型 × 3 种精度与 ONNX Runtime CPU 对照通过。
- [INT8 和 INT4 双核](docs/quant-dual.md) · Qwen 中文、英文分别为 1.162×、1.167×。INT8 YOLO 在[20 轮单独测试](tests/yolo20.log)中为 1.052×，在三轮混合测试中为 0.959×。
- [USB 实时检测](docs/vision.md) · 新默认值为 160×128 等比例输入，置信度 0.35。实拍中位数从 16.806 提升至 17.402 FPS。两张公开样图生成的 12 帧回放中，160 宽度行人 F1 从 0.217 提升至 0.338。优先检出行人可尝试 `A1_SIDE=416 A1_STRETCH=1`。

**第十四至十九阶段已在 DshanPi A1 上实测。** 新增 USB 摄像头 DMA-BUF 输入、13 层 INT8 YOLO、分组 INT4 Qwen、双核 GQA 和 Python 静态图编译器。运行 `python tests/extended-check.py` 复核[板测日志](tests/extended.log)。

- [摄像头与 INT8 检测](docs/video.md) · 160×160 双核 FP16 输入实测 15.27～16.57 帧/秒。公开公交车照片检出 3 人和 1 辆公交车。
- [INT4 与双核注意力](docs/language.md) · 模型文件从 1260 MB 减至 335 MB。INT4 当前节省内存，速度低于 FP16。Softmax 的指数与归一化仍由 CPU 执行。
- [编译器与 Python API](docs/compiler.md) · 在主机建图，通过 ADB 调用板上程序。示例从 13 节点降至 7 节点，输出逐元素相同。

**第十三阶段已在 DshanPi A1 实测 [DMA 零拷贝与双核模型推理](docs/fast.md)。** 独立驱动的 `a1-open` 默认自动拆分 FP16 矩阵。和同样使用 DMA 的单核相比，YOLOv3-tiny 达到 1.39 倍速度，Qwen2.5-0.5B 中文、英文任务分别达到 1.36 和 1.41 倍速度。零拷贝覆盖提交时的张量传输，首次载入权重和 CPU 布局转换仍有开销。[27 次推理存档](tests/fast.log)可在电脑上用 `python tests/fast-check.py` 复核。

**第十二阶段验证了自编译内核与双核 FP16 并行。** Linux 6.1.75 编译时移除了 RKNPU。通过 `/dev/opennpu0` 运行两次完整回归，每次完成 9312 笔任务，包含矩阵、量化、卷积、四进程并发、YOLO 检测和 Qwen 中英文推理。两次正常启动都通过了内核配置和 boot 分区回读校验。

[内核源码](kernel/) · [驱动和寄存器原理](docs/kernel.md) · [编译与上板](docs/kernel-lab.md) · [完整固件与恢复](docs/firmware.md) · [双核并行实验](docs/parallel.md)

| 验收内容 | 真机结果 |
|---|---|
| [保护版驱动](tests/open-guard.log) | 在原内核临时跳过 RKNPU，完成 9312 笔任务及[卸载](tests/open-guard-unload.log) |
| [定制内核启动](tests/boot-serial.log) | 无需 initcall 黑名单，[运行配置及回读哈希](tests/boot-custom.log)与构建产物一致 |
| [独立驱动完整回归](tests/open-custom.log) · [正常重启后复测](tests/open-reboot.log) | 两核每轮分别完成 9144、168 笔，结果与存档一致 |
| [双核时序和对拍](tests/pair-soak.log) | 512 轮串并行对照，134,217,728 个输出全部正确 |

针对两个 128×512×512 FP16 矩阵任务，首次启动到最后一次中断的中位耗时由 1119.65 µs 降至 574.15 µs。计入数据拷贝后，整次 ioctl 的串行与并行耗时比为 1.335。该数字只适用于第十二阶段的矩阵实验。模型实测请看[三组对照](docs/fast.md)。

| 学习路径 | 使用条件 | 入口 |
|---|---|---|
| 独立内核驱动 | DshanPi A1 Linux 6.1.75，启动时关闭原厂 NPU 驱动，加载本项目模块 | [a1-open 和 liba1-open.so](src/open.c) |
| 原系统入门与对照 | 保留出厂 RKNPU v0.9.7，可直接用下面的入门步骤 | [a1 和 liba1.so](src/bsp.c) · [早期完整回归](tests/release.log) |

两套程序在编译时选择后端。独立路径不依赖 RKNPU 的内核接口、DRM 或闭源 NPU 运行库，仍使用板级 Linux 提供的时钟、电源域、IOMMU 等系统设施。[内核编译记录](tests/open-build.log)可复核。整机固件仍包含原厂二进制组件。外部模型与图片另行获取。

## 学习顺序

| 内容 | 代码和中文教程 | 真机证据 |
|---|---|---|
| 矩阵入门 | [第一次 FP16 乘法](docs/lesson-01.md) | [串口记录](tests/serial.txt) |
| 硬件架构和寄存器 | [任务启动原理](docs/lesson-02.md) · [122 字逐条对照](docs/words.md) · [编码器](src/encode.h) | [6 组命令](tests/lesson02.log) |
| 第四阶段 | [W8A8、W4A16 与误差](docs/quant.md) | [原生点积](tests/quant.log) |
| 第五阶段 | [Tensor、广播与算子](docs/tensor.md) | [四种后端](tests/tensor.log) |
| 第六阶段 | [NPU 原生卷积、ReLU、最大池化](docs/spatial.md) | [直接卷积与池化](tests/spatial.log) |
| 第七阶段 | [双核调度、异步任务、权重缓存](docs/dual.md) | [500 对任务](tests/dual.log) |
| 第八阶段 | [YOLOv3-tiny 实拍照片检测](docs/yolo.md) | [板测](tests/yolo.log) · [PyTorch 对照](tests/yolo-reference.txt) |
| 第九阶段 | [Qwen2.5、KV Cache 和增量解码](docs/qwen.md) | [中文](tests/qwen-zh.log) · [英文](tests/qwen.log) |
| 第十阶段 | [独立用户态驱动与内核研究](docs/driver.md) · [C 计算图](docs/graph.md) | [动态库与两颗核心](tests/framework.log) |
| 第十一阶段 | [独立内核驱动](docs/kernel.md) · [动手实验](docs/kernel-lab.md) | [独立运行](tests/open-stock.log) · [卸载](tests/open-unload.log) |
| 第十二阶段 | [编译完整固件](docs/firmware.md) · [双核调度与测量](docs/parallel.md) | [内核启动](tests/boot-custom.log) · [双核对照](tests/pair-custom.log) |
| 第十三阶段 | [DMA 映射、自动分块和双核推理](docs/fast.md) · [调度代码](src/dma.c) | [边界测试](tests/dma-check.log) · [模型对照](tests/fast.log) |
| 第十四阶段 | [DMA-BUF 与 USB 摄像头](docs/video.md) · [采集代码](src/camera.c) | [实时检测](tests/live-fast.log) |
| 第十五阶段 | [INT8 YOLO 与输出融合](docs/video.md) · [量化代码](src/yolo8.h) | [街景 FP16](tests/bus-0.log) · [INT8](tests/bus-1.log) |
| 第十六阶段 | [INT4 权重与内存](docs/language.md) · [打包程序](tools/q4.py) | [中文](tests/q4zh-reference.log) · [英文](tests/q4en-reference.log) |
| 第十七阶段 | [双核注意力、Softmax 和 KV Cache](docs/language.md) · [实现](src/gqa.h) | [分段及全序列](tests/extended.log) |
| 第十八阶段 | [静态计算图编译与优化](docs/compiler.md) · [执行器](src/runner.c) | [编译与对拍](tests/python-api.log) |
| 第十九阶段 | [Python API](python/opennpu/) · [使用手册](docs/compiler.md) | [真机测试程序](tests/python-api.py) |
| 第二十阶段 | [ONNX 独立编译和混合推理](docs/onnx.md) | [15 组板测](tests/onnx-board.log) |
| 第二十一阶段 | [INT8、INT4 双核调度](docs/quant-dual.md) | [矩阵和模型](tests/next.log) |
| 第二十二阶段 | [相机速度和精度](docs/vision.md) | [600 帧实拍](tests/vision.log) · [可重复回放](tests/replay.log) |
| 第二十三阶段 | [板端独立运行 ONNX](docs/standalone.md) | [串口演示](tests/board-serial.log) · [21 组板测](tests/standalone.log) |
| 第二十四阶段 | [将 ONNX 算子映射到 NPU](docs/native.md) | [逐层对照](tests/standalone-compare.log) |
| 第二十五阶段 | [INT8 YOLO 与 INT4 Qwen 双核优化](docs/speed.md) | [88 次推理](tests/board-speed.log) |
| 第二十六阶段 | [ONNX 编译、算子融合、缓存复用](docs/compile26.md) | [21 组回归](tests/standalone31.log) |
| 第二十七阶段 | [三种归一化的 NPU 归约研究](docs/norm27.md) | [九组数值测试](tests/sdk.log) |
| 第二十八阶段 | [异步提交与流水线](docs/queue28.md) | [384 帧对照](tests/sdk.log) |
| 第二十九阶段 | [YOLOv8n 和 YOLO11n](docs/yolo29.md) | [三幅图、八次推理](tests/heads31.log) · [CPU 对照](tests/heads-compare.log) |
| 第三十阶段 | [Qwen 分词与多轮对话](docs/chat30.md) | [缓存与重算](tests/chat.log) · [分词](tests/tokens.log) |
| 第三十一阶段 | [C、C++ 与 Python 推理 SDK](docs/sdk31.md) | [C++](tests/sdk.log) · [Python](tests/device.log) |

先在板上运行 `A1_DUMP=1 A1_TRACE=1 ./a1 smoke` 查看提交前的命令字。在电脑上运行 `python tools/commands.py --archive` 复核 732 个命令字和中文表格。表中“待”表示位义尚未独立证实。

## 独立内核驱动实验

先阅读[实验手册](docs/kernel-lab.md)。出厂系统把原驱动编进内核，**请勿在线解绑 RKNPU**，实测会引发内核异常。可通过串口让本次启动跳过 rknpu_init，正常重启即可恢复。已安装独立内核的板卡无需再设置临时启动参数。当前教学模块支持 FP16、W8A8 和 W4A16 矩阵双核并行。已支持张量映射与只读输入 DMA-BUF 导入，尚未实现 DVFS 和休眠恢复。

无需开发板即可在仓库根目录复核真机存档。

```sh
python tests/open-check.py tests/open-guard.log --unload tests/open-guard-unload.log
python tests/open-check.py tests/open-custom.log --unload tests/open-custom-unload.log
python tests/open-check.py tests/open-reboot.log
python tests/pair-check.py tests/pair-soak.log
python tests/open-check.py tests/fast-legacy.log
python tests/pair-check.py tests/fast-pair.log
python tests/fast-check.py
```

自行编译并完成一次板测后，运行 `python tests/open-check.py open-full.log --bin bin`，同时核对这次测试的五个二进制文件。

## 第一次实验（原系统）

已测环境为 DshanPi A1，Buildroot 2024.02，Linux 6.1.75 aarch64，RKNPU v0.9.7，IOMMU 开启。板上无需编译器、Python 或网络。使用原系统即可，不用刷机。

1. 在电脑上克隆仓库并编译。Windows 实测使用 Zig 0.13.0 自带的 C 编译器。

```powershell
git clone https://github.com/Rongkangqi/OpenNPU_RK3576.git
cd OpenNPU_RK3576
.\build.ps1 -Zig C:\zig\zig.exe
```

在 Linux 主机上执行以下任意一种编译方式。GCC 工具链的 glibc 必须与目标系统兼容。

```sh
make CC="zig cc -target aarch64-linux-gnu.2.28"
# 或
make CC=aarch64-linux-gnu-gcc
```

两种构建脚本均生成 bin/a1、bin/liba1.so、bin/inspect 和 bin/compute。第一次实验只用 a1。Windows 交叉编译和板测使用 Zig 0.13.0。

2. 通过 USB 连接开发板，电脑安装 adb 和 Python 3.9 以上版本。执行以下命令。脚本确认 card1 的设备树兼容标识，在 /tmp 创建全新目录，上传四个构建产物和 run.sh，并逐一核对 SHA-256。它不会自动运行测试。多个设备时使用 `python tools/deploy.py -s 设备编号`。

```sh
adb devices
python tools/deploy.py
adb shell
```

3. 进入脚本打印的目录，把 XXXXXX 换成实际后缀。也可以在调试串口上操作，实测 COM8，1500000 波特、8N1、无流控。先做内存测试，再提交一笔任务。重启后 /tmp 里的文件会消失。

```sh
cd /tmp/a1adb.XXXXXX
./a1 probe
A1_TRACE=1 ./a1 smoke
./a1 test
./a1 digits
./a1 lm
./a1 fir
./a1 int8
./a1 int4
./a1 tensor
./a1 spatial
./a1 dual
```

**仅有串口时**，先安装 pyserial，确认板端已登录并停在空闲的 root 提示符，退出占用 COM8 的终端，再运行 `python tools/upload.py COM8`。脚本只传输 a1，每块校验 SHA-256，全部成功后再核对整份程序并赋予执行权限。使用它打印的目录，传输结束后重新打开串口即可。大文件优先使用 ADB。

请使用空闲开发板。程序检查设备树、card1 对应驱动、驱动版本与 IOMMU。不支持直接在 RK3588、其他驱动版本或主线 rocket 上运行。若探测失败，请先检查系统环境。错误的底层指令可能导致 NPU 挂起，修改寄存器前请保存板上工作。

## 如何读原系统的结果

| 命令 | 实验 | 本板结果 |
|---|---|---|
| probe | 查询驱动，分配 GEM 缓冲并映射读写 | 通过，未提交计算 |
| smoke | 64×64 的两个矩阵相乘 | 4096 个元素与 CPU 完全一致，另连续跑通 100 次 |
| test | 64×64×64、1×768×768、13×37×19、173×768×80 | 四组最大绝对误差均为 0 |
| digits | 3×3 卷积转矩阵乘法，ReLU，全连接 | 100 张带噪合成七段数码管图像，正确 100 张 |
| lm | 单头因果注意力，逐词贪心生成 | 从首词复现全部 4 个训练短句 |
| fir | 5 抽头平滑与一阶差分 | 512 个输出和 CPU 一致 |

矩阵测试用了能用半精度精确表示的输入。实际浮点模型需要按误差容限比较。数字实验不代表真实相机准确率，语言实验只验证训练句复现。运行期间没有 CPU 矩阵乘法兜底。CPU 负责数据整理、激活、Softmax、采样和参考结果计算。尚未评估端到端加速比。

## 复现原系统的整套实验

上面的脚本已准备好四个构建产物和 [tests/run.sh](tests/run.sh)。以下命令在板上执行，未准备外部模型时只运行第一组。

```sh
chmod +x a1 compute inspect
sh run.sh > base.log 2>&1
tail -3 base.log
```

按第八、九阶段准备好 yolo.weights、dog.rgb、qwen.bin、zh.txt、prompt.txt 后，可用 `python tools/deploy.py --models 模型所在目录` 建立含外部文件的新目录。在板上该目录执行 `sh run.sh --models > release.log 2>&1`。脚本遇到错误立即结束，完整成功时最后一行为 SUITE_PASS。

以下命令在电脑上执行，不需要板卡或外部模型。测试脚本默认验证 Git 内的日志。

```sh
python tests/check.py
python tools/commands.py --archive
python tools/pc.py
python tests/release.py
```

复制自己的板测日志回电脑，执行 `python tests/release.py base.log --bin bin`，或把 base.log 换成完整测试产生的 release.log。参数 --bin 要求四个文件与日志的 SHA-256 完全一致。不同阶段的存档对应不同构建。首课 tests/check.py 的可选哈希只适用于当时的程序。完整回归对固定模型输入要求框与获选分数和存档相同，不同编译环境如有浮点差异，请用各课的 PyTorch 对照工具查看误差。复核中断增量需要板卡空闲。[重新通过 ADB 传输后的回归](tests/adb.log)亦通过相同校验。

## 代码地图

| 文件 | 读代码时要解决的问题 |
|---|---|
| [kernel/platform.c](kernel/platform.c) · [kernel/jobs.c](kernel/jobs.c) | 怎样给 NPU 上电、分配 DMA 缓冲、提交命令和处理中断？ |
| [kernel/opennpu_uapi.h](kernel/opennpu_uapi.h) · [src/open.c](src/open.c) | 应用如何通过 ioctl 请求计算？ |
| [src/main.c](src/main.c) | 怎样生成输入并逐个核对结果？ |
| [src/a1.h](src/a1.h) · [src/a1.c](src/a1.c) | 如何把行主序矩阵变成 NPU 任务？ |
| [src/encode.h](src/encode.h) | 122 个 64 位命令字装了什么？ |
| [src/examples.c](src/examples.c) | 卷积、注意力和滤波怎样共享同一算子？ |
| [tools/train.py](tools/train.py) · [src/models.h](src/models.h) | 如何在电脑上训练并把权重编进 C？ |

第一课的两个小型演示模型已随源码提供。可用 CPU PyTorch 2.0.1 运行 `python tools/train.py` 重新生成，无需下载数据集。训练会覆盖 `src/models.h`，之后需重新编译。

## 五个学习方向

| 方向 | 从哪里继续读 |
|---|---|
| A · 视觉 | [真实图像检测](src/yolo.c) 将 13 层卷积转为 NPU 矩阵任务，CPU 负责窗口、激活、池化和 NMS |
| B · 大模型 | [Qwen2.5](src/qwen.c) 在 NPU 上运行 FP16 投影，CPU 做注意力与缓存，电脑分词，最多 128 个位置 |
| C · 通用接口 | [计算图](src/graph.h) 在节点上指定后端，复用常量权重 |
| D · 开源底层 | [内核驱动实现](kernel/) · [原系统 GEM 与提交](src/bsp.c) · [PC 配置推算](tools/pc.py) |
| E · 自定义计算 | [流式 FIR](examples/compute.c) 跨块保存 4 个历史值，分别在 CPU 和 NPU 上计时和对拍 |

## 开源来源

应用和共享寄存器编码采用 [MIT](LICENSE)，独立内核驱动采用 [GPL-2.0-only](licenses/GPL-2.0.txt)。用户接口头 [opennpu_uapi.h](kernel/opennpu_uapi.h) 可按 MIT 或 GPL-2.0 WITH [Linux-syscall-note](licenses/Linux-syscall-note.txt) 使用。保留了相关第三方版权及许可。仓库没有包含厂商二进制模型或运行库。

- [rocket-userspace 的 FP16 编码实现](https://github.com/gregordinary/rocket-userspace/blob/12254e48d965abe50b643109f14f9e0f318eeac6/src/npu_regcmd_rk3576.c#L4402-L4719) 提供寄存器表和形状公式，见 [MIT 声明](licenses/rocket-userspace.txt)。独立路径由内核生成寄存器表，原系统路径由用户态生成。该上游说明了通过研究编译后程序得到寄存器规律的过程。
- [OpenNPU RK3588](https://github.com/poad42/opennpu_rk3588/blob/983282e3ebadad80c9a3c6062d7541c2c20bc112/src/opennpu/pjrt_c/cna_matmul.c) 提供任务组织参考，见 [MIT 声明](licenses/opennpu.txt)。
- [Rockchip 内核 ABI](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/include/rknpu_ioctl.h) 与 [任务提交](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_job.c) 是对照资料。仓库只定义所用接口，未分发内核。具体 BSP 源码应与板端版本核对。
- [DshanPi A1 串口说明](https://wiki.dshanpi.org/en/docs/DshanPi-A1/SystemDev/SerialTerminal/)。
