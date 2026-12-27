# 第十四、十五阶段 · 从 USB 摄像头到 INT8 YOLO

[平台驱动](../kernel/platform.c) · [任务校验](../kernel/jobs.c) · [摄像头](../src/camera.c) · [INT8 卷积](../src/yolo8.h) · [实测](../tests/extended.log)

**版本说明**　下文记录第十四、十五阶段。当前 camera 命令默认宽度 160，等比例补边，阈值 0.35。按[第二十二阶段教程](vision.md)复测。复现下文旧几何和量化单核行为时显式设置 A1_STRETCH=1、A1_Q_SINGLE=1 和 A1_SIDE。

## 一、先跑通相机

实测平台为 DshanPi A1、Linux 6.1.75、关闭 RKNPU 的[自编译内核](firmware.md)。按[驱动手册](kernel-lab.md)编译新模块和程序。装有之前定制内核的板卡只需一次正常重启，重新部署模块和程序。不要在线解绑原厂驱动。工具默认把文件传到 /tmp，掉电后需重新传输。

在主机按[照片检测课](yolo.md)和[大模型课](qwen.md)准备五个文件。另按[第十六阶段](language.md)生成 q4.bin 后，可一次部署所有实验。仅运行相机时也可去掉 --models 并单独传 yolo.weights。

```sh
python tools/deploy.py --open --models models
```

在板上进入部署工具输出的目录。模块未加载时执行一次 `insmod ./opennpu_rk3576.ko`。先确认设备节点，编号可能随插拔改变。

```sh
./a1-open probe
./open-import
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video11 --list-formats-ext
A1_VERIFY_CAMERA=1 A1_SIDE=160 ./a1-open camera yolo.weights /dev/video11 100
A1_YOLO8=1 A1_SIDE=160 ./a1-open camera yolo.weights /dev/video11 30
./a1-open camera yolo.weights /dev/video11 24
```

本板 /dev/video0 属于 RK628 HDMI 接收链，实测 USB 摄像头在 /dev/video11。程序目前只接受单平面、紧密排列的 640×480 YUYV，设备须支持 V4L2_MEMORY_DMABUF。最后一个参数是处理的帧数。A1_SIDE 必须是 128 至 416 之间的 32 的倍数，当时默认 416。输出为逐帧 BOX 和耗时，未内置预览窗口或视频编码。运行会访问摄像头，结束时停止采集。

| 板上记录 | 网络输入 | 处理帧数 | 吞吐量 |
|---|---:|---:|---:|
| [FP16 双核](../tests/extended.log) | 160×160 | 100 | 15.266 帧/秒 |
| [FP16 复测](../tests/live-fast.log) | 160×160 | 100 | 16.572 帧/秒 |
| [INT8 单核](../tests/extended.log) | 160×160 | 30 | 7.974 帧/秒 |
| [FP16 双核](../tests/live-person.log) | 416×416 | 24 | 3.008 帧/秒 |

吞吐量包含采集等待、图像预处理、首次权重装载与推理。相机支持 30 帧/秒。推理较慢时，程序取出已经排队的较新帧，跳过旧帧。dropped_queued 只统计应用主动跳过的帧。160 分辨率可缩短等待，小目标更容易漏检。现场两组专门检查人的补测都没有超过阈值的人体框。未保存摄像头画面，无法事后判断现场漏检原因。下文另有可复现的公开照片对照。

## 二、追踪一个 DMA-BUF 的所有权

1. 从 /dev/dma_heap/system 申请 4 个各 614400 字节的 DMA-BUF。每个文件描述符同时交给相机 QBUF 和 NPU 的 ONPU_IMPORT。相机、应用和 NPU 使用的地址空间各自独立。
2. import_input 持有 dma_buf_get 引用，通过 dma_buf_attach 绑定 NPU，按 DMA_TO_DEVICE 映射散列表。检查每一段 DMA 地址连续、起点 64 字节对齐、总长度充足并落在 32 位地址范围。一个槽最多 16 MiB，只允许作为 X，禁止作为 W 和 Y。导入不支持任意物理地址。
3. DQBUF 表示相机已经完成当前帧。驱动等待已有写入栅栏，执行 DMA 同步。应用独占该缓冲，直到 NPU 使用完才再次 QBUF。这套协议要求生产者配合。驱动未对任意外部写入者发布通用读取栅栏。
4. 原始数据按 Y0 U Y1 V 排列。每帧拆为 10 个 960×64 字节的块。NPU 通过带 0、1 权重的 W8A8 投影，把每组 64 字节分成 32 个 Y、16 个 U、16 个 V。输入直接指向导入的相机缓冲。CPU 按无符号字节解释输出，完成 BT.601 有限范围转换、最近邻缩放与归一化。图像直接拉伸成正方形。
5. 第一次开启 A1_VERIFY_CAMERA 时，程序额外映射首帧作 CPU 对照，实测 614400 字节均一致。常规运行不在 CPU 读取原始相机页。检测网络仍需要预处理和后处理，整个流程没有实现全程零拷贝。
6. 关闭时先 STREAMOFF，最后一个 NPU 文件引用释放后按顺序 unmap、detach、put。仅限可信的 CAP_SYS_RAWIO 进程。

[open-import.c](../tests/open-import.c) 单独验证了错误 fd、重复导入、把外部槽作为输出、越界输入，并以四种尺寸对拍 247424 个 INT32 结果和尾部保护区。测试只覆盖本板 exporter 和上述所有权协议。

## 三、把 13 层卷积送入 W8A8 通路

旧接口适合单向量。ONPU_I8_MM 把 M 行矩阵解释成宽 4、高 M/4 的 1×1 卷积。K 按 64 补齐，N 按 32 补齐且至少为 64，M 按 4 补齐。驱动检查 M≤1024、K≤768、N≤1024、MK≤131072、MN≤262144。把命令中的 DPU 输出阶段换成完整 INT32 写回，避免部分和被提前夹到 8 位。

从 [cube.h](../src/cube.h) 读三个索引。输入以 16 通道为一组存放，权重按 32×32 子块打包。INT32 写回把每 32 个输出拆到八个平面，像素号和通道组共同决定落点。布局与写回组合参考 [rocket-userspace 的 RK3576 实现](https://github.com/gregordinary/rocket-userspace/blob/12254e48d965abe50b643109f14f9e0f318eeac6/src/npu_regcmd_rk3576.c#L3398-L3518)，保留其 [MIT 许可](../licenses/rocket-userspace.txt)。

每层先计算一个输入尺度 sx，每个输出通道计算一个权重尺度 sw。尺度取绝对峰值除以 127，全零时取 1。先量化特征图再展开窗口，避免一个像素在多个重叠窗口重复量化。长 K 分成多个块，各块共用尺度。最大点积绝对值不超过 9216×127²，INT32 足够。

对有 BN 的 11 层，把归一化和偏置提前合成两项。最后一个 K 块写出时同时执行反量化、仿射变换及 Leaky ReLU，减少单独遍历。检测头两层只加偏置。视频流内打包一次权重，下一帧按相同层序取回。

```text
gain[j]  = gamma[j] / sqrt(variance[j] + 1e-5)
mul[j]   = sx * sw[j] * gain[j]
shift[j] = bias[j] - mean[j] * gain[j]
v        = sum_int32[j] * mul[j] + shift[j]
output   = max(v, 0.1 * v)
```

INT8 实际走核心 0。上述融合发生在 CPU 的输出循环，NPU 负责点积。CPU 仍做窗口整理、反量化、池化、部分和归并及 NMS。当前主要收益是减少量化、逐层中间遍历及权重驻留空间，实测 INT8 整体仍慢于双核 FP16。160 输入的流式推理，INT8 驻留权重 8859648 字节，FP16 为 17707008 字节。

## 四、复现公开照片推理

使用 Ultralytics 公开样例 [bus.jpg](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg) 和 [zidane.jpg](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/zidane.jpg)。源图不随仓库分发。工具会在原图旁写入同名 .rgb，请在自己的模型目录操作。以下为主机命令，需 Pillow。最后两条 CPU 对照还需 NumPy、PyTorch。

```sh
curl -fL https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg -o models/bus.jpg
curl -fL https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/zidane.jpg -o models/zidane.jpg
python tools/yolo.py models/bus.jpg
python tools/yolo.py models/zidane.jpg
python tools/people.py models people.html
python tools/yolo.py models/bus.jpg models/yolo.weights --log tests/bus-0.log
python tools/yolo.py models/zidane.jpg models/yolo.weights --log tests/zidane-0.log
```

people.html 在本地显示两份存档的框，可切换精度。脚本校验两张 JPEG 的 SHA-256。重新测量时把 .rgb 和 tests/people-run.sh 传入板端实验目录，执行 `sh people-run.sh`。文件后缀 -0 是 FP16，-1 是 INT8。

| 输入 | FP16 人体置信度 | INT8 人体置信度 | 说明 |
|---|---|---|---|
| [公交车街景](../tests/bus-0.log) | 98.29%、95.72%、65.83% | [98.03%、94.64%、59.51%](../tests/bus-1.log) | 两种精度还各检出 1 辆公交车 |
| [双人照片](../tests/zidane-0.log) | 26.04% | [32.52%](../tests/zidane-1.log) | 两种精度均只检出 1 人 |

两张图的 [FP32 街景对照](../tests/bus-reference.log)和 [FP32 双人对照](../tests/zidane-reference.log)与 FP16 的框数相同，最低 IoU 为 0.9995344。这个指标衡量不同实现的一致性。双人照片仍有漏检，不能据此推断数据集精度。
