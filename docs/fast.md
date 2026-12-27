# 第十三阶段 · 让两个 NPU 核共同完成一次推理

[映射接口](../kernel/opennpu_uapi.h) · [内核映射](../kernel/platform.c) · [提交与中断](../kernel/jobs.c) · [用户态拆分](../src/dma.c) · [板测原始数据](../tests/fast.log)

## 1. 先看三组测量

板子为 DshanPi A1，Linux 6.1.75 编译时关闭了 CONFIG_ROCKCHIP_RKNPU。使用同一版模块、同一个 a1-open 和相同输入，每个组合测三次。表内为单次演示总耗时的中位数，单位为毫秒，越小越好。

| 任务 | copy 单核复制 | single 单核 DMA | auto 双核 DMA | copy / auto | single / auto |
|---|---:|---:|---:|---:|---:|
| YOLOv3-tiny，416×416，一张图 | 1420.485 | 467.000 | 336.929 | 4.22× | 1.39× |
| Qwen2.5-0.5B 中文，生成 6 步 | 5234.537 | 3935.858 | 2892.448 | 1.81× | 1.36× |
| Qwen2.5-0.5B 英文，生成 8 步 | 6942.175 | 4953.204 | 3513.631 | 1.98× | 1.41× |

想知道第二颗核的贡献，请读最右一列。single 和 auto 共享数据整理、权重缓存和 DMA 路径。copy 到 auto 的差异还包括 YOLO 输入重排优化、Qwen 权重复用等。这里没有单独测量一次内存复制的成本。

[测试脚本](../tests/fast-run.sh)每轮轮换三种模式的顺序，每个样本重启应用进程。DEMO_MS 用 CLOCK_MONOTONIC 包住整个演示函数，包含打开文件、首次准备权重、CPU 运算、结果指纹和资源释放。输入和模型已放在板上 /tmp，测试前读过文件计算 SHA-256。计时不含电脑端图像转换、分词、ADB 传输或进程启动。三轮样本较少，例如 auto 的 YOLO 为 333.557、336.929、391.006 ms。这些数据只描述本板和本组输入。

Qwen 的首步同时处理提示词并建立权重缓存。去掉首步，按每次运行的剩余步数除以剩余 STEP 时间之和，取三次的中位数。

| 增量解码，token/s | copy | single | auto |
|---|---:|---:|---:|
| 中文 | 1.190 | 2.094 | 3.320 |
| 英文 | 1.187 | 2.081 | 3.396 |

## 2. 什么地方实现了零拷贝

从 [ONPU_RUN 的旧流程](kernel.md)开始看。应用有一份 X、W、Y，内核另有一份。每次提交需要复制输入和权重，完成后还要复制结果。新接口让用户进程与 NPU 访问同一批 DMA 页。

```text
应用写 X 和 W → mmap 共享页 ← NPU 读 X 和 W
应用读 Y      ← mmap 共享页 ← NPU 写 Y
应用发 ONPU_DIRECT → 内核校验偏移 → 生成命令 → 启动 → 等待 IRQ → 返回
```

1. open 创建独立的 onpu_file。onpu_mmap 用 dma_alloc_coherent 分配数据页，再用 dma_mmap_coherent 建立用户地址映射。IOMMU 为硬件提供 DMA 地址。应用只见映射指针和文件内偏移。
2. mmap 文件偏移为槽号乘 16 MiB，每次最多映射 16 MiB，最多 96 槽。用户库按需申请整槽。槽 0 中 X 从 0 开始，Y 从 512 KiB 开始，临时 W 从 8 MiB 开始。Qwen 额外使用槽 1 至 62。
3. 一次 ONPU_DIRECT 复制 56 字节控制结构。count 为 1 或 2，每核收到六个 32 位整数 m、k、n、x、w、y。后三项为字节偏移。内核确认形状、64 字节对齐、槽存在、完整区间在槽内。两核可共读 X 或 W，任一 Y 都不能覆盖其他有效区间。
4. 内核把槽的 DMA 基址加上槽内偏移，写进 [122 字命令表](words.md)。命令和寄存器均不映射给应用。两核按核号顺序加锁，准备好两份命令再依次启动。dma_wmb 约束发射前写入顺序，两个 completion 完成后用 dma_rmb 约束读取。直接路径跳过张量的 copy_from_user 和 copy_to_user。
5. ioctl 是同步的。调用方在返回前不得改写输入、权重或读取正在写入的结果。只在成功返回后使用 Y。coherent 解决可见性，调用方仍须管理线程间的访问顺序。

每个独立 open 有自己的槽表。映射要求 MAP_SHARED，禁止执行和 fork 继承映射。槽只分配一次，即使 munmap 也要等最后一个文件引用消失才回收。反过来，先 close 时映射本身仍持有文件引用。设备出现故障后拒绝新任务，相关缓冲隔离到设备清理时。仅限有 CAP_SYS_RAWIO 的可信程序，未做多租户审计或硬件挂死注入。

这里的零拷贝范围是 **FP16 任务提交时的用户态与内核态张量传输**。从普通 FP32 数组转换、从文件首次填充缓存、拼回输出等仍需 CPU 读写。本课记录第十三阶段。后续增加了[相机导入和 INT8](video.md)及[INT4 权重映射](language.md)。整个网络仍有 CPU 数据处理。

## 3. 如何自动决定拆哪一维

设 X 为 M×K，W 为 K×N，Y 为 M×N。X 和 W 每项 2 字节，Y 每项 4 字节。K 补成 32 的倍数，N 至少为 64 并补成 16 的倍数。先按硬件容量分块，再对每个块执行 [a1_dma_left 和 a1_dma_run](../src/dma.c)。下面的 M、K、N 都是当前块的尺寸。

| 条件，按顺序判断 | 两核如何分工 | 核 1 相对核 0 的偏移，单位为字节 |
|---|---|---|
| auto 且 N ≥ 128 且（M = 1 或 N ≥ 256） | 列拆分，L = floor(N/32) × 16 | X 不变，W 加 2×K×L，Y 加 4×M×L |
| auto 且未选列拆分，M ≥ 2 | 行拆分，T = floor(M/2) | X 加 2×T×K，W 不变，Y 加 4×T×N |
| 其余情况 | 核 0 计算整个块 | 不提交核 1 |

**单行也能并行。** 以 split 测试中的 1×65×143 为例，补齐后为 1×96×144。两个核分别算 64 列和 80 列，共用同一行 X。W 按 [N/16][K/32][16][32] 存放，所以右半块从第 12288 字节开始，右侧输出从第 256 字节开始。最后忽略第 144 列的填充。这就是单 token 投影也能使用两核的原因。

**行拆分直接拼接。** 7×33×65 补为 7×64×80，上三行交给核 0，下四行交给核 1。两核共用 W，核 1 的 X 偏移为 384 字节，Y 偏移为 960 字节。两段结果天然组成一张行主序矩阵。

列拆分且 M 大于 1 时，内存中先存完整的左矩形，再存完整的右矩形。读第 i 行第 j 列时，左侧索引为 i×L+j，右侧索引为 M×L+i×(N−L)+(j−L)。把两段直接当成 M×N 行主序矩阵会使行与列错位。跨核不拆 K，避免引入新的部分和归并及舍入顺序变化。模型原有的长 K 分段与累加仍保留。

这是一条基于形状的经验规则，未对所有小矩阵搜索最优阈值。它用于独立后端的 a1_mm、YOLO 和 Qwen。指定核心的 A1Plan、INT8、INT4、原生卷积和池化沿用各自的旧路径。

## 4. 两个模型怎样接入

[YOLO](../src/yolo.c) 把输出像素看成 M，卷积核窗口展开为 K，输出通道为 N。direct_conv 直接把 Darknet 权重从 [N,K] 打包进 DMA 槽。每个 K 分段只计算一次采样偏移表，内部像素复用偏移，边界像素按坐标补零。CPU 在采样时直接写 FP16 输入，读回 FP32 分块结果后累加。13 层卷积共 300 个逻辑块，其中按行拆 259 个、按列拆 41 个。两核各完成 300 笔。归一化、激活、池化、检测框解码和 NMS 仍由 CPU 完成。

[Qwen](../src/qwen.c) 的每次 forward 按固定顺序访问 605 个投影权重块，包括词表投影。首次遇到一块时把已打包的权重写到 DMA 槽并记录偏移。后续每步把 cursor 归零，按相同顺序复用偏移。该缓存仅适用于本进程同一份不可变模型、固定遍历顺序。更换模型或改变分支顺序时必须重建。KV Cache 另存于 CPU 内存，注意力和采样仍在 CPU 上执行。

| 输入 | 逻辑块 | 按行拆 | 按列拆 | 核 0 / 核 1 完成数 |
|---|---:|---:|---:|---:|
| 中文 | 3630 | 48 | 3582 | 3630 / 3630 |
| 英文 | 4840 | 48 | 4792 | 4840 / 4840 |

Qwen 驻留权重为 987922432 字节，含工作区和槽内余量共分配 63×16 = **1008 MiB** DMA 空间，还要为模型文件和系统预留内存。single 也会保留权重。内存紧张时显式设置 A1_MODE=copy，映射失败时程序会报告错误。程序退出后释放本次映射和权重缓存。

## 5. 在开发板复现

无需开发板即可在仓库根目录运行以下命令，使用 Python 标准库复核存档。

```sh
python tests/fast-check.py
python tests/open-check.py tests/fast-legacy.log
python tests/pair-check.py tests/fast-pair.log
```

上板前按[内核实验手册](kernel-lab.md)构建匹配的模块与程序。准备[照片和 YOLO 权重](yolo.md)及[Qwen 权重和提示词](qwen.md)。本次使用关闭原厂 RKNPU 的[自编译内核](firmware.md)。请勿在线解绑原厂驱动。新程序需要含 ONPU_DIRECT 的模块，旧版模块只能使用 copy。不要在模块已加载时再次 insmod。

电脑执行 `python tools/deploy.py --open --models 模型所在目录`，进入 adb shell 后切到脚本输出的临时目录。下列命令从干净启动、模块尚未加载的状态开始。

```sh
insmod ./opennpu_rk3576.ko
./a1-open probe
./open-dma
A1_TRACE=1 ./a1-open split
./a1-open yolo yolo.weights dog.rgb
./a1-open qwen qwen.bin zh.txt 12
A1_MODE=single ./a1-open qwen qwen.bin prompt.txt 12
A1_MODE=copy ./a1-open yolo yolo.weights dog.rgb
```

查看 DMA 行的 jobs、rows、cols 和 resident。jobs 是每核实际完成数，rows 和 cols 统计采用该拆分方式的逻辑块数。若只想重跑测试，保持模块加载且避免其他进程使用 NPU，在同一目录执行以下命令。

```sh
(
    set -e
    sha256sum opennpu_rk3576.ko a1-open open-dma
    ./a1-open probe
    ./open-dma
    A1_TRACE=1 ./a1-open split
    ./a1-open probe
    cat /proc/sys/kernel/tainted
) > dma-check.log 2>&1
sh fast-run.sh > fast.log 2>&1
sh open-run.sh --models > fast-legacy.log 2>&1
sh pair-run.sh 64 > fast-pair.log 2>&1
```

用 adb pull 取回四个日志到电脑仓库根目录。用本次部署的 bin 目录校验哈希。模块重新编译后哈希可能变化，请勿混用不同构建的日志。

```sh
python tests/fast-check.py fast.log --dma dma-check.log --bin bin
python tests/open-check.py fast-legacy.log --bin bin
python tests/pair-check.py fast-pair.log --bin bin
```

## 6. 如何区分结果正确、两核参与和时间重叠

- [DMA 边界测试](../tests/open-dma.c)覆盖 5 个映射错误、1 个跨文件请求和 9 个非法提交。随后两核共读单位矩阵 128 轮，比对 16384 个输出，检查文件隔离及先关闭文件再解除映射。[五个拆分样例](../tests/dma-check.log)覆盖单核回退、奇数行、不等宽列和多块输入，最大绝对误差均为 0。
- [模型复核脚本](../tests/fast-check.py)逐次检查两个硬件完成计数和 IRQ 47、48 在各 CPU 上的增量。三种模式、三个输入、三轮共 27 次，taint 始终为 4096，仅标识树外模块，poisoned 为 0。4 个检测框和 14 步生成记录均与旧存档相符。
- A1_PROOF=1 还会对两个检测头合并后的 FP32 字节序列、每步全部 151936 个 logits 分别计算 FNV-1a 64 位指纹。三种模式的指纹一致。指纹用于回归比较，有碰撞可能，不能代替逐元素误差分析。
- 中断增量说明两核都参与了计算。另用共用底层发射逻辑的 [ONPU_PAIR 实验](parallel.md)检查执行重叠。[本次 64 轮](../tests/fast-pair.log)均观测到两核同时等待完成，从启动到最后 IRQ 的串并行耗时中位数比为 1.985。没有对每个模型块单独记录重叠时间。
- [旧接口复测](../tests/fast-legacy.log)由 open-run.sh 固定为 copy，完成 9312 笔任务。这样可与前两阶段的历史计数直接比较。
