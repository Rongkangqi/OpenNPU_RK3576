# 第十一阶段 · 自己写 RK3576 NPU 内核驱动

[自编译内核实测](firmware.md) · [第十二阶段双核并行](parallel.md) · [从源码编译、启动及恢复](kernel-lab.md) · [内核平台驱动](../kernel/platform.c) · [任务执行](../kernel/jobs.c) · [用户接口](../kernel/opennpu_uapi.h) · [实测记录](../tests/open-stock.log)

## 1. 这次把哪些工作移进了内核

先读[第十阶段](driver.md)中对原驱动的研究。同一套矩阵乘法现在可以经过两条路径。选择哪个后端发生在编译期，没有运行失败后自动改用 CPU 或另一套驱动的逻辑。

| 问题 | 原实验 a1 | 独立实验 a1-open |
|---|---|---|
| 打开哪个节点 | /dev/dri/card1 | /dev/opennpu0 |
| 谁注册设备 | Rockchip RKNPU 的 DRM 驱动 | 本项目的 Linux 平台驱动和 misc 设备 |
| 用户提交什么 | BSP 的 GEM 对象和任务描述符 | 有界的算子请求、形状、用户数据指针或本文件的映射偏移 |
| 哪一层生成命令字 | 用户进程 | 本模块的内核代码 |
| 谁分配 DMA 缓冲区 | 厂商 DRM GEM | 本模块调用 Linux coherent DMA API |
| 谁写 PC 寄存器、响应中断 | 原 RKNPU | 本模块的 configure、kick 和 onpu_interrupt |
| 如何判断算对 | 与 CPU 参考结果比较 | 同样比较数值，额外检查模块计数、IRQ 和设备归属 |

独立路径没有打开 DRM 节点，不需要 rknpu 内核导出符号、RKNN、RKLLM 或闭源 NPU 运行库。模块采用 GPL-2.0-only。寄存器编码复用仓库内的 MIT 代码，包含来自 [rocket-userspace](../licenses/rocket-userspace.txt) 的工作。用户态负责数据布局和模型流程。内核自身的时钟、电源域、调压、复位、IOMMU、DMA 和中断子系统仍是硬件工作所必需的基础设施。

使用的是 DshanPi 的 Linux 6.1.75 源码和板级设备树。开源范围是仓库提供的驱动、程序和构建流程。启动固件、DDR 初始化、系统管理固件及板上其余驱动没有被这个模块替换。尚未在上游主线 Linux 上验证。

## 2. 为什么必须先处理设备归属

Linux 平台总线上，设备 27700000.npu 只有一个驱动所有者。原板把 RKNPU 编进了内核。直接 rmmod 无法移除内建驱动。初次试验在原驱动已挂起时尝试解绑，Linux 在进入原驱动 remove 回调前就发生了同步外部异常，开发板需要复位。调用栈包含下列路径。

```text
device_release_driver_internal
  -> rpm_resume
     -> rpm_get_suppliers
        -> rk_iommu_resume
           -> rk_iommu_is_stall_active
```

结合[设备核心](https://github.com/dshanpi/dshanpi-a1-linux-kernel/blob/ae04d9d9b285bb61e71d2a51f163f840edc734ae/drivers/base/dd.c)及 [IOMMU 驱动](https://github.com/dshanpi/dshanpi-a1-linux-kernel/blob/ae04d9d9b285bb61e71d2a51f163f840edc734ae/drivers/iommu/rockchip-iommu.c)，推断是 IOMMU 先于 NPU 所需电源域恢复，寄存器访问无法完成。没有总线级追踪，这个归因仍属于推断。

**在本板不要对挂起的原厂 RKNPU 写 unbind。** 最干净的方案是在编译内核时关闭 CONFIG_ROCKCHIP_RKNPU。已有固件也可以在一次性启动参数里跳过原驱动注册，详见[实验手册](kernel-lab.md)。本模块在注册前检查设备占用和旧 IOMMU 关联，关闭手工 bind、unbind 属性。卸载后旧关联可能仍在，遇到 EBUSY 请重新走一次干净启动流程。

## 3. 从设备树找到硬件

[板级 DTS](https://github.com/dshanpi/dshanpi-a1-linux-kernel/blob/ae04d9d9b285bb61e71d2a51f163f840edc734ae/arch/arm64/boot/dts/rockchip/rk3576-100ask-dshanpi-a1-common.dtsi) 提供供电与使能状态。[SoC DTSI](https://github.com/dshanpi/dshanpi-a1-linux-kernel/blob/ae04d9d9b285bb61e71d2a51f163f840edc734ae/arch/arm64/boot/dts/rockchip/rk3576.dtsi#L2040-L2064) 提供资源。compatible 中沿用 rockchip,rk3576-rknpu 这个硬件标识。使用这一标识不需要链接原厂驱动。

| 资源 | 核心 0 | 核心 1 |
|---|---|---|
| 设备树寄存器基址 | 0x27700000 | 0x27708000 |
| 申请 PC 和 CNA 的范围 | 0x27700000 至 0x27701fff | 0x27708000 至 0x27709fff |
| 申请 CORE 配置页 | 0x27703000 至 0x27703fff | 0x2770b000 至 0x2770bfff |
| 电源域名 | npu0 | npu1 |
| 此板 Linux 中断号 | 47 | 48 |
| 此板版本读数 | 0x46495247 | 0x46495247 |

每个设备树窗口长 0x8000，但偏移 0x2000 和 0x2100 附近属于系统 IOMMU。map_core 只申请用到的页，不会映射整个大窗口。中断号通过 platform_get_irq 解析。DPU 和 PPU 的配置通过命令表送入，不需要应用直接写对应的 MMIO 页。

## 4. 先让电路能工作

顺着 [platform.c](../kernel/platform.c) 中的 resources、power_up、onpu_probe 阅读。

1. 确认设备已有 DMA 类型的 IOMMU 域，取得电源、六路时钟、复位组和 IOMMU 设备引用。将 DMA 地址限制在 32 位，因为当前编码的地址字段只有 32 位。
2. 分别关联 npu0 和 npu1 两个电源域。开启调压器和时钟，恢复两个电源域，解除复位，再恢复 IOMMU 与 NPU 的运行时电源状态。上电顺序影响寄存器是否可访问。
3. 驱动读取实际时钟和电压，若首路时钟高于 300 MHz 则申请降到 300 MHz。若仍超限、时钟为零或电压低于 725 mV，停止探测。本实验没有提高电压。第一次冷启动实测为 198 MHz、750 mV。
4. 读取两核偏移 0 和 4 的值，按版本公式核对。init_banks 选直接写入模式，分别初始化两组 CNA 状态，再交给命令处理器。该顺序参考了公开的 [RK3576 状态初始化](https://github.com/dshanpi/dshanpi-a1-linux-kernel/blob/ae04d9d9b285bb61e71d2a51f163f840edc734ae/drivers/rknpu/rknpu_drv.c#L111-L122)，没有独立证明每个位的含义。
5. 清除残留中断，注册两路共享 IRQ，最后注册权限 0600 的 misc 设备。加载期间保持电源域开启以简化调试。模块在位时拒绝系统休眠，未实现空闲降频和自动门控。

## 5. 从一个 ioctl 走到一次点积

```mermaid
sequenceDiagram
    participant A as a1-open
    participant K as OpenNPU 内核模块
    participant M as DMA 缓冲区
    participant N as NPU
    A->>K: ONPU_RUN 形状与用户指针
    K->>K: 检查参数并锁定所需核心
    K->>M: 拷贝 X、W，准备系数和命令
    K->>N: 配置 PC 并启动
    N->>M: 取命令和操作数，写 Y
    N-->>K: IRQ
    K->>K: 检查状态并唤醒等待队列
    K->>A: 返回 Y、命令字数、状态和耗时
```

[opennpu_uapi.h](../kernel/opennpu_uapi.h) 定义九个 ioctl。第二十一阶段的 ONPU_I8_PAIR 和 ONPU_W4_PAIR 见[双核量化](quant-dual.md)。新增 ONPU_IMPORT、ONPU_I8_MM 和 ONPU_W4_MM 见[相机与量化](video.md)及[语言模型](language.md)。本节讲最初的两个，ONPU_PAIR 见[双核实验](parallel.md)，ONPU_DIRECT 见[映射与自动拆分](fast.md)。ONPU_INFO 返回 40 字节的版本、硬件读数、两个完成计数和故障标志。ONPU_RUN 结构体为 72 字节。接口针对 64 位小端进程，指针通过 8 字节对齐的整数传递。内核只接受有界的形状，应用无法向此接口传入物理地址、任意偏移或命令流。

| 算子 | 传入的维度约束 | X、W 和 Y 的字节数 |
|---|---|---|
| FP16 | m、k、n 均不超过 2048，k 对齐 32，n 至少 64 且对齐 16，m×k ≤ 131072 | 2mk、2kn、4mn |
| W8A8 | m=1，k 对齐 64，n 至少 64 且对齐 32 | k、kn、4n |
| W4A16 | 同上，每字节装两个 4 位权重 | 2k、kn/2、4n |
| CONV8 | m 表示高，width 表示宽，k、n 为补齐至 32 的通道数，kernel 为 1 或 3，relu 为 0 或 1 | 高×宽×k、核面积×k×n、高×宽×n |
| POOL8 | 高宽都是 4 的倍数，k 对齐 16，n 和权重指针为零 | 高×宽×k、无、输入字节数除以 4 |

实际值必须大于零，未使用的字段按 [validate](../kernel/jobs.c) 要求置零。卷积和池化另有面积与通道限制。FP16 可选两个核心，其余算子限定核心 0。高层调用建议使用 [a1.h](../src/a1.h)、[quant.h](../src/quant.h)、[spatial.h](../src/spatial.h)，避免手工排列数据。

以一次 64×64 的 FP16 矩阵乘法为例，输入需要 8192 字节，权重也是 8192 字节。输出为 4096 个 FP32 数，占 16384 字节。用户端先把权重变成 [N/16, K/32, 16, 32] 顺序。内核 reserve 为每块分配可复用的 coherent DMA 缓冲并在尾部留出零填充区域。内核端使用 CPU 映射访问数据，命令表使用 dma_alloc_coherent 返回的设备地址。两者不应互换。

[encode.h](../src/encode.h) 负责 FP16 的基础表，[program.h](../src/program.h) 负责核心 1、量化和空间任务的变体。内核填入当前 X、W、Y 的 DMA 地址。对应的 FP16 写入字是第 036、044、055 项，参阅[逐字表](words.md)。内核全程只处理整数和二进制缓冲，不执行浮点运算。

## 6. PC 怎样读懂 122 个字

下表是 [configure 和 kick](../kernel/jobs.c) 使用的相对偏移。启动协议对照公开的 [rknpu_job.c](https://github.com/dshanpi/dshanpi-a1-linux-kernel/blob/ae04d9d9b285bb61e71d2a51f163f840edc734ae/drivers/rknpu/rknpu_job.c#L272-L374)，执行时不调用该文件中的函数。

| 寄存器 | 本驱动的操作 |
|---|---|
| 0x10 | 先写 1 选直接配置，设置两处指针后写命令缓冲 DMA 地址 |
| 0x1004、0x3004 | 写入 0xE 或 0x1000000E，选择对应的核心配置 |
| 0x14 | 以 128 位为单位，写入向上取整的命令字数除以 2 再减 1。122 字为 60，127 字为 63，143 字为 71，35 字为 17 |
| 0x20、0x24 | 写完成掩码并清除旧状态。乘加路径使用 0x300，池化使用 0xC00 |
| 0x30 | 0x70001，单任务、ping-pong 配置 |
| 0x34 | 单独提交的任务基址字段为 0 |
| 0x08 | 写 1 再写 0，启动处理器 |
| 0x28 | IRQ 回调读取状态，再通过 0x24 确认 |

DMA coherent 保证映射的一致性，写入命令后的 dma_wmb 仍用于约束顺序。启动后进程在 completion 上等待，每次等待上限为 2 秒。中断与 IOMMU 共线，状态为 0 时返回 IRQ_NONE。只有处于 armed 状态的任务才会触发唤醒。FP16 的 0x100 与 0x200 都是可接受的返回位，池化常见 0x400 或 0x800。唤醒后执行 dma_rmb 并将有效输出复制回用户缓冲。当前版本的 elapsed_ns 从 kick 时刻计到等待线程取回状态，包含唤醒延迟。ONPU_PAIR 另有两路 IRQ 时刻用于精确比较。

## 7. 错误处理与可验证边界

- 请求不合法时在提交前返回错误。ONPU_RUN 的用户数据通过 copy_from_user 和 copy_to_user 传递。应用需要有 CAP_SYS_RAWIO，设备节点只给 root 使用。这是教学用实现，尚未做面向不可信多租户的安全审计。
- 第十一阶段的初版和保护版通过一把任务锁串行执行。当前版本已拆分每核 DMA 缓冲和锁，支持 [FP16 双核并行](parallel.md)以及[INT8 和 INT4 双核矩阵](quant-dual.md)。
- 超时或无效中断触发故障隔离，驱动尝试保持复位并拒绝后续计算，防止回收仍在使用的缓冲。没有在板上刻意制造死锁或总线错误来验证这条分支。
- 正常卸载前先关闭所有打开的文件。file_operations 中的 owner 会在文件打开时持有模块引用。移除时先注销 misc 节点，取得任务锁，再注销 IRQ、按依赖顺序挂起设备并释放 DMA 缓冲。
- 目前是固定硬件、固定内核版本的教学驱动。第十三阶段增加了 FP16 共享 DMA 映射，第十四阶段支持只读 DMA-BUF 输入。尚无运行时 DVFS。

可进一步阅读 Linux 官方的 [DMA API 使用说明](https://docs.kernel.org/6.1/core-api/dma-api-howto.html) 和 [外部模块构建说明](https://docs.kernel.org/6.1/kbuild/modules.html)。
