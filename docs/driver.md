# 第十阶段 · 独立用户态驱动与内核任务研究

> 本文保留原系统的研究过程。要从内核层接管设备，请继续阅读[第十一阶段](kernel.md)和[实验手册](kernel-lab.md)。请勿在运行中解绑本板的原厂 RKNPU。

[设备与内存实现](../src/bsp.c) · [ABI 声明](../src/bsp.h) · [硬件探测程序](../examples/inspect.c) · [板端记录](../tests/framework.log) · [计算图库教程](graph.md)

这次把寄存器编码、内存对象管理、任务提交和计算接口做成 liba1.so。应用可以仅链接这个库，自己在 C 中定义计算。库不依赖 RKNN 运行时。内核继续使用这块板上已经绑定的 RKNPU v0.9.7，未替换内核模块、修改设备树或刷机。下文把测量值、从源码推算的值和未来移植工作分开。

## 1. 先观察设备

按 [README](../README.md) 编译。将 bin/inspect 和 bin/liba1.so 复制至板上同一独立目录，在该目录执行

```sh
chmod +x inspect
LD_LIBRARY_PATH=. A1_ABI_TRACE=1 A1_TRACE=1 ./inspect > inspect.log 2>&1
cat inspect.log
```

程序从 /sys/class/drm/card1/device/of_node 读取大端的设备树属性。compatible 必须与本实验相符。寄存器区域通过两个 64 位数描述起点和长度，中断按三个 32 位单元解析。下表的最后一列来自本机 /proc/interrupts。

| 物理核心 | 寄存器窗口起点 | 长度 | 设备树 interrupts | GIC 硬件号 | Linux IRQ |
|---|---|---|---|---|---|
| 0 | 0x27700000 | 0x8000 | 0,247,4 | 279 | 47 |
| 1 | 0x27708000 | 0x8000 | 0,248,4 | 280 | 48 |

设备树的第一项 0 表示 SPI，第二项加 32 得到这两条 GIC 中断号，末项 4 对应高电平触发。Linux 分配的 IRQ 可随系统变化。两行都有 NPU 和 IOMMU 的名字，统计时要结合空闲开发板、ioctl 的完成数以及输出数据交叉验证。inspect 没有访问 /dev/mem 或直接读写 MMIO。

## 2. 让应用掌握缓冲区和任务

从 [src/plan.c](../src/plan.c) 的 a1_plan_new 开始跟踪两个 1×64 乘单位矩阵的任务。核心 0 用正数，核心 1 用负数。程序逐字节验证各 64 个输出。下面链接的是公开的 Rockchip develop-6.1 分支，无法证明它与厂商构建镜像的提交完全一致。以板上探测和实测行为为准。

| 用户态步骤 | 公开内核对照 | 应该跟踪的值 |
|---|---|---|
| 确认设备并打开 card1 | [rknpu_drv.c](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_drv.c) 的 rknpu_action | 查询 0、1、18 得硬件版本、驱动版本、IOMMU。实测 0x46495247、907、1 |
| CREATE | [rknpu_gem.c](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_gem.c) 的 rknpu_gem_create_ioctl | TASK、CMD、X、W、Y 分开创建。请求 DMA32 和默认非缓存映射，TASK 另加内核映射位 |
| MAP 与 mmap | 同文件的 rknpu_gem_map_ioctl | 以 handle 换取映射偏移，用户地址用于 CPU 读写。命令中的 X、W、Y 用设备地址 |
| SUBMIT | [rknpu_job.c](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_job.c) 的 rknpu_submit 与 rknpu_job_subcore_commit_pc | job 中的 task_object 只原样传回内核，task.cmds 指向 CMD 的设备地址。flags=5 表示 PC 模式、阻塞、ping-pong |
| 等待和释放 | 同文件的 rknpu_irq_handler、rknpu_job_done、rknpu_job_wait | 驱动确认中断并唤醒调用者。应用检查完成数、输出和状态，再解除映射并关闭 fd |

**四种值不能混用**。GEM handle 属于打开的文件，映射偏移供 mmap 使用，CPU 指针只适用于当前进程，IOVA 供设备访问。task_object 还属于 BSP 的特殊接口，应用不解释它的值。驱动结构体布局见 [rknpu_ioctl.h](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/include/rknpu_ioctl.h)。本例只接受能完整落在 32 位设备地址范围内的缓冲区。提交前后的 dsb sy 控制访问顺序，改成可缓存映射时还需重新设计缓存同步。

## 3. 从用户态描述符推算 PC 寄存器

在电脑运行 `python tools/pc.py` 读取存档，或 `python tools/pc.py inspect.log` 读取自己的日志。这个[离线脚本](../tools/pc.py)对照真实 ioctl 参数、完成中断和单位矩阵结果，推算内核应写入的两个值。它不采样硬件总线，也不模拟矩阵计算。

| 项目 | 核心 0 | 核心 1 |
|---|---:|---:|
| 核心掩码 | 1 | 2 |
| 命令字数 | 122 | 127 |
| CMD 有效字节 | 976 | 1016 |
| 描述符 count | 118 | 123 |
| 推算 PC_DATA_AMOUNT，偏移 0x14 | 60 | 63 |
| 推算 PC_TASK_CONTROL，偏移 0x30 | 0x70001 | 0x70001 |

命令尾部的四个字在描述符计数中扣除。公开内核按 RK3576 的比例 2，先加回四个字，把 64 位字数除以 2 向上取整，再减 1。故 122 字得到 60，127 字得到 63。单任务时控制字段高位由模式 6 和 ping-pong 位组成，移到高 16 位，再填低位任务数 1。这里是内核启动首个任务时的配置，第二课命令流尾部对同一偏移的写入属于命令流内部。

日志里的 0x300 是可接受的完成中断掩码，返回的 0x100 或 0x200 是单次观察到的状态。不能用相等比较代替掩码判断。离线脚本还检查 48、40、104 字节三种结构体长度以及核心槽位。可以复制日志，将 count=118 改成 120，观察脚本在电脑上拒绝不一致描述符。不要将改动过的描述符送到硬件。

## 4. 独立内核驱动还有哪些工作

当前研究证明了自行组织用户态命令、分配对象和提交任务可行。设备绑定、电源域与时钟、IOMMU 隔离、调度、硬件中断和异常恢复仍由 BSP 完成。另一个可对照的接口是 Linux [rocket_accel.h](https://github.com/torvalds/linux/blob/master/include/uapi/drm/rocket_accel.h)，其对象、提交和同步 ABI 与本库使用的 BSP 不同。板上没有可用的 rocket 设备，本项目没有在该后端运行。也未验证独立内核模块。

后续若替换内核后端，应先取得与板卡匹配的内核源码、配置和可恢复启动介质，验证电源、复位、两路中断和 IOMMU 映射，再用相同的单位矩阵和时序测试建立对照。两套驱动同时控制同一组寄存器会破坏任务所有权。当前示例留在已绑定驱动的 ioctl 边界内。
