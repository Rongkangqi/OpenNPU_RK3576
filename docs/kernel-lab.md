# 第十一阶段实验手册 · 编译、接管、验证与恢复

[完整固件及回读](firmware.md) · [双核并行](parallel.md) · [驱动原理](kernel.md) · [编译记录](../tests/open-build.log) · [板上回归](../tests/open-stock.log) · [卸载记录](../tests/open-unload.log)

新版模块增加了[两种量化并行 ioctl](quant-dual.md)。本次驱动回归见[9312 笔任务](../tests/next-legacy.log)和[64 轮双核对拍](../tests/next-pair.log)。新程序与新模块需配套使用。下文早期存档保留对应版本的验证结果。

## 先读实验边界

板型为百问网 DshanPi A1，RK3576，8 GB，eMMC 上的 Buildroot，Linux 6.1.75，64 位小端。实测 U-Boot 2017.09-231221，串口 COM8，1500000 波特、8N1、无流控。其他内核构建即使版本号相同也可能有 ABI 差异。先保留正常启动途径和板上的工作，再做内核实验。开发板必须能通过实体 RESET 恢复。

本页的临时启动流程不修改 eMMC 启动分区。已实测的两种方式如下。自行编译的固件另见[整机包说明](firmware.md)。

| 模式 | 怎样确认 |
|---|---|
| 使用原厂内核，一次启动跳过 RKNPU | 配置为 y，dmesg 有 initcall rknpu_init blacklisted，驱动目录不存在 |
| 自己构建 Linux 时移除 RKNPU | 配置为 # CONFIG_ROCKCHIP_RKNPU is not set，System.map 不含 rknpu 符号 |

两条路线都保留系统 IOMMU。不要使用强制加载模块、手工写原厂驱动的 unbind 或更改 IOMMU 开关。第一次直接解绑时，板上 IOMMU 在恢复期间触发内核异常，已通过实体复位恢复。后面的验证使用干净启动。另一次额外尝试中，现有 U-Boot 读取 ext4 目录触发异常，故本手册不把直接从该文件系统加载测试镜像作为复现步骤。

## 1. 编译内核与独立模块

以下命令在 Linux 或 WSL 中执行，从本仓库根目录开始。建议将 Linux 源码与内核输出放在 Linux 原生文件系统。实测 Ubuntu 24.04，GCC 13.3.0，binutils 2.42。板端原系统使用 Arm GCC 10.3.1。仓库配置从原机 /proc/config.gz 导出，关闭 RKNPU 后执行 olddefconfig、savedefconfig 并重新生成核对。请使用独立构建目录，不要覆盖自己已有的 .config。

需备好 GNU make、GCC、aarch64-linux-gnu 交叉工具链、bc、bison、flex、libelf 和 OpenSSL 开发包、kmod、curl、Python 3。Ubuntu 可先用 apt 的模拟安装查看是否与你已有的多架构工具链冲突。

```sh
set -eu
REPO="$PWD"
BASE=$(mktemp -d "$HOME/a1-build.XXXXXX")
export ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu-
export KDIR="$BASE/out"
REV=ae04d9d9b285bb61e71d2a51f163f840edc734ae
mkdir -p "$BASE/linux" "$KDIR"
curl -fL "https://codeload.github.com/dshanpi/dshanpi-a1-linux-kernel/tar.gz/$REV" -o "$BASE/linux.tar.gz"
echo "828cde58a34e5cd5031f36f465a8d5122e5bf33d7a48c9b7f2f24d08d1b1050b  $BASE/linux.tar.gz" | sha256sum -c -
tar -xzf "$BASE/linux.tar.gz" --strip-components=1 -C "$BASE/linux"
cp kernel/configs/dshanpi_a1_defconfig "$KDIR/.config"
make -C "$BASE/linux" O="$KDIR" olddefconfig
grep 'CONFIG_ROCKCHIP_RKNPU' "$KDIR/.config"
make -C "$BASE/linux" O="$KDIR" -j8 Image modules
sh tools/build-module.sh
```

内核取自 [DshanPi 官方仓库固定提交](https://github.com/dshanpi/dshanpi-a1-linux-kernel/tree/ae04d9d9b285bb61e71d2a51f163f840edc734ae)。如上游改变压缩包生成方式导致归档哈希不同，请核对固定提交和源码。完整编译会生成 Module.symvers，便于 modpost 检查符号。仅执行 modules_prepare 得不到这份完整清单。

| 文件 | 作用 |
|---|---|
| $KDIR/arch/arm64/boot/Image | 裁掉厂商 NPU 驱动后的 Linux 内核，无法直接当成整块板的固件刷写 |
| $KDIR/System.map | 内核静态符号清单 |
| bin/opennpu_rk3576.ko | 本项目的外部模块 |
| kernel/opennpu_uapi.h | 内核与程序共享的二进制协议 |

可以独立查验构建依赖。最后两条命令正常应没有匹配行。

```sh
modinfo bin/opennpu_rk3576.ko
aarch64-linux-gnu-nm -u bin/opennpu_rk3576.ko
grep -i rknpu "$KDIR/System.map" || true
aarch64-linux-gnu-nm -u bin/opennpu_rk3576.ko | grep -Ei 'drm_|rknpu|rk_iommu|rockchip_' || true
```

实测模块 vermagic 为 `6.1.75 SMP mod_unload aarch64`。模块路径、构建目录和工具链可能影响文件哈希。不要忽略 modpost 依赖错误、Unknown symbol、签名错误或版本不匹配提示。若使用自己的内核，请重新为该内核配置编译模块。

## 2. 编译用户态程序

在 Linux 上用 `make open CC=aarch64-linux-gnu-gcc`，或用 Zig 0.13.0 执行下列命令。Windows 也可以运行 README 中的 build.ps1，脚本会同时构建原后端和独立后端，内核模块仍需上一步的 Linux 构建环境。

```sh
make open CC="zig cc -target aarch64-linux-gnu.2.28"
```

| 产物 | 说明 |
|---|---|
| a1-open | 独立驱动命令行，FP16 默认使用 ONPU_DIRECT |
| liba1-open.so | 独立后端的动态库 |
| compute-open | 链接独立库的残差与流式 FIR 示例 |
| open-abi | 直接调用新 ioctl，检查错误码和多进程结果 |
| open-import | DMA-BUF 只读导入与多行 INT8 核对 |
| a1-graph | 运行 Python 编译的静态矩阵图 |
| open-dma | 映射边界、两核共读权重与文件隔离 |
| open-pair | ONPU_PAIR 两核时间对照和逐个输出比对 |

## 3. 在原系统上做一次性启动验证

原厂内核中的驱动通过 late_initcall(rknpu_init) 注册。内核的 [initcall_blacklist 实现](https://github.com/dshanpi/dshanpi-a1-linux-kernel/blob/ae04d9d9b285bb61e71d2a51f163f840edc734ae/init/main.c#L1182-L1251) 依赖 CONFIG_KALLSYMS。本板具备这个选项。以下流程仅适用于匹配的开发板和 U-Boot 版本。

1. 串口终端设置为 1500000、8N1。板上保存工作，执行 sync 后正常 reboot。在 U-Boot 主程序出现时连续按 Ctrl+C。本机 bootdelay 为 0，需提前开始。看到 `=>` 后停下。
2. 用 printenv 检查现有启动命令与参数。确保没有同名的 initcall_blacklist 参数，正常启动使用 eMMC 的 boot_fit 路径。
3. 在 U-Boot 控制台依次执行以下命令。**不要执行 saveenv**，也无需写分区。

```text
printenv bootcmd bootargs
setenv bootargs "${bootargs} initcall_blacklist=rknpu_init"
printenv bootargs
run bootcmd
```

电脑端另有 [串口辅助脚本](../tools/boot-once.py)。安装 pyserial 并关闭占用串口的终端，先执行 `python tools/boot-once.py COM8`，再让板子重启。脚本只监听下一次启动，在匹配的 U-Boot 提示符临时追加参数，不负责重启、持久保存环境或安装模块。首版使用分步串口命令。保护版复测使用此脚本，在本板实际确认了临时启动参数和 dmesg 记录。脚本退出后若仍停在 U-Boot 控制台，可复位恢复默认启动。

4. 登录 Linux，检查原驱动没有注册。串口打印了启动参数，只能说明 Linux 收到了参数。实际是否跳过初始化还要在板上检查 dmesg 和设备归属。若使用自行编译的禁用版内核，可跳过上面的 U-Boot 参数和黑名单检查，先确认配置中已经关闭 RKNPU。

```sh
uname -rm
zcat /proc/config.gz | grep ROCKCHIP_RKNPU
dmesg | grep 'initcall rknpu_init blacklisted'
ls /dev/dri
test ! -d /sys/bus/platform/drivers/RKNPU && echo no_vendor_driver
test ! -L /sys/bus/platform/devices/27700000.npu/driver && echo device_free
test ! -L /sys/bus/platform/devices/27700000.npu/iommu_group && echo fresh_device
```

本板 display 驱动仍保留 card0。若看到原 NPU 的 card1、设备已绑定或旧 iommu_group 仍在，停止本次加载，检查启动参数。不要通过现场解绑抢占设备。

## 4. 部署与测试

在电脑上执行 `python tools/deploy.py --open`。脚本通过 ADB 检查板型和设备归属，在板上 /tmp 新建私有目录并逐个验证 SHA-256。它会打印下一步命令，不会自动加载内核模块。若已按 [YOLO](yolo.md) 和 [Qwen](qwen.md) 备好五个外部文件，可以改用 `python tools/deploy.py --open --models 模型目录`。多个 ADB 设备时另加 -s 和设备编号。

进入板端打印出的目录后，依次执行

```sh
insmod ./opennpu_rk3576.ko
readlink /sys/bus/platform/devices/27700000.npu/driver
dmesg | grep opennpu
./a1-open probe
A1_TRACE=1 ./a1-open smoke
./open-abi
sh pair-run.sh 64 > pair.log 2>&1
LD_LIBRARY_PATH=. ./compute-open
sh open-run.sh > open.log 2>&1
tail -6 open.log
```

`open-run.sh` 固定使用 `A1_MODE=copy` 以复核历史计数。测试新版映射和双核模型时按[第十三阶段](fast.md)另跑 `fast-run.sh`。

五个模型文件齐全后可运行 `sh open-run.sh --models > open-full.log 2>&1`。将日志通过 adb pull 取回电脑，用下面的命令复核。最后一条只在本机 bin 目录中的构建产物与板端相同的情况下使用。

```sh
python tests/open-check.py
python tests/open-check.py --unload tests/open-unload.log
python tests/open-check.py tests/open-guard.log --unload tests/open-guard-unload.log
python tests/open-check.py open-full.log --bin bin
```

在单独查看模型结果时，可分别执行 `./a1-open yolo yolo.weights dog.rgb` 和 `./a1-open qwen qwen.bin zh.txt 12`。模型准备和 PyTorch 验证步骤与原来相同。

## 5. 理解测试记录

### 源码和二进制的对应关系

| 版本 | 模块 SHA-256 前 12 位 | 实证范围 |
|---|---|---|
| [完整板测的源码](https://github.com/Rongkangqi/OpenNPU_RK3576/tree/e3dbda13380ed6f61c920edd9ac425b939a01c4d) | `57f1cf9d2242` | 完整计算、模型、卸载。按原构建目录重编译，文件和板测哈希一致 |
| 增加接管检查后 | `aca324c787d2` | 在旧 IOMMU 关联仍存在时加载返回 EBUSY。未重新跑全套计算 |
| 使用仓库构建脚本编译的保护版 | `3ed961c8609a` | [完整复测](../tests/open-guard.log)通过 9312 笔任务并[正常卸载](../tests/open-guard-unload.log)。随后再次加载被拒绝，返回 EBUSY |

引入保护时，内核代码只修改了驱动注册和手动绑定属性。上述保护版对应 [9b882b5](https://github.com/Rongkangqi/OpenNPU_RK3576/tree/9b882b51ed57dca47f8bec7d11288e7b38381ddf)，这几份存档仍使用当时的串行调度。为复核归档原始输出可使用不加 `--bin` 的命令。若本机是新构建的模块，直接拿它对照旧日志的 `--bin` 校验会按预期报错。请用同一次实际部署的日志和文件做校验。

[实测日志](../tests/open-stock.log)记录了原厂内核跳过 rknpu_init 后的运行。新版的[独立内核回归](../tests/open-custom.log)和[再次启动记录](../tests/open-reboot.log)不需要临时跳过原厂驱动。复核脚本同时检查绑定关系、任务字数、中断状态、核心计数增量、输出以及模型对照。4096 是外部模块加载后的内核 taint 值，含义是加载了树外模块。这里没有清除标志，也没有使用强制加载。非本套环境若另有树外模块或告警，需独立核查。

| 用例 | 核心 0 | 核心 1 | 判断方法 |
|---|---:|---:|---|
| 非法请求 | 0 | 0 | 16 个错误请求返回预期 errno，完成数不变 |
| 多进程 | 64 | 64 | 4 个进程各发 32 笔，比较 8192 个数 |
| 矩阵与三个入门示例 | 99 | 0 | 5 组矩阵、数字分类、微型语言模型、FIR |
| 量化、Tensor、空间算子 | 31 | 0 | 14、5、12 笔，检查量化误差及逐点输出 |
| 双核调用接口 | 121 | 101 | 保护版由主机异步发起、驱动串行执行。新版允许两核并行 |
| 计算图 | 59 | 3 | 5 种配置与流式 FIR |
| YOLO | 300 | 0 | 13 层卷积，4 个候选框与已有对照相同 |
| Qwen 中文与英文 | 8470 | 0 | 14 步，每步 605 笔，核对 ID 和获选分数 |
| **完整回归** | **9144** | **168** | **合计 9312 笔** |

注意计数为同一轮前后的差值。pair-run.sh 的独立时序测试不计入这 9312 笔。只运行基础组时为 374 和 168。中断是共享线，若有其它任务或 IOMMU 故障，请先排查内核日志。

## 6. 卸载与恢复

结束使用此设备的进程，再执行以下命令。

```sh
rmmod opennpu_rk3576
test ! -e /dev/opennpu0 && echo removed
grep 2770 /proc/interrupts
cat /sys/devices/platform/27702000.iommu/power/runtime_status
```

[实测卸载](../tests/open-unload.log)中节点消失，IRQ 的 OpenNPU 名字消失，IOMMU 为 suspended。卸载不会使启动时跳过的原驱动重新出现。需要继续做独立实验时重新进行一次干净启动。仅当使用临时黑名单时，正常重启且不打断 U-Boot 即恢复原驱动。若已安装关闭 RKNPU 的自编译内核，重启后仍是该内核，恢复原系统需使用自己的原机备份。

若出现超时、poisoned=1、Oops 或外部总线访问异常，停止提交并保留串口日志。软件无法恢复时需按 RESET。不同板卡、其它 BSP、休眠恢复、错误强制注入和性能极限均未覆盖。
