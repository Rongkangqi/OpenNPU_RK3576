# DshanPi A1 完整固件与自编译内核验证

[内核配置及编译](kernel-lab.md) · [串口摘录](../tests/boot-serial.log) · [板上回读](../tests/boot-custom.log) · [双核调度](parallel.md)

## 1. 先看运行中的内核

在 DshanPi A1 的 root 终端执行下面几条只读命令。

```sh
uname -rm
zcat /proc/config.gz | grep ROCKCHIP_RKNPU
zcat /proc/config.gz | sha256sum
cat /proc/cmdline | tr ' ' '\n' | grep '^initcall_blacklist='
readlink /sys/bus/platform/devices/27700000.npu/driver
```

实测版本为 6.1.75 aarch64。原系统临时跳过驱动时，配置仍显示 `CONFIG_ROCKCHIP_RKNPU=y`。自编译内核显示 `# CONFIG_ROCKCHIP_RKNPU is not set`，没有 initcall 黑名单。独立模块加载前最后一条命令没有输出，加载后指向 opennpu-rk3576。测试特意采用外部模块，方便更新驱动，修改调度器只需重编译模块，不必重刷系统。

板上运行的配置 SHA-256 与编译目录的 .config 相同。系统仍使用板级 Linux、设备树、启动固件和 Buildroot。独立 NPU 路径不调用厂商 RKNPU。整机包包含原厂二进制组件，Git 仓库仅保存构建脚本、源码和测试记录。

## 2. 理解三个文件

| 文件 | 作用 | 使用边界 |
|---|---|---|
| Image | ARM64 内核 | 裸内核，没有板级设备树 |
| boot.img | FIT 容器，含 Image、DTB 和 resource | 仅对应原分区表中的 boot，起始扇区 0x8000，容量 64 MiB |
| update.img | Rockchip RKFW 外层、RKAF 内层及完整分区镜像 | 对应这块 RK3576 eMMC 板的整机恢复，刷写会覆盖原数据 |

**整机刷写前先把需要保留的数据独立备份。不要把 boot.img 当作整机包，或者把 update.img 直接写入 boot。** 已能启动本内核的板只需要编译和加载模块。

本次实验确认过两个容易混淆的问题。

1. 仅在外层放下载用 Loader 时，LYNX 的 openrockcli 会报告缺少内层 bootloader 条目。内层 MiniLoaderAll.bin 与 U-Boot 主程序 uboot.img 也不是同一个文件。
2. 只包含引导参数和 boot 的增量包不能用于整盘擦除。在本板一次整盘操作后，SPL 提示 0x4000、0x5000 两处均为 Not fit magic，无法启动主引导程序。后续使用包含全部分区的原厂包替换其中的 boot，恢复了正常启动。原厂镜像只能恢复系统，不能找回用户原有文件。

还尝试过在这版 U-Boot 中读 ext4 目录和直接从 eMMC 读取测试文件。两条路径分别遇到异常和串口停止响应，故未将它们作为安装步骤。这里不给出手写扇区命令。

## 3. 准备已验证的输入

原始包来自[百问网官方 Buildroot 资源](https://wiki.dshanpi.org/docs/DshanPi-A1/OtherSystem/RockChip-SDK/05-2_Flash2eMMC/)。下面使用 Linux 或 WSL，运行目录为本仓库根目录。准备好带 rkbin、kernel-6.1 和 Linux_Pack_Firmware 的 DshanPi A1 SDK，按[编译实验](kernel-lab.md)先生成关闭 RKNPU 的 Image。还需要 dtc、fdtget、7z、curl、Python 3 和足够的临时空间，建议预留 10 GiB。

```sh
set -eu
SDK="$HOME/100ask-rk3576_SDK"
: "${KDIR:?先设置内核编译输出目录}"
WORK=$(mktemp -d "$HOME/a1-firmware.XXXXXX")
curl -fL https://dl.100ask.net/Hardware/MPU/RK3576-DshanPi-A1/DshanPi-A1_Default_Buildroot.7z -o "$WORK/factory.7z"
echo "65d51c896d8f6283720cc7786efcc9961cf1ca9212b4d9f5c1b8f01b2f4f6131  $WORK/factory.7z" | sha256sum -c -
7z x "$WORK/factory.7z" -o"$WORK"
BASE="$WORK/DshanPi-A1_Default_Buildroot.img"
python3 tools/boot-inputs.py "$BASE" "$WORK/inputs"
grep -Fx '# CONFIG_ROCKCHIP_RKNPU is not set' "$KDIR/.config"
sh tools/pack-boot.sh "$SDK" "$KDIR/arch/arm64/boot/Image" \
  "$WORK/inputs/board.dtb" "$WORK/inputs/resource.img" "$WORK/boot.img"
sh tools/pack-update.sh "$SDK" "$BASE" "$WORK/boot.img" "$WORK/update.img"
python3 tools/verify-update.py "$WORK/update.img" "$WORK/boot.img"
```

[boot-inputs.py](../tools/boot-inputs.py) 先检查原厂文件的完整哈希，之后才使用该版本的 FIT 偏移。本板原始 DTB 与资源分区内容已核对，和从官方包提取的两份文件相同。其他版本更换了分区布局或文件内容时，这些脚本会停止。

[pack-boot.sh](../tools/pack-boot.sh) 复用 SDK 的 boot.its 及 mkimage，指定 arm64、无压缩和 0x800 的数据起点。逐个比较 FIT 内的字节及其 SHA-256。[pack-update.sh](../tools/pack-update.sh) 用 rkImageMaker 和 afptool 解包，仅替换 boot.img，再执行反向解包核对。脚本只生成文件，无 USB 写入操作。

[verify-update.py](../tools/verify-update.py) 在 Windows 或 Linux 上都可运行。它检查 RK3576 标识、外层校验、10 个条目及起始扇区、两份 Loader 是否相同、各原厂文件的 SHA-256、新 boot 与传入文件是否相同。文件校验用于发现误包和传输损坏，不验证发布者身份。

## 4. 怎样看打包结果

| 条目 | 起始扇区 | 本次处理 |
|---|---:|---|
| package-file、parameter、bootloader | 元数据及下载固件 | 复用原厂 |
| uboot | 0x4000 | 复用原厂，可由 SPL 加载 |
| misc | 0x6000 | 复用原厂 |
| boot | 0x8000 | 替换成 39,834,112 字节的 FIT |
| recovery | 0x28000 | 复用原厂，仍为原恢复环境 |
| rootfs | 0x78000 | 复用原厂 Buildroot |
| oem | 0x1c78000 | 复用原厂 |
| userdata | 0x1cb8000 | 复用原厂初始内容 |

LYNX openrockcli 1.3.0 的只读命令为 `openrockcli inspect update.img`。应看到 Chip Tag 3576、Entry Count 10 和完整的表。核实板型、存储介质和备份之后再使用烧录工具，保持供电，启用回读验证。不要把烧录工具的写入成功当成 Linux 启动成功。

本次固件的文件哈希如下。时间戳、工具链和构建目录会影响再次打包的结果。自己构建时应核对自己的产物和板端回读值。

```text
74e8aa13eb1d9d354a7b20b1120b25465739545b73e16710998d1cd75919d61c  factory.img
c6b14f358e5b76db6fcf33f5beae7d6817c37153741da4aa4b89a8eef71401cf  Image
3ba7f757e0bb4972d150db14e887f54854d544b9dec36e20cfff682b2f5941b7  boot.img
2f3d0590e0a08da85b7dac5d9e009dbefb7c4c1d25d82f473cff2b92f81d3834  update.img
```

## 5. 串口和 Linux 双重验收

用 1500000 波特、8N1 查看串口。[本次串口摘录](../tests/boot-serial.log)保留了内核及设备树哈希、启动、分区和根文件系统挂载行。构建主机标识已省略。启动后用 ADB 获得终端，在第一次加载模块之前运行以下只读校验。

```sh
adb push tests/boot-check.sh /tmp/a1-boot-check.sh
size=$(stat -c%s "$WORK/boot.img")
digest=$(sha256sum "$WORK/boot.img" | cut -d ' ' -f1)
adb shell "sh /tmp/a1-boot-check.sh $size $digest"
```

[验收脚本](../tests/boot-check.sh) 只读取实际写入长度，排除分区尾部填充。两次正常启动均得到相同的[回读结果](../tests/boot-custom.log)，内核未携带 RKNPU，未使用黑名单，初始 taint 为 0。随后使用 `python tools/deploy.py --open` 和脚本打印的命令。重启后需重新部署到 /tmp 并加载模块。

本次验证针对内核启动、ADB、NPU 与模型。启动日志可见 I²C 超时和蓝牙控制器报错，没有据此判定所有外设正常。整机恢复后请按需要重新检查与配置其他外设。
