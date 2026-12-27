# 缺少板端程序时怎样补齐

[总目录](README.md) · [电脑准备](setup.md) · [检查文件](00/06.md) · [准备模型](assets.md)

本页是条件式安装说明。99 张步骤截图使用已部署的 DshanPi A1，安装命令按需要选择。本次编写没有重刷系统或覆盖已有程序。

## 1　先分清设备归谁

在电脑的项目根目录运行。三行只读取信息，输出示例分别见 [02-01](02/01.md)、[02-02](02/02.md)、[11-01](11/01.md)。

```powershell
adb shell 'zcat /proc/config.gz | grep RKNPU'
adb shell 'readlink /sys/bus/platform/devices/27700000.npu/driver'
adb shell 'ls -l /dev/opennpu0'
```

- **链接末尾是 opennpu-rk3576，设备节点存在**。驱动已就位，跳过加载。缺应用看第 2、3 节。
- **显示厂商驱动或配置不明**。停在电脑练习。原厂示例 `a1` 与独立版 `a1-open` 不能混用。曾经在线解绑导致内核异常，切勿写 unbind、强制装载或直接改时钟。要保留原系统可从[早期入门](../lesson-01.md)开始。
- **定制内核关闭 RKNPU，设备尚未绑定**。先读[内核实验手册](../kernel-lab.md)核实内核构建、配置、模块、板型和恢复路径。仅同一份构建配套的模块才能进入第 4 节。版本号同为 6.1.75 仍可能不兼容。

## 2　准备应用文件

在电脑上执行 `Test-Path bin/a1-open`。如果学习包里已存在，可跳过编译。只有源码时，按项目实测环境准备 Zig 0.13.0，下面路径替换成自己的 zig.exe。脚本会在 bin 写入一套用户态程序，已有自编译版本请先另存。编译完应看到多个文件的 SHA256。

```powershell
.\build.ps1 -Zig C:\zig\zig.exe
Get-ChildItem bin -Name
```

`build.ps1` 不生成 Linux 内核模块。只需要前三十一阶段中的小模型实验时，源码用户还可用以下命令生成第 24、27 阶段的输入。已解压 standalone 的读者跳过。

```powershell
python tests/standalone.py prepare standalone
```

## 3　只向缺少文件的新目录部署

`/opt/opennpu-31` 存放应用和小模型。`/tmp/opennpu-a1` 是测试工作区，重启可能清空。`/opt/opennpu-23` 保留早期照片和提示词。它们都是本教程的示例路径。只有目录不存在时，才运行对应块。若已经有同名目录，先用 00-06 检查，缺哪个只传哪个。`adb push` 会替换同名文件。没有写入权限时请用自己有权限的目录并同步修改命令中的路径。

**常驻应用与数字分类**，从电脑执行。若 mkdir 报错，先停止，确认目标没有已有文件。

```powershell
adb shell 'mkdir /opt/opennpu-31'
if ($LASTEXITCODE -ne 0) { throw '请先检查目标目录' }
foreach ($n in 'a1-open','a1-graph','a1-onnx','a1-sdk-test','a1-cpp','liba1-open.so') {
    adb push "bin/$n" /opt/opennpu-31/
    if ($LASTEXITCODE -ne 0) { throw $n }
}
adb push examples/digits.onnx /opt/opennpu-31/
adb push examples/digits.0.f32 /opt/opennpu-31/
adb push examples/digits-run.sh /opt/opennpu-31/
adb push tests/conversation.txt /opt/opennpu-31/
adb shell 'cd /opt/opennpu-31 && chmod 700 a1-open a1-graph a1-onnx a1-sdk-test a1-cpp'
```

若板上执行脚本出现文件名末尾带 `\r` 或 bad interpreter，确认脚本以 LF 换行保存后重传。需要残差和 MLP 模型时再执行下列命令。目标 standalone 应当不存在，传完直接在该目录下看到 residual.onnx。

```powershell
adb push standalone /opt/opennpu-31/standalone
adb shell 'ls /opt/opennpu-31/standalone'
```

**断电后补回临时测试工具**，第 10、11、12、13、14、21、22 阶段用到。

```powershell
adb shell 'mkdir -m 700 /tmp/opennpu-a1'
if ($LASTEXITCODE -ne 0) { throw '请先检查临时目录' }
foreach ($n in 'a1-open','liba1-open.so','compute-open','open-abi','open-pair','open-import','open-dma','open-quant') {
    adb push "bin/$n" /tmp/opennpu-a1/
    if ($LASTEXITCODE -ne 0) { throw $n }
}
adb shell 'cd /tmp/opennpu-a1 && chmod 700 a1-open compute-open open-abi open-pair open-import open-dma open-quant'
```

## 4　仅在确认匹配且尚未加载时处理模块

先查 `adb shell 'ls /opt/opennpu-31/opennpu_rk3576.ko'`。若没有模块，从第 1 节确认配套的构建输出复制到该目录。例如 `adb push bin/opennpu_rk3576.ko /opt/opennpu-31/`。有模块时不要重复传，先确认版本。备好串口与物理复位途径。只有在配置、构建和设备归属都确认无误后，才能在板端 Linux 执行下面的加载操作。

```sh
cd /opt/opennpu-31 && test ! -e /dev/opennpu0 && test ! -L /sys/bus/platform/devices/27700000.npu/driver && zcat /proc/config.gz | grep -qx '# CONFIG_ROCKCHIP_RKNPU is not set' && insmod ./opennpu_rk3576.ko
```

insmod 成功时可能没有文字输出。检查 `dmesg | tail -n 30`，再做 [01-01](01/01.md) 与 [01-02](01/02.md)。若出现 invalid module format、unknown symbol 或设备已占用，停下来核对内核与模块，不要强制继续。没有匹配模块时按[源码构建](../kernel-lab.md)操作。刷整包会覆盖存储，另见[固件与恢复](../firmware.md)。

## 5　最短验收

只做 [01-02 矩阵乘法](01/02.md) 和 [23-02 数字分类](23/02.md)，两者都无需第三方模型。想跑照片、回放和对话时再去[素材准备](assets.md)。
