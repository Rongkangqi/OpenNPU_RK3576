# 在 Windows 上开始

[总目录](README.md) · [确认目录](00/01.md) · [安装板端程序](deploy.md) · [扩展素材](assets.md)

## 1　拿到完整项目

- **本地学习包**。将 ZIP 全部解压到一个新文件夹，例如 `D:\NPU\course`。不要在压缩包预览窗口直接运行。解压后的 `bin` 有本次配套 ARM64 程序，`standalone` 有小模型与输入。双击根目录里的 HTML 可以先看教程。
- **GitHub**。进入[项目首页](https://github.com/Rongkangqi/OpenNPU_RK3576)，点绿色的 Code，选择 Download ZIP 并解压。也可以用下方 Git 命令。源码已有测试日志和数字示例，没有预编译程序和第三方大模型。

```powershell
git clone https://github.com/Rongkangqi/OpenNPU_RK3576.git
Set-Location OpenNPU_RK3576
```

打开有 README.md、examples、tests 的文件夹。在资源管理器地址栏输入 `pwsh` 并回车，打开 PowerShell 7。若没有 pwsh，先安装 PowerShell 7 或从已安装的 PowerShell 7 终端用 `Set-Location 'D:\NPU\course'` 进入实际路径。先做[第一项路径检查](00/01.md)。

## 2　看懂本教程的命令

电脑命令放在 powershell 代码块，板端 Linux 命令放在 sh 代码块。每次只选一种，回车后先等输出结束。不要复制提示符、截图里的“执行”函数和输出。`adb shell '...'` 让电脑把引号内的内容送到板上执行。PowerShell 单引号内的两个连续单引号表示一个引号。`&&` 表示前一条成功才继续，`|` 将输出交给后一条处理，`./` 表示当前文件夹。遇到输入提示 `>>` 通常是少了引号，按 Ctrl+C 后整块重贴。

## 3　选好 Python 环境

仅看图文不需要安装。离线验收用 Python 3.9 及以上，先输入 `python --version`，再运行[离线验收](00/03.md)。要复现全套 Python 例子，下面以安装了 Windows Python 启动器和 64 位 Python 3.9 的电脑为例。版本取自本次测试，建议把实验依赖隔离在项目内。若系统只有 `python` 而没有 `py`，并且已选用合适版本，第一行改成 `python -m venv .venv`。

```powershell
py -3.9 -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
python -m pip install numpy==1.26.4 onnx==1.17.0 onnxruntime==1.19.2 pillow
python -m pip install ./python
```

新开窗口后在项目根目录只需重做第二行。用 [00-02](00/02.md) 检查四个版本。安装报错时先看 `python -m pip --version` 是否指向 .venv。模型转换若有不同版本要求，请为它另建环境。

## 4　连接开发板

电脑安装 Android SDK Platform-Tools。把解压后包含 adb.exe 的目录加入路径，例如 `$env:Path = "D:\platform-tools;$env:Path"`。给 DshanPi A1 正常供电，用**可传数据**的 USB 线连接板子的设备端口，等系统启动完成。运行 [00-04](00/04.md) 和 [00-05](00/05.md)。这台板的 Linux 启用了 ADB，其他系统需先确认服务已经启用。

| 现象 | 先做这一项 |
|---|---|
| adb 无法识别 | `Get-Command adb` 应指向 adb.exe，重新检查目录 |
| no devices | 运行 `adb devices`，确认 USB 数据线和接口。公开日志前隐藏设备序列号 |
| offline | 等系统启动完成后重连数据线，重新执行 `adb get-state` |
| 多个目标 | 先只保留这块板，避免把命令发给别的设备 |
| 只有串口 | 使用调试串口，示例为 COM8，实际以设备管理器为准。1500000 波特，8 数据位，无校验，1 停止位，无流控，UTF-8。登录后输入 `uname -rm`。带“板端 Linux”代码的步骤可以直接做，带 --adb 的电脑脚本仍需要 ADB |

下一站是[盘点已有文件](00/06.md)。若手头只有电脑，先读 [03-01](03/01.md)、[18-01](18/01.md)、[20-01](20/01.md) 和 [22-03](22/03.md)。
