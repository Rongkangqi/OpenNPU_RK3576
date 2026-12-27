# 第九阶段 · 在板上运行 Qwen2.5-0.5B-Instruct

> 本课保留原系统实验及数据准备步骤。使用独立驱动时，请接着阅读[第十三阶段的 DMA 映射与双核推理](fast.md)。

[板端推理](../src/qwen.c) · [主机打包与校验](../tools/qwen.py) · [中文记录](../tests/qwen-zh.log) · [英文记录](../tests/qwen.log)

目标是跟着一个 token 看完 24 层 Transformer，理解预填充和增量解码为什么能共用同一套矩阵指令。模型来自 [Qwen 官方 Q8_0 GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)，分词来自 [官方 tokenizer.json](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer.json)。文件由读者按模型发布条款自行获取。本仓库没有重发权重。

## 在电脑上准备

实测 Python 3.9，主机需要几 GB 内存，留出约 2 GB 存放两份模型。使用 Linux shell，Windows 下载时用 curl.exe，生成文本时按下方 PowerShell 写法保存为 ASCII。

```sh
python -m pip install gguf==0.17.1 numpy==1.24.3 tokenizers==0.20.1 torch==2.0.1
curl -fL https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/master/qwen2.5-0.5b-instruct-q8_0.gguf -o qwen.gguf
curl -fL https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct/resolve/master/tokenizer.json -o tokenizer.json
python tools/qwen.py pack qwen.gguf qwen.bin
python tools/qwen.py prompt tokenizer.json "中国的首都是哪里？" --chat > zh.txt
python tools/qwen.py prompt tokenizer.json "What is the capital of France?" --chat > prompt.txt
```

```powershell
python tools/qwen.py prompt tokenizer.json "中国的首都是哪里？" --chat | Set-Content -Encoding ascii zh.txt
python tools/qwen.py prompt tokenizer.json "What is the capital of France?" --chat | Set-Content -Encoding ascii prompt.txt
```

打包器校验 GGUF 的 SHA-256，固定模型版本并拒绝覆盖已有输出。分词器也验证哈希。若网盘版本更新，可通过上面链接找到同一发布文件。下表可用于排查下载中断或文本编码问题。

| 文件 | SHA-256 |
|---|---|
| qwen.gguf | `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` |
| tokenizer.json | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| qwen.bin | `9747371c2b045308f9915d86cb079a3ec9cb30904544894b77dfee1007ae3db3` |

## 运行

按 README 编译，通过 adb push 或 U 盘把 a1、qwen.bin、zh.txt、prompt.txt 放入板上同一空目录。实测 8 GB 板的 /tmp 可容纳 1,260,477,960 字节的 qwen.bin。先核对哈希，C 程序只检查长度和格式标志。在该目录下运行

```sh
sha256sum qwen.bin
chmod +x a1
./a1 qwen qwen.bin zh.txt 12 > zh.log
./a1 qwen qwen.bin prompt.txt 12 > en.log
```

最后的 12 是新生成 token 的上限，遇到结束符会提前停止。输入与上限合计必须不超过 128。换问题只需重新生成文本 ID 文件。去掉 --chat 可测试续写。把两份日志取回电脑，执行

```sh
python tools/qwen.py verify qwen.gguf tokenizer.json zh.log
python tools/qwen.py verify qwen.gguf tokenizer.json en.log
```

也可直接传仓库中的 tests/qwen-zh.log 或 tests/qwen.log。校验程序直接对原始 GGUF 解量化，用 PyTorch FP32 对完整序列做一次带因果掩码的前向计算。它从日志读取每步的历史 token，屏蔽未来位置，逐步独立求最高分 ID。每步要求 ID 一致、位置连续、获选 token 的 logit 绝对差不超过 0.5。这是两条固定用例的回归标准，其他问题中很接近的两个分数可能因舍入而交换次序。

## 从文件到矩阵

1. **存储和计算精度**。原始 Q8_0 每 32 个权重带一个半精度比例因子。主机解量化后把大矩阵存为 FP16，偏置与归一化系数存为 FP32。板端复用第二课的 FP16×FP16 → FP32 指令，未使用 INT8 执行这个模型。
2. **固定文件顺序**。8 字节标记 A1QW2501 后面是按行存放的词嵌入。每层先读两份 RMSNorm 系数和三份 Q、K、V 偏置，然后读 Q、K、V、O、gate、up、down 七个投影。最后有输出归一化参数和单独的输出矩阵。文件采用小端序。主机和板端的读写顺序必须一致。
3. **送给 NPU**。输出通道和归约维分别按 1024 分块。一个子矩阵的存储顺序为 [N/16, K/32, 16, 32]。CPU 从只读映射拷到循环复用的 2 MiB 权重区，附加 4 KiB 余量。每层四次注意力投影加三组各五次前馈投影，一共 19 笔。最后只为末位置计算词表 151936 个分数，需要 149 笔。每轮 24×19+149=605 笔，与实测中断增量对应。所有投影都走核心 0，未实现权重常驻优化。
4. **CPU 辅助**。查词表得到 896 维向量，先做 RMSNorm。Q 共有 14 个头，K、V 各 2 个头，每头 64 维。每 7 个查询头共享一组 K、V。给 Q、K 加上偏置后，按绝对位置旋转前 32 维与后 32 维组成的数对。V 只加偏置。每个头计算 softmax(QKᵀ/8)V，随后做输出投影和残差相加。前馈层计算 down(SiLU(gate)×up)，再次加残差。CPU 负责各次归一化、偏置、旋转、注意力、激活、累加与贪心选词。分词和解码文本在电脑端进行。
5. **缓存**。预填充把提示词按多行矩阵共同计算，每个位置只能看见自己及以前的 K、V。之后每步只写一个新位置，复用之前的旋转后 K 和 V。FP32 缓存每位置占 24×2×128×4=24576 字节。代码静态预留 128 个位置，共 3 MiB。日志 kv_bytes 只计已写入的部分。刚生成的末尾 token 还没有再次输入，所以缓存长度为输入长度加生成长度减 1。

## 真机与电脑对照

| 提问 | 实际生成文本 | 预填充行数 | 生成步数（含结束符） | NPU 提交 | 已用缓存 |
|---|---|---:|---:|---:|---:|
| 中国的首都是哪里？ | 中国的首都是北京。 | 13 | 6 | 3630 | 442368 B |
| What is the capital of France? | The capital of France is Paris. | 15 | 8 | 4840 | 540672 B |

[中文对照](../tests/qwen-zh-reference.txt) 和 [英文对照](../tests/qwen-reference.txt) 合计 14 步的最高分 ID 都相同，获选 logit 最大绝对差 0.009182。未对每个词表分数做全量误差统计。使用单会话、短上下文、贪心解码，未测长文本、并发对话或其它模型。Linux BSP 仍负责内存映射、任务提交和中断。

原理对照可读 [Transformers 的 Qwen2 模型](https://github.com/huggingface/transformers/blob/v4.48.1/src/transformers/models/qwen2/modeling_qwen2.py) 和 [llama.cpp 的 Qwen2 计算图](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen2.cpp)。
