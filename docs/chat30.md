# 第三十阶段 · Qwen 板端分词、多轮对话与持续 KV Cache

[分词表导出](../tools/bpe.py) · [分词器](../src/bpe.h) · [对话过程](../src/chat.h) · [GQA 缓存](../src/gqa.h) · [串行对照记录](../tests/chat.log)

## 一、用串口开始对话

本次板端已经备好 q4.bin 和 qwen.bpe。切到以下目录，启动同一个进程后逐行输入文本。32 表示每次回答最多生成 32 个 token。支持中文和英文。串口建议使用 UTF-8。

```sh
cd /opt/opennpu-31
./a1-open chat q4.bin qwen.bpe 32
```

可以先输入 `My name is Lin. Say OK.`，等待回答后输入 `What is my name?`。使用 `/reset` 清除本次上下文，`/quit` 离开。命令一次只读取一行。原始提示中出现的角色标记不会作为特权控制 token 插入。板端模型使用贪心解码，回答质量受模型本身和 INT4 量化影响。达到步数上限时，文本可能停在不完整的句子或 UTF-8 字符中间。

本实验只在同一进程内保留 KV。进程退出或掉电后不会恢复会话。没有写入历史数据库。总上下文为 128 个 token，包含模板、历史、用户新输入和预留的输出上限。容量不足显示 CONTEXT_FULL，已经保留的状态不变。可以缩短问题或输入 `/reset`。长对话尚未实现滑动窗口和跨进程缓存。

## 二、从文本到 token ID

权重准备见[第十六阶段](language.md)，tokenizer.json 来自[Qwen 课程](qwen.md)所列的同一模型。主机只需转换一次。

```sh
python tools/bpe.py models/tokenizer.json models/qwen.bpe
```

导出程序先核对原词表哈希，把字节级词表的可打印替代字符还原成原始字节，再按 token ID 顺序保存长度和值，随后按合并优先级写入 151387 个三元组。每个三元组是左 ID、右 ID、合并结果 ID。文件为 2944264 字节，包含 151643 个普通 token，不含预训练权重。

启动时程序为单个字节建立 256 项索引，并为合并对构建哈希表。使用板上已有的 libunistring.so.5 做 NFC 规范化，用 libpcre2-8.so.0 将文本切成词段。两个系统库只在分词和对话模式动态加载。其他固件需检查这两个库是否存在。BPE 在每段内反复合并优先级最高的相邻对，优先级相同时选择最左一对。还原时按 token ID 拼回字节。

```sh
echo hello | ./a1-open tokenize qwen.bpe
```

结果为 `TOKENS 14990`。测试覆盖中文、英文、组合重音、韩文、日文、表情、数字、连续空格和标点。主机安装 tokenizers 0.20.1 后，执行 `python tests/tokens.py models/tokenizer.json --root /opt/opennpu-31`。20 个例子的 ID 与参考分词器相同，详见[记录](../tests/tokens.log)。不代表任意 Unicode 文本与所有 tokenizer 版本都完全一致。

## 三、KV 缓存和文本历史为什么长度不同

`used` 是已写入文本历史的 ID 数，`cached` 是已完成前向传播并写入 KV 的位置数。每次 forward 只传 `ids + cached` 开始的 `used − cached` 个 ID。注意力中使用绝对位置，RoPE 的位置偏移要从 cached 开始。

例如，模型刚选出下一个 token 时，这个 token 还没作为输入经过模型。它已经写入历史，KV 尚未包括它。如果直接令 cached 等于写入新 token 之后的 used，下次就会跳过该 token。代码在写入新 token 前推进 cached。每次回复结束后追加一次角色结束标志和换行，下一轮统一处理尚未缓存的部分。

INT4 权重缓存在后续 token 间复用。注意力缓存单独位于 DMA 槽 0 的权重区域。24 层、2 个 KV 组、128 的 span，K 和 V 每行共 144 个 FP16 元素，打包缓存占 1769472 字节。`/reset` 将计数归零并清空这块缓存，权重仍可继续使用。

## 四、用完整重算验证缓存

板端运行 `sh chat-run.sh > local-chat.log 2>&1`。脚本使用[固定对话](../tests/conversation.txt)，最大生成长度为 8，分别执行缓存模式与 A1_CHAT_REPLAY=1。后者在每一轮开始时清零 KV 并重算全部历史。A1_PROOF=1 会记录完整输入和输出 ID，日常使用请勿对私人对话开启该选项。

| 验证项 | 持续 KV | 每轮重算 |
|---|---:|---:|
| 第一轮预填充 | 16 | 16 |
| 第二轮已缓存 | 21 | 0 |
| 第二轮实际预填充 | 15 | 36 |
| reset 后中文输入预填充 | 9 | 9 |
| 核心 0 任务数 | 87672 | 117408 |
| 核心 1 任务数 | 72492 | 97188 |

两次执行的三组输入历史和生成 ID 全部相同。第二轮都回答 Your name is Lin.。整组任务从 214596 降至 160164，减少约 25.4%。任务数不等于时间，本实验没有据此推导同比例的速度提升。
