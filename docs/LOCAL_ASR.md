# 本地 QwenASR（Beta）

本地模式使用 Qwen3-ASR 0.6B 和 Qwen3 Forced Aligner，在模型下载完成后全程离线转写：

```text
本地媒体 -> FFmpeg -> 本地 Qwen3-ASR -> Forced Aligner -> 切句 -> SRT + .mosp -> MAWE
```

它不会读取 DashScope / Soniox API Key，不会把媒体上传到网络，也不会在失败时改走云端。当前打包版 Launcher 的完整安装流程仅面向 macOS Apple Silicon；其他平台的打包版保持现有云端功能。源码 CLI 能否运行取决于 QwenASR / PyTorch 对当前平台的支持。

## Launcher 安装

在 macOS arm64 Launcher 的「识别方式」选择「本地 QwenASR（Beta）」：

1. 点击「安装」创建独立 Python 3.12 环境；已安装时可点击「修复」。安装或修复都可以取消。
2. 模型缓存目录留空时，点击「下载固定版本模型」会复用 Hugging Face 标准共享缓存；中断后再次点击会利用缓存元数据续传。如需与其它应用隔离，可先选择一个私有缓存目录。
3. 也可以分别选择已有的主模型目录和 Forced Aligner 目录，再点击「重新扫描」。两个目录都必须包含完整的 Hugging Face 模型文件；手动目录优先于缓存中的固定版本。
4. 选择 `自动`、`MPS` 或 `CPU`。`自动`优先 MPS，不可用时使用 CPU。
5. 可选开启「口述数学增强」，然后生成字幕。

Python 运行环境默认位于：

```text
~/Library/Application Support/Moy/MAW/
└── local-runtime/   # Python 3.12 与固定 Python 依赖
```

模型权重默认使用 Hugging Face 的标准 Hub 缓存：

```text
~/.cache/huggingface/hub/
├── models--Qwen--Qwen3-ASR-0.6B/snapshots/<固定 revision>/
└── models--Qwen--Qwen3-ForcedAligner-0.6B/snapshots/<固定 revision>/
```

这套目录使用 Hugging Face 的 `blobs` / `snapshots` 结构，同一用户下的 MAW、Python 脚本和其它 Hugging Face 工具可以复用已经下载的 blob，避免 MAW 再保存一份相同权重。`MAW_LOCAL_QWEN_CACHE_DIR` 可把两份模型改放到独立的私有 Hub 缓存；它优先于 `HF_HUB_CACHE`，留空时继续遵循 Hugging Face 的 `HF_HUB_CACHE`、`HF_HOME` 与 `XDG_CACHE_HOME` 约定。

应用本身只携带 arm64 `uv` 和本地转写脚本，不携带 Torch 或模型。运行环境固定为：

```text
qwen-asr==0.0.6
torch==2.13.0
huggingface-hub==0.36.0
```

模型下载固定为：

```text
Qwen/Qwen3-ASR-0.6B@5eb144179a02acc5e5ba31e748d22b0cf3e303b0
Qwen/Qwen3-ForcedAligner-0.6B@c7cbfc2048c462b0d63a45797104fc9db3ad62b7
```

两份模型合计约 3.72 GB；还需要为 Python 运行环境与推理时内存留出额外空间。模型下载需要网络，转写子进程则设置 `HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`。

## 源码 CLI

安装同一组锁定依赖：

```bash
uv sync --extra local
```

指定已下载的本地目录：

```bash
uv run --extra local python generate_subtitle_local.py lesson.wav \
  --model-path "/path/to/Qwen3-ASR-0.6B" \
  --forced-aligner-path "/path/to/Qwen3-ForcedAligner-0.6B" \
  --device auto \
  --json --with-waveform --no-html
```

也可以在 `.env` 或系统环境变量中保存默认值：

```ini
MAW_LOCAL_QWEN_CACHE_DIR=/path/to/private/huggingface/hub
MAW_LOCAL_QWEN_MODEL_PATH=/path/to/Qwen3-ASR-0.6B
MAW_LOCAL_QWEN_ALIGNER_PATH=/path/to/Qwen3-ForcedAligner-0.6B
MAW_LOCAL_QWEN_DEVICE=auto
```

只想改变下载位置时，仅设置 `MAW_LOCAL_QWEN_CACHE_DIR`，主模型与 Aligner 路径保持空白即可；只有复用非托管模型目录时才需要设置后两项。

常用参数：

```text
--device auto|mps|cpu   auto 优先 MPS
--math-mode             开启口述数学增强；默认关闭
--language zh           可选语言提示；不填自动识别
-ll, --length-limit 30s 只处理开头一段
-o, --output PATH       指定 SRT 输出
--json                  同时生成 .mosp
--with-waveform         把波形嵌入 .mosp（需要 --json）
--no-html               不生成便携 HTML
```

Forced Aligner 的秒级时间戳会四舍五入为整数毫秒，再进入与云端相同的切句、SRT、工程、波形和编辑器链路。

## 口述数学增强

数学模式会给 Qwen 一段固定的“忠实转写、不求解”上下文，并在本机对结果做纯文本后处理。它保守处理明确口述的运算符、等式/不等式、平方/立方/一般次方、根号、简单单原子分数、显式括号、下标和常见希腊字母。例如：

```text
x的平方加二x等于零    -> x² + 2x = 0
二分之一乘以根号x     -> 1/2 × √x
```

它不引入 LaTeX/KaTeX、不求解公式，也不增加工程字段。一个连续公式覆盖的 timestamp items 会合并为一个时间范围，未匹配 items 保持不变；每条字幕仍满足 `segment.text == "".join(items[*].text)`。面积单位等普通短语（如“平方公里”）不会被格式化。

## MPS 与排错

- `auto` 在可用时选择 MPS，否则选择 CPU；它不会在一次转写中静默改设备。
- MAW 会移除 `PYTORCH_ENABLE_MPS_FALLBACK`，避免某个 MPS 算子悄悄在 CPU 上执行。
- 若 PyTorch 明确报告某个算子未在 MPS 实现，任务会停止并提示改选 CPU。修正设备后手动重试即可。
- “模型目录无效”通常表示下载未完成或选到了 Hugging Face cache 的上级目录；重试下载可续传，手动选择时应选 `snapshots/<revision>` 下含 `config.json` 和完整权重文件的实际模型目录。
- 运行环境损坏或固定依赖版本变化时，点击「修复」。模型目录与运行环境彼此独立，修复环境不会删除模型。
