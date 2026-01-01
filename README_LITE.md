# CosyVoice Lite

CosyVoice Lite是CosyVoice3的精简异步版本，专注于核心语音合成功能。

## 特性

- **异步接口**: 基于asyncio的完全异步API
- **进程分离**: VLLM flow在独立进程中运行，提高稳定性
- **模型组织**: 自动重新组织模型文件，便于管理
- **简化API**: 仅保留最基本的合成接口
- **流式支持**: 支持流式音频生成
- **批量处理**: 支持批量文本合成

## 安装依赖

```bash
# 安装基本依赖
pip install -r requirements.txt

# 如果使用VLLM加速
pip install vllm
```

## 快速开始

### 基本使用

```python
import asyncio
from cosyvoice_lite.api import CosyVoiceLite

async def main():
    # 初始化TTS引擎
    tts = CosyVoiceLite(
        model_dir='pretrained_models/Fun-CosyVoice3-0.5B',
        organize_models=True  # 自动组织模型文件
    )

    # 合成语音
    result = await tts.synthesize_to_file(
        text="你好，这是CosyVoice Lite！",
        reference_audio="./asset/zero_shot_prompt.wav",
        reference_text="You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。",
        output_path="output.wav"
    )

    print(f"合成完成: {result['output_path']}")
    await tts.cleanup()

asyncio.run(main())
```

### 流式合成

```python
async def streaming_synthesis():
    tts = CosyVoiceLite(model_dir='your_model_path')

    async for result in tts.synthesize(
        text="较长的文本内容...",
        reference_audio="reference.wav",
        reference_text="参考文本<|endofprompt|>"
    ):
        # 实时处理每个音频片段
        duration = result['audio_features']['duration']
        print(f"生成音频片段: {duration:.2f}秒")

    await tts.cleanup()
```

### 指令合成

```python
async def instruction_synthesis():
    tts = CosyVoiceLite(model_dir='your_model_path')

    await tts.synthesize_to_file(
        text="今天天气真好！",
        reference_audio="reference.wav",
        instruction="请用快乐的语调说这句话<|endofprompt|>",
        output_path="happy_speech.wav"
    )

    await tts.cleanup()
```

### 批量合成

```python
async def batch_synthesis():
    tts = CosyVoiceLite(model_dir='your_model_path')

    texts = [
        "第一句话",
        "第二句话",
        "第三句话"
    ]

    results = await tts.batch_synthesize(
        text_list=texts,
        reference_audio="reference.wav",
        output_dir="batch_output"
    )

    print(f"批量合成完成: {len(results)}个文件")
    await tts.cleanup()
```

## VLLM加速

启用VLLM加速可以提高推理速度：

```python
tts = CosyVoiceLite(
    model_dir='your_model_path',
    use_vllm=True,
    num_vllm_processes=2  # VLLM进程数
)
```

## 目录结构

```
cosyvoice_lite/
├── core/
│   ├── async_tts.py      # 异步TTS核心
│   └── vllm_process.py   # VLLM进程管理
├── models/
│   └── model_manager.py  # 模型文件管理
├── utils/
│   └── audio_utils.py    # 音频工具
└── api.py               # 主API接口
```

## 测试

运行测试脚本：

```bash
python test_lite.py
```

运行示例：

```bash
python example_lite.py
```

## 与原版对比

| 功能 | 原版CosyVoice | CosyVoice Lite |
|------|---------------|----------------|
| 接口类型 | 同步 | 异步 |
| VLLM集成 | 嵌入式 | 独立进程 |
| 模型组织 | 原始结构 | 分离组织 |
| API复杂度 | 完整功能 | 核心功能 |
| 内存占用 | 较高 | 较低 |
| 并发性能 | 一般 | 优秀 |

## 配置说明

### 模型组织

启用`organize_models=True`时，模型文件将被重新组织：

```
models/
├── llm/           # LLM模型文件
├── flow/          # Flow模型文件
├── hift/          # HiFT模型文件
├── tokenizer/     # 分词器文件
├── configs/       # 配置文件
└── vllm/          # VLLM模型文件
```

### 性能调优

- 设置`fp16=True`启用半精度推理
- 调整`num_vllm_processes`优化VLLM并发
- 使用`normalize_output=False`跳过音频标准化

## 注意事项

1. **模型路径**: 确保模型目录包含所需的CosyVoice3模型文件
2. **参考音频**: 提供高质量的参考音频以获得更好效果
3. **文本格式**: 指令文本需要包含`<|endofprompt|>`标记
4. **资源清理**: 使用完毕后调用`await tts.cleanup()`释放资源

## 故障排除

### 常见问题

1. **模型加载失败**: 检查模型路径和文件完整性
2. **VLLM启动失败**: 确认VLLM正确安装且GPU可用
3. **音频质量差**: 检查参考音频质量和采样率
4. **内存不足**: 降低batch大小或启用fp16

### 日志输出

启用详细日志：

```python
import logging
logging.basicConfig(level=logging.INFO)
```

## 许可证

与原CosyVoice项目保持一致的Apache 2.0许可证。