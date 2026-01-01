# CosyVoice Lite 部署指南

## 系统要求

### 基本要求
- **Python**: 3.8+ (当前环境: 3.6 ❌)
- **操作系统**: Linux (推荐), macOS, Windows
- **内存**: 8GB+ RAM
- **磁盘**: 10GB+ 可用空间

### 推荐配置
- **Python**: 3.9 或 3.10
- **内存**: 16GB+ RAM
- **GPU**: NVIDIA GPU (CUDA 11.8+) 用于加速
- **磁盘**: SSD 存储

## 安装步骤

### 1. 环境准备

```bash
# 创建虚拟环境 (Python 3.8+)
python3.8 -m venv cosyvoice_lite_env
source cosyvoice_lite_env/bin/activate

# 更新pip
pip install --upgrade pip
```

### 2. 安装依赖

```bash
# 安装PyTorch (根据你的CUDA版本选择)
# CPU版本:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# GPU版本 (CUDA 11.8):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
pip install -r cosyvoice_lite/requirements_lite.txt
```

### 3. 安装原版CosyVoice

```bash
# 克隆原版CosyVoice (如果还没有)
git clone https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice

# 安装原版依赖
pip install -r requirements.txt

# 安装子模块
git submodule update --init --recursive
```

### 4. 下载模型

```bash
# 下载CosyVoice3模型
mkdir -p pretrained_models
cd pretrained_models

# 从ModelScope下载
python -c "
from modelscope import snapshot_download
snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B', local_dir='Fun-CosyVoice3-0.5B')
"

# 或从Hugging Face下载
# huggingface-cli download FunAudioLLM/Fun-CosyVoice3-0.5B --local-dir Fun-CosyVoice3-0.5B
```

### 5. 验证安装

```bash
# 运行兼容性检查
python run_cosyvoice_lite.py --check-only

# 运行基本测试
python run_cosyvoice_lite.py
```

## 使用方法

### 命令行使用

```bash
# 基本演示
python run_cosyvoice_lite.py

# 交互式模式
python run_cosyvoice_lite.py --interactive

# 运行测试套件
python test_lite_simple.py
```

### Python API使用

```python
import asyncio
from cosyvoice_lite.api import CosyVoiceLite

async def main():
    # 初始化
    tts = CosyVoiceLite(
        model_dir='pretrained_models/Fun-CosyVoice3-0.5B',
        use_vllm=False,  # 基础模式
        organize_models=True,
        fp16=False
    )

    # 合成语音
    result = await tts.synthesize_to_file(
        text="你好，这是CosyVoice Lite！",
        reference_audio="./asset/zero_shot_prompt.wav",
        reference_text="参考文本<|endofprompt|>",
        output_path="output.wav"
    )

    print(f"合成完成: {result['output_path']}")
    await tts.cleanup()

asyncio.run(main())
```

## 性能优化

### RTF优化建议

1. **使用GPU加速**
   ```python
   tts = CosyVoiceLite(model_dir='...', fp16=True)  # 启用FP16
   ```

2. **启用VLLM加速**
   ```bash
   pip install vllm
   ```
   ```python
   tts = CosyVoiceLite(
       model_dir='...',
       use_vllm=True,
       num_vllm_processes=2
   )
   ```

3. **批量处理**
   ```python
   results = await tts.batch_synthesize(
       text_list=['文本1', '文本2', '文本3'],
       reference_audio='ref.wav',
       output_dir='batch_output'
   )
   ```

### 预期性能

| 配置 | 预期RTF | 说明 |
|------|---------|------|
| CPU + 基础模式 | ~0.8 | 仍可实时 |
| GPU + FP16 | ~0.4 | 良好性能 |
| GPU + VLLM | ~0.25 | 优秀性能 |

## 故障排除

### 常见问题

1. **Python版本太低**
   ```
   错误: Python 3.6 < 3.8
   解决: 升级到Python 3.8+
   ```

2. **缺少PyTorch**
   ```
   错误: No module named 'torch'
   解决: pip install torch torchaudio
   ```

3. **CosyVoice组件不可用**
   ```
   错误: No module named 'cosyvoice'
   解决: 确保原版CosyVoice正确安装
   ```

4. **模型文件缺失**
   ```
   错误: Model directory not found
   解决: 下载对应模型到pretrained_models/
   ```

5. **参考音频缺失**
   ```
   错误: Reference audio not found
   解决: 提供正确的参考音频路径
   ```

### 调试模式

```python
import logging
logging.basicConfig(level=logging.INFO)

# 启用详细日志
tts = CosyVoiceLite(model_dir='...', debug=True)
```

## 目录结构说明

```
CosyVoice/
├── cosyvoice_lite/           # Lite版本代码
│   ├── api.py               # 主API
│   ├── core/                # 核心模块
│   ├── models/              # 模型管理
│   └── utils/               # 工具函数
├── pretrained_models/        # 模型文件
├── asset/                   # 资源文件
├── test_lite_simple.py      # 测试脚本
├── run_cosyvoice_lite.py    # 启动脚本
└── README_LITE.md           # Lite文档
```

## 部署建议

### 开发环境
```bash
python run_cosyvoice_lite.py --interactive
```

### 生产环境
```python
# 使用模型组织和VLLM加速
tts = CosyVoiceLite(
    model_dir='pretrained_models/Fun-CosyVoice3-0.5B',
    use_vllm=True,
    num_vllm_processes=4,
    organize_models=True,
    fp16=True
)
```

### 服务器部署
```python
# 创建FastAPI服务
from fastapi import FastAPI
app = FastAPI()

@app.post("/synthesize")
async def synthesize_speech(text: str, reference_audio: str):
    result = await tts.synthesize_to_file(
        text=text,
        reference_audio=reference_audio,
        output_path=f"outputs/{uuid4()}.wav"
    )
    return {"audio_url": result['output_path']}
```

## 支持与反馈

如果遇到问题：
1. 查看本指南的故障排除部分
2. 检查GitHub Issues
3. 运行兼容性检查: `python run_cosyvoice_lite.py --check-only`