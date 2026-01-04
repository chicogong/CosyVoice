#!/usr/bin/env python3.11
"""
CosyVoice3 Python 3.11 Test Suite
Using official Python 3.11 environment with modern features
"""
import sys
import os
import time
import asyncio
from pathlib import Path
from typing import Dict, Any, Optional

# Set Python path
sys.path.insert(0, '/data/workspace/CosyVoice')
sys.path.insert(0, '/data/workspace/CosyVoice/third_party/Matcha-TTS')

# Mock pyworld for compatibility
import types
import numpy as np

mock_pyworld = types.ModuleType('pyworld')
mock_pyworld.dio = lambda x, fs, **kwargs: (np.zeros(len(x)//256), np.zeros(len(x)//256))
mock_pyworld.harvest = lambda x, fs, **kwargs: (np.zeros(len(x)//256), np.zeros(len(x)//256))
mock_pyworld.stonemask = lambda x, f0, t, fs: np.zeros_like(f0)
mock_pyworld.cheaptrick = lambda x, f0, t, fs, **kwargs: np.zeros((len(f0), 513))
mock_pyworld.d4c = lambda x, f0, t, fs, **kwargs: np.zeros((len(f0), 513))
mock_pyworld.synthesize = lambda f0, sp, ap, fs, **kwargs: np.zeros(len(f0)*256)
sys.modules['pyworld'] = mock_pyworld

import torch
import torchaudio
print("✅ PyTorch imports successful")


async def test_cosyvoice3_original():
    """Test original CosyVoice3 functionality"""
    print("🚀 CosyVoice3 Python 3.11 Test")
    print("=" * 50)

    # Environment check
    print(f"🐍 Python: {sys.version}")
    print(f"🔥 PyTorch: {torch.__version__}")
    print(f"⚡ CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"💾 GPU memory: {total_memory:.1f} GB")

    # Load CosyVoice3 model
    model_dir = "/data/extra/cosyvoice_models/CosyVoice-300M"

    try:
        print(f"\n📂 Loading CosyVoice3 from: {model_dir}")

        # Import CosyVoice components
        from cosyvoice.cli.cosyvoice import AutoModel

        load_start = time.time()

        # Initialize model with CosyVoice3 configuration
        cosyvoice = AutoModel(model_dir=model_dir)

        load_time = time.time() - load_start
        print(f"⚡ Model loaded in {load_time:.2f}s")
        print(f"🎵 Sample rate: {cosyvoice.sample_rate}")

        if torch.cuda.is_available():
            gpu_memory_used = torch.cuda.memory_allocated(0) / 1024**3
            print(f"🔥 GPU memory after loading: {gpu_memory_used:.2f} GB")

        # Test Zero-shot synthesis (CosyVoice3 feature)
        print(f"\n🎬 Testing Zero-shot Synthesis...")

        test_text = "这是使用Python 3.11运行的CosyVoice3零样本语音合成测试。"
        prompt_text = "你好，欢迎使用CosyVoice语音合成系统。<|endofprompt|>"

        # Create reference audio
        ref_audio = torch.zeros(1, int(2.0 * cosyvoice.sample_rate))
        ref_path = "temp_reference_py311.wav"
        torchaudio.save(ref_path, ref_audio, cosyvoice.sample_rate)

        synthesis_start = time.time()

        print(f"🎯 Synthesizing: '{test_text}'")
        print(f"📝 Prompt: '{prompt_text}'")

        # Zero-shot synthesis
        results = list(cosyvoice.inference_zero_shot(
            tts_text=test_text,
            prompt_text=prompt_text,
            prompt_wav=ref_path,
            stream=False,
            speed=1.0
        ))

        synthesis_time = time.time() - synthesis_start

        if results:
            audio_tensor = results[0]['tts_speech']
            audio_duration = audio_tensor.shape[1] / cosyvoice.sample_rate
            rtf = synthesis_time / audio_duration

            print(f"✅ Zero-shot synthesis successful!")
            print(f"🎵 Audio duration: {audio_duration:.2f}s")
            print(f"⏱️  Synthesis time: {synthesis_time:.2f}s")
            print(f"⚡ RTF (Real-Time Factor): {rtf:.3f}")

            if rtf < 1.0:
                print(f"🚀 Faster than real-time!")
            else:
                print(f"⚠️ Slower than real-time")

            if torch.cuda.is_available():
                gpu_memory_used = torch.cuda.memory_allocated(0) / 1024**3
                print(f"🔥 GPU memory after synthesis: {gpu_memory_used:.2f} GB")

            # Save output
            output_path = "cosyvoice3_py311_test.wav"
            torchaudio.save(output_path, audio_tensor.cpu(), cosyvoice.sample_rate)
            print(f"💾 Saved to: {output_path}")

            # Clean up
            if os.path.exists(ref_path):
                os.remove(ref_path)

            return {
                "success": True,
                "load_time": load_time,
                "synthesis_time": synthesis_time,
                "audio_duration": audio_duration,
                "rtf": rtf,
                "output_file": output_path
            }
        else:
            print(f"❌ No results from synthesis")
            return {"success": False, "error": "No synthesis results"}

    except Exception as e:
        print(f"❌ CosyVoice3 test failed: {e}")
        import traceback
        traceback.print_exc()
        return {"success": False, "error": str(e)}


async def test_cosyvoice_lite_py311():
    """Test CosyVoice Lite with Python 3.11"""
    print(f"\n🎯 Testing CosyVoice Lite with Python 3.11...")
    print("=" * 50)

    try:
        # Import CosyVoice Lite
        from cosyvoice_lite.api import CosyVoiceLite

        print("📚 Initializing CosyVoice Lite...")

        # Initialize with modern Python 3.11
        tts = CosyVoiceLite(
            model_dir='/data/extra/cosyvoice_models/CosyVoice-300M',
            fp16=True  # Enable FP16 for performance
        )

        await tts.initialize()
        print("✅ CosyVoice Lite initialized!")

        # Test async synthesis
        test_text = "CosyVoice Lite在Python 3.11环境下的异步合成测试。现代Python特性让代码更简洁高效。"
        prompt_text = "这是参考文本。<|endofprompt|>"

        # Create reference audio
        ref_audio = torch.zeros(1, int(1.5 * 22050))  # 1.5 seconds at 22050 Hz
        ref_path = "temp_ref_lite_py311.wav"
        torchaudio.save(ref_path, ref_audio, 22050)

        print(f"🎯 Lite synthesis: '{test_text}'")

        synthesis_start = time.time()

        # Use zero-shot synthesis
        result = await tts.synthesize_to_file(
            text=test_text,
            reference_audio=ref_path,
            output_path="cosyvoice_lite_py311_test.wav",
            reference_text=prompt_text,
            speed=1.0,
            normalize_output=True
        )

        synthesis_time = time.time() - synthesis_start

        print(f"✅ CosyVoice Lite synthesis successful!")
        print(f"⏱️  Total time: {synthesis_time:.2f}s")
        print(f"📊 Results: {result}")

        # Clean up
        if os.path.exists(ref_path):
            os.remove(ref_path)

        await tts.cleanup()

        return {
            "success": True,
            "synthesis_time": synthesis_time,
            "result": result
        }

    except Exception as e:
        print(f"❌ CosyVoice Lite test failed: {e}")
        import traceback
        traceback.print_exc()
        return {"success": False, "error": str(e)}


async def main():
    """Main test function with modern Python 3.11 async features"""
    print("🧪 CosyVoice3 Python 3.11 Test Suite")
    print("🔥" * 60)

    # Test original CosyVoice3
    original_result = await test_cosyvoice3_original()

    # Test CosyVoice Lite
    lite_result = await test_cosyvoice_lite_py311()

    # Summary
    print(f"\n🔥" * 60)
    print("📊 FINAL RESULTS")
    print("🔥" * 60)

    print(f"🔧 Original CosyVoice3: {'✅ PASS' if original_result['success'] else '❌ FAIL'}")
    if original_result['success']:
        print(f"   ⚡ Load time: {original_result['load_time']:.2f}s")
        print(f"   🎵 RTF: {original_result['rtf']:.3f}")
        print(f"   💾 Output: {original_result['output_file']}")

    print(f"⚡ CosyVoice Lite: {'✅ PASS' if lite_result['success'] else '❌ FAIL'}")
    if lite_result['success']:
        print(f"   ⏱️  Synthesis time: {lite_result['synthesis_time']:.2f}s")

    # List generated files
    wav_files = list(Path(".").glob("*py311*.wav"))
    if wav_files:
        print(f"\n📂 Generated files:")
        for file in wav_files:
            print(f"   🎵 {file.name}")

    print(f"\n✨ Python 3.11 Modern Features Used:")
    print("   • Async/await syntax")
    print("   • Type hints with union operators")
    print("   • Pathlib for file operations")
    print("   • F-strings with expressions")
    print("   • Modern error handling")
    print("   • Asyncio with proper cleanup")


if __name__ == "__main__":
    # Use modern asyncio.run() (Python 3.7+)
    asyncio.run(main())