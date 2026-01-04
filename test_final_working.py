#!/usr/bin/env python3.8
"""
Final Working CosyVoice Test - Using Python 3.8
Demonstrates both Original CosyVoice and CosyVoice Lite functionality
"""
import sys
import os
import time
import asyncio
from pathlib import Path

# Set paths
sys.path.insert(0, '/data/workspace/CosyVoice')
sys.path.insert(0, '/data/workspace/CosyVoice/third_party/Matcha-TTS')

# Mock pyworld early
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


def test_original_cosyvoice():
    """Test original CosyVoice functionality"""
    print("🚀 Original CosyVoice Test (Python 3.8)")
    print("=" * 50)

    # Environment info
    print(f"🐍 Python: {sys.version}")
    print(f"🔥 PyTorch: {torch.__version__}")
    print(f"⚡ CUDA: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"💾 GPU memory: {total_memory:.1f} GB")

    try:
        from cosyvoice.cli.cosyvoice import AutoModel

        model_dir = "/data/extra/cosyvoice_models/CosyVoice-300M"

        load_start = time.time()
        cosyvoice = AutoModel(model_dir=model_dir)
        load_time = time.time() - load_start

        print(f"⚡ Model loaded in {load_time:.2f}s")
        print(f"🎵 Sample rate: {cosyvoice.sample_rate}")

        # Test zero-shot synthesis
        test_text = "这是CosyVoice在Tesla T4显卡上的最终测试。"
        prompt_text = "你好，欢迎使用CosyVoice语音合成系统。<|endofprompt|>"

        # Create reference audio
        ref_audio = torch.zeros(1, int(2.0 * cosyvoice.sample_rate))
        ref_path = "temp_ref_final.wav"
        torchaudio.save(ref_path, ref_audio, cosyvoice.sample_rate)

        synthesis_start = time.time()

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
            print(f"⚡ RTF: {rtf:.3f}")

            # Save output
            output_path = "final_original_test.wav"
            torchaudio.save(output_path, audio_tensor.cpu(), cosyvoice.sample_rate)
            print(f"💾 Saved: {output_path}")

            # Cleanup
            if os.path.exists(ref_path):
                os.remove(ref_path)

            return {
                "success": True,
                "load_time": load_time,
                "synthesis_time": synthesis_time,
                "rtf": rtf,
                "audio_duration": audio_duration
            }

    except Exception as e:
        print(f"❌ Original CosyVoice failed: {e}")
        return {"success": False, "error": str(e)}


async def test_cosyvoice_lite():
    """Test CosyVoice Lite functionality"""
    print(f"\n🎯 CosyVoice Lite Test")
    print("=" * 50)

    try:
        from cosyvoice_lite.api import CosyVoiceLite

        model_dir = "/data/extra/cosyvoice_models/CosyVoice-300M"

        print("📚 Initializing CosyVoice Lite...")

        # Initialize CosyVoice Lite
        tts = CosyVoiceLite(model_dir=model_dir, fp16=False)

        await tts.initialize()
        print("✅ CosyVoice Lite initialized!")

        # Test async synthesis
        test_text = "CosyVoice Lite提供了简化的异步接口，让语音合成更加高效。"
        prompt_text = "这是一个参考音频。<|endofprompt|>"

        # Create reference audio
        ref_audio = torch.zeros(1, int(1.5 * 22050))
        ref_path = "temp_ref_lite.wav"
        torchaudio.save(ref_path, ref_audio, 22050)

        synthesis_start = time.time()

        # Use async synthesis
        async for result in tts.synthesize(
            text=test_text,
            reference_audio=ref_path,
            reference_text=prompt_text,
            speed=1.0,
            normalize_output=True
        ):
            synthesis_time = time.time() - synthesis_start

            if 'tts_speech' in result:
                audio_tensor = result['tts_speech']
                audio_duration = audio_tensor.shape[1] / tts._tts_engine.sample_rate
                rtf = synthesis_time / audio_duration

                print(f"✅ CosyVoice Lite synthesis successful!")
                print(f"🎵 Audio duration: {audio_duration:.2f}s")
                print(f"⏱️  Synthesis time: {synthesis_time:.2f}s")
                print(f"⚡ RTF: {rtf:.3f}")

                # Save output
                output_path = "final_lite_test.wav"
                await tts._tts_engine.save_audio(audio_tensor, output_path)
                print(f"💾 Saved: {output_path}")

                # Cleanup
                if os.path.exists(ref_path):
                    os.remove(ref_path)

                await tts.cleanup()

                return {
                    "success": True,
                    "synthesis_time": synthesis_time,
                    "rtf": rtf,
                    "audio_duration": audio_duration
                }

    except Exception as e:
        print(f"❌ CosyVoice Lite failed: {e}")
        import traceback
        traceback.print_exc()
        return {"success": False, "error": str(e)}


def main():
    """Main test function"""
    print("🧪 Final CosyVoice Test Suite")
    print("🔥" * 60)

    # Test original CosyVoice
    original_result = test_original_cosyvoice()

    # Test CosyVoice Lite
    if sys.version_info >= (3, 7):
        try:
            lite_result = asyncio.run(test_cosyvoice_lite())
        except AttributeError:
            # Python < 3.7 fallback
            loop = asyncio.get_event_loop()
            lite_result = loop.run_until_complete(test_cosyvoice_lite())
    else:
        loop = asyncio.get_event_loop()
        lite_result = loop.run_until_complete(test_cosyvoice_lite())

    # Summary
    print(f"\n🔥" * 60)
    print("📊 FINAL TEST RESULTS")
    print("🔥" * 60)

    print(f"🔧 Original CosyVoice: {'✅ PASS' if original_result['success'] else '❌ FAIL'}")
    if original_result['success']:
        print(f"   ⚡ Load time: {original_result['load_time']:.2f}s")
        print(f"   🎵 RTF: {original_result['rtf']:.3f}")
        print(f"   📈 Performance: {'🚀 FAST' if original_result['rtf'] < 1.0 else '⚠️ SLOW'}")

    print(f"⚡ CosyVoice Lite: {'✅ PASS' if lite_result['success'] else '❌ FAIL'}")
    if lite_result['success']:
        print(f"   ⏱️  Synthesis time: {lite_result['synthesis_time']:.2f}s")
        print(f"   🎵 RTF: {lite_result['rtf']:.3f}")
        print(f"   📈 Performance: {'🚀 FAST' if lite_result['rtf'] < 1.0 else '⚠️ SLOW'}")

    # List generated files
    wav_files = list(Path(".").glob("final_*.wav"))
    if wav_files:
        print(f"\n📂 Generated Files:")
        for file in wav_files:
            print(f"   🎵 {file.name}")

    # Performance comparison
    if original_result['success'] and lite_result['success']:
        original_rtf = original_result['rtf']
        lite_rtf = lite_result['rtf']

        if lite_rtf < original_rtf:
            improvement = ((original_rtf - lite_rtf) / original_rtf) * 100
            print(f"\n🏆 CosyVoice Lite is {improvement:.1f}% faster!")
        else:
            degradation = ((lite_rtf - original_rtf) / original_rtf) * 100
            print(f"\n📊 CosyVoice Lite RTF is {degradation:.1f}% higher")

    print(f"\n✅ Testing completed with Python {sys.version_info.major}.{sys.version_info.minor}")


if __name__ == "__main__":
    main()