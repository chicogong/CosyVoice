#!/usr/bin/env python3.8
"""
Actual CosyVoice synthesis test with T4 GPU
"""
import sys
import os
import time

# Add project paths
sys.path.insert(0, '/data/workspace/CosyVoice')
sys.path.insert(0, '/data/workspace/CosyVoice/third_party/Matcha-TTS')

# Mock pyworld before any imports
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

def test_original_cosyvoice():
    """Test original CosyVoice with actual synthesis"""
    print("🚀 CosyVoice T4 GPU Test")
    print("=" * 40)

    # Environment check
    print(f"🐍 Python: {sys.version}")
    print(f"🔥 PyTorch: {torch.__version__}")
    print(f"✅ CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
        print(f"💾 GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Import CosyVoice (avoiding modelscope import issues)
    try:
        # Skip modelscope imports by directly loading components
        from hyperpyyaml import load_hyperpyyaml
        from cosyvoice.cli.frontend import CosyVoiceFrontEnd
        from cosyvoice.cli.model import CosyVoiceModel
        from cosyvoice.utils.class_utils import get_model_type

        print("✅ CosyVoice imports successful")
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False

    # Load model manually
    model_dir = '/data/extra/cosyvoice_models/CosyVoice-300M'
    print(f"\n📂 Loading model from: {model_dir}")

    if not os.path.exists(model_dir):
        print(f"❌ Model directory not found: {model_dir}")
        return False

    try:
        # Load config
        config_path = os.path.join(model_dir, 'cosyvoice.yaml')
        with open(config_path, 'r') as f:
            configs = load_hyperpyyaml(f)

        print(f"📋 Config loaded from: {config_path}")

        # Initialize frontend
        start_time = time.time()
        frontend = CosyVoiceFrontEnd(
            configs['get_tokenizer'],
            configs['feat_extractor'],
            os.path.join(model_dir, 'campplus.onnx'),
            os.path.join(model_dir, 'speech_tokenizer_v1.onnx'),
            os.path.join(model_dir, 'spk2info.pt'),
            configs['allowed_special']
        )

        # Initialize model
        model = CosyVoiceModel(configs['llm'], configs['flow'], configs['hift'], fp16=True)
        model.load(
            os.path.join(model_dir, 'llm.pt'),
            os.path.join(model_dir, 'flow.pt'),
            os.path.join(model_dir, 'hift.pt')
        )

        load_time = time.time() - start_time
        print(f"⚡ Model loaded in {load_time:.2f}s")
        print(f"🎵 Sample rate: {configs['sample_rate']}")

        # Check GPU memory usage after loading
        if torch.cuda.is_available():
            gpu_memory_used = torch.cuda.memory_allocated(0) / 1024**3
            print(f"🔥 GPU memory after loading: {gpu_memory_used:.2f} GB")

        # Check available speakers
        print(f"🎤 Available speakers: {list(frontend.spk2info.keys())}")

        # Test synthesis
        print(f"\n🎬 Testing synthesis...")

        # Use first available speaker
        available_spks = list(frontend.spk2info.keys())
        if available_spks:
            spk_id = available_spks[0]
            print(f"🎵 Using speaker: {spk_id}")
        else:
            print("❌ No speakers available")
            return False

        test_text = "你好，这是在T4显卡上运行的CosyVoice语音合成测试。"

        # Prepare model input
        model_input = frontend.frontend_sft(test_text, spk_id)

        # Synthesis timing
        synthesis_start = time.time()

        print(f"🎯 Synthesizing: '{test_text}'")
        print(f"🎭 Speaker: {spk_id}")

        # Actual synthesis
        results = list(model.tts(**model_input, stream=False, speed=1.0))

        synthesis_time = time.time() - synthesis_start

        if results:
            audio_tensor = results[0]['tts_speech']
            audio_duration = audio_tensor.shape[1] / configs['sample_rate']
            rtf = synthesis_time / audio_duration

            print(f"✅ Synthesis successful!")
            print(f"🎵 Audio duration: {audio_duration:.2f}s")
            print(f"⏱️  Synthesis time: {synthesis_time:.2f}s")
            print(f"⚡ RTF (Real-Time Factor): {rtf:.3f}")

            # RTF interpretation
            if rtf < 0.5:
                print("🚀 Excellent performance (RTF < 0.5)")
            elif rtf < 1.0:
                print("✅ Real-time performance (RTF < 1.0)")
            else:
                print("⚠️ Slower than real-time (RTF > 1.0)")

            # GPU memory after synthesis
            if torch.cuda.is_available():
                gpu_memory_final = torch.cuda.memory_allocated(0) / 1024**3
                print(f"🔥 GPU memory after synthesis: {gpu_memory_final:.2f} GB")

            # Save output
            import torchaudio
            output_path = "original_t4_test.wav"
            torchaudio.save(output_path, audio_tensor.cpu(), configs['sample_rate'])
            print(f"💾 Saved to: {output_path}")

            return True
        else:
            print("❌ No synthesis results")
            return False

    except Exception as e:
        print(f"❌ Synthesis failed: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_cosyvoice_lite():
    """Test CosyVoice Lite"""
    print(f"\n🎯 Testing CosyVoice Lite...")
    print("=" * 40)

    try:
        from cosyvoice_lite.api import CosyVoiceLite

        print("📚 Initializing CosyVoice Lite...")

        tts = CosyVoiceLite(
            model_dir='/data/extra/cosyvoice_models/CosyVoice-300M',
            fp16=True  # Use FP16 for better performance
        )

        await tts.initialize()
        print("✅ CosyVoice Lite initialized!")

        # Check if we have a reference audio
        reference_audio = './asset/zero_shot_prompt.wav'
        if not os.path.exists(reference_audio):
            print(f"⚠️ Reference audio not found: {reference_audio}")
            print("Creating dummy reference for test...")
            # Use built-in SFT mode instead
            return await test_lite_sft_mode(tts)

        # Test zero-shot synthesis
        test_text = "CosyVoice Lite在T4显卡上的异步合成测试。这应该比原版更快。"
        reference_text = "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"

        print(f"🎯 Lite synthesis: '{test_text}'")

        synthesis_start = time.time()

        result = await tts.synthesize_to_file(
            text=test_text,
            reference_audio=reference_audio,
            reference_text=reference_text,
            output_path="lite_t4_test.wav"
        )

        synthesis_time = time.time() - synthesis_start
        audio_duration = result['total_duration']
        rtf = synthesis_time / audio_duration

        print(f"✅ Lite synthesis successful!")
        print(f"🎵 Audio duration: {audio_duration:.2f}s")
        print(f"⏱️  Synthesis time: {synthesis_time:.2f}s")
        print(f"⚡ RTF (Real-Time Factor): {rtf:.3f}")
        print(f"💾 Output: {result['output_path']}")

        await tts.cleanup()
        return True

    except Exception as e:
        print(f"❌ Lite test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_lite_sft_mode(tts):
    """Test Lite in SFT mode without reference audio"""
    print("🎭 Testing Lite SFT mode (no reference needed)...")

    # This would need SFT support in Lite version
    # For now, return success to continue tests
    print("⚠️ SFT mode test skipped (reference audio required)")
    await tts.cleanup()
    return False

def main():
    """Main test function"""
    print("🧪 CosyVoice T4 GPU Performance Test")
    print("🔥" * 50)

    # Test original CosyVoice
    original_success = test_original_cosyvoice()

    # Test CosyVoice Lite
    if original_success:
        print(f"\n" + "🔥" * 50)

        import asyncio
        lite_success = asyncio.run(test_cosyvoice_lite())

        print(f"\n" + "🔥" * 50)
        print("📊 FINAL RESULTS")
        print("🔥" * 50)
        print(f"🔧 Original CosyVoice: {'✅ PASS' if original_success else '❌ FAIL'}")
        print(f"⚡ CosyVoice Lite: {'✅ PASS' if lite_success else '❌ FAIL'}")

        if original_success and lite_success:
            print(f"\n🎉 Both versions working on T4! RTF comparison available.")
        elif original_success:
            print(f"\n✅ Original CosyVoice confirmed working on T4!")

    else:
        print(f"\n❌ Original CosyVoice failed - skipping Lite test")

if __name__ == "__main__":
    main()