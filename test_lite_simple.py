#!/usr/bin/env python3
"""
Simple test for CosyVoice Lite to check integration
"""
import sys
import os
import time

# Add paths
sys.path.insert(0, '/data/workspace/CosyVoice')
sys.path.insert(0, '/data/workspace/CosyVoice/third_party/Matcha-TTS')

def test_imports():
    """Test if all required imports work"""
    print("Testing imports...")

    try:
        # Test basic imports
        import torch
        print(f"✓ PyTorch available: {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch not available: {e}")
        return False

    try:
        import torchaudio
        print(f"✓ TorchAudio available: {torchaudio.__version__}")
    except ImportError as e:
        print(f"✗ TorchAudio not available: {e}")
        return False

    try:
        from cosyvoice.cli.cosyvoice import CosyVoice3
        print("✓ Original CosyVoice3 import successful")
    except ImportError as e:
        print(f"✗ CosyVoice3 import failed: {e}")
        return False

    try:
        from cosyvoice.cli.model import CosyVoice3Model
        print("✓ CosyVoice3Model import successful")
    except ImportError as e:
        print(f"✗ CosyVoice3Model import failed: {e}")
        return False

    try:
        from cosyvoice_lite.api import CosyVoiceLite
        print("✓ CosyVoice Lite import successful")
    except ImportError as e:
        print(f"✗ CosyVoice Lite import failed: {e}")
        return False

    return True

def test_model_availability():
    """Check if model files are available"""
    print("\nTesting model availability...")

    model_paths = [
        'pretrained_models/Fun-CosyVoice3-0.5B',
        'pretrained_models/CosyVoice3-0.5B',
        'pretrained_models/CosyVoice-300M'
    ]

    available_models = []
    for model_path in model_paths:
        if os.path.exists(model_path):
            print(f"✓ Model found: {model_path}")
            available_models.append(model_path)
        else:
            print(f"✗ Model not found: {model_path}")

    if not available_models:
        print("No models available for testing")
        return None

    return available_models[0]

def test_original_cosyvoice(model_dir):
    """Test original CosyVoice functionality"""
    print(f"\nTesting original CosyVoice with model: {model_dir}")

    try:
        from cosyvoice.cli.cosyvoice import AutoModel

        print("Loading model...")
        start_time = time.time()
        cosyvoice = AutoModel(model_dir=model_dir)
        load_time = time.time() - start_time
        print(f"✓ Model loaded in {load_time:.2f}s")

        # Check if asset files exist
        reference_audio = './asset/zero_shot_prompt.wav'
        if not os.path.exists(reference_audio):
            print(f"✗ Reference audio not found: {reference_audio}")
            return False

        print("Testing synthesis...")
        start_time = time.time()

        results = list(cosyvoice.inference_zero_shot(
            '测试音频合成功能。',
            'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
            reference_audio,
            stream=False
        ))

        synthesis_time = time.time() - start_time

        if results:
            audio_duration = results[0]['tts_speech'].shape[1] / cosyvoice.sample_rate
            rtf = synthesis_time / audio_duration
            print(f"✓ Synthesis successful")
            print(f"  Audio duration: {audio_duration:.2f}s")
            print(f"  Synthesis time: {synthesis_time:.2f}s")
            print(f"  RTF (Real-Time Factor): {rtf:.3f}")

            # Save test audio
            import torchaudio
            output_path = "test_original.wav"
            torchaudio.save(output_path, results[0]['tts_speech'], cosyvoice.sample_rate)
            print(f"  Saved to: {output_path}")

            return True
        else:
            print("✗ No synthesis results")
            return False

    except Exception as e:
        print(f"✗ Original CosyVoice test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_lite_cosyvoice(model_dir):
    """Test CosyVoice Lite functionality"""
    print(f"\nTesting CosyVoice Lite with model: {model_dir}")

    try:
        from cosyvoice_lite.api import CosyVoiceLite

        print("Initializing CosyVoice Lite...")
        start_time = time.time()

        tts = CosyVoiceLite(
            model_dir=model_dir,
            use_vllm=False,  # Disable VLLM for basic test
            organize_models=False,  # Skip organization for faster test
            fp16=False
        )

        await tts.initialize()
        init_time = time.time() - start_time
        print(f"✓ Lite version initialized in {init_time:.2f}s")

        reference_audio = './asset/zero_shot_prompt.wav'
        if not os.path.exists(reference_audio):
            print(f"✗ Reference audio not found: {reference_audio}")
            return False

        print("Testing lite synthesis...")
        start_time = time.time()

        result = await tts.synthesize_to_file(
            text='测试CosyVoice Lite合成功能。',
            reference_audio=reference_audio,
            reference_text='You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
            output_path='test_lite.wav'
        )

        synthesis_time = time.time() - start_time
        audio_duration = result['total_duration']
        rtf = synthesis_time / audio_duration

        print(f"✓ Lite synthesis successful")
        print(f"  Audio duration: {audio_duration:.2f}s")
        print(f"  Synthesis time: {synthesis_time:.2f}s")
        print(f"  RTF (Real-Time Factor): {rtf:.3f}")
        print(f"  Output: {result['output_path']}")

        await tts.cleanup()
        return True

    except Exception as e:
        print(f"✗ CosyVoice Lite test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function"""
    print("CosyVoice Integration Test")
    print("=" * 40)

    # Test imports
    if not test_imports():
        print("\nSkipping further tests due to import failures")
        return

    # Find available models
    model_dir = test_model_availability()
    if not model_dir:
        print("\nSkipping synthesis tests - no models available")
        return

    # Test original CosyVoice
    print("\n" + "="*40)
    original_success = test_original_cosyvoice(model_dir)

    # Test CosyVoice Lite
    print("\n" + "="*40)
    if original_success:
        import asyncio
        lite_success = asyncio.run(test_lite_cosyvoice(model_dir))

        print("\n" + "="*40)
        print("SUMMARY")
        print("="*40)
        print(f"Original CosyVoice: {'✓ PASS' if original_success else '✗ FAIL'}")
        print(f"CosyVoice Lite: {'✓ PASS' if lite_success else '✗ FAIL'}")

        if original_success and lite_success:
            print("\n🎉 All tests passed! CosyVoice Lite is working properly.")
        elif original_success:
            print("\n⚠️ Original works, but Lite version has issues.")
        else:
            print("\n❌ Both versions have issues - check dependencies.")
    else:
        print("\nSkipping Lite test due to original CosyVoice failure")

if __name__ == "__main__":
    main()