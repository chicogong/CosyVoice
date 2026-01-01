#!/usr/bin/env python3
"""
Test script for CosyVoice Lite
"""
import sys
import asyncio
import os
from pathlib import Path

sys.path.append('third_party/Matcha-TTS')

from cosyvoice_lite.api import CosyVoiceLite


async def test_basic_synthesis():
    """Test basic synthesis functionality"""
    print("Testing CosyVoice Lite basic synthesis...")

    # Initialize CosyVoice Lite
    tts = CosyVoiceLite(
        model_dir='pretrained_models/Fun-CosyVoice3-0.5B',  # Adjust path as needed
        use_vllm=False,  # Start without VLLM for basic test
        fp16=False,
        organize_models=True
    )

    try:
        # Check if asset files exist
        reference_audio = './asset/zero_shot_prompt.wav'
        if not os.path.exists(reference_audio):
            print(f"Warning: Reference audio {reference_audio} not found")
            print("Please ensure you have the asset files for testing")
            return

        # Test zero-shot synthesis
        print("\n1. Testing zero-shot synthesis...")
        result = await tts.synthesize_to_file(
            text="这是一个测试句子，用来验证CosyVoice Lite的基本合成功能。",
            reference_audio=reference_audio,
            reference_text="You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。",
            output_path="test_output_zeroshot.wav",
            speed=1.0
        )
        print(f"Zero-shot synthesis completed: {result}")

        # Test instruction synthesis
        print("\n2. Testing instruction synthesis...")
        result = await tts.synthesize_to_file(
            text="收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福让我心中充满了甜蜜的快乐。",
            reference_audio=reference_audio,
            instruction="You are a helpful assistant. 请用温柔的语调说这句话。<|endofprompt|>",
            output_path="test_output_instruct.wav",
            speed=1.0
        )
        print(f"Instruction synthesis completed: {result}")

        # Test batch synthesis
        print("\n3. Testing batch synthesis...")
        texts = [
            "第一句测试文本。",
            "第二句测试文本。",
            "第三句测试文本。"
        ]

        results = await tts.batch_synthesize(
            text_list=texts,
            reference_audio=reference_audio,
            reference_text="You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。",
            output_dir="test_batch_output"
        )
        print(f"Batch synthesis completed: {len(results)} files generated")

        # Display model info
        print("\n4. Model Information:")
        model_info = tts.get_model_info()
        print(f"Sample rate: {model_info.get('sample_rate', 'Unknown')}")
        print(f"Initialized: {model_info.get('initialized', False)}")

        print("\n✓ All basic tests completed successfully!")

    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        await tts.cleanup()


async def test_vllm_synthesis():
    """Test VLLM-accelerated synthesis"""
    print("\nTesting CosyVoice Lite with VLLM acceleration...")

    tts = CosyVoiceLite(
        model_dir='pretrained_models/Fun-CosyVoice3-0.5B',
        use_vllm=True,
        num_vllm_processes=1,
        fp16=False,
        organize_models=True
    )

    try:
        reference_audio = './asset/zero_shot_prompt.wav'
        if not os.path.exists(reference_audio):
            print(f"Warning: Reference audio {reference_audio} not found")
            return

        print("Testing VLLM synthesis...")
        result = await tts.synthesize_to_file(
            text="这是使用VLLM加速的合成测试。",
            reference_audio=reference_audio,
            reference_text="You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。",
            output_path="test_output_vllm.wav"
        )
        print(f"VLLM synthesis completed: {result}")

        print("\n✓ VLLM test completed successfully!")

    except Exception as e:
        print(f"✗ VLLM test failed with error: {e}")
        print("Note: VLLM requires proper setup and may not work in all environments")

    finally:
        await tts.cleanup()


async def main():
    """Main test function"""
    print("CosyVoice Lite Test Suite")
    print("=" * 40)

    # Check if model directory exists
    model_dir = 'pretrained_models/Fun-CosyVoice3-0.5B'
    if not os.path.exists(model_dir):
        print(f"Warning: Model directory {model_dir} not found")
        print("Please download the model first or adjust the path in the script")
        return

    # Run basic tests
    await test_basic_synthesis()

    # Optionally run VLLM tests
    run_vllm_tests = input("\nRun VLLM tests? (y/N): ").lower().startswith('y')
    if run_vllm_tests:
        await test_vllm_synthesis()

    print("\nTest suite completed!")


if __name__ == "__main__":
    asyncio.run(main())