#!/usr/bin/env python3
"""
CosyVoice Lite Example
Demonstrates the simplified async interface
"""
import sys
import asyncio
import os

sys.path.append('third_party/Matcha-TTS')

from cosyvoice_lite.api import CosyVoiceLite


async def simple_synthesis_example():
    """Simple synthesis example"""
    print("CosyVoice Lite - Simple Example")
    print("-" * 30)

    # Initialize TTS engine
    tts = CosyVoiceLite(
        model_dir='pretrained_models/Fun-CosyVoice3-0.5B',
        use_vllm=False,
        organize_models=True
    )

    try:
        # Ensure reference audio exists
        reference_audio = './asset/zero_shot_prompt.wav'
        if not os.path.exists(reference_audio):
            print(f"Reference audio not found: {reference_audio}")
            print("Please ensure you have the asset files")
            return

        # Synthesize speech
        print("Synthesizing speech...")
        result = await tts.synthesize_to_file(
            text="你好，这是CosyVoice Lite的简单示例。",
            reference_audio=reference_audio,
            reference_text="You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。",
            output_path="simple_example.wav"
        )

        print("Synthesis completed!")
        print(f"Output: {result['output_path']}")
        print(f"Duration: {result['total_duration']:.2f} seconds")
        print(f"Sample Rate: {result['sample_rate']} Hz")

    except Exception as e:
        print(f"Error: {e}")

    finally:
        await tts.cleanup()


async def streaming_synthesis_example():
    """Streaming synthesis example"""
    print("\nCosyVoice Lite - Streaming Example")
    print("-" * 35)

    tts = CosyVoiceLite(
        model_dir='pretrained_models/Fun-CosyVoice3-0.5B',
        use_vllm=False,
        organize_models=False  # Skip reorganization for faster startup
    )

    try:
        reference_audio = './asset/zero_shot_prompt.wav'
        if not os.path.exists(reference_audio):
            print("Reference audio not found")
            return

        text = "这是一个较长的文本，用来演示流式合成功能。我们可以实时获取合成的音频片段。"

        print("Starting streaming synthesis...")
        segment_count = 0

        async for result in tts.synthesize(
            text=text,
            reference_audio=reference_audio,
            reference_text="You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"
        ):
            segment_count += 1
            duration = result['audio_features']['duration']
            print(f"Segment {segment_count}: {duration:.2f}s")

            # Save each segment
            segment_path = f"stream_segment_{segment_count}.wav"
            await tts._tts_engine.save_audio(result['tts_speech'], segment_path)

        print(f"Streaming completed! Generated {segment_count} segments")

    except Exception as e:
        print(f"Error: {e}")

    finally:
        await tts.cleanup()


async def main():
    """Main example function"""
    print("CosyVoice Lite Examples")
    print("=" * 25)

    # Check model availability
    model_dir = 'pretrained_models/Fun-CosyVoice3-0.5B'
    if not os.path.exists(model_dir):
        print(f"Model directory not found: {model_dir}")
        print("Please download the model or adjust the path")
        return

    # Run examples
    await simple_synthesis_example()
    await streaming_synthesis_example()

    print("\nExamples completed!")


if __name__ == "__main__":
    asyncio.run(main())