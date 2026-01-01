#!/usr/bin/env python3
"""
CosyVoice Lite Launcher
Handles environment setup and compatibility checking
"""
import sys
import os
import asyncio

# Add project paths
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'third_party/Matcha-TTS'))

def setup_environment():
    """Setup environment for CosyVoice Lite"""
    print("Setting up CosyVoice Lite environment...")

    # Check compatibility first
    try:
        from cosyvoice_lite.utils.compatibility import print_compatibility_report
        results = print_compatibility_report()

        if not results['overall_ok']:
            print("\n❌ Environment not ready. Please fix the issues above.")
            return False

        print("\n✅ Environment setup complete!")
        return True

    except ImportError as e:
        print(f"❌ Cannot check compatibility: {e}")
        print("Proceeding anyway...")
        return True

async def demo_synthesis(model_dir: str):
    """Run demo synthesis"""
    try:
        from cosyvoice_lite.api import CosyVoiceLite

        print(f"\nInitializing CosyVoice Lite with model: {model_dir}")

        tts = CosyVoiceLite(
            model_dir=model_dir,
            use_vllm=False,  # Start without VLLM for compatibility
            organize_models=True,
            fp16=False
        )

        # Check for reference audio
        reference_audio = './asset/zero_shot_prompt.wav'
        if not os.path.exists(reference_audio):
            print(f"Warning: Reference audio not found at {reference_audio}")
            print("Please ensure you have the asset files or provide a different reference audio path")
            return

        print("Starting synthesis...")
        import time
        start_time = time.time()

        result = await tts.synthesize_to_file(
            text="你好，欢迎使用CosyVoice Lite！这是一个简化的异步语音合成接口。",
            reference_audio=reference_audio,
            reference_text="You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。",
            output_path="demo_output.wav"
        )

        synthesis_time = time.time() - start_time
        audio_duration = result['total_duration']
        rtf = synthesis_time / audio_duration if audio_duration > 0 else 0

        print(f"\n✅ Synthesis completed successfully!")
        print(f"   Output file: {result['output_path']}")
        print(f"   Audio duration: {audio_duration:.2f}s")
        print(f"   Synthesis time: {synthesis_time:.2f}s")
        print(f"   Real-Time Factor (RTF): {rtf:.3f}")

        if rtf < 1.0:
            print("   🚀 Real-time synthesis achieved!")
        else:
            print("   ⚠️ Synthesis slower than real-time")

        await tts.cleanup()

    except Exception as e:
        print(f"❌ Synthesis failed: {e}")
        import traceback
        traceback.print_exc()

def find_model_directory():
    """Find available model directory"""
    model_candidates = [
        'pretrained_models/Fun-CosyVoice3-0.5B',
        'pretrained_models/CosyVoice3-0.5B',
        'pretrained_models/CosyVoice2-0.5B',
        'models/Fun-CosyVoice3-0.5B'
    ]

    for model_dir in model_candidates:
        if os.path.exists(model_dir):
            print(f"Found model directory: {model_dir}")
            return model_dir

    print("No model directory found. Please download a model first:")
    print("Available models:")
    print("- Fun-CosyVoice3-0.5B (recommended for this demo)")
    print("- CosyVoice2-0.5B")
    return None

async def main():
    """Main function"""
    print("🎙️ CosyVoice Lite Launcher")
    print("=" * 40)

    # Setup environment
    if not setup_environment():
        return 1

    # Find model
    model_dir = find_model_directory()
    if not model_dir:
        print("\nPlease download a model and place it in the pretrained_models/ directory")
        return 1

    # Run demo
    try:
        await demo_synthesis(model_dir)
        return 0
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user")
        return 0
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        return 1

def run_interactive_mode():
    """Interactive mode for custom synthesis"""
    print("\n🎤 Interactive Mode")
    print("-" * 20)

    try:
        # Get user input
        text = input("Enter text to synthesize: ").strip()
        if not text:
            print("No text provided, using default")
            text = "这是一个交互式合成测试。"

        reference_audio = input("Reference audio path (or press Enter for default): ").strip()
        if not reference_audio:
            reference_audio = './asset/zero_shot_prompt.wav'

        reference_text = input("Reference text (or press Enter for default): ").strip()
        if not reference_text:
            reference_text = "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"

        output_path = input("Output file path (or press Enter for default): ").strip()
        if not output_path:
            output_path = "interactive_output.wav"

        print(f"\nSynthesizing: {text}")
        print(f"Output: {output_path}")

        # Run synthesis
        async def interactive_synthesis():
            from cosyvoice_lite.api import CosyVoiceLite
            model_dir = find_model_directory()
            if not model_dir:
                return

            tts = CosyVoiceLite(model_dir=model_dir)
            await tts.synthesize_to_file(
                text=text,
                reference_audio=reference_audio,
                reference_text=reference_text,
                output_path=output_path
            )
            await tts.cleanup()

        asyncio.run(interactive_synthesis())
        print(f"✅ Interactive synthesis completed: {output_path}")

    except Exception as e:
        print(f"❌ Interactive synthesis failed: {e}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CosyVoice Lite Launcher")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive mode")
    parser.add_argument("--check-only", action="store_true", help="Only run compatibility check")

    args = parser.parse_args()

    if args.check_only:
        setup_environment()
    elif args.interactive:
        if setup_environment():
            run_interactive_mode()
    else:
        exit_code = asyncio.run(main())
        sys.exit(exit_code)