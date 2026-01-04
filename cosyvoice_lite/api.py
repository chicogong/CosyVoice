"""
CosyVoice Lite API
Simplified async interface for CosyVoice3 synthesis
"""
import asyncio
import os
import torch
from typing import AsyncGenerator, Dict, Any, Optional, List
from pathlib import Path

from .core.async_tts import AsyncCosyVoice3
from .utils.audio_utils import save_audio, normalize_audio


class CosyVoiceLite:
    """Simplified async interface for CosyVoice3 basic synthesis"""

    def __init__(self, model_dir: str, fp16: bool = False):
        self.model_dir = model_dir
        self.fp16 = fp16
        self._tts_engine = None
        self._initialized = False

    async def initialize(self):
        """Initialize the TTS engine"""
        if self._initialized:
            return

        working_model_dir = self.model_dir

        # Initialize TTS engine
        self._tts_engine = AsyncCosyVoice3(str(working_model_dir), fp16=self.fp16)
        await self._tts_engine.initialize()

        self._initialized = True

    async def synthesize(
        self,
        text: str,
        reference_audio: str,
        reference_text: str = "",
        instruction: Optional[str] = None,
        speed: float = 1.0,
        normalize_output: bool = True
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Synthesize speech from text

        Args:
            text: Text to synthesize
            reference_audio: Path to reference audio file
            reference_text: Reference text (for zero-shot)
            instruction: Instruction text (for instruction mode)
            speed: Speech speed multiplier
            normalize_output: Whether to normalize audio output

        Yields:
            Dict containing synthesized audio and metadata
        """
        await self.initialize()

        if instruction:
            # Instruction mode
            if not instruction.endswith('<|endofprompt|>'):
                instruction += '<|endofprompt|>'

            async for result in self._tts_engine.synthesize_instruct(
                text, instruction, reference_audio, speed
            ):
                if normalize_output:
                    result['tts_speech'] = normalize_audio(result['tts_speech'])


                yield result
        else:
            # Zero-shot mode
            if not reference_text:
                reference_text = f"Reference audio.<|endofprompt|>"
            elif '<|endofprompt|>' not in reference_text:
                reference_text += '<|endofprompt|>'

            async for result in self._tts_engine.synthesize_zero_shot(
                text, reference_text, reference_audio, speed
            ):
                if normalize_output:
                    result['tts_speech'] = normalize_audio(result['tts_speech'])


                yield result

    async def synthesize_to_file(
        self,
        text: str,
        reference_audio: str,
        output_path: str,
        reference_text: str = "",
        instruction: Optional[str] = None,
        speed: float = 1.0,
        normalize_output: bool = True
    ) -> Dict[str, Any]:
        """
        Synthesize speech and save to file

        Args:
            text: Text to synthesize
            reference_audio: Path to reference audio file
            output_path: Output audio file path
            reference_text: Reference text (for zero-shot)
            instruction: Instruction text (for instruction mode)
            speed: Speech speed multiplier
            normalize_output: Whether to normalize audio output

        Returns:
            Dict containing synthesis metadata
        """
        synthesis_results = []
        total_duration = 0.0

        async for result in self.synthesize(
            text=text,
            reference_audio=reference_audio,
            reference_text=reference_text,
            instruction=instruction,
            speed=speed,
            normalize_output=normalize_output
        ):
            synthesis_results.append(result)
            total_duration += result['audio_features']['duration']

        if not synthesis_results:
            raise ValueError("No audio generated")

        # Concatenate all audio segments
        if len(synthesis_results) == 1:
            final_audio = synthesis_results[0]['tts_speech']
        else:
            audio_segments = [result['tts_speech'] for result in synthesis_results]
            final_audio = torch.cat(audio_segments, dim=-1)

        # Save to file
        await self._tts_engine.save_audio(final_audio, output_path)

        return {
            'output_path': output_path,
            'total_duration': total_duration,
            'num_segments': len(synthesis_results),
            'sample_rate': self._tts_engine.sample_rate,
            'audio_features': compute_audio_features(final_audio, self._tts_engine.sample_rate)
        }

    async def batch_synthesize(
        self,
        text_list: List[str],
        reference_audio: str,
        output_dir: str,
        reference_text: str = "",
        instruction: Optional[str] = None,
        speed: float = 1.0,
        normalize_output: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Batch synthesize multiple texts

        Args:
            text_list: List of texts to synthesize
            reference_audio: Path to reference audio file
            output_dir: Output directory for audio files
            reference_text: Reference text (for zero-shot)
            instruction: Instruction text (for instruction mode)
            speed: Speech speed multiplier
            normalize_output: Whether to normalize audio output

        Returns:
            List of synthesis results
        """
        os.makedirs(output_dir, exist_ok=True)
        results = []

        for i, text in enumerate(text_list):
            output_path = os.path.join(output_dir, f"synthesis_{i:04d}.wav")

            try:
                result = await self.synthesize_to_file(
                    text=text,
                    reference_audio=reference_audio,
                    output_path=output_path,
                    reference_text=reference_text,
                    instruction=instruction,
                    speed=speed,
                    normalize_output=normalize_output
                )
                result['text'] = text
                result['index'] = i
                results.append(result)

            except Exception as e:
                results.append({
                    'text': text,
                    'index': i,
                    'error': str(e),
                    'success': False
                })

        return results

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models"""
        info = {
            'model_dir': self.model_dir,
            'use_vllm': self.use_vllm,
            'num_vllm_processes': self.num_vllm_processes,
            'fp16': self.fp16,
            'initialized': self._initialized
        }

        if self._model_manager:
            info['model_files'] = self._model_manager.get_model_info()

        if self._tts_engine:
            info['sample_rate'] = self._tts_engine.sample_rate

        return info

    async def cleanup(self):
        """Cleanup resources"""
        if self._tts_engine:
            await self._tts_engine.cleanup()

        if self.use_vllm:
            await shutdown_vllm_manager()

        self._initialized = False
        print("CosyVoice Lite cleaned up")

    def __del__(self):
        """Cleanup on deletion"""
        if self._initialized:
            try:
                asyncio.create_task(self.cleanup())
            except:
                pass