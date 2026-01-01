"""
Async CosyVoice3 TTS Core Interface
Simplified and optimized for basic synthesis functionality
"""
import asyncio
import os
import torch
import torchaudio
from typing import AsyncGenerator, Optional, Dict, Any
from hyperpyyaml import load_hyperpyyaml
from modelscope import snapshot_download

try:
    from cosyvoice.cli.frontend import CosyVoiceFrontEnd
    from cosyvoice.cli.model import CosyVoice3Model
    from cosyvoice.utils.class_utils import get_model_type
    from cosyvoice.utils.file_utils import logging
except ImportError as e:
    raise ImportError(f"CosyVoice components not available: {e}. Please ensure CosyVoice is properly installed.")


class AsyncCosyVoice3:
    """Async CosyVoice3 with minimal interface for basic synthesis"""

    def __init__(self, model_dir: str, fp16: bool = False):
        self.model_dir = model_dir
        self.fp16 = fp16
        self._model = None
        self._frontend = None
        self._sample_rate = None
        self._lock = asyncio.Lock()

    async def initialize(self):
        """Initialize model asynchronously"""
        async with self._lock:
            if self._model is not None:
                return

            await asyncio.get_event_loop().run_in_executor(
                None, self._load_model
            )

    def _load_model(self):
        """Load model synchronously (called in executor)"""
        if not os.path.exists(self.model_dir):
            self.model_dir = snapshot_download(self.model_dir)

        config_path = f'{self.model_dir}/cosyvoice3.yaml'
        if not os.path.exists(config_path):
            raise ValueError(f'{config_path} not found!')

        with open(config_path, 'r') as f:
            configs = load_hyperpyyaml(f, overrides={
                'qwen_pretrain_path': os.path.join(self.model_dir, 'CosyVoice-BlankEN')
            })

        assert get_model_type(configs) == CosyVoice3Model

        # Initialize frontend
        self._frontend = CosyVoiceFrontEnd(
            configs['get_tokenizer'],
            configs['feat_extractor'],
            f'{self.model_dir}/campplus.onnx',
            f'{self.model_dir}/speech_tokenizer_v3.onnx',
            f'{self.model_dir}/spk2info.pt',
            configs['allowed_special']
        )
        self._sample_rate = configs['sample_rate']

        # Initialize model
        if torch.cuda.is_available() is False and self.fp16 is True:
            self.fp16 = False
            logging.warning('no cuda device, set fp16 to False')

        self._model = CosyVoice3Model(configs['llm'], configs['flow'], configs['hift'], self.fp16)
        self._model.load(
            f'{self.model_dir}/llm.pt',
            f'{self.model_dir}/flow.pt',
            f'{self.model_dir}/hift.pt'
        )

        logging.info("CosyVoice3 model loaded successfully")

    async def synthesize_zero_shot(
        self,
        tts_text: str,
        prompt_text: str,
        prompt_wav: str,
        speed: float = 1.0
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Zero-shot synthesis with async generator

        Args:
            tts_text: Text to synthesize
            prompt_text: Reference text with <|endofprompt|> marker
            prompt_wav: Path to reference audio
            speed: Speech speed multiplier

        Yields:
            Dict containing 'tts_speech' tensor and metadata
        """
        await self.initialize()

        if '<|endofprompt|>' not in prompt_text + tts_text:
            logging.warning('<|endofprompt|> not found, check your input text')

        # Text normalization
        normalized_prompt = self._frontend.text_normalize(prompt_text, split=False, text_frontend=True)

        for text_chunk in self._frontend.text_normalize(tts_text, split=True, text_frontend=True):
            if len(text_chunk) < 0.5 * len(normalized_prompt):
                logging.warning(f'synthesis text {text_chunk} too short than prompt text {normalized_prompt}')

            # Prepare model input
            model_input = await asyncio.get_event_loop().run_in_executor(
                None,
                self._frontend.frontend_zero_shot,
                text_chunk,
                normalized_prompt,
                prompt_wav,
                self._sample_rate,
                ''
            )

            # Generate speech
            async for output in self._generate_speech(model_input, speed):
                yield output

    async def synthesize_instruct(
        self,
        tts_text: str,
        instruct_text: str,
        prompt_wav: str,
        speed: float = 1.0
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Instruction-based synthesis

        Args:
            tts_text: Text to synthesize
            instruct_text: Instruction prompt with <|endofprompt|> marker
            prompt_wav: Path to reference audio
            speed: Speech speed multiplier

        Yields:
            Dict containing 'tts_speech' tensor and metadata
        """
        await self.initialize()

        for text_chunk in self._frontend.text_normalize(tts_text, split=True, text_frontend=True):
            model_input = await asyncio.get_event_loop().run_in_executor(
                None,
                self._frontend.frontend_instruct2,
                text_chunk,
                instruct_text,
                prompt_wav,
                self._sample_rate,
                ''
            )

            async for output in self._generate_speech(model_input, speed):
                yield output

    async def _generate_speech(self, model_input: Dict[str, Any], speed: float) -> AsyncGenerator[Dict[str, Any], None]:
        """Generate speech from model input"""
        def _inference():
            return list(self._model.tts(**model_input, stream=False, speed=speed))

        results = await asyncio.get_event_loop().run_in_executor(None, _inference)

        for result in results:
            yield result

    async def save_audio(self, speech_tensor: torch.Tensor, output_path: str):
        """Save audio tensor to file"""
        await asyncio.get_event_loop().run_in_executor(
            None,
            torchaudio.save,
            output_path,
            speech_tensor,
            self._sample_rate
        )

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    async def cleanup(self):
        """Cleanup resources"""
        self._model = None
        self._frontend = None
        torch.cuda.empty_cache() if torch.cuda.is_available() else None