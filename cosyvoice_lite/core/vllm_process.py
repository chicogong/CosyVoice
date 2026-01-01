"""
VLLM Process Manager
Isolates VLLM flow processing in separate processes
"""
import os
import sys
import asyncio
import multiprocessing as mp
import pickle
import logging
import torch
from typing import Dict, Any, Optional
from queue import Queue, Empty
from threading import Thread


class VLLMProcess:
    """VLLM Process Wrapper"""

    def __init__(self, model_dir: str, gpu_id: int = 0):
        self.model_dir = model_dir
        self.gpu_id = gpu_id
        self.process = None
        self.input_queue = None
        self.output_queue = None
        self._is_running = False

    def start(self):
        """Start VLLM process"""
        if self._is_running:
            return

        ctx = mp.get_context('spawn')
        self.input_queue = ctx.Queue()
        self.output_queue = ctx.Queue()

        self.process = ctx.Process(
            target=self._run_vllm_worker,
            args=(self.model_dir, self.gpu_id, self.input_queue, self.output_queue)
        )
        self.process.start()
        self._is_running = True
        logging.info(f"VLLM process started with PID: {self.process.pid}")

    def stop(self):
        """Stop VLLM process"""
        if not self._is_running:
            return

        self.input_queue.put(('stop', None))
        self.process.join(timeout=10)

        if self.process.is_alive():
            self.process.terminate()
            self.process.join()

        self._is_running = False
        logging.info("VLLM process stopped")

    async def process_request(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process request through VLLM"""
        if not self._is_running:
            raise RuntimeError("VLLM process not started")

        request_id = id(data)
        self.input_queue.put(('process', request_id, data))

        # Wait for response
        while True:
            try:
                result_id, result = self.output_queue.get(timeout=1)
                if result_id == request_id:
                    return result
                else:
                    # Put back if not our result
                    self.output_queue.put((result_id, result))
            except Empty:
                await asyncio.sleep(0.1)

    @staticmethod
    def _run_vllm_worker(model_dir: str, gpu_id: int, input_queue: Queue, output_queue: Queue):
        """VLLM worker function running in separate process"""
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

        # Import VLLM in worker process to avoid conflicts
        sys.path.append('/data/workspace/CosyVoice')
        sys.path.append('/data/workspace/CosyVoice/third_party/Matcha-TTS')

        try:
            from vllm import ModelRegistry
            from cosyvoice.vllm.cosyvoice2 import CosyVoice2ForCausalLM
            ModelRegistry.register_model("CosyVoice2ForCausalLM", CosyVoice2ForCausalLM)

            from cosyvoice.cli.cosyvoice import AutoModel

            # Load model
            cosyvoice = AutoModel(model_dir=model_dir, load_vllm=True)
            logging.info(f"VLLM model loaded in process {os.getpid()}")

            # Process requests
            while True:
                try:
                    msg = input_queue.get(timeout=1)
                    if msg[0] == 'stop':
                        break
                    elif msg[0] == 'process':
                        request_id, data = msg[1], msg[2]
                        try:
                            # Process with VLLM model
                            results = list(cosyvoice.inference_zero_shot(
                                data['tts_text'],
                                data['prompt_text'],
                                data['prompt_wav'],
                                stream=False
                            ))
                            output_queue.put((request_id, {'success': True, 'results': results}))
                        except Exception as e:
                            output_queue.put((request_id, {'success': False, 'error': str(e)}))
                except Empty:
                    continue

        except Exception as e:
            logging.error(f"VLLM worker error: {e}")
        finally:
            logging.info("VLLM worker process ending")


class VLLMManager:
    """Manager for multiple VLLM processes"""

    def __init__(self, model_dir: str, num_processes: int = 1):
        self.model_dir = model_dir
        self.num_processes = num_processes
        self.processes = []
        self.current_process = 0

    async def start(self):
        """Start all VLLM processes"""
        for i in range(self.num_processes):
            process = VLLMProcess(self.model_dir, gpu_id=i % torch.cuda.device_count() if torch.cuda.is_available() else 0)
            process.start()
            self.processes.append(process)

        # Wait for processes to be ready
        await asyncio.sleep(2)
        logging.info(f"Started {self.num_processes} VLLM processes")

    async def stop(self):
        """Stop all VLLM processes"""
        for process in self.processes:
            process.stop()
        self.processes.clear()
        logging.info("All VLLM processes stopped")

    async def process_request(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process request using round-robin load balancing"""
        if not self.processes:
            raise RuntimeError("No VLLM processes available")

        process = self.processes[self.current_process]
        self.current_process = (self.current_process + 1) % len(self.processes)

        return await process.process_request(data)


# Global VLLM manager instance
_vllm_manager: Optional[VLLMManager] = None


async def get_vllm_manager(model_dir: str, num_processes: int = 1) -> VLLMManager:
    """Get or create global VLLM manager"""
    global _vllm_manager

    if _vllm_manager is None:
        _vllm_manager = VLLMManager(model_dir, num_processes)
        await _vllm_manager.start()

    return _vllm_manager


async def shutdown_vllm_manager():
    """Shutdown global VLLM manager"""
    global _vllm_manager

    if _vllm_manager is not None:
        await _vllm_manager.stop()
        _vllm_manager = None