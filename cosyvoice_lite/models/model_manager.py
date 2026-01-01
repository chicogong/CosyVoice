"""
Model File Manager
Organizes and manages model files separately
"""
import os
import shutil
import yaml
from typing import Dict, List, Optional
from pathlib import Path


class ModelManager:
    """Manages model files and configurations"""

    def __init__(self, base_dir: str = "models"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)

        # Separate directories for different components
        self.llm_dir = self.base_dir / "llm"
        self.flow_dir = self.base_dir / "flow"
        self.hift_dir = self.base_dir / "hift"
        self.tokenizer_dir = self.base_dir / "tokenizer"
        self.configs_dir = self.base_dir / "configs"

        self._create_directories()

    def _create_directories(self):
        """Create model directories"""
        for dir_path in [self.llm_dir, self.flow_dir, self.hift_dir, self.tokenizer_dir, self.configs_dir]:
            dir_path.mkdir(exist_ok=True)

    def organize_model_files(self, source_model_dir: str) -> Dict[str, str]:
        """
        Organize model files from original structure into separated structure

        Args:
            source_model_dir: Path to original model directory

        Returns:
            Dictionary mapping component types to their new paths
        """
        source_path = Path(source_model_dir)
        if not source_path.exists():
            raise ValueError(f"Source model directory {source_model_dir} does not exist")

        file_mapping = {}

        # LLM files
        llm_files = ['llm.pt']
        for file_name in llm_files:
            source_file = source_path / file_name
            if source_file.exists():
                dest_file = self.llm_dir / file_name
                shutil.copy2(source_file, dest_file)
                file_mapping[f'llm_{file_name}'] = str(dest_file)

        # Flow files
        flow_files = ['flow.pt']
        for file_name in flow_files:
            source_file = source_path / file_name
            if source_file.exists():
                dest_file = self.flow_dir / file_name
                shutil.copy2(source_file, dest_file)
                file_mapping[f'flow_{file_name}'] = str(dest_file)

        # HiFT files
        hift_files = ['hift.pt']
        for file_name in hift_files:
            source_file = source_path / file_name
            if source_file.exists():
                dest_file = self.hift_dir / file_name
                shutil.copy2(source_file, dest_file)
                file_mapping[f'hift_{file_name}'] = str(dest_file)

        # Tokenizer and other files
        tokenizer_files = [
            'speech_tokenizer_v3.onnx',
            'campplus.onnx',
            'spk2info.pt'
        ]
        for file_name in tokenizer_files:
            source_file = source_path / file_name
            if source_file.exists():
                dest_file = self.tokenizer_dir / file_name
                shutil.copy2(source_file, dest_file)
                file_mapping[f'tokenizer_{file_name}'] = str(dest_file)

        # Config files
        config_files = ['cosyvoice3.yaml']
        for file_name in config_files:
            source_file = source_path / file_name
            if source_file.exists():
                dest_file = self.configs_dir / file_name
                shutil.copy2(source_file, dest_file)
                file_mapping[f'config_{file_name}'] = str(dest_file)

        # Copy VLLM directory if exists
        vllm_source = source_path / 'vllm'
        if vllm_source.exists():
            vllm_dest = self.base_dir / 'vllm'
            if vllm_dest.exists():
                shutil.rmtree(vllm_dest)
            shutil.copytree(vllm_source, vllm_dest)
            file_mapping['vllm_dir'] = str(vllm_dest)

        # Copy CosyVoice-BlankEN if exists
        blank_source = source_path / 'CosyVoice-BlankEN'
        if blank_source.exists():
            blank_dest = self.base_dir / 'CosyVoice-BlankEN'
            if blank_dest.exists():
                shutil.rmtree(blank_dest)
            shutil.copytree(blank_source, blank_dest)
            file_mapping['blank_en_dir'] = str(blank_dest)

        self._save_file_mapping(file_mapping)
        return file_mapping

    def _save_file_mapping(self, file_mapping: Dict[str, str]):
        """Save file mapping for future reference"""
        mapping_file = self.base_dir / 'file_mapping.yaml'
        with open(mapping_file, 'w') as f:
            yaml.dump(file_mapping, f, default_flow_style=False)

    def load_file_mapping(self) -> Dict[str, str]:
        """Load saved file mapping"""
        mapping_file = self.base_dir / 'file_mapping.yaml'
        if mapping_file.exists():
            with open(mapping_file, 'r') as f:
                return yaml.safe_load(f)
        return {}

    def create_lite_config(self, original_config_path: str, output_path: Optional[str] = None) -> str:
        """
        Create a lite version of the config with updated paths

        Args:
            original_config_path: Path to original config file
            output_path: Output path for lite config (optional)

        Returns:
            Path to created lite config
        """
        if output_path is None:
            output_path = self.configs_dir / 'cosyvoice3_lite.yaml'

        # Load original config
        with open(original_config_path, 'r') as f:
            config = yaml.safe_load(f)

        # Update paths to point to organized model files
        file_mapping = self.load_file_mapping()

        # Update model paths in config
        lite_config = {
            'model_dir': str(self.base_dir),
            'llm_path': file_mapping.get('llm_llm.pt', ''),
            'flow_path': file_mapping.get('flow_flow.pt', ''),
            'hift_path': file_mapping.get('hift_hift.pt', ''),
            'tokenizer_dir': str(self.tokenizer_dir),
            'vllm_dir': file_mapping.get('vllm_dir', ''),
            'sample_rate': config.get('sample_rate', 22050),
            'allowed_special': config.get('allowed_special', [])
        }

        # Save lite config
        with open(output_path, 'w') as f:
            yaml.dump(lite_config, f, default_flow_style=False)

        return str(output_path)

    def get_model_info(self) -> Dict[str, any]:
        """Get information about organized models"""
        file_mapping = self.load_file_mapping()

        info = {
            'base_directory': str(self.base_dir),
            'components': {
                'llm': list(self.llm_dir.glob('*.pt')),
                'flow': list(self.flow_dir.glob('*.pt')),
                'hift': list(self.hift_dir.glob('*.pt')),
                'tokenizer': list(self.tokenizer_dir.glob('*')),
                'configs': list(self.configs_dir.glob('*.yaml'))
            },
            'file_mapping': file_mapping,
            'total_size_mb': self._calculate_total_size()
        }

        return info

    def _calculate_total_size(self) -> float:
        """Calculate total size of all model files in MB"""
        total_size = 0
        for root, dirs, files in os.walk(self.base_dir):
            for file in files:
                file_path = os.path.join(root, file)
                total_size += os.path.getsize(file_path)
        return total_size / (1024 * 1024)  # Convert to MB

    def cleanup(self):
        """Remove all organized model files"""
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir)
            self.base_dir.mkdir(exist_ok=True)
            self._create_directories()