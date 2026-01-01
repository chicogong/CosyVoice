"""
Audio utilities for CosyVoice Lite
"""
import torch
import torchaudio
import numpy as np
from typing import Tuple, Optional


def load_audio(file_path: str, target_sr: int = 22050) -> Tuple[torch.Tensor, int]:
    """
    Load audio file and resample if necessary

    Args:
        file_path: Path to audio file
        target_sr: Target sample rate

    Returns:
        Tuple of (audio_tensor, sample_rate)
    """
    waveform, sample_rate = torchaudio.load(file_path)

    # Convert to mono if stereo
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    # Resample if necessary
    if sample_rate != target_sr:
        resampler = torchaudio.transforms.Resample(sample_rate, target_sr)
        waveform = resampler(waveform)
        sample_rate = target_sr

    return waveform, sample_rate


def save_audio(waveform: torch.Tensor, file_path: str, sample_rate: int = 22050):
    """
    Save audio tensor to file

    Args:
        waveform: Audio tensor
        file_path: Output file path
        sample_rate: Sample rate
    """
    # Ensure waveform is 2D (channels, samples)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    torchaudio.save(file_path, waveform.cpu(), sample_rate)


def normalize_audio(waveform: torch.Tensor, target_peak: float = 0.95) -> torch.Tensor:
    """
    Normalize audio to target peak level

    Args:
        waveform: Input audio tensor
        target_peak: Target peak level (0-1)

    Returns:
        Normalized audio tensor
    """
    current_peak = torch.max(torch.abs(waveform))
    if current_peak > 0:
        scale_factor = target_peak / current_peak
        return waveform * scale_factor
    return waveform


def fade_in_out(waveform: torch.Tensor, fade_samples: int = 1024) -> torch.Tensor:
    """
    Apply fade in/out to audio

    Args:
        waveform: Input audio tensor
        fade_samples: Number of samples for fade

    Returns:
        Audio with fade applied
    """
    if waveform.shape[-1] <= 2 * fade_samples:
        return waveform

    fade_window = torch.linspace(0, 1, fade_samples)

    # Apply fade in
    waveform[..., :fade_samples] *= fade_window

    # Apply fade out
    waveform[..., -fade_samples:] *= torch.flip(fade_window, [0])

    return waveform


def compute_audio_features(waveform: torch.Tensor, sample_rate: int) -> dict:
    """
    Compute basic audio features

    Args:
        waveform: Audio tensor
        sample_rate: Sample rate

    Returns:
        Dictionary of audio features
    """
    duration = waveform.shape[-1] / sample_rate
    rms = torch.sqrt(torch.mean(waveform ** 2))
    peak = torch.max(torch.abs(waveform))

    # Zero crossing rate
    zero_crossings = torch.sum(torch.diff(torch.sign(waveform))) / 2
    zcr = zero_crossings / waveform.shape[-1]

    return {
        'duration': duration,
        'rms': rms.item(),
        'peak': peak.item(),
        'zero_crossing_rate': zcr.item(),
        'sample_rate': sample_rate,
        'num_samples': waveform.shape[-1]
    }