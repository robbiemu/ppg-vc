"""
Audio processing utilities for the PPG voice conversion project.

This module provides high-performance audio processing functions using PyTorch
and torchaudio for loading, resampling, and feature extraction.
"""
import torch
import torchaudio
import torchaudio.transforms as T
import numpy as np
from typing import Tuple, Optional, Union
from pathlib import Path


class AudioProcessor:
    """High-performance audio processing using PyTorch and torchaudio."""
    
    # Cache for reusable transforms to avoid repeated initialization
    _resamplers = {}
    _mel_transforms = {}
    
    @staticmethod
    def load_audio(file_path: Union[str, Path], 
                   target_sr: Optional[int] = None,
                   device: str = "cpu") -> Tuple[torch.Tensor, int]:
        """
        Load audio file and optionally resample to target sample rate.
        
        Args:
            file_path: Path to audio file
            target_sr: Target sample rate (will resample if needed)  
            device: Device to load tensor on
            
        Returns:
            (waveform, sample_rate) where waveform is shape (channels, samples)
        """
        waveform, sample_rate = torchaudio.load(file_path)
        
        if target_sr is not None and sample_rate != target_sr:
            waveform = AudioProcessor.resample(
                waveform, sample_rate, target_sr, device=device
            )
            sample_rate = target_sr
            
        return waveform.to(device), sample_rate
    
    @staticmethod
    def resample(waveform: torch.Tensor, 
                 orig_sr: int, 
                 target_sr: int,
                 device: str = "cpu") -> torch.Tensor:
        """
        Resample audio waveform to target sample rate.
        
        Args:
            waveform: Audio tensor (channels, samples)
            orig_sr: Original sample rate
            target_sr: Target sample rate
            device: Device for processing
            
        Returns:
            Resampled waveform tensor
        """
        if orig_sr == target_sr:
            return waveform
            
        # Cache resampler for efficiency
        key = f"{orig_sr}_{target_sr}_{device}"
        if key not in AudioProcessor._resamplers:
            AudioProcessor._resamplers[key] = T.Resample(
                orig_freq=orig_sr, 
                new_freq=target_sr
            ).to(device)
            
        return AudioProcessor._resamplers[key](waveform.to(device))
    
    @staticmethod
    def mel_spectrogram(waveform: torch.Tensor,
                       sample_rate: int,
                       n_fft: int = 2048,
                       hop_length: Optional[int] = None,
                       win_length: Optional[int] = None, 
                       n_mels: int = 128,
                       f_min: float = 0.0,
                       f_max: Optional[float] = None,
                       device: str = "cpu") -> torch.Tensor:
        """
        Compute mel spectrogram from audio waveform.
        
        Args:
            waveform: Audio tensor (channels, samples) or (samples,)
            sample_rate: Sample rate
            n_fft: FFT window size
            hop_length: Hop length (defaults to n_fft // 4)
            win_length: Window length (defaults to n_fft)
            n_mels: Number of mel bins
            f_min: Minimum frequency
            f_max: Maximum frequency (defaults to sample_rate // 2)
            device: Device for processing
            
        Returns:
            Mel spectrogram tensor (channels, n_mels, time) or (n_mels, time)
        """
        if hop_length is None:
            hop_length = n_fft // 4
        if win_length is None:
            win_length = n_fft
        if f_max is None:
            f_max = sample_rate // 2
            
        # Ensure proper tensor shape
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
            
        # Cache mel transform for efficiency  
        key = f"mel_{sample_rate}_{n_fft}_{hop_length}_{win_length}_{n_mels}_{f_min}_{f_max}_{device}"
        if key not in AudioProcessor._mel_transforms:
            AudioProcessor._mel_transforms[key] = T.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                n_mels=n_mels,
                f_min=f_min,
                f_max=f_max
            ).to(device)
        
        mel_spec = AudioProcessor._mel_transforms[key](waveform.to(device))
        
        if squeeze_output:
            mel_spec = mel_spec.squeeze(0)
            
        return mel_spec

    @staticmethod
    def load_audio_numpy(file_path: str, target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """
        Load audio and return as numpy array (for compatibility with existing code).
        
        Args:
            file_path: Path to audio file
            target_sr: Target sample rate
            
        Returns:
            (audio_array, sample_rate) as numpy arrays
        """
        waveform, sr = AudioProcessor.load_audio(file_path, target_sr)
        return waveform.squeeze().cpu().numpy(), sr


# Reusable transform classes for integration into models
class ResampleTransform(torch.nn.Module):
    """Resampling transform that can be part of a model or data pipeline."""
    
    def __init__(self, orig_freq: int, new_freq: int):
        super().__init__()
        self.resample = T.Resample(orig_freq=orig_freq, new_freq=new_freq)
    
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.resample(waveform)


class MelSpectrogramTransform(torch.nn.Module):
    """Mel spectrogram transform that can be part of a model or data pipeline."""
    
    def __init__(self, 
                 sample_rate: int,
                 n_fft: int = 2048,
                 hop_length: Optional[int] = None,
                 win_length: Optional[int] = None,
                 n_mels: int = 128,
                 f_min: float = 0.0,
                 f_max: Optional[float] = None):
        super().__init__()
        
        if hop_length is None:
            hop_length = n_fft // 4
        if win_length is None:
            win_length = n_fft
        if f_max is None:
            f_max = sample_rate // 2
            
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max
        )
    
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.mel_spectrogram(waveform)


if __name__ == "__main__":
    # Test the audio processing utilities
    print("Testing audio processing utilities...")
    
    # Test with dummy audio
    dummy_audio = torch.randn(1, 16000)
    print(f"✅ Created dummy audio: {dummy_audio.shape}")
    
    # Test resampling
    resampled = AudioProcessor.resample(dummy_audio, 16000, 24000)
    print(f"✅ Resampling 16k→24k: {resampled.shape}")
    
    # Test mel spectrogram
    mel = AudioProcessor.mel_spectrogram(resampled, 24000, n_mels=80)
    print(f"✅ Mel spectrogram: {mel.shape}")
    
    # Test reusable transforms
    resample_transform = ResampleTransform(16000, 24000)
    mel_transform = MelSpectrogramTransform(24000, n_mels=80)
    
    pipeline_output = mel_transform(resample_transform(dummy_audio))
    print(f"✅ Transform pipeline: {pipeline_output.shape}")
    
    print("🎵 Audio processing utilities ready!")
