import sys
import os
import torch
import numpy as np
import pytest

# Add the project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.audio_processing import AudioProcessor
from utils.f0_utils import compute_f0


def create_synthetic_audio(frequency=220.0, duration=1.0, sample_rate=16000):
    """Create a synthetic audio signal with known fundamental frequency."""
    t = np.linspace(0, duration, int(sample_rate * duration))
    # Create a harmonic signal with fundamental frequency
    signal = np.sin(2 * np.pi * frequency * t)  # Fundamental
    signal += 0.5 * np.sin(2 * np.pi * 2 * frequency * t)  # 2nd harmonic
    signal += 0.3 * np.sin(2 * np.pi * 3 * frequency * t)  # 3rd harmonic
    
    # Add some noise
    noise = 0.1 * np.random.normal(0, 1, len(signal))
    signal = signal + noise
    
    return signal.astype(np.float32)


def test_f0_computation_basic():
    """Test basic F0 computation with a simple synthetic signal."""
    # Create a 220 Hz signal (A3)
    audio = create_synthetic_audio(220.0, 0.5, 16000)
    
    # Compute F0
    f0 = compute_f0(audio, sr=16000, frame_period=10.0)
    
    # Check that we got some results
    assert len(f0) > 0
    
    # Check that we have some voiced frames
    voiced_frames = f0[f0 > 0]
    assert len(voiced_frames) > 0
    
    # Check that the mean F0 is reasonably close to 220 Hz
    mean_f0 = np.mean(voiced_frames)
    assert abs(mean_f0 - 220.0) < 20.0  # Within 20 Hz tolerance


def test_f0_computation_edge_cases():
    """Test F0 computation with edge cases."""
    sample_rate = 16000
    
    # Test with silence (all zeros)
    silence = np.zeros(16000)  # 1 second of silence
    f0_silence = compute_f0(silence, sr=sample_rate, frame_period=10.0)
    # Most frames should be unvoiced (0)
    unvoiced_ratio = np.sum(f0_silence == 0) / len(f0_silence)
    assert unvoiced_ratio > 0.9  # At least 90% should be unvoiced


def test_f0_computation_different_frequencies():
    """Test F0 computation with different fundamental frequencies."""
    test_frequencies = [110.0, 220.0, 440.0]  # A2, A3, A4
    sample_rate = 16000
    duration = 0.5
    
    for target_freq in test_frequencies:
        audio = create_synthetic_audio(target_freq, duration, sample_rate)
        f0 = compute_f0(audio, sr=sample_rate, frame_period=10.0)
        
        voiced_frames = f0[f0 > 0]
        assert len(voiced_frames) > 0
        
        mean_f0 = np.mean(voiced_frames)
        # For speech frequencies, we should be within 10% error
        error_percent = abs(mean_f0 - target_freq) / target_freq * 100
        assert error_percent < 10.0


if __name__ == "__main__":
    pytest.main([__file__])