import sys
import os
import torch
import numpy as np
import pytest
import time

# Add the project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from utils.f0_utils import compute_f0


def generate_sine(freq: float, sr: int, duration: float = 1.0):
    """Generate synthetic sine wave at specified frequency."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return 0.1 * np.sin(2 * np.pi * freq * t).astype(np.float32)


def test_yin_f0_extraction_basic():
    """Test basic YIN F0 extraction functionality."""
    # Generate a 220 Hz sine wave
    wav = generate_sine(220, 16000, 1.0)
    
    # Test YIN backend
    f0_yin = compute_f0(wav, 16000, backend="yin")
    
    # Check that we got results
    assert len(f0_yin) > 0
    
    # Check that we have voiced frames
    voiced_frames = f0_yin[f0_yin > 0]
    assert len(voiced_frames) > 0
    
    # Check that the mean F0 is reasonably close to 220 Hz
    mean_f0 = np.mean(voiced_frames)
    error = abs(mean_f0 - 220)
    assert error < 20  # Within 20 Hz tolerance


def test_yin_vs_torchaudio_comparison():
    """Compare YIN and TorchAudio F0 extraction results."""
    # Generate a 220 Hz sine wave
    wav = generate_sine(220, 16000, 1.0)
    
    # Test both backends
    f0_yin = compute_f0(wav, 16000, backend="yin")
    f0_ta = compute_f0(wav, 16000, backend="torchaudio")
    
    # Both should detect voiced frames
    voiced_yin = f0_yin[f0_yin > 0]
    voiced_ta = f0_ta[f0_ta > 0]
    
    assert len(voiced_yin) > 0
    assert len(voiced_ta) > 0
    
    # Both should give similar results for this simple case
    mean_yin = np.mean(voiced_yin)
    mean_ta = np.mean(voiced_ta)
    
    # Allow up to 10% difference
    diff_percent = abs(mean_yin - mean_ta) / ((mean_yin + mean_ta) / 2) * 100
    assert diff_percent < 10


def test_yin_f0_extraction_edge_cases():
    """Test YIN F0 extraction with edge cases."""
    sr = 16000
    
    # Test with silence
    silence = np.zeros(sr)  # 1 second of silence
    f0_silence = compute_f0(silence, sr, backend="yin")
    
    # Most frames should be unvoiced (0)
    unvoiced_ratio = np.sum(f0_silence == 0) / len(f0_silence)
    assert unvoiced_ratio > 0.9  # At least 90% should be unvoiced


def test_yin_f0_multiple_frequencies():
    """Test YIN F0 extraction with multiple frequencies."""
    test_freqs = [110, 220, 440]  # A2, A3, A4
    sr = 16000
    
    for freq in test_freqs:
        wav = generate_sine(freq, sr, 0.5)
        f0 = compute_f0(wav, sr, backend="yin")
        
        voiced_frames = f0[f0 > 0]
        assert len(voiced_frames) > 0
        
        mean_f0 = np.mean(voiced_frames)
        # For these speech frequencies, we should be within 10% error
        error_percent = abs(mean_f0 - freq) / freq * 100
        assert error_percent < 10


@pytest.mark.skipif(not hasattr(torch, 'compile'), reason="torch.compile not available")
def test_yin_runtime_reasonable():
    """Test that YIN runtime is reasonable."""
    # Generate a longer test signal
    wav = generate_sine(220, 16000, 2.0)
    
    # Time the computation
    start = time.time()
    f0 = compute_f0(wav, 16000, backend="yin")
    elapsed = time.time() - start
    
    # Should complete in reasonable time (less than 1 second for 2 seconds of audio)
    assert elapsed < 1.0
    assert len(f0) > 0


if __name__ == "__main__":
    pytest.main([__file__])