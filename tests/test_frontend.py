import torch

from conformer_ppg_model.frontend import DefaultFrontend


def test_frontend_initialization():
    """Test that DefaultFrontend can be initialized successfully."""
    frontend = DefaultFrontend(fs=16000)
    assert isinstance(frontend, DefaultFrontend)
    assert frontend.n_mels == 80  # Default value


def test_frontend_forward():
    """Test that the frontend processes audio correctly."""
    # Create a dummy audio waveform
    batch_size = 2
    sample_rate = 16000
    duration = 1.0  # 1 second
    num_samples = int(sample_rate * duration)

    # Create random audio data
    waveform = torch.randn(batch_size, num_samples)
    lengths = torch.tensor(
        [num_samples, num_samples // 2]
    )  # Different lengths for each batch

    # Initialize frontend
    frontend = DefaultFrontend(fs=sample_rate)

    # Process the waveform
    features, feature_lengths = frontend(waveform, lengths)

    # Check output shapes
    assert features.dim() == 3  # (batch, time, n_mels)
    assert features.size(0) == batch_size
    assert features.size(2) == frontend.n_mels  # Should match n_mels
    assert feature_lengths.size(0) == batch_size

    # Check that features have the expected data type
    assert features.dtype == torch.float32

    # Check that lengths are reasonable
    assert torch.all(feature_lengths > 0)
    assert torch.all(feature_lengths <= features.size(1))
