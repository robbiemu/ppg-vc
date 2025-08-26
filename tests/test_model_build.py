import argparse

import torch

from conformer_ppg_model.build_ppg_model import PPGModel, build_model


def test_build_model():
    """Test that build_model function creates a PPGModel successfully."""
    # Create a minimal, valid configuration
    args = argparse.Namespace(
        frontend_conf={
            "fs": 16000,
            "n_fft": 1024,
            "n_mels": 80,
        },
        normalize_conf={},  # Empty config for UtteranceMVN
        encoder_conf={
            "input_size": 80,
            "attention_dim": 256,
            "attention_heads": 4,
            "linear_units": 512,
            "num_blocks": 6,
            "dropout_rate": 0.1,
            "positional_dropout_rate": 0.1,
            "attention_dropout_rate": 0.1,
            "input_layer": "linear",
            "normalize_before": True,
        },
    )

    # Build the model
    model = build_model(args)

    # Check that model is created successfully
    assert isinstance(model, PPGModel)
    assert hasattr(model, "frontend")
    assert hasattr(model, "normalize")
    assert hasattr(model, "encoder")


def test_model_forward():
    """Test that the full model can process audio through the entire pipeline."""
    # Create a minimal, valid configuration
    args = argparse.Namespace(
        frontend_conf={
            "fs": 16000,
            "n_fft": 1024,
            "n_mels": 80,
        },
        normalize_conf={},  # Empty config for UtteranceMVN
        encoder_conf={
            "input_size": 80,
            "attention_dim": 256,
            "attention_heads": 4,
            "linear_units": 512,
            "num_blocks": 2,  # Use fewer blocks for faster testing
            "dropout_rate": 0.1,
            "positional_dropout_rate": 0.1,
            "attention_dropout_rate": 0.1,
            "input_layer": "linear",
            "normalize_before": True,
        },
    )

    # Build the model
    model = build_model(args)

    # Create dummy audio data
    batch_size = 2
    sample_rate = 16000
    duration = 1.0  # 1 second
    num_samples = int(sample_rate * duration)

    speech = torch.randn(batch_size, num_samples)
    speech_lengths = torch.tensor([num_samples, num_samples // 2])

    # Process through the full model
    # Note: PPGModel.forward returns only the encoder output, not lengths
    ppgs = model(speech, speech_lengths)

    # Check output shapes
    assert ppgs.dim() == 3  # (batch, time, attention_dim)
    assert ppgs.size(0) == batch_size
    assert ppgs.size(2) == 256  # attention_dim from our config

    # Check that outputs have the expected data type
    assert ppgs.dtype == torch.float32
