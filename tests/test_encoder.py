import torch

from conformer_ppg_model.encoder.conformer_encoder import ConformerEncoder


def test_conformer_encoder_initialization():
    """Test that ConformerEncoder can be initialized successfully."""
    encoder = ConformerEncoder(
        input_size=80,  # Match the output of frontend
        attention_dim=256,
        attention_heads=4,
        linear_units=512,
        num_blocks=6,
        dropout_rate=0.1,
        positional_dropout_rate=0.1,
        attention_dropout_rate=0.1,
        input_layer="linear",
        normalize_before=True,
    )
    assert isinstance(encoder, ConformerEncoder)


def test_conformer_encoder_forward():
    """Test that the encoder processes features correctly."""
    # Create dummy feature tensor (matching frontend output)
    batch_size = 2
    seq_length = 100
    feature_dim = 80

    # Create random feature data
    features = torch.randn(batch_size, seq_length, feature_dim)
    lengths = torch.tensor(
        [seq_length, seq_length // 2]
    )  # Different lengths for each batch

    # Initialize encoder
    encoder = ConformerEncoder(
        input_size=feature_dim,
        attention_dim=256,
        attention_heads=4,
        linear_units=512,
        num_blocks=6,
        dropout_rate=0.1,
        positional_dropout_rate=0.1,
        attention_dropout_rate=0.1,
        input_layer="linear",
        normalize_before=True,
    )

    # Process the features (encoder returns 3 values)
    encoded, encoded_lengths, _ = encoder(features, lengths)

    # Check output shapes
    assert encoded.dim() == 3  # (batch, time, attention_dim)
    assert encoded.size(0) == batch_size
    assert (
        encoded.size(2) == encoder._output_size
    )  # Should match attention_dim (property, not method)
    assert encoded_lengths.size(0) == batch_size

    # Check that features have the expected data type
    assert encoded.dtype == torch.float32

    # Check that lengths are reasonable
    assert torch.all(encoded_lengths > 0)
    assert torch.all(encoded_lengths <= encoded.size(1))
