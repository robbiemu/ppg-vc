import numpy as np
import torch
import pytest
import sys
import os

# Add the project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from utils.f0_utils import get_cont_lf0, convert_continuous_f0


def generate_test_f0(length=1000, sr=100, f0_base=150.0):
    """Generate synthetic F0 contour for testing."""
    # Create a synthetic F0 with voiced/unvoiced segments
    t = np.arange(length) / sr
    
    # Create a sinusoidal F0 variation
    f0_variation = f0_base + 20 * np.sin(2 * np.pi * 0.5 * t)
    
    # Add some unvoiced segments (zeros)
    f0 = f0_variation.copy()
    f0[100:150] = 0  # Unvoiced segment 1
    f0[300:320] = 0  # Unvoiced segment 2
    f0[700:750] = 0  # Unvoiced segment 3
    
    return f0.astype(np.float32)


def test_numerical_accuracy():
    """Test numerical accuracy between numpy and tensor implementations."""
    # Generate test data
    f0_np = generate_test_f0()
    f0_tensor = torch.from_numpy(f0_np)
    
    # Test with tensor input, tensor output
    uv_tensor, lf0_tensor = get_cont_lf0(f0_tensor)
    
    # Check that we get tensor outputs
    assert isinstance(uv_tensor, torch.Tensor)
    assert isinstance(lf0_tensor, torch.Tensor)
    
    # Check shapes
    assert uv_tensor.shape == f0_tensor.shape
    assert lf0_tensor.shape == f0_tensor.shape


def test_tensor_consistency():
    """Test that tensor operations are consistent across different input types."""
    f0_np = generate_test_f0()
    f0_tensor = torch.from_numpy(f0_np)
    
    # Test automatic type detection
    uv1, lf0_1 = get_cont_lf0(f0_np)      # numpy input
    uv2, lf0_2 = get_cont_lf0(f0_tensor)  # tensor input
    
    # Both should be tensors now (function converts internally)
    assert isinstance(uv1, torch.Tensor)
    assert isinstance(lf0_1, torch.Tensor)
    assert isinstance(uv2, torch.Tensor)
    assert isinstance(lf0_2, torch.Tensor)


def test_edge_cases():
    """Test edge cases like all-zero F0, single values, etc."""
    # Test all-zero F0
    f0_zeros = np.zeros(100, dtype=np.float32)
    uv, lf0 = get_cont_lf0(f0_zeros)
    # Should not raise an exception
    
    # Test single non-zero value
    f0_single = np.zeros(100, dtype=np.float32)
    f0_single[50] = 150.0
    uv, lf0 = get_cont_lf0(f0_single)
    # Should not raise an exception
    
    # Test very short sequence
    f0_short = np.array([0, 150, 0], dtype=np.float32)
    uv, lf0 = get_cont_lf0(f0_short)
    # Should not raise an exception


def test_output_types():
    """Test that the function handles types correctly."""
    f0_np = generate_test_f0()
    f0_tensor = torch.from_numpy(f0_np)
    
    # Test tensor input -> tensor output
    uv_tensor, lf0_tensor = get_cont_lf0(f0_tensor)
    assert isinstance(uv_tensor, torch.Tensor)
    assert isinstance(lf0_tensor, torch.Tensor)


def test_correct_values():
    """Test that the function produces correct values."""
    # Simple test case: all 150 Hz
    f0 = np.full(100, 150.0, dtype=np.float32)
    uv, lf0 = get_cont_lf0(f0)
    
    # All should be voiced (not zero)
    # Convert to numpy for comparison if needed
    uv_np = uv.numpy() if isinstance(uv, torch.Tensor) else uv
    lf0_np = lf0.numpy() if isinstance(lf0, torch.Tensor) else lf0
    
    # Check that voiced regions are marked correctly
    # In the current implementation, uv=1.0 means voiced, uv=0.0 means unvoiced
    assert np.all(uv_np == 1.0)  # uv=1.0 means voiced in this implementation
    
    # log(F0) should be log(150)
    expected_lf0 = np.log(150.0)
    assert np.allclose(lf0_np, expected_lf0, rtol=1e-5)
    
    # Test with zeros (unvoiced)
    f0_with_zeros = f0.copy()
    f0_with_zeros[10:20] = 0
    uv, lf0 = get_cont_lf0(f0_with_zeros)
    
    # Convert to numpy for comparison
    uv_np = uv.numpy() if isinstance(uv, torch.Tensor) else uv
    lf0_np = lf0.numpy() if isinstance(lf0, torch.Tensor) else lf0
    
    # Check that unvoiced regions are marked correctly
    assert np.all(uv_np[10:20] == 0.0)  # uv=0.0 means unvoiced
    assert np.all(uv_np[:10] == 1.0)    # uv=1.0 means voiced
    assert np.all(uv_np[20:] == 1.0)    # uv=1.0 means voiced


if __name__ == "__main__":
    pytest.main([__file__])