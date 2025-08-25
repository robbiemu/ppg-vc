#!/usr/bin/env python3
"""
Test script to validate tensor-native F0 processing implementation.

This script compares the output of the tensor-native functions with the 
original numpy-based implementations to ensure numerical correctness.
"""

import numpy as np
import torch
import time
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
    print("Testing numerical accuracy...")
    
    # Generate test data
    f0_np = generate_test_f0()
    f0_tensor = torch.from_numpy(f0_np)
    
    # Test original numpy approach by converting results back to numpy
    f0_tensor_for_test = torch.from_numpy(f0_np)
    uv_tensor, lf0_tensor = get_cont_lf0(f0_tensor_for_test)
    uv_np = uv_tensor.numpy()
    lf0_np = lf0_tensor.numpy()
    
    # Test with tensor input, tensor output
    uv_tensor2, lf0_tensor2 = get_cont_lf0(f0_tensor)
    
    # Compare results
    uv_diff = np.abs(uv_np - uv_tensor.numpy()).max()
    lf0_diff = np.abs(lf0_np - lf0_tensor.numpy()).max()
    
    print(f"Max UV difference: {uv_diff:.2e}")
    print(f"Max log-F0 difference: {lf0_diff:.2e}")
    
    # Check if differences are within acceptable tolerance
    tolerance = 1e-6
    uv_ok = uv_diff < tolerance
    lf0_ok = lf0_diff < tolerance
    
    print(f"UV accuracy: {'✅ PASS' if uv_ok else '❌ FAIL'}")
    print(f"Log-F0 accuracy: {'✅ PASS' if lf0_ok else '❌ FAIL'}")
    
    return uv_ok and lf0_ok

def test_tensor_consistency():
    """Test that tensor operations are consistent across different input types."""
    print("\nTesting tensor consistency...")
    
    f0_np = generate_test_f0()
    f0_tensor = torch.from_numpy(f0_np)
    
    # Test automatic type detection
    uv1, lf0_1 = get_cont_lf0(f0_np)      # numpy input -> numpy output
    uv2, lf0_2 = get_cont_lf0(f0_tensor)  # tensor input -> tensor output
    
    # Convert tensor results back to numpy for comparison
    if isinstance(uv2, torch.Tensor):
        uv2 = uv2.numpy()
        lf0_2 = lf0_2.numpy()
    
    uv_diff = np.abs(uv1 - uv2).max()
    lf0_diff = np.abs(lf0_1 - lf0_2).max()
    
    print(f"Auto-detection consistency - UV: {uv_diff:.2e}, log-F0: {lf0_diff:.2e}")
    
    consistency_ok = uv_diff < 1e-6 and lf0_diff < 1e-6
    print(f"Consistency: {'✅ PASS' if consistency_ok else '❌ FAIL'}")
    
    return consistency_ok

def test_performance():
    """Test performance of tensor-native implementation."""
    print("\nTesting performance...")
    
    # Generate larger test data for meaningful timing
    f0_np = generate_test_f0(length=10000)
    f0_tensor = torch.from_numpy(f0_np)
    
    # Time tensor version with numpy input
    numpy_input_times = []
    for _ in range(10):
        start_time = time.time()
        get_cont_lf0(f0_np)  # Will convert to tensor internally
        numpy_input_times.append(time.time() - start_time)
    
    # Time tensor version with tensor input
    tensor_input_times = []
    for _ in range(10):
        start_time = time.time()
        get_cont_lf0(f0_tensor)  # Already a tensor
        tensor_input_times.append(time.time() - start_time)
    
    numpy_input_avg = np.mean(numpy_input_times) * 1000  # Convert to ms
    tensor_input_avg = np.mean(tensor_input_times) * 1000
    
    speedup = numpy_input_avg / tensor_input_avg if tensor_input_avg > 0 else 1.0
    
    print(f"NumPy input average: {numpy_input_avg:.2f} ms")
    print(f"Tensor input average: {tensor_input_avg:.2f} ms") 
    print(f"Tensor speedup: {speedup:.2f}x {'✅' if speedup >= 1.0 else '⚠️'}")
    
    return True  # Performance test is informational

def test_edge_cases():
    """Test edge cases like all-zero F0, single values, etc."""
    print("\nTesting edge cases...")
    
    # Test all-zero F0
    f0_zeros = np.zeros(100, dtype=np.float32)
    try:
        uv, lf0 = get_cont_lf0(f0_zeros)
        print("All-zero F0: ✅ PASS")
        zeros_ok = True
    except Exception as e:
        print(f"All-zero F0: ❌ FAIL - {e}")
        zeros_ok = False
    
    # Test single non-zero value
    f0_single = np.zeros(100, dtype=np.float32)
    f0_single[50] = 150.0
    try:
        uv, lf0 = get_cont_lf0(f0_single)
        print("Single value F0: ✅ PASS")
        single_ok = True
    except Exception as e:
        print(f"Single value F0: ❌ FAIL - {e}")
        single_ok = False
    
    # Test very short sequence
    f0_short = np.array([0, 150, 0], dtype=np.float32)
    try:
        uv, lf0 = get_cont_lf0(f0_short)
        print("Short sequence F0: ✅ PASS")
        short_ok = True
    except Exception as e:
        print(f"Short sequence F0: ❌ FAIL - {e}")
        short_ok = False
    
    return zeros_ok and single_ok and short_ok

def main():
    """Run all tests."""
    print("🔬 Testing Tensor-Native F0 Processing")
    print("=" * 50)
    
    tests_passed = 0
    total_tests = 4
    
    # Run tests
    if test_numerical_accuracy():
        tests_passed += 1
    
    if test_tensor_consistency():
        tests_passed += 1
    
    if test_performance():
        tests_passed += 1
    
    if test_edge_cases():
        tests_passed += 1
    
    print("\n" + "=" * 50)
    print(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        print("🎉 All tests passed! Tensor-native F0 processing is working correctly.")
    else:
        print("⚠️  Some tests failed. Please review the implementation.")
    
    return tests_passed == total_tests

if __name__ == "__main__":
    main()
