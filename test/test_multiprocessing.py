#!/usr/bin/env python3
"""
Test script to verify multiprocessing implementation.

This script verifies that:
1. The code uses Python's standard multiprocessing library
2. The multiprocessing functionality works correctly
"""

import sys
from pathlib import Path

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))


def square(x):
    """Helper function for testing multiprocessing."""
    return x * x


def test_multiprocessing_import():
    """Test that we can import the preprocessing function."""
    try:
        # We're importing this to verify it works, even though we don't use it directly
        from speaker_encoder.preprocess import _preprocess_speaker_dirs_vox2

        # Store it to avoid F401 unused import warning
        _ = _preprocess_speaker_dirs_vox2

        print("✓ Successfully imported _preprocess_speaker_dirs_vox2")
    except ImportError as e:
        print(f"✗ Failed to import _preprocess_speaker_dirs_vox2: {e}")
        raise AssertionError(
            f"Failed to import _preprocess_speaker_dirs_vox2: {e}"
        ) from e


def test_multiprocessing_pool():
    """Test that we can create and use a multiprocessing pool."""
    try:
        from multiprocessing import Pool

        with Pool(processes=2) as pool:
            result = pool.map(square, [1, 2, 3, 4])

        expected = [1, 4, 9, 16]
        if result == expected:
            print("✓ Multiprocessing Pool works correctly")
        else:
            print(f"✗ Multiprocessing Pool returned unexpected result: {result}")
            raise AssertionError(
                f"Multiprocessing Pool returned unexpected result: {result}"
            )
    except Exception as e:
        print(f"✗ Multiprocessing Pool test failed: {e}")
        raise AssertionError(f"Multiprocessing Pool test failed: {e}") from e


def test_preprocess_function_source():
    """Test that the preprocess function uses multiprocessing."""
    try:
        import inspect

        # We're importing this to verify it works, even though we don't use it directly
        from speaker_encoder.preprocess import _preprocess_speaker_dirs_vox2

        # Store it to avoid F401 unused import warning
        _ = _preprocess_speaker_dirs_vox2

        source = inspect.getsource(_preprocess_speaker_dirs_vox2)

        if "from multiprocessing import Pool" in source:
            print("✓ _preprocess_speaker_dirs_vox2 uses multiprocessing")
        else:
            print("✗ _preprocess_speaker_dirs_vox2 does not use multiprocessing")
            raise AssertionError(
                "_preprocess_speaker_dirs_vox2 does not use multiprocessing"
            )

        # Check that it doesn't use any third-party multiprocessing libraries
        third_party_multiprocessing_libs = [
            "from pathos.multiprocessing",
            "from multiprocess.",
        ]

        for lib in third_party_multiprocessing_libs:
            if lib in source:
                print(f"✗ _preprocess_speaker_dirs_vox2 still uses {lib}")
                raise AssertionError(f"_preprocess_speaker_dirs_vox2 still uses {lib}")

        print(
            "✓ _preprocess_speaker_dirs_vox2 does not use third-party multiprocessing libraries"
        )
    except Exception as e:
        print(f"✗ Failed to inspect _preprocess_speaker_dirs_vox2 source: {e}")
        raise AssertionError(
            f"Failed to inspect _preprocess_speaker_dirs_vox2 source: {e}"
        ) from e


def main():
    """Run all tests."""
    print("Testing multiprocessing implementation...")
    print()

    tests = [
        test_multiprocessing_import,
        test_multiprocessing_pool,
        test_preprocess_function_source,
    ]

    for test in tests:
        test()
        print()

    print("🎉 All tests passed! Multiprocessing implementation is correct.")


if __name__ == "__main__":
    sys.exit(main())
