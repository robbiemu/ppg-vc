import sys
from pathlib import Path

# Add the project root to the path so we can import modules
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_multiprocessing_import():
    """Test that we can import the refactored preprocessing function."""
    try:
        # We're importing this to verify it works, even though we don't use it directly
        from speaker_encoder.preprocess import _preprocess_speaker_dirs_vox2

        # Store it to avoid F401 unused import warning
        _ = _preprocess_speaker_dirs_vox2
        # Import successful if no exception
    except ImportError as e:
        raise AssertionError(f"Import failed: {e}") from e


def test_multiprocessing_pool_creation():
    """Test that we can create a multiprocessing pool."""
    try:
        from multiprocessing import Pool

        pool = Pool(processes=2)
        pool.close()
        pool.join()
        # Pool creation successful if no exception
    except Exception as e:
        raise AssertionError(f"Pool creation failed: {e}") from e


def test_pathos_import_fails():
    """Test that pathos import fails (since we removed it)."""
    try:
        # We're intentionally trying to import this to verify it's not available
        from pathos.multiprocessing import ProcessingPool as Pool

        # Store it to avoid F401 unused import warning
        _ = Pool
        raise AssertionError("pathos import should fail")
    except ImportError:
        # Expected to fail
        pass


def test_preprocess_function_uses_multiprocessing():
    """Test that the preprocess function uses multiprocessing."""
    # Import the refactored preprocessing function
    # Check the source code to verify it uses multiprocessing
    import inspect

    from speaker_encoder.preprocess import _preprocess_speaker_dirs_vox2

    # Store it to avoid F401 unused import warning
    _ = _preprocess_speaker_dirs_vox2

    source = inspect.getsource(_preprocess_speaker_dirs_vox2)

    # Check that it imports from multiprocessing, not pathos
    assert "from multiprocessing import Pool" in source
    assert "from pathos.multiprocessing" not in source
