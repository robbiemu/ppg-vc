# Tests

This directory contains all the tests for the PPG-VC project, refactored to use pytest.

## Running Tests

To run all tests:

```bash
pytest tests/
```

To run a specific test file:

```bash
pytest tests/test_f0_computation.py
```

To run a specific test function:

```bash
pytest tests/test_f0_computation.py::test_f0_computation_basic
```

## Test Structure

- `test_f0_computation.py` - Tests for F0 computation functionality
- `test_f0_yin.py` - Tests for YIN F0 extraction algorithm
- `test_solver.py` - Tests for the BaseSolver class
- `test_tensor_f0.py` - Tests for tensor-native F0 processing
- `test_torch_compile.py` - Tests for torch.compile integration

## Dependencies

Make sure to install the development dependencies:

```bash
uv sync --extra dev
```

This will install pytest and other development tools.