import sys
import os
import torch
import torch.nn as nn
import pytest
from unittest.mock import patch

# Add the project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.solver import BaseSolver
from utils.load_yaml import HpsYaml
import argparse


class SimpleTestModel(nn.Module):
    """Simple model for testing torch.compile functionality."""
    
    def __init__(self, input_dim=128, hidden_dim=256, output_dim=80):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(), 
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x):
        return self.layers(x)


class CompileTestSolver(BaseSolver):
    """Test solver to validate torch.compile integration."""
    
    def __init__(self, config, paras, mode="test"):
        # Mock the SummaryWriter to avoid directory creation issues
        with patch('src.solver.SummaryWriter'):
            super().__init__(config, paras, mode)
        
    def load_data(self):
        """Dummy data loader for testing."""
        pass
        
    def set_model(self):
        """Set up test model and apply torch.compile optimization."""
        self.model = SimpleTestModel().to(self.device)
        # Apply torch.compile optimization
        self.optimize_model_with_compile()
        
    def exec(self):
        """Execute a simple forward pass to test compilation."""
        # Create dummy input
        batch_size = 4
        input_dim = 128
        dummy_input = torch.randn(batch_size, input_dim).to(self.device)
        
        # Forward pass
        self.model.eval()
        with torch.no_grad():
            output = self.model(dummy_input)
            return output.shape


def create_test_config():
    """Create a minimal config for testing."""
    class SimpleConfig:
        def __init__(self):
            self.hparas = argparse.Namespace(
                max_step=100,
                valid_step=50
            )
    return SimpleConfig()


def create_test_args():
    """Create minimal args for testing."""
    return argparse.Namespace(
        gpu=torch.cuda.is_available(),
        torch_compile=True,  # Enable torch.compile
        verbose=False,  # Disable verbose for cleaner test output
        name='torch_compile_test',
        seed=42
    )


def test_torch_compile_availability():
    """Test that torch.compile is available."""
    assert hasattr(torch, 'compile'), "torch.compile is not available"


def test_torch_compile_integration():
    """Test torch.compile integration in BaseSolver."""
    config = create_test_config()
    args = create_test_args()
    
    # Create and run test solver
    with patch('src.solver.SummaryWriter'):
        solver = CompileTestSolver(config, args, mode="test")
        solver.set_model()
    
    # Verify model was created
    assert hasattr(solver, 'model')
    assert isinstance(solver.model, nn.Module)


def test_torch_compile_forward_pass():
    """Test that compiled model can perform forward pass."""
    config = create_test_config()
    args = create_test_args()
    
    # Create and run test solver
    with patch('src.solver.SummaryWriter'):
        solver = CompileTestSolver(config, args, mode="test")
        solver.set_model()
    
    # Test forward pass
    output_shape = solver.exec()
    assert output_shape == torch.Size([4, 80])


@pytest.mark.skipif(not hasattr(torch, 'compile'), reason="torch.compile not available")
def test_torch_compile_functionality():
    """Test that torch.compile actually compiles the model."""
    # Create a simple model
    model = SimpleTestModel()
    
    # Apply torch.compile
    compiled_model = torch.compile(model)
    
    # Check that compilation was applied (this is a basic check)
    # The exact behavior may vary, but we should be able to call it
    dummy_input = torch.randn(2, 128)
    output = compiled_model(dummy_input)
    assert output.shape == torch.Size([2, 80])


def test_base_solver_optimize_model_with_compile():
    """Test that optimize_model_with_compile correctly compiles the model
    and that the compiled model is a functional callable."""
    config = create_test_config()
    args = create_test_args()
    
    with patch('src.solver.SummaryWriter'):
        solver = CompileTestSolver(config, args, mode="test")
        
        # 1. Set up the initial model (it's an nn.Module)
        solver.set_model()
        assert isinstance(solver.model, torch.nn.Module)  # Verify initial state
        
        # 2. Store the original nn.Module instance
        original_model = solver.model
        
        # 3. Apply the optimization, which reassigns solver.model
        solver.optimize_model_with_compile()
        
        # 4. Assert that solver.model is no longer the original nn.Module
        #    It's now the compiled callable.
        assert solver.model is not original_model
        assert not isinstance(solver.model, torch.nn.Module)  # It's a compiled function/object
        
        # 5. Set the *original* model to eval mode. This affects the underlying
        #    module that the compiled function will call.
        original_model.eval()
        
        # 6. Test the forward pass using the *compiled* model
        dummy_input = torch.randn(1, 128).to(solver.device)
        with torch.no_grad():
            # This call uses the fast, compiled path
            output = solver.model(dummy_input)
            
        # 7. Assert the output is correct
        assert output.shape == torch.Size([1, 80])


if __name__ == "__main__":
    pytest.main([__file__])