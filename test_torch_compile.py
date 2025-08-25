#!/usr/bin/env python3
"""
Test script to validate torch.compile integration in the PPG-VC project.
This script creates a simple test case to ensure torch.compile is working properly.
"""

import sys
import os
import torch
import torch.nn as nn

# Add the project root to Python path
sys.path.insert(0, '/Users/Shared/Public/github/ppg-vc')

from bin.solver import BaseSolver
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


class TestSolver(BaseSolver):
    """Test solver to validate torch.compile integration."""
    
    def __init__(self, config, paras, mode="test"):
        super().__init__(config, paras, mode)
        
    def load_data(self):
        """Dummy data loader for testing."""
        pass
        
    def set_model(self):
        """Set up test model and apply torch.compile optimization."""
        self.model = SimpleTestModel().to(self.device)
        self.verbose(f"Model created on device: {self.device}")
        self.verbose(f"torch.compile available: {hasattr(torch, 'compile')}")
        self.verbose(f"torch.compile enabled: {self.enable_torch_compile}")
        
        # Apply torch.compile optimization
        self.optimize_model_with_compile()
        
    def exec(self):
        """Execute a simple forward pass to test compilation."""
        self.verbose("Testing torch.compile with forward pass...")
        
        # Create dummy input
        batch_size = 4
        input_dim = 128
        dummy_input = torch.randn(batch_size, input_dim).to(self.device)
        
        # Forward pass
        self.model.eval()
        with torch.no_grad():
            output = self.model(dummy_input)
            self.verbose(f"Output shape: {output.shape}")
            self.verbose(f"Forward pass successful!")
            
        # Test compilation by running multiple times (compiled model should be faster after warmup)
        import time
        
        # Warmup runs
        for _ in range(5):
            with torch.no_grad():
                _ = self.model(dummy_input)
        
        # Timed runs
        start_time = time.time()
        for _ in range(100):
            with torch.no_grad():
                _ = self.model(dummy_input)
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        elapsed_time = time.time() - start_time
        
        self.verbose(f"100 forward passes took {elapsed_time:.4f} seconds")
        self.verbose(f"Average time per forward pass: {elapsed_time/100*1000:.2f} ms")
        self.verbose("torch.compile integration test completed successfully!")


def main():
    """Main function to run the torch.compile test."""
    # Create minimal config as simple object
    class SimpleConfig:
        def __init__(self):
            self.hparas = argparse.Namespace(
                max_step=100,
                valid_step=50
            )
    
    config = SimpleConfig()
    
    # Create minimal args
    args = argparse.Namespace(
        gpu=torch.cuda.is_available(),
        torch_compile=True,  # Enable torch.compile
        verbose=True,
        name='torch_compile_test',
        seed=42
    )
    
    print("=" * 60)
    print("Testing torch.compile integration in PPG-VC")
    print("=" * 60)
    
    # Create and run test solver
    solver = TestSolver(config, args, mode="test")
    solver.set_model()
    solver.exec()
    
    print("=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
