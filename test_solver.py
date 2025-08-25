import os
import shutil
import torch
import yaml
import unittest
from unittest.mock import MagicMock, patch, mock_open

from src.solver import BaseSolver
from utils.load_yaml import HpsYaml

class MockModel(torch.nn.Module):
    def __init__(self):
        super(MockModel, self).__init__()
        self.layer = torch.nn.Linear(10, 2)

    def forward(self, x):
        return self.layer(x)

class MockOptimizer:
    def __init__(self, params):
        self.param_groups = [{'params': list(params)}]
    def step(self):
        pass
    def zero_grad(self):
        pass
    def load_opt_state_dict(self, state_dict):
        pass
    def get_opt_state_dict(self):
        return {}

class MockSolver(BaseSolver):
    def __init__(self, config, paras, mode="train"):
        self.verbose_prints = []
        super(MockSolver, self).__init__(config, paras, mode)

    def load_data(self):
        self.tr_set = "mock_tr_set"
        self.dev_set = "mock_dev_set"

    def set_model(self):
        self.model = MockModel()
        self.optimizer = MockOptimizer(self.model.parameters())

    def exec(self):
        pass
    
    def verbose(self, msg):
        super().verbose(msg)
        self.verbose_prints.append(msg)


class TestBaseSolver(unittest.TestCase):
    def setUp(self):
        self.config_str = """
hparas:
  valid_step: 1
  max_step: 10
model:
  ignore_layers: []
"""
        # Mock HpsYaml instead of creating a file
        self.config = MagicMock()
        self.config.hparas.valid_step = 1
        self.config.hparas.max_step = 10
        self.config.model.ignore_layers = []

        self.paras = MagicMock()
        self.paras.gpu = False
        self.paras.verbose = False # Disable verbose for cleaner test output
        self.paras.name = "test_solver"
        self.paras.config = "test.yaml"
        self.paras.seed = 123
        self.paras.ckpdir = "./test_ckp"
        self.paras.logdir = "./test_log"
        self.paras.load = None
        self.paras.warm_start = False
        self.paras.torch_compile = True

    @patch('os.makedirs')
    def test_init(self, mock_makedirs):
        solver = MockSolver(self.config, self.paras)
        self.assertEqual(solver.exp_name, "test_solver_seed123")
        self.assertEqual(solver.ckpdir, os.path.join(self.paras.ckpdir, solver.exp_name))
        self.assertEqual(solver.logdir, os.path.join(self.paras.logdir, solver.exp_name))
        mock_makedirs.assert_any_call(os.path.join(self.paras.ckpdir, solver.exp_name), exist_ok=True)

    @patch('src.solver.torch.load')
    @patch('os.makedirs')
    def test_load_ckpt(self, mock_makedirs, mock_torch_load):
        # Prepare a dummy checkpoint
        model = MockModel()
        ckpt = {'model': model.state_dict(), 'global_step': 5, 'optimizer': {}}
        mock_torch_load.return_value = ckpt

        self.paras.load = "dummy.ckpt"
        solver = MockSolver(self.config, self.paras)
        solver.set_model()
        solver.load_ckpt()

        self.assertEqual(solver.step, 5)
        mock_torch_load.assert_called_with("dummy.ckpt", map_location=torch.device('cpu'))

    @patch('src.solver.torch.save')
    @patch('os.makedirs')
    def test_save_checkpoint(self, mock_makedirs, mock_torch_save):
        solver = MockSolver(self.config, self.paras)
        solver.set_model()
        solver.step = 10
        
        solver.save_checkpoint("test.ckpt", "loss", 0.1, show_msg=False)
        
        ckpt_path = os.path.join(solver.ckpdir, "test.ckpt")
        mock_torch_save.assert_called_once()
        saved_dict = mock_torch_save.call_args[0][0]
        self.assertEqual(saved_dict['global_step'], 10)
        self.assertIn('model', saved_dict)

    @patch('src.solver.SummaryWriter')
    @patch('os.makedirs')
    def test_write_log(self, mock_makedirs, mock_summary_writer):
        # This test only runs if tensorboard is available
        from src import solver
        if not solver.TENSORBOARD_AVAILABLE:
            self.skipTest("TensorBoard not available, skipping test_write_log")

        solver = MockSolver(self.config, self.paras)
        solver.step = 1
        
        # Test scalar logging
        solver.write_log("test_log", {'loss': 0.1})
        mock_summary_writer.return_value.add_scalars.assert_called_with("test_log", {'loss': 0.1}, 1)

        # Test image logging
        img = torch.rand(1, 3, 32, 32)
        solver.write_log("test_align", (img, "CHW"))
        mock_summary_writer.return_value.add_image.assert_called_with("test_align", img, global_step=1, dataformats="CHW")

    @patch('src.solver.torch.compile')
    @patch('os.makedirs')
    def test_optimize_model_with_compile(self, mock_makedirs, mock_torch_compile):
        solver = MockSolver(self.config, self.paras)
        solver.set_model()
        solver.optimize_model_with_compile()
        
        if hasattr(torch, 'compile'):
            mock_torch_compile.assert_called_once()
        else:
            mock_torch_compile.assert_not_called()

if __name__ == '__main__':
    # Temporarily add `src` to path to run this test standalone
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    
    # Run tests
    unittest.main(argv=['first-arg-is-ignored'], exit=False)