import os
import yaml
from utils.load_yaml import Dotdict

# Global config object
_config = None

def load_config():
    """Load the default configuration parameters."""
    global _config
    if _config is None:
        # Load default parameters
        with open('config/default_params.yaml', 'r') as f:
            default_params = yaml.safe_load(f)
        _config = Dotdict(default_params)
    return _config

def get_config():
    """Get the global configuration object."""
    global _config
    if _config is None:
        _config = load_config()
    return _config