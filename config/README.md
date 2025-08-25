# Configuration System

This directory contains all configuration files for the PPG-VC project.

## Directory Structure

```
config/
├── experiments/                 # Experiment-specific configurations
│   └── seq2seq_mol_vctk_oneshot.yaml
├── default_params.yaml         # Default parameters for all modules
├── .env.example                # Template for environment variables
```

## Environment Variables

Copy `.env.example` to `.env` in the project root and customize the paths for your system:

```bash
cp config/.env.example .env
```

The `.env` file is ignored by git and should never be committed.

## Configuration Hierarchy

1. `default_params.yaml` - Default values for all parameters
2. Experiment YAML files - Experiment-specific overrides
3. Environment variables - Machine-specific paths

Parameters are merged in this order, with later stages overriding earlier ones.

## Usage

The configuration system is automatically loaded by `main.py`. Individual modules can access parameters through:

```python
from speaker_encoder.config import get_config
config = get_config()
sampling_rate = config.audio.sampling_rate
```