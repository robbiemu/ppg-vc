# Makefile for setting up the PPG-VC project environment with uv

# --- Configuration ---
# Project root directory
PROJECT_ROOT := $(abspath $(CURDIR)/..)
VENV_DIR := $(PROJECT_ROOT)/.venv

# Prefer user-local uv if present; otherwise fall back to 'uv' on PATH
UV ?= uv
ifeq ($(wildcard $(HOME)/.local/bin/uv),$(HOME)/.local/bin/uv)
UV := $(HOME)/.local/bin/uv
endif

.PHONY: all install clean help sync

all: install

help:
	@echo "Makefile for PPG-VC Project Setup with uv"
	@echo ""
	@echo "Targets:"
	@echo "  make install    Create .venv and install all dependencies"
	@echo "  make sync       Sync dependencies (same as install)"
	@echo "  make clean      Remove .venv and pyc files"
	@echo ""
	@echo "Note: PyTorch CUDA/CPU selection is handled automatically:"
	@echo "  - Linux: Uses CUDA 12.1 by default"
	@echo "  - macOS: Uses MPS-enabled PyTorch from PyPI"
	@echo "  - Modify pyproject.toml [tool.uv.sources] to change PyTorch index"
	@echo ""

install sync: $(VENV_DIR)/pyvenv.cfg

$(VENV_DIR)/pyvenv.cfg: $(PROJECT_ROOT)/pyproject.toml
	@echo ">>> Setting up PPG-VC environment with uv sync..."
	cd "$(PROJECT_ROOT)" && $(UV) sync
	@echo ">>> Setup complete!"
	@echo ">>> Activate with: source .venv/bin/activate"
	@echo ">>> Or use: uv run python your_script.py"

clean:
	@echo ">>> Removing virtual environment at $(VENV_DIR)..."
	@rm -rf "$(VENV_DIR)"
	@echo ">>> Cleaning Python bytecode..."
	@find "$(PROJECT_ROOT)" -name "*.pyc" -delete
	@find "$(PROJECT_ROOT)" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
