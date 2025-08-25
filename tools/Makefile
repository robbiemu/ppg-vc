# Makefile for setting up the project environment with uv

# --- Configuration ---
PYTHON ?= python3.11            # Override as needed (e.g., PYTHON=python3.12)
PYTORCH_VERSION ?= 2.1.0        # Target PyTorch version
CUDA_VERSION ?= 12.1            # Target CUDA version for Linux/NVIDIA
# Virtual environment lives at project root
VENV_DIR ?= $(abspath $(CURDIR)/../.venv)
VENV_PYTHON := $(VENV_DIR)/bin/python

# Prefer user-local uv if present; otherwise fall back to 'uv' on PATH
UV ?= uv
ifeq ($(wildcard $(HOME)/.local/bin/uv),$(HOME)/.local/bin/uv)
UV := $(HOME)/.local/bin/uv
endif

UNAME_S := $(shell uname -s)

# Build the correct PyTorch channel.
# Linux GPU default: cu121 for CUDA 12.1, etc.
# macOS: use default PyPI (no special index/channel).
CU_MAJ := $(word 1,$(subst ., ,$(CUDA_VERSION)))
CU_MIN := $(word 2,$(subst ., ,$(CUDA_VERSION)))
TORCH_CHANNEL := cu$(CU_MAJ)$(CU_MIN)

# Allow manual override: make install TORCH_CHANNEL=cpu
ifdef TORCH_CHANNEL
TORCH_CHANNEL := $(TORCH_CHANNEL)
endif

.PHONY: all install clean help

all: install

help:
	@echo "Makefile for Project Setup with uv"
	@echo ""
	@echo "Targets:"
	@echo "  make install            Create .venv and install PyTorch + deps"
	@echo "  make clean              Remove .venv and pyc files"
	@echo ""
	@echo "Variables (override like VAR=value):"
	@echo "  PYTHON=python3.11       Python interpreter to use"
	@echo "  PYTORCH_VERSION=2.1.0   PyTorch version"
	@echo "  CUDA_VERSION=12.1       CUDA version (Linux/NVIDIA)"
	@echo "  TORCH_CHANNEL=cpu       Force a specific channel (cpu|cu117|cu121, etc.)"
	@echo ""

install: $(VENV_DIR)/bin/activate

$(VENV_DIR)/bin/activate: ../requirements.txt
	@echo ">>> Creating virtual environment with uv at $(VENV_DIR)..."
	$(UV) venv -p $(PYTHON) "$(VENV_DIR)"
	@echo ">>> Installing PyTorch $(PYTORCH_VERSION)..."
ifeq ($(UNAME_S),Darwin)
	# macOS: install from default PyPI (MPS available if supported)
	$(UV) pip install -p "$(VENV_PYTHON)" \
		torch==$(PYTORCH_VERSION) torchvision torchaudio
else
	# Linux: install from the appropriate PyTorch channel (CUDA/CPU)
	$(UV) pip install -p "$(VENV_PYTHON)" \
		--index-url https://download.pytorch.org/whl/$(TORCH_CHANNEL) \
		torch==$(PYTORCH_VERSION) torchvision torchaudio
endif
	@echo ">>> Installing project dependencies from requirements.txt..."
	$(UV) pip install -p "$(VENV_PYTHON)" -r "$(abspath $(CURDIR)/../requirements.txt)"
	@touch "$(VENV_DIR)/bin/activate"
	@echo ">>> Setup complete. Activate with: source $(VENV_DIR)/bin/activate"

clean:
	@echo ">>> Removing virtual environment at $(VENV_DIR)..."
	@rm -rf "$(VENV_DIR)"
	@echo ">>> Cleaning Python bytecode..."
	@find "$(abspath $(CURDIR)/..)" -name "*.pyc" -delete
