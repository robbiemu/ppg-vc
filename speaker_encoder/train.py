from pathlib import Path

import torch

from speaker_encoder.config import get_config
from speaker_encoder.data_objects import (
    SpeakerVerificationDataLoader,
    SpeakerVerificationDataset,
)
from speaker_encoder.model import SpeakerEncoder
# Use our new TensorBoard implementation instead of Visdom
from speaker_encoder.train_tensorboard import train as tensorboard_train
from utils.profiler import Profiler

# Get configuration
config = get_config()


def sync(device: torch.device):
    # FIXME
    return
    # For correct profiling (cuda operations are async)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train(
    run_id: str,
    clean_data_root: Path,
    models_dir: Path,
    umap_every: int,
    save_every: int,
    backup_every: int,
    vis_every: int,
    force_restart: bool,
    visdom_server: str,
    no_visdom: bool,
):
    # Delegate to our new TensorBoard implementation
    tensorboard_train(
        run_id,
        clean_data_root,
        models_dir,
        umap_every,
        save_every,
        backup_every,
        vis_every,
        force_restart,
        visdom_server,
        no_visdom,
    )
