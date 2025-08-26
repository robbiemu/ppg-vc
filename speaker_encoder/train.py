from pathlib import Path

import torch

from speaker_encoder.config import get_config
from speaker_encoder.data_objects import (
    SpeakerVerificationDataLoader,
    SpeakerVerificationDataset,
)
from speaker_encoder.model import SpeakerEncoder
from speaker_encoder.visualizations import Visualizations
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
    # Create a dataset and a dataloader
    dataset = SpeakerVerificationDataset(clean_data_root)
    loader = SpeakerVerificationDataLoader(
        dataset,
        config.speaker_encoder.speakers_per_batch,  # 64
        config.speaker_encoder.utterances_per_speaker,  # 10
        num_workers=8,
    )

    # Setup the device on which to run the forward pass and the loss. These can be different,
    # because the forward pass is faster on the GPU whereas the loss is often (depending on your
    # hyperparameters) faster on the CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # FIXME: currently, the gradient is None if loss_device is cuda
    loss_device = torch.device("cpu")

    # Create the model and the optimizer
    model = SpeakerEncoder(device, loss_device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.speaker_encoder.learning_rate_init
    )
    init_step = 1

    # Configure file path for the model
    state_fpath = models_dir.joinpath(run_id + ".pt")
    backup_dir = models_dir.joinpath(run_id + "_backups")

    # Load any existing model
    if not force_restart:
        if state_fpath.exists():
            print(f'Found existing model "{run_id}", loading it and resuming training.')
            checkpoint = torch.load(state_fpath, weights_only=True)
            init_step = checkpoint["step"]
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            optimizer.param_groups[0]["lr"] = config.speaker_encoder.learning_rate_init
        else:
            print(f'No model "{run_id}" found, starting training from scratch.')
    else:
        print("Starting the training from scratch.")
    model.train()

    # Initialize the visualization environment
    vis = Visualizations(run_id, vis_every, server=visdom_server, disabled=no_visdom)
    vis.log_dataset(dataset)
    vis.log_params()
    device_name = str(
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    )
    vis.log_implementation({"Device": device_name})

    # Training loop
    profiler = Profiler(summarize_every=10, disabled=False)
    for step, speaker_batch in enumerate(loader, init_step):
        profiler.tick("Blocking, waiting for batch (threaded)")

        # Forward pass
        inputs = torch.from_numpy(speaker_batch.data).to(device)
        sync(device)
        profiler.tick(f"Data to {device}")
        embeds = model(inputs)
        sync(device)
        profiler.tick("Forward pass")
        embeds_loss = embeds.view(
            (
                config.speaker_encoder.speakers_per_batch,
                config.speaker_encoder.utterances_per_speaker,
                -1,
            )
        ).to(loss_device)
        loss, eer = model.loss(embeds_loss)
        sync(loss_device)
        profiler.tick("Loss")

        # Backward pass
        model.zero_grad()
        loss.backward()
        profiler.tick("Backward pass")
        model.do_gradient_ops()
        optimizer.step()
        profiler.tick("Parameter update")

        # Update visualizations
        # learning_rate = optimizer.param_groups[0]["lr"]
        vis.update(loss.item(), eer, step)

        # Draw projections and save them to the backup folder
        if umap_every != 0 and step % umap_every == 0:
            print(f"Drawing and saving projections (step {step})")
            backup_dir.mkdir(exist_ok=True)
            projection_fpath = backup_dir.joinpath(f"{run_id}_umap_{step:06d}.png")
            embeds = embeds.detach().cpu().numpy()
            vis.draw_projections(
                embeds,
                config.speaker_encoder.utterances_per_speaker,
                step,
                projection_fpath,
            )
            vis.save()

        # Overwrite the latest version of the model
        if save_every != 0 and step % save_every == 0:
            print(f"Saving the model (step {step})")
            torch.save(
                {
                    "step": step + 1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                },
                state_fpath,
            )

        # Make a backup
        if backup_every != 0 and step % backup_every == 0:
            print(f"Making a backup (step {step})")
            backup_dir.mkdir(exist_ok=True)
            backup_fpath = backup_dir.joinpath(f"{run_id}_bak_{step:06d}.pt")
            torch.save(
                {
                    "step": step + 1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                },
                backup_fpath,
            )

        profiler.tick("Extras (visualizations, saving)")
