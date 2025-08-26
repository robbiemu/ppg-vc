from pathlib import Path
import torch
import numpy as np
from datetime import datetime
from time import perf_counter as timer
import matplotlib.pyplot as plt

# Try to import tensorboard, fallback to print if not available
try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    SummaryWriter = None
    TENSORBOARD_AVAILABLE = False

from speaker_encoder.config import get_config
from speaker_encoder.data_objects import (
    SpeakerVerificationDataLoader,
    SpeakerVerificationDataset,
)
from speaker_encoder.model import SpeakerEncoder
# Profiler import removed as it's not available in this project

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

    # Initialize TensorBoard writer
    if TENSORBOARD_AVAILABLE and not no_visdom:
        logdir = Path("log") / run_id
        logdir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(logdir)

        # Log dataset information
        writer.add_text(
            "dataset", f"Speakers: {len(dataset.speakers)}\n{dataset.get_logs()}"
        )

        # Log model parameters
        from speaker_encoder import params_data, params_model

        param_string = "<b>Model parameters</b>:<br>"
        for param_name in (p for p in dir(params_model) if not p.startswith("__")):
            value = getattr(params_model, param_name)
            param_string += f"\t{param_name}: {value}<br>"
        param_string += "<b>Data parameters</b>:<br>"
        for param_name in (p for p in dir(params_data) if not p.startswith("__")):
            value = getattr(params_data, param_name)
            param_string += f"\t{param_name}: {value}<br>"
        writer.add_text("parameters", param_string)

        device_name = str(
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )
        writer.add_text("implementation", f"<b>Device</b>: {device_name}")
    else:
        writer = None
        print(
            "TensorBoard not available. Install with: uv add --optional-group training"
        )

    # Tracking data
    last_update_timestamp = timer()
    step_times = []
    losses = []
    eers = []
    print(f"Updating the visualizations every {vis_every} steps.")

    # Training loop
    # Profiler removed as it's not available in this project
    for step, speaker_batch in enumerate(loader, init_step):
        # Forward pass
        inputs = torch.from_numpy(speaker_batch.data).to(device)
        sync(device)
        # profiler.tick(f"Data to {device}")
        embeds = model(inputs)
        sync(device)
        # profiler.tick("Forward pass")
        embeds_loss = embeds.view(
            (
                config.speaker_encoder.speakers_per_batch,
                config.speaker_encoder.utterances_per_speaker,
                -1,
            )
        ).to(loss_device)
        loss, eer = model.loss(embeds_loss)
        sync(loss_device)
        # profiler.tick("Loss")

        # Backward pass
        model.zero_grad()
        loss.backward()
        # profiler.tick("Backward pass")
        model.do_gradient_ops()
        optimizer.step()
        # profiler.tick("Parameter update")

        # Update tracking data
        now = timer()
        step_times.append(1000 * (now - last_update_timestamp))
        last_update_timestamp = now
        losses.append(loss.item())
        eers.append(eer)
        print(".", end="")

        # Update logs every <vis_every> steps
        if step % vis_every == 0:
            time_string = f"Step time:  mean: {int(np.mean(step_times)):5d}ms  std: {int(np.std(step_times)):5d}ms"
            print(
                f"\nStep {step:6d}   Loss: {np.mean(losses):.4f}   EER: {np.mean(eers):.4f}   {time_string}"
            )

            if writer is not None:
                # Log scalars
                writer.add_scalar("loss", np.mean(losses), step)
                writer.add_scalar("eer", np.mean(eers), step)

                # Log implementation details with timing
                time_info = f"<b>{time_string}</b>"
                writer.add_text(
                    "implementation", f"<b>Device</b>: {device_name}<br>{time_info}"
                )

            # Reset the tracking
            losses.clear()
            eers.clear()
            step_times.clear()

        # Draw projections and save them to the backup folder
        if umap_every != 0 and step % umap_every == 0:
            print(f"Drawing and saving projections (step {step})")
            backup_dir.mkdir(exist_ok=True)
            projection_fpath = backup_dir.joinpath(f"{run_id}_umap_{step:06d}.png")

            with torch.no_grad():
                embeds_np = embeds.detach().cpu().numpy()

            # Create UMAP projection
            try:
                import umap

                n_speakers = min(
                    10, len(embeds_np) // config.speaker_encoder.utterances_per_speaker
                )
                embeds_subset = embeds_np[
                    : n_speakers * config.speaker_encoder.utterances_per_speaker
                ]
                ground_truth = np.repeat(
                    np.arange(n_speakers), config.speaker_encoder.utterances_per_speaker
                )

                # Define colormap
                colormap = (
                    np.array(
                        [
                            [76, 255, 0],
                            [0, 127, 70],
                            [255, 0, 0],
                            [255, 217, 38],
                            [0, 135, 255],
                            [165, 0, 165],
                            [255, 167, 255],
                            [0, 255, 255],
                            [255, 96, 38],
                            [142, 76, 0],
                            [33, 0, 127],
                            [0, 0, 0],
                            [183, 183, 183],
                        ],
                        dtype=np.float,
                    )
                    / 255
                )
                colors = [colormap[i] for i in ground_truth]

                reducer = umap.UMAP()
                projected = reducer.fit_transform(embeds_subset)
                plt.scatter(projected[:, 0], projected[:, 1], c=colors)
                plt.gca().set_aspect("equal", "datalim")
                plt.title(f"UMAP projection (step {step})")
                plt.savefig(projection_fpath)
                plt.close()

                # Log to TensorBoard if available
                if writer is not None:
                    import PIL.Image

                    image = PIL.Image.open(projection_fpath)
                    writer.add_image(
                        "umap_projection", np.array(image), step, dataformats="HWC"
                    )
            except ImportError:
                print("UMAP not available for projections")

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

        # profiler.tick("Extras (visualizations, saving)")

    # Close the writer
    if writer is not None:
        writer.close()