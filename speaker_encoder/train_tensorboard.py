from dataclasses import dataclass
from pathlib import Path
from time import perf_counter as timer

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.profiler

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

# Get configuration
config = get_config()


@dataclass
class TrainingState:
    """Encapsulates training state variables."""

    step_times: list = None
    losses: list = None
    eers: list = None
    last_update_timestamp: float = 0.0

    def __post_init__(self):
        if self.step_times is None:
            self.step_times = []
        if self.losses is None:
            self.losses = []
        if self.eers is None:
            self.eers = []


def sync(device: torch.device):
    """Synchronize CUDA operations."""
    # FIXME
    return
    # For correct profiling (cuda operations are async)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def initialize_training(
    clean_data_root: Path, models_dir: Path, force_restart: bool, run_id: str
) -> tuple[
    SpeakerVerificationDataset,
    SpeakerVerificationDataLoader,
    SpeakerEncoder,
    torch.optim.Optimizer,
    Path,
    Path,
    int,
]:
    """Initialize training components."""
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

    return dataset, loader, model, optimizer, state_fpath, backup_dir, init_step


def setup_tensorboard(
    dataset: SpeakerVerificationDataset, no_visdom: bool, run_id: str
) -> tuple[SummaryWriter | None, str]:
    """Setup TensorBoard writer and log initial information."""
    writer = None
    device_name = "CPU"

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
        print(
            "TensorBoard not available. Install with: uv add --optional-group training"
        )

    return writer, device_name


def process_batch(
    speaker_batch, model: SpeakerEncoder, device, loss_device
) -> tuple[torch.Tensor, float, float]:
    """Process a single batch through forward pass and loss calculation."""
    # Forward pass
    inputs = torch.from_numpy(speaker_batch.data).to(device)
    sync(device)
    embeds = model(inputs)
    sync(device)
    embeds_loss = embeds.view(
        (
            config.speaker_encoder.speakers_per_batch,
            config.speaker_encoder.utterances_per_speaker,
            -1,
        )
    ).to(loss_device)
    loss, eer = model.loss(embeds_loss)
    sync(loss_device)

    return embeds, loss, eer


def update_logs(
    state: TrainingState,
    writer: SummaryWriter | None,
    device_name: str,
    step: int,
    vis_every: int,
) -> None:
    """Update logs every vis_every steps."""
    # Update logs every <vis_every> steps
    if step % vis_every == 0:
        time_string = f"Step time:  mean: {int(np.mean(state.step_times)):5d}ms  std: {int(np.std(state.step_times)):5d}ms"
        print(
            f"\nStep {step:6d}   Loss: {np.mean(state.losses):.4f}   EER: {np.mean(state.eers):.4f}   {time_string}"
        )

        if writer is not None:
            # Log scalars
            writer.add_scalar("loss", np.mean(state.losses), step)
            writer.add_scalar("eer", np.mean(state.eers), step)

            # Log implementation details with timing
            time_info = f"<b>{time_string}</b>"
            writer.add_text(
                "implementation", f"<b>Device</b>: {device_name}<br>{time_info}"
            )

        # Reset the tracking
        state.losses.clear()
        state.eers.clear()
        state.step_times.clear()


def handle_projections(
    embeds: torch.Tensor,
    step: int,
    run_id: str,
    backup_dir: Path,
    writer: SummaryWriter | None,
) -> None:
    """Handle UMAP projections and visualization."""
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


def save_model(
    model: SpeakerEncoder,
    optimizer: torch.optim.Optimizer,
    state_fpath: Path,
    backup_dir: Path,
    run_id: str,
    step: int,
    save_every: int,
    backup_every: int,
) -> None:
    """Handle model saving and backups."""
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
    """Main training function - refactored for better complexity."""
    # Initialize training components
    dataset, loader, model, optimizer, state_fpath, backup_dir, init_step = (
        initialize_training(clean_data_root, models_dir, force_restart, run_id)
    )

    # Setup TensorBoard
    writer, device_name = setup_tensorboard(dataset, no_visdom, run_id)

    # Initialize training state
    state = TrainingState()
    state.last_update_timestamp = timer()
    print(f"Updating the visualizations every {vis_every} steps.")

    # Define a schedule for the profiler
    prof_schedule = torch.profiler.schedule(
        wait=5,  # Ignore the first 5 steps
        warmup=1,  # Warm up for 1 step
        active=3,  # Record the next 3 steps
        repeat=2,  # Repeat this cycle 2 times
    )

    # Define the profiler context manager
    profiler = torch.profiler.profile(
        schedule=prof_schedule,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(f"log/{run_id}"),
        record_shapes=True,
        with_stack=True,
    )

    # Training loop
    print("Starting training...")
    with profiler:
        for step, speaker_batch in enumerate(loader, init_step):
            # Process batch
            embeds, loss, eer = process_batch(
                speaker_batch, model, model.device, torch.device("cpu")
            )

            # Backward pass
            model.zero_grad()
            loss.backward()
            model.do_gradient_ops()
            optimizer.step()

            # Update tracking data
            now = timer()
            state.step_times.append(1000 * (now - state.last_update_timestamp))
            state.last_update_timestamp = now
            state.losses.append(loss.item())
            state.eers.append(eer)
            print(".", end="")

            # Update logs
            update_logs(state, writer, device_name, step, vis_every)

            # Draw projections and save them to the backup folder
            if umap_every != 0 and step % umap_every == 0:
                handle_projections(embeds, step, run_id, backup_dir, writer)

            # Save model
            save_model(
                model,
                optimizer,
                state_fpath,
                backup_dir,
                run_id,
                step,
                save_every,
                backup_every,
            )

            # At the end of the loop, signal the profiler to step
            profiler.step()

    # Print the summary of the last active cycle
    if hasattr(profiler, "key_averages") and profiler.key_averages:
        print(profiler.key_averages().table(sort_by="cpu_time_total", row_limit=10))

    # Close the writer
    if writer is not None:
        writer.close()
