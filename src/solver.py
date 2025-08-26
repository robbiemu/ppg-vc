import abc
import math
import os
import sys
import logging

import torch

# Optional tensorboard import for training logging
try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    SummaryWriter = None
    TENSORBOARD_AVAILABLE = False

from src.option import default_hparas
from src.util import Timer, human_format

logger = logging.getLogger(__name__)


class BaseSolver:
    """
    Prototype Solver for all kinds of tasks
    Arguments
        config - yaml-styled config
        paras  - argparse outcome
        mode   - "train"/"test"
    """

    def __init__(self, config, paras, mode="train"):
        # General Settings
        self.config = config  # load from yaml file
        self.paras = paras  # command line args
        self.mode = mode  # 'train' or 'test'
        for k, v in default_hparas.items():
            setattr(self, k, v)
        self.device = (
            torch.device("cuda")
            if self.paras.gpu and torch.cuda.is_available()
            else torch.device("cpu")
        )

        # Name experiment
        self.exp_name = paras.name
        if self.exp_name is None:
            self.exp_name = self.config.get("exp_name") or self.paras.config.split("/")[
                -1
            ].replace(".yaml", "")
        if self.mode == "train":
            self.exp_name += f"_seed{self.paras.seed}"

        if mode == "train":
            # Filepath setup
            os.makedirs(paras.ckpdir, exist_ok=True)
            self.ckpdir = os.path.join(paras.ckpdir, self.exp_name)
            os.makedirs(self.ckpdir, exist_ok=True)

            # Logger settings
            self.logdir = os.path.join(paras.logdir, self.exp_name)
            if TENSORBOARD_AVAILABLE:
                self.log = SummaryWriter(self.logdir, flush_secs=self.TB_FLUSH_FREQ)
            else:
                self.log = None
                self.verbose(
                    "Warning: TensorBoard not available. Install with: uv add --optional-group training"
                )
            self.timer = Timer()

            # Hyper-parameters
            self.step = 0
            self.valid_step = config.hparas.valid_step
            self.max_step = config.hparas.max_step

            self.verbose(f"Exp. name : {self.exp_name}")
            self.verbose("Loading data... large corpus may took a while.")

        # elif mode == 'test':
        # # Output path
        # os.makedirs(paras.outdir, exist_ok=True)
        # self.ckpdir = os.path.join(paras.outdir, self.exp_name)

        # Load training config to get acoustic feat and build model
        # self.src_config = HpsYaml(config.src.config)
        # self.paras.load = config.src.ckpt

        # self.verbose('Evaluating result of tr. config @ {}'.format(
        # config.src.config))

    def backward(self, loss):
        """
        Standard backward step with self.timer and debugger
        Arguments
            loss - the loss to perform loss.backward()
        """
        self.timer.set()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.GRAD_CLIP
        )
        if math.isnan(grad_norm):
            self.verbose("Error : grad norm is NaN @ step " + str(self.step))
        else:
            self.optimizer.step()
        self.timer.cnt("bw")
        return grad_norm

    def load_ckpt(self):
        """Load ckpt if --load option is specified"""
        if self.paras.load is not None:
            if self.paras.warm_start:
                self.verbose(f"Warm starting model from checkpoint {self.paras.load}.")
                ckpt = torch.load(
                    self.paras.load,
                    map_location=self.device if self.mode == "train" else "cpu",
                    weights_only=True,
                )
                model_dict = ckpt["model"]
                if len(self.config.model.ignore_layers) > 0:
                    model_dict = {
                        k: v
                        for k, v in model_dict.items()
                        if k not in self.config.model.ignore_layers
                    }
                    dummy_dict = self.model.state_dict()
                    dummy_dict.update(model_dict)
                    model_dict = dummy_dict
                self.model.load_state_dict(model_dict)
            else:
                # Load weights
                ckpt = torch.load(
                    self.paras.load,
                    map_location=self.device if self.mode == "train" else "cpu",
                    weights_only=True,
                )
                self.model.load_state_dict(ckpt["model"])

                # Load task-dependent items
                if self.mode == "train":
                    self.step = ckpt["global_step"]
                    self.optimizer.load_opt_state_dict(ckpt["optimizer"])
                    self.verbose(
                        f"Load ckpt from {self.paras.load}, restarting at step {self.step}"
                    )
                else:
                    for k, v in ckpt.items():
                        if type(v) is float:
                            metric, score = k, v
                    self.model.eval()
                    self.verbose(
                        f"Evaluation target = {self.paras.load} (recorded {metric} = {score:.2f} %)"
                    )

    def verbose(self, msg):
        """Verbose function for print information to stdout"""
        if self.paras.verbose:
            if isinstance(msg, list):
                for m in msg:
                    logger.info(m)
            else:
                logger.info(msg)

    def progress(self, msg):
        """Verbose function for updating progress on stdout (do not include newline)"""
        if self.paras.verbose:
            sys.stdout.write("\033[K")  # Clear line
            print(f"[{human_format(self.step)}] {msg}", end="\r")

    def write_log(self, log_name, log_dict):
        """
        Write log to TensorBoard
            log_name  - <str> Name of tensorboard variable
            log_value - <dict>/<array> Value of variable (e.g. dict of losses), passed if value = None
        """
        if not TENSORBOARD_AVAILABLE or self.log is None:
            return  # Skip logging if tensorboard is not available

        if type(log_dict) is dict:
            log_dict = {
                key: val
                for key, val in log_dict.items()
                if (val is not None and not math.isnan(val))
            }
        if log_dict is None:
            pass
        elif len(log_dict) > 0:
            if "align" in log_name or "spec" in log_name:
                img, form = log_dict
                self.log.add_image(
                    log_name, img, global_step=self.step, dataformats=form
                )
            elif "text" in log_name or "hyp" in log_name:
                self.log.add_text(log_name, log_dict, self.step)
            elif "audio" in log_name:
                audio_data, sample_rate = log_dict
                self.log.add_audio(
                    log_name, audio_data, global_step=self.step, sample_rate=sample_rate
                )
            else:
                self.log.add_scalars(log_name, log_dict, self.step)

    def log_hparams(self, hparams_dict):
        """
        Log hyperparameters to TensorBoard
            hparams_dict - <dict> Dictionary of hyperparameters to log
        """
        if not TENSORBOARD_AVAILABLE or self.log is None:
            return  # Skip logging if tensorboard is not available
            
        # Add hyperparameters to TensorBoard
        self.log.add_hparams(hparams_dict, {})

    def optimize_model_with_compile(self):
        """
        Apply torch.compile optimization to the model if enabled and available
        Should be called after model initialization and before training
        """
        # PyTorch 2.x optimization settings - enable by default if available
        enable_torch_compile = getattr(self.paras, "torch_compile", True)

        if hasattr(torch, "compile") and enable_torch_compile:
            try:
                self.verbose("Applying torch.compile optimization to model...")
                self.model = torch.compile(self.model)
                self.verbose("torch.compile optimization applied successfully")
            except Exception as e:
                self.verbose(
                    f"Warning: torch.compile failed: {e}. Continuing without compilation."
                )
        elif not hasattr(torch, "compile"):
            self.verbose(
                "torch.compile not available (PyTorch < 2.0), skipping optimization"
            )
        else:
            self.verbose("torch.compile optimization disabled")

    def save_checkpoint(self, f_name, metric, score, show_msg=True):
        """'
        Ckpt saver
            f_name - <str> the name of ckpt file (w/o prefix) to store, overwrite if existed
            score  - <float> The value of metric used to evaluate model
        """
        ckpt_path = os.path.join(self.ckpdir, f_name)
        full_dict = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.get_opt_state_dict(),
            "global_step": self.step,
            metric: score,
        }

        torch.save(full_dict, ckpt_path)
        if show_msg:
            self.verbose(
                f"Saved checkpoint (step = {human_format(self.step)}, {metric} = {score:.2f}) and status @ {ckpt_path}"
            )

    # ----------------------------------- Abtract Methods ------------------------------------------ #
    @abc.abstractmethod
    def load_data(self):
        """
        Called by main to load all data
        After this call, data related attributes should be setup (e.g. self.tr_set, self.dev_set)
        No return value
        """
        raise NotImplementedError

    @abc.abstractmethod
    def set_model(self):
        """
        Called by main to set models
        After this call, model related attributes should be setup (e.g. self.l2_loss)
        The followings MUST be setup
            - self.model (torch.nn.Module)
            - self.optimizer (src.Optimizer),
                init. w/ self.optimizer = src.Optimizer(self.model.parameters(),**self.config['hparas'])
        Loading pre-trained model should also be performed here
        No return value
        """
        raise NotImplementedError

    @abc.abstractmethod
    def exec(self):
        """
        Called by main to execute training/inference
        """
        raise NotImplementedError
