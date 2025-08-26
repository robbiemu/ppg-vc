#!/usr/bin/env python
import argparse
import os
import sys
import logging

import numpy as np
import torch
import yaml
from dotenv import load_dotenv

from utils.load_yaml import HpsYaml, merge_dict

# Load environment variables from .env file in the project root
load_dotenv()

# Configure logging
log_format = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
logging.basicConfig(
    level=logging.INFO,
    format=log_format,
    stream=sys.stdout,  # Log to console
)

# For reproducibility, comment these may speed up training
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Arguments
parser = argparse.ArgumentParser(description="Training PPG2Mel VC model.")
parser.add_argument(
    "--config", type=str, help="Path to experiment config, e.g., config/vc.yaml"
)
parser.add_argument("--name", default=None, type=str, help="Name for logging.")
parser.add_argument(
    "--logdir", default="log/", type=str, help="Logging path.", required=False
)
parser.add_argument(
    "--ckpdir", default="ckpt/", type=str, help="Checkpoint path.", required=False
)
parser.add_argument(
    "--outdir", default="result/", type=str, help="Decode output path.", required=False
)
parser.add_argument(
    "--load",
    default=None,
    type=str,
    help="Load pre-trained model (for training only)",
    required=False,
)
parser.add_argument(
    "--warm_start",
    action="store_true",
    help="Load model weights only, ignore specified layers.",
)
parser.add_argument(
    "--seed",
    default=0,
    type=int,
    help="Random seed for reproducable results.",
    required=False,
)
parser.add_argument(
    "--njobs",
    default=8,
    type=int,
    help="Number of threads for dataloader/decoding.",
    required=False,
)
parser.add_argument("--cpu", action="store_true", help="Disable GPU training.")
parser.add_argument(
    "--no-pin", action="store_true", help="Disable pin-memory for dataloader"
)
parser.add_argument("--test", action="store_true", help="Test the model.")
parser.add_argument("--no-msg", action="store_true", help="Hide all messages.")
parser.add_argument("--finetune", action="store_true", help="Finetune model")
parser.add_argument("--oneshotvc", action="store_true", help="Oneshot VC model")
parser.add_argument("--bilstm", action="store_true", help="BiLSTM VC model")
parser.add_argument(
    "--lsa", action="store_true", help="Use location-sensitive attention (LSA)"
)

###

paras = parser.parse_args()
paras.gpu = not paras.cpu
paras.pin_memory = not paras.no_pin
paras.verbose = not paras.no_msg

# Load default parameters
with open("config/default_params.yaml") as f:
    default_params = yaml.safe_load(f)

# Load experiment-specific parameters
experiment_config = HpsYaml(paras.config)

# Merge them (experiment file overrides defaults)
# Convert HpsYaml to dict for merging
experiment_dict = {}
for k, v in experiment_config.items():
    experiment_dict[k] = v

merged_config_dict = merge_dict(experiment_dict, default_params)
config = HpsYaml(merged_config_dict)  # Re-create the Dotdict object

# Resolve paths using environment variables
data_root = os.getenv("DATA_ROOT")
if hasattr(config, "data"):
    if hasattr(config.data, "train_fid_list"):
        config.data.train_fid_list = os.path.join(data_root, config.data.train_fid_list)
    if hasattr(config.data, "dev_fid_list"):
        config.data.dev_fid_list = os.path.join(data_root, config.data.dev_fid_list)
    if hasattr(config.data, "eval_fid_list"):
        config.data.eval_fid_list = os.path.join(data_root, config.data.eval_fid_list)
    if hasattr(config.data, "vctk_ppg_dir"):
        config.data.vctk_ppg_dir = os.path.join(data_root, config.data.vctk_ppg_dir)
    if hasattr(config.data, "libri_ppg_dir"):
        config.data.libri_ppg_dir = os.path.join(data_root, config.data.libri_ppg_dir)
    if hasattr(config.data, "vctk_f0_dir"):
        config.data.vctk_f0_dir = os.path.join(data_root, config.data.vctk_f0_dir)
    if hasattr(config.data, "libri_f0_dir"):
        config.data.libri_f0_dir = os.path.join(data_root, config.data.libri_f0_dir)
    if hasattr(config.data, "vctk_wav_dir"):
        config.data.vctk_wav_dir = os.path.join(data_root, config.data.vctk_wav_dir)
    if hasattr(config.data, "libri_wav_dir"):
        config.data.libri_wav_dir = os.path.join(data_root, config.data.libri_wav_dir)
    if hasattr(config.data, "vctk_spk_dvec_dir"):
        config.data.vctk_spk_dvec_dir = os.path.join(
            data_root, config.data.vctk_spk_dvec_dir
        )
    if hasattr(config.data, "libri_spk_dvec_dir"):
        config.data.libri_spk_dvec_dir = os.path.join(
            data_root, config.data.libri_spk_dvec_dir
        )

# Set seed for reproducibility
seed = config.training.seed if hasattr(config.training, "seed") else paras.seed
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# Set deterministic behavior if specified
if hasattr(config.training, "deterministic") and config.training.deterministic:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
# For debug use
# torch.autograd.set_detect_anomaly(True)

# Hack to preserve GPU ram just in case OOM later on server
# if paras.gpu and paras.reserve_gpu > 0:
# buff = torch.randn(int(paras.reserve_gpu*1e9//4)).cuda()
# del buff

if paras.oneshotvc:
    print(">>> OneShot VC training ...")
    if paras.bilstm:
        from bin.train_ppg2mel_oneshotvc import Solver
    else:
        from bin.train_linglf02mel_seq2seq_oneshotvc import Solver
    mode = "train"
    solver = Solver(config, paras, mode)
    solver.load_data()
    solver.set_model()
    solver.exec()
    print(">>> Oneshot VC train finished!")
    sys.exit(0)
elif paras.lsa:
    print(">>> Use location sensitive attention based seq2seq model")
    from bin.train_linglf02mel_seq2seq_lsa import Solver

    mode = "train"
    solver = Solver(config, paras, mode)
    solver.load_data()
    solver.set_model()
    solver.exec()
    print(">>> VC train finished!")
    sys.exit(0)
else:
    if paras.finetune:
        from bin.finetune_linglf02mel_seq2seq_encAddlf0 import Solver
    else:
        from bin.train_linglf02mel_seq2seq_encAddlf0 import Solver
    mode = "train"
    solver = Solver(config, paras, mode)
    solver.load_data()
    solver.set_model()
    solver.exec()
    print(">>> VC train finished!")
    sys.exit(0)
