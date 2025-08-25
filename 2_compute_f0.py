import os
import glob2
import numpy as np
import io
from tqdm import tqdm
from src.audio_processing import AudioProcessor
import torch
from multiprocessing import cpu_count
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import yaml

# Try to use enhanced F0 utilities with YIN support
try:
    from utils.f0_utils import compute_f0 as enhanced_compute_f0
    F0_ENHANCED = True
except ImportError:
    # Fallback to basic torchaudio
    import torchaudio.functional as F
    F0_ENHANCED = False

# Load configuration
with open('config/default_params.yaml', 'r') as f:
    config = yaml.safe_load(f)
default_f0_floor = config['f0_extraction']['f0_floor']
default_f0_ceil = config['f0_extraction']['f0_ceil']
default_frame_period = config['f0_extraction']['frame_period_ms']


def compute_f0(
    wav, 
    sr,
    f0_floor=20.0,
    f0_ceil=600.0,
    frame_period=10.0
):
    """F0 computation with enhanced backend support (YIN preferred, torchaudio fallback)."""
    
    if F0_ENHANCED:
        # Use enhanced F0 utilities with YIN/torchaudio automatic selection
        # Map parameters to the enhanced function signature
        return enhanced_compute_f0(
            wav, 
            sr=int(sr), 
            frame_period=frame_period,
            backend="yin"  # Prefer YIN, will fallback to torchaudio if unavailable
        )
    else:
        # Fallback to basic torchaudio implementation
        # Convert numpy array to torch tensor
        if isinstance(wav, np.ndarray):
            wav_tensor = torch.from_numpy(wav).float()
        else:
            wav_tensor = wav.float()
        
        # Add batch dimension if needed
        if wav_tensor.dim() == 1:
            wav_tensor = wav_tensor.unsqueeze(0)
        
        # Convert frame_period from ms to seconds
        frame_time = frame_period / 1000.0
        
        # Use torchaudio's pitch detection
        f0 = F.detect_pitch_frequency(
            wav_tensor, 
            sample_rate=int(sr),
            frame_time=frame_time,
            freq_low=int(f0_floor),
            freq_high=int(f0_ceil)
        )
        
        # Convert back to numpy and squeeze batch dimension
        f0_numpy = f0.squeeze(0).numpy().astype(np.float32)
        
        return f0_numpy


def compute_f0_from_wav(
    wavfile_path,
    sampling_rate,
    f0_floor, 
    f0_ceil,
    frame_period_ms,
):
    # Load and resample audio using torchaudio
    wav_tensor, sr = AudioProcessor.load_audio(wavfile_path, target_sr=sampling_rate)
    
    # Convert to numpy for pyworld (when available)
    wav = wav_tensor.squeeze().cpu().numpy()
    
    if len(wav) < sr:
        return None, sr, len(wav)
    
    # Note: sr is already sampling_rate due to target_sr parameter above
    f0 = compute_f0(wav, sr, f0_floor, f0_ceil, frame_period_ms)
    return f0, sr, len(wav)


def process_one(
    wav_file_path,
    args,
    output_dir,
):
    fid = os.path.basename(wav_file_path)[:-4]
    save_fname = f"{output_dir}/{fid}.f0.npy"
    if os.path.isfile(save_fname):
        return

    f0, sr, wav_len = compute_f0_from_wav(
        wav_file_path, args.sampling_rate,
        args.f0_floor, args.f0_ceil, args.frame_period_ms)
    if f0 is None:
        return
    np.save(save_fname, f0, allow_pickle=False)


def run(args):
    """Compute merged f0 values."""
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    wav_dir = args.wav_dir
    # Get file id list
    wav_file_list = glob2.glob(f"{wav_dir}/**/*.wav")
    print(f"Globbed {len(wav_file_list)} wave files.")
    
    # Multi-process worker
    if args.num_workers < 2 :
        for wav_file_path in tqdm(wav_file_list):
            process_one(wav_file_path, args, output_dir)
    else:
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            futures = []
            for wav_file_path in wav_file_list:
                futures.append(executor.submit(
                    partial(
                        process_one, wav_file_path, args, output_dir,
                    )
                ))
            results = [future.result() for future in tqdm(futures)]
    

def get_parser():
    import argparse
    parser = argparse.ArgumentParser(description="Compute merged f0 values")
    parser.add_argument(
        "--wav_dir",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--frame_period_ms",
        default=10,
        type=float,
    )
    parser.add_argument(
        "--sampling_rate",
        default=24000,
        type=int,
    )
    parser.add_argument(
        "--f0_floor",
        default=80,
        type=int,
    )
    parser.add_argument(
        "--f0_ceil",
        default=600,
        type=int
    )
    parser.add_argument(
        "--num_workers",
        default=10,
        type=int
    )
    return parser


def main():
    parser = get_parser()
    args = parser.parse_args()
    print(args)
    
    # Display F0 backend information
    if F0_ENHANCED:
        print("✅ Using enhanced F0 extraction with YIN/TorchAudio backends")
    else:
        print("⚠️  Using basic TorchAudio F0 extraction (install utils.f0_utils for YIN support)")
    
    run(args)


if __name__ == "__main__":
    main()   
