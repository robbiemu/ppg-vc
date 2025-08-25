import logging
import numpy as np
import torch
import torchaudio.functional as F
from scipy.interpolate import interp1d
from scipy.signal import firwin, get_window, lfilter

# Optional YIN import for better high-frequency F0 detection
try:
    import torchyin
    YIN_AVAILABLE = True
except ImportError:
    YIN_AVAILABLE = False


def compute_f0(wav, sr=16000, frame_period=10.0, backend="yin"):
    """Compute F0 using either YIN (preferred) or torchaudio backend.
    
    Args:
        wav: Audio waveform (numpy array or torch tensor)
        sr: Sample rate in Hz
        frame_period: Frame period in milliseconds
        backend: "yin" for torch-pitch-shift YIN, "torchaudio" for torchaudio
        
    Returns:
        f0: F0 contour as numpy array
    """
    # Convert numpy array to torch tensor
    if isinstance(wav, np.ndarray):
        wav_tensor = torch.from_numpy(wav.astype(np.float32))
    else:
        wav_tensor = wav.float()
    
    # Add batch dimension if needed
    if wav_tensor.dim() == 1:
        wav_tensor = wav_tensor.unsqueeze(0)
    
    if backend == "yin" and YIN_AVAILABLE:
        # Use YIN algorithm for better high-frequency performance
        frame_stride = frame_period / 1000.0  # Convert frame_period to seconds
        
        f0 = torchyin.estimate(
            wav_tensor.squeeze(0),  # Remove batch dimension for torchyin
            sample_rate=int(sr),
            pitch_min=50.0,         # Lower bound for human speech
            pitch_max=800.0,        # Upper bound for speech + children's voices
            frame_stride=frame_stride,
            threshold=0.1           # Harmonic threshold
        )
        
        # Convert back to numpy
        f0_numpy = f0.numpy().astype(np.float32)
        
    elif backend == "torchaudio" or not YIN_AVAILABLE:
        # Fallback to torchaudio implementation
        if backend == "yin" and not YIN_AVAILABLE:
            logging.warning("YIN backend requested but torchyin not available. Using torchaudio.")
            
        frame_time = frame_period / 1000.0
        
        f0 = F.detect_pitch_frequency(
            wav_tensor, 
            sample_rate=int(sr),
            frame_time=frame_time,
            win_length=15,   # Smaller window for better high-freq resolution
            freq_low=60,     # Slightly lower bound
            freq_high=1000   # Higher upper bound for better high-freq detection
        )
        
        # Convert back to numpy and squeeze batch dimension
        f0_numpy = f0.squeeze(0).numpy().astype(np.float32)
        
    else:
        raise ValueError(f"Unknown F0 backend: {backend}. Use 'yin' or 'torchaudio'.")
    
    return f0_numpy


def low_pass_filter(x, fs, cutoff=70, padding=True):
    """FUNCTION TO APPLY LOW PASS FILTER

    Args:
        x (ndarray): Waveform sequence
        fs (int): Sampling frequency
        cutoff (float): Cutoff frequency of low pass filter

    Return:
        (ndarray): Low pass filtered waveform sequence
    """

    nyquist = fs // 2
    norm_cutoff = cutoff / nyquist

    # low cut filter
    numtaps = 255
    fil = firwin(numtaps, norm_cutoff)
    x_pad = np.pad(x, (numtaps, numtaps), 'edge')
    lpf_x = lfilter(fil, 1, x_pad)
    lpf_x = lpf_x[numtaps + numtaps // 2: -numtaps // 2]

    return lpf_x


def convert_continuous_f0(f0):
    """CONVERT F0 TO CONTINUOUS F0

    Args:
        f0 (ndarray): original f0 sequence with the shape (T)

    Return:
        (ndarray): continuous f0 with the shape (T)
    """
    # get uv information as binary
    uv = np.float32(f0 != 0)

    # get start and end of f0
    if (f0 == 0).all():
        logging.warn("all of the f0 values are 0.")
        return uv, f0
    start_f0 = f0[f0 != 0][0]
    end_f0 = f0[f0 != 0][-1]

    # padding start and end of f0 sequence
    start_idx = np.where(f0 == start_f0)[0][0]
    end_idx = np.where(f0 == end_f0)[0][-1]
    f0[:start_idx] = start_f0
    f0[end_idx:] = end_f0

    # get non-zero frame index
    nz_frames = np.where(f0 != 0)[0]

    # perform linear interpolation
    f = interp1d(nz_frames, f0[nz_frames])
    cont_f0 = f(np.arange(0, f0.shape[0]))

    return uv, cont_f0


def get_cont_lf0(f0, frame_period=10.0, lpf=False):
    uv, cont_f0 = convert_continuous_f0(f0)
    if lpf:
        cont_f0_lpf = low_pass_filter(cont_f0, int(1.0 / (frame_period * 0.001)), cutoff=20)
        cont_lf0_lpf = cont_f0_lpf.copy()
        nonzero_indices = np.nonzero(cont_lf0_lpf)
        cont_lf0_lpf[nonzero_indices] = np.log(cont_f0_lpf[nonzero_indices])
        # cont_lf0_lpf = np.log(cont_f0_lpf)
        return uv, cont_lf0_lpf 
    else:
        nonzero_indices = np.nonzero(cont_f0)
        cont_lf0 = cont_f0.copy()
        cont_lf0[cont_f0>0] = np.log(cont_f0[cont_f0>0])
        return uv, cont_lf0
