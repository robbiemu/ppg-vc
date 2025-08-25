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


def interp1d_torch(x, y, new_x, device=None):
    """PyTorch-based linear interpolation.
    
    Args:
        x: input x values (1D tensor or numpy array)
        y: input y values (1D tensor or numpy array)
        new_x: new x values to interpolate at (1D tensor or numpy array)
        device: device to perform computation on
        
    Returns:
        Interpolated y values at new_x positions
    """
    # Convert inputs to tensors if needed
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x.astype(np.float32))
    if isinstance(y, np.ndarray):
        y = torch.from_numpy(y.astype(np.float32))
    if isinstance(new_x, np.ndarray):
        new_x = torch.from_numpy(new_x.astype(np.float32))
    
    # Move to specified device if needed
    if device is not None:
        x = x.to(device)
        y = y.to(device)
        new_x = new_x.to(device)
    
    # Ensure tensors are on the same device and sorted
    sorted_x, indices = torch.sort(x)
    sorted_y = y[indices]
    
    # Find the interval for each new_x point
    right_indices = torch.searchsorted(sorted_x, new_x, right=False)
    
    # Handle boundary conditions
    right_indices = torch.clamp(right_indices, 1, len(sorted_x) - 1)
    left_indices = right_indices - 1
    
    # Get the interval boundaries
    x_left, x_right = sorted_x[left_indices], sorted_x[right_indices]
    y_left, y_right = sorted_y[left_indices], sorted_y[right_indices]
    
    # Calculate the slope and interpolate
    # Handle case where x_left == x_right to avoid division by zero
    x_diff = x_right - x_left
    x_diff = torch.where(x_diff == 0, torch.ones_like(x_diff), x_diff)
    slope = (y_right - y_left) / x_diff
    
    return y_left + slope * (new_x - x_left)


def compute_f0(wav, sr=16000, frame_period=10.0, backend="yin"):
    """Compute F0 using either YIN (preferred) or torchaudio backend.
    
    Args:
        wav: Audio waveform (numpy array or torch tensor)
        sr: Sample rate in Hz
        frame_period: Frame period in milliseconds
        backend: "yin" for torchyin, "torchaudio" for torchaudio
        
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


def convert_continuos_f0(f0):
    """CONVERT F0 TO CONTINUOUS F0 (Legacy function with typo - kept for compatibility)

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


def convert_continuous_f0(f0, return_tensors=True):
    """CONVERT F0 TO CONTINUOUS F0 (Tensor-native version)

    Args:
        f0 (ndarray or tensor): original f0 sequence with the shape (T)
        return_tensors (bool): if True, return tensors; if False, return numpy arrays

    Return:
        uv, cont_f0: (tensor/ndarray) continuous f0 and voicing flags with the shape (T)
    """
    # Convert input to tensor if needed, but keep track of original type
    original_was_numpy = isinstance(f0, np.ndarray)
    if original_was_numpy:
        f0_tensor = torch.from_numpy(f0.astype(np.float32))
    else:
        f0_tensor = f0.clone().float()
    
    # get uv information as binary
    uv = (f0_tensor != 0).float()

    # get start and end of f0
    if (f0_tensor == 0).all():
        logging.warn("all of the f0 values are 0.")
        if return_tensors:
            return uv, f0_tensor
        else:
            return uv.numpy(), f0_tensor.numpy()
    
    # Get non-zero values
    nonzero_mask = f0_tensor != 0
    nonzero_f0 = f0_tensor[nonzero_mask]
    start_f0 = nonzero_f0[0]
    end_f0 = nonzero_f0[-1]

    # Find start and end indices
    start_idx = torch.where(f0_tensor == start_f0)[0][0]
    end_idx = torch.where(f0_tensor == end_f0)[0][-1]
    
    # Create a copy for modification
    f0_padded = f0_tensor.clone()
    
    # padding start and end of f0 sequence
    f0_padded[:start_idx] = start_f0
    f0_padded[end_idx:] = end_f0

    # get non-zero frame indices
    nz_frames = torch.where(f0_padded != 0)[0].float()
    nz_f0_values = f0_padded[nz_frames.long()]

    # perform linear interpolation using our tensor-native function
    all_frames = torch.arange(0, f0_tensor.shape[0], device=f0_tensor.device, dtype=torch.float32)
    cont_f0 = interp1d_torch(nz_frames, nz_f0_values, all_frames, device=f0_tensor.device)

    # Return in requested format
    if return_tensors and not original_was_numpy:
        return uv, cont_f0
    else:
        return uv.numpy(), cont_f0.numpy()


def get_cont_lf0(f0, frame_period=10.0, lpf=False, return_tensors=None):
    """Get continuous log-F0 and voicing flags (Tensor-native version).
    
    Args:
        f0: F0 contour (numpy array or torch tensor)
        frame_period: Frame period in milliseconds
        lpf: Whether to apply low-pass filtering
        return_tensors: If None, auto-detect based on input type. If True/False, force return type.
        
    Returns:
        uv: Voicing flags (tensor or numpy array based on input/return_tensors)
        cont_lf0: Continuous log-F0 (tensor or numpy array based on input/return_tensors)
    """
    # Determine return type
    input_is_tensor = isinstance(f0, torch.Tensor)
    if return_tensors is None:
        return_tensors = input_is_tensor
    
    # Get continuous F0 using tensor-native function
    uv, cont_f0 = convert_continuous_f0(f0, return_tensors=True)  # Always work with tensors internally
    
    if lpf:
        # For LPF, we need to convert to numpy temporarily since scipy is used
        cont_f0_np = cont_f0.numpy() if isinstance(cont_f0, torch.Tensor) else cont_f0
        cont_f0_lpf = low_pass_filter(cont_f0_np, int(1.0 / (frame_period * 0.001)), cutoff=20)
        
        if return_tensors:
            cont_f0_lpf_tensor = torch.from_numpy(cont_f0_lpf).float()
            # Apply log to non-zero values
            nonzero_mask = cont_f0_lpf_tensor > 0
            cont_lf0_lpf = cont_f0_lpf_tensor.clone()
            cont_lf0_lpf[nonzero_mask] = torch.log(cont_f0_lpf_tensor[nonzero_mask])
            return uv, cont_lf0_lpf
        else:
            cont_lf0_lpf = cont_f0_lpf.copy()
            nonzero_indices = np.nonzero(cont_lf0_lpf)
            cont_lf0_lpf[nonzero_indices] = np.log(cont_f0_lpf[nonzero_indices])
            return uv.numpy(), cont_lf0_lpf
    else:
        # No LPF case - pure tensor operations
        if return_tensors:
            # Apply log to non-zero values using tensor operations
            nonzero_mask = cont_f0 > 0
            cont_lf0 = cont_f0.clone()
            cont_lf0[nonzero_mask] = torch.log(cont_f0[nonzero_mask])
            return uv, cont_lf0
        else:
            # Return numpy arrays
            cont_f0_np = cont_f0.numpy() if isinstance(cont_f0, torch.Tensor) else cont_f0
            uv_np = uv.numpy() if isinstance(uv, torch.Tensor) else uv
            
            nonzero_indices = np.nonzero(cont_f0_np)
            cont_lf0 = cont_f0_np.copy()
            cont_lf0[cont_f0_np > 0] = np.log(cont_f0_np[cont_f0_np > 0])
            return uv_np, cont_lf0
