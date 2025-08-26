import struct
from pathlib import Path

import numpy as np
import torch
import webrtcvad
from scipy.ndimage.morphology import binary_dilation

from speaker_encoder.config import get_config
from src.audio_processing import AudioProcessor

# Get configuration
config = get_config()

int16_max = (2**15) - 1


def preprocess_wav(fpath_or_wav: str | Path | np.ndarray, source_sr: int | None = None):
    """
    Applies the preprocessing operations used in training the Speaker Encoder to a waveform
    either on disk or in memory. The waveform will be resampled to match the data hyperparameters.

    :param fpath_or_wav: either a filepath to an audio file (many extensions are supported, not
    just .wav), either the waveform as a numpy array of floats.
    :param source_sr: if passing an audio waveform, the sampling rate of the waveform before
    preprocessing. After preprocessing, the waveform's sampling rate will match the data
    hyperparameters. If passing a filepath, the sampling rate will be automatically detected and
    this argument will be ignored.
    """
    # Load the wav from disk if needed
    if isinstance(fpath_or_wav, str | Path):
        # Use torchaudio for loading and automatic resampling
        wav_tensor, source_sr = AudioProcessor.load_audio(
            fpath_or_wav, target_sr=config.speaker_encoder.sampling_rate
        )
        wav = wav_tensor.squeeze().cpu().numpy()  # Convert to numpy for compatibility
    else:
        wav = fpath_or_wav
        # If source_sr is provided and differs, resample using torchaudio
        if source_sr is not None and source_sr != config.speaker_encoder.sampling_rate:
            wav_tensor = torch.from_numpy(wav).float().unsqueeze(0)
            resampled = AudioProcessor.resample(
                wav_tensor, source_sr, config.speaker_encoder.sampling_rate
            )
            wav = resampled.squeeze().cpu().numpy()

    # Apply the preprocessing: normalize volume and shorten long silences
    wav = normalize_volume(
        wav, config.speaker_encoder.audio_norm_target_dBFS, increase_only=True
    )
    wav = trim_long_silences(wav)

    return wav


def wav_to_mel_spectrogram(wav):
    """
    Derives a mel spectrogram ready to be used by the encoder from a preprocessed audio waveform.
    Note: this not a log-mel spectrogram.
    """
    # Convert numpy array to torch tensor
    wav_tensor = torch.from_numpy(wav).float()

    # Use torchaudio for mel spectrogram computation
    mel_tensor = AudioProcessor.mel_spectrogram(
        wav_tensor,
        sample_rate=config.speaker_encoder.sampling_rate,
        n_fft=int(
            config.speaker_encoder.sampling_rate
            * config.speaker_encoder.mel_window_length_ms
            / 1000
        ),
        hop_length=int(
            config.speaker_encoder.sampling_rate
            * config.speaker_encoder.mel_window_step_ms
            / 1000
        ),
        n_mels=config.speaker_encoder.mel_n_channels,
    )

    # Convert back to numpy and transpose to match librosa output format
    frames = mel_tensor.cpu().numpy()
    return frames.astype(np.float32).T


def trim_long_silences(wav):
    """
    Ensures that segments without voice in the waveform remain no longer than a
    threshold determined by the VAD parameters in params.py.

    :param wav: the raw waveform as a numpy array of floats
    :return: the same waveform with silences trimmed away (length <= original wav length)
    """
    # Compute the voice detection window size
    samples_per_window = (
        config.speaker_encoder.vad_window_length * config.speaker_encoder.sampling_rate
    ) // 1000

    # Trim the end of the audio to have a multiple of the window size
    wav = wav[: len(wav) - (len(wav) % samples_per_window)]

    # Convert the float waveform to 16-bit mono PCM
    pcm_wave = struct.pack(
        f"{len(wav)}h", *(np.round(wav * int16_max)).astype(np.int16)
    )

    # Perform voice activation detection
    voice_flags = []
    vad = webrtcvad.Vad(mode=3)
    for window_start in range(0, len(wav), samples_per_window):
        window_end = window_start + samples_per_window
        voice_flags.append(
            vad.is_speech(
                pcm_wave[window_start * 2 : window_end * 2],
                sample_rate=config.speaker_encoder.sampling_rate,
            )
        )
    voice_flags = np.array(voice_flags)

    # Smooth the voice detection with a moving average
    def moving_average(array, width):
        array_padded = np.concatenate(
            (np.zeros((width - 1) // 2), array, np.zeros(width // 2))
        )
        ret = np.cumsum(array_padded, dtype=float)
        ret[width:] = ret[width:] - ret[:-width]
        return ret[width - 1 :] / width

    audio_mask = moving_average(
        voice_flags, config.speaker_encoder.vad_moving_average_width
    )
    audio_mask = np.round(audio_mask).astype(np.bool)

    # Dilate the voiced regions
    audio_mask = binary_dilation(
        audio_mask, np.ones(config.speaker_encoder.vad_max_silence_length + 1)
    )
    audio_mask = np.repeat(audio_mask, samples_per_window)

    return wav[audio_mask]


def normalize_volume(wav, target_dBFS, increase_only=False, decrease_only=False):
    if increase_only and decrease_only:
        raise ValueError("Both increase only and decrease only are set")
    dBFS_change = target_dBFS - 10 * np.log10(np.mean(wav**2))
    if (dBFS_change < 0 and increase_only) or (dBFS_change > 0 and decrease_only):
        return wav
    return wav * (10 ** (dBFS_change / 20))
