## Plan for Modernizing Your Voice Conversion Project: Migrating to TorchAudio and Upgrading to PyTorch 2.8

This document outlines a comprehensive plan to upgrade your voice conversion project by migrating from `librosa` and `resampy` to `torchaudio` and leveraging the modern features of PyTorch 2.8. This will not only modernize your codebase but also potentially improve performance and simplify your data processing pipelines.

### Part 1: Migrating from `librosa` and `resampy` to `torchaudio`

The core of this migration involves replacing audio processing functions from `librosa` and `resampy` with their equivalents from `torchaudio`. `torchaudio` is tightly integrated with PyTorch, which allows for GPU acceleration of audio processing tasks and simplifies the overall workflow.

#### 1.1. Audio Loading

Your project currently uses a mix of `librosa.load`, `soundfile.read`, and `scipy.io.wavfile.read` for loading audio files. These can all be consolidated by using `torchaudio.load`.

**Current Implementation (example from `1_compute_ctc_att_bnf.py`):**
```python
import soundfile
import librosa

# ...
audio, sr = soundfile.read(wav_file, always_2d=False)
if sr != SAMPLE_RATE:
    audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
wav_tensor = torch.from_numpy(audio).float().to(device).unsqueeze(0)
```

**Proposed `torchaudio` Implementation:**
```python
import torchaudio
import torchaudio.transforms as T

# ...
waveform, sample_rate = torchaudio.load(wav_file)
if sample_rate != TARGET_SAMPLE_RATE:
    resampler = T.Resample(orig_freq=sample_rate, new_freq=TARGET_SAMPLE_RATE)
    waveform = resampler(waveform)
wav_tensor = waveform.float().to(device) # torchaudio.load already returns a tensor
```

**Key Changes and Benefits:**

*   **Unified API**: Use a single function, `torchaudio.load`, for all audio loading.
*   **Direct Tensor Output**: `torchaudio.load` returns a PyTorch tensor directly, eliminating the need for `torch.from_numpy`.
*   **GPU Compatibility**: `torchaudio` operations can be performed on the GPU, which can accelerate your preprocessing pipeline.

**Action Items:**

*   Replace all instances of `librosa.load`, `soundfile.read`, and `scipy.io.wavfile.read` with `torchaudio.load`.
*   Update the subsequent code to handle the tensor output from `torchaudio.load`.

#### 1.2. Resampling

You are currently using both `librosa.resample` and `resampy.resample`. These should be replaced with `torchaudio.transforms.Resample`.

**Current Implementation (example from `2_compute_f0.py`):**
```python
import resampy

# ...
if sr != sampling_rate:
    wav = resampy.resample(wav, sr, sampling_rate)
```

**Proposed `torchaudio` Implementation:**
```python
import torchaudio.transforms as T

# ...
if sr != sampling_rate:
    resampler = T.Resample(orig_freq=sr, new_freq=sampling_rate)
    wav = resampler(torch.from_numpy(wav).float().unsqueeze(0)).squeeze(0).numpy() # Assuming wav is a numpy array
```

**Key Changes and Benefits:**

*   **`nn.Module` Integration**: `torchaudio.transforms.Resample` is an `nn.Module`, making it easy to integrate into your data loading pipeline and even use on the GPU.
*   **Consistency**: Uses the same library for all audio operations.

**Action Items:**

*   Identify all calls to `librosa.resample` and `resampy.resample`.
*   Replace them with `torchaudio.transforms.Resample`. Be mindful of the input and output types (tensors vs. numpy arrays).

#### 1.3. Mel Spectrogram Calculation

This is a critical step. Your project uses `librosa.feature.melspectrogram` and `librosa.filters.mel`. You can replace this with `torchaudio.transforms.MelSpectrogram`.

**Current Implementation (example from `speaker_encoder/audio.py`):**
```python
import librosa

# ...
def wav_to_mel_spectrogram(wav):
    frames = librosa.feature.melspectrogram(
        wav,
        sampling_rate,
        n_fft=int(sampling_rate * mel_window_length / 1000),
        hop_length=int(sampling_rate * mel_window_step / 1000),
        n_mels=mel_n_channels
    )
    return frames.astype(np.float32).T
```

**Proposed `torchaudio` Implementation:**
```python
import torch
import torchaudio.transforms as T

# ...
def wav_to_mel_spectrogram(wav_tensor, sampling_rate, mel_window_length_ms, mel_window_step_ms, n_mels):
    n_fft = int(sampling_rate * mel_window_length_ms / 1000)
    hop_length = int(sampling_rate * mel_window_step_ms / 1000)
    
    mel_spectrogram_transform = T.MelSpectrogram(
        sample_rate=sampling_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    )
    
    mel_spectrogram = mel_spectrogram_transform(wav_tensor)
    return mel_spectrogram.squeeze(0).T # Output is (Channels, Mels, Time), so we transpose
```

**Important Considerations for Mel Spectrograms:**

*   **Parameter Matching**: Ensure that parameters like `n_fft`, `hop_length`, `n_mels`, `fmin`, and `fmax` are identical between your old and new implementations to maintain compatibility with your pretrained models.
*   **Output Differences**: `librosa` and `torchaudio` might produce slightly different mel spectrograms even with the same parameters due to differences in their underlying implementations (e.g., filter bank generation). It is crucial to test and potentially fine-tune your models after migrating this part of the code. You can find resources online comparing the two and explaining how to match their outputs as closely as possible.

**Action Items:**

*   Replace the `wav_to_mel_spectrogram` function and other mel spectrogram calculations with `torchaudio.transforms.MelSpectrogram`.
*   Carefully match all parameters.
*   Validate the output of the new implementation against the old one and be prepared for potential fine-tuning.

### Part 2: Upgrading to PyTorch 2.8 and Modern Practices

With the migration to `torchaudio` complete, you can now leverage the new features in PyTorch 2.8 to improve performance and modernize your code.

#### 2.1. `torch.compile` for Performance

PyTorch 2.0 introduced `torch.compile`, a feature that can significantly speed up your models by JIT-compiling them. This is a one-line change that can yield substantial performance gains.

**How to use it:**

In your `BaseSolver` class, after you initialize your model, you can compile it:

```python
# In bin/solver.py, within the set_model method of your Solver classes

# ... after model initialization
self.model = self.model.to(self.device)
if torch.__version__ >= "2.0.0":
    self.model = torch.compile(self.model)
# ... rest of the set_model method
```

**Benefits:**

*   **Speed**: Can lead to significant training and inference speedups.
*   **Ease of Use**: It's a simple, one-line addition to your code.

**Action Items:**

*   Add `self.model = torch.compile(self.model)` to your `set_model` methods in your solver classes.
*   Benchmark your training and inference pipelines to quantify the performance improvement.

#### 2.2. Modern `torchaudio` APIs

As you migrate, prefer using the `torchaudio.transforms` classes over the functional equivalents in `torchaudio.functional`. The transform classes are `nn.Module`s, which means they can be part of your model definitions, serialized with the model, and easily moved between devices.

**Example:**

Instead of calling `torchaudio.functional.resample` every time, you can have a resampling layer in your data loading pipeline or model:

```python
class MyDataPreprocessor(nn.Module):
    def __init__(self, source_sr, target_sr):
        super().__init__()
        self.resampler = T.Resample(orig_freq=source_sr, new_freq=target_sr)

    def forward(self, waveform):
        return self.resampler(waveform)
```

#### 2.3. Future-Proofing I/O with `TorchCodec`

The `torchaudio` 2.8 release notes mention that audio and video I/O capabilities are being consolidated into a new library called `TorchCodec`. While `torchaudio.load` is still the standard, be aware of this future direction. For now, using `torchaudio.load` is the correct approach, but keep an eye on `TorchCodec` for future updates to your project.

### Summary of the Upgrade Plan

1.  **Replace Audio I/O**: Systematically replace all audio loading functions with `torchaudio.load`.
2.  **Replace Resampling**: Replace all resampling functions with `torchaudio.transforms.Resample`.
3.  **Replace Mel Spectrogram Calculation**: Replace mel spectrogram generation with `torchaudio.transforms.MelSpectrogram`, paying close attention to parameter matching and potential output differences.
4.  **Boost Performance with `torch.compile`**: Apply `torch.compile` to your models for a potentially significant speedup.
5.  **Embrace `torchaudio.transforms`**: Use the `nn.Module`-based transforms for a cleaner and more integrated audio processing pipeline.

By following this plan, you will have a more modern, efficient, and maintainable voice conversion project that is well-positioned for future developments in the PyTorch ecosystem.