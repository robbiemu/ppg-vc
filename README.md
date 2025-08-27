This is a modernization of the original ppg-vc repo.

# One-shot Phonetic PosteriorGram (PPG)-Based Voice Conversion (PPG-VC): Any-to-Many Voice Conversion with Location-Relative Sequence-to-Sequence Modeling (TASLP 2021)

### [Paper](https://arxiv.org/abs/2009.02725v3) | [Pre-trained models](https://drive.google.com/drive/folders/1JeFntg2ax9gX4POFbQwcS85eC9hyQ6W6?usp=sharing) | [Paper Demo](https://liusongxiang.github.io/BNE-Seq2SeqMoL-VC/)

This paper proposes an any-to-many location-relative, sequence-to-sequence (seq2seq) based, non-parallel voice conversion approach. In this approach, we combine a bottle-neck feature extractor (BNE) with a seq2seq based synthesis module. During the training stage, an encoder-decoder based hybrid connectionist-temporal-classification-attention (CTC-attention) phoneme recognizer is trained, whose encoder has a bottle-neck layer. A BNE is obtained from the phoneme recognizer and is utilized to extract speaker-independent, dense and rich linguistic representations from spectral features. Then a multi-speaker location-relative attention based seq2seq synthesis model is trained to reconstruct spectral features from the bottle-neck features, conditioning on speaker representations for speaker identity control in the generated speech. To mitigate the difficulties of using seq2seq based models to align long sequences, we down-sample the input spectral feature along the temporal dimension and equip the synthesis model with a discretized mixture of logistic (MoL) attention mechanism. Since the phoneme recognizer is trained with large speech recognition data corpus, the proposed approach can conduct any-to-many voice conversion. Objective and subjective evaluations shows that the proposed any-to-many approach has superior voice conversion performance in terms of both naturalness and speaker similarity. Ablation studies are conducted to confirm the effectiveness of feature selection and model design strategies in the proposed approach. The proposed VC approach can readily be extended to support any-to-any VC (also known as one/few-shot VC), and achieve high performance according to objective and subjective evaluations.

<p align="center">
	<img src='./figs/seq2seq_bnf2mel.png' width=500 >
</p>
<p align="center">
Diagram of the BNE-Seq2seqMoL system.
</p>


This repo implements an updated version of PPG-based VC models.

Notes:

- The PPG model provided in `conformer_ppg_model` is based on Hybrid CTC-Attention phoneme recognizer, trained with LibriSpeech (960hrs). PPGs have frame-shift of 10 ms, with dimensionality of 144. This modelis very much similar to the one used in [this paper](https://arxiv.org/pdf/2011.05731v2.pdf).

- This repo uses [Hifi-GAN V1](https://github.com/jik876/hifi-gan) as the vocoder model, sampling rate of synthesized audio is 24kHz.

## Updates!
- We provide an audio sample uttered by Barack Obama ([link](https://drive.google.com/file/d/10Cgtw14UtVf2jTqKtR-C1y5bZqq6Ue7U/view?usp=sharing)), you can convert any voice into Obama's voice using this sample as reference. Please have a try!
- BNE-Seq2seqMoL One-shot VC model are uploaded ([link](https://drive.google.com/drive/folders/1JeFntg2ax9gX4POFbQwcS85eC9hyQ6W6?usp=sharing))
- BiLSTM-based One-shot VC model are uploaded ([link](https://drive.google.com/drive/folders/1JeFntg2ax9gX4POFbQwcS85eC9hyQ6W6?usp=sharing))


## Configuration System

This project now uses a hierarchical configuration system:

1. `config/default_params.yaml` - Default parameters for all modules
2. Experiment YAML files - Experiment-specific configurations (in `config/experiments/`)
3. Environment variables - Machine-specific paths (defined in `.env`)

To set up your environment:

```bash
cp config/.env.example .env
```

Then edit `.env` to match your local paths.

See `config/README.md` for more details.
```
$ cd tools
$ make
```

Note: If you want to specify Python version, CUDA version or PyTorch version, please run for example:

```
$ make PYTHON=3.7 CUDA_VERSION=10.1 PYTORCH_VERSION=1.6
```

### Conversion with a pretrained model
1. Download a model from [here](https://drive.google.com/drive/folders/1JeFntg2ax9gX4POFbQwcS85eC9hyQ6W6?usp=sharing), we recommend to first try the model `bneSeq2seqMoL-vctk-libritts460-oneshot`. Put the config file and the checkpoint file in a folder `<model_dir>`.
2. Prepare a source wav directory `<source_wav_dur>`, where the wavs inside are what you want to convert.
3. Prepare a reference audio sample (i.e., the target voice you want convert to) `<ref_wavpath>`.
4. Run `test.sh` as:
```
sh test.sh <model_dir>/seq2seq_mol_ppg2mel_vctk_libri_oneshotvc_r4_normMel_v2.yaml <model_dir>/best_loss_step_304000.pth \
  <source_wav_dir> <ref_wavpath>
```
The converted wavs are saved in the folder `vc_gen_wavs`.

## F0 (Fundamental Frequency) Extraction

This project features a modern, dual-backend F0 extraction system as part of the comprehensive migration from legacy audio libraries (librosa, pyworld) to PyTorch/torchaudio.

### Backend Options

#### 1. YIN Algorithm (Default - Recommended)
The preferred F0 extraction uses the **YIN algorithm** via the `torch-yin` package, providing:
- **Superior high-frequency accuracy** for children's voices, falsetto, and singing
- **Eliminates sub-harmonic detection errors** common with autocorrelation methods
- **8x faster runtime** compared to torchaudio
- **Better robustness** across the full speech frequency spectrum

#### 2. TorchAudio Backend (Fallback)
Automatic fallback to torchaudio's `detect_pitch_frequency` when `torch-yin` is unavailable:
- **Reliable baseline performance** for standard speech frequencies (80-400 Hz)
- **Part of the core PyTorch ecosystem** (always available)
- **Backward compatibility** with existing processing pipelines

### Performance Comparison
Based on synthetic sine wave testing across the speech frequency range:

| Frequency Range | YIN Algorithm | TorchAudio | Notes |
|----------------|---------------|------------|-------|
| **Speech Range (≤265 Hz)** | 0.6 Hz avg error | 0.5 Hz avg error | Both excellent |
| **High Frequency (>265 Hz)** | **2.6 Hz avg error** | **149.8 Hz avg error** | YIN major advantage |
| **Sub-harmonic Errors** | **0/3 cases** | **2/3 cases** | YIN eliminates issue |
| **Runtime Performance** | **8x faster** | Baseline | YIN efficiency boost |

### Automatic Backend Selection
The system automatically selects the best available backend:

```python
from utils.f0_utils import compute_f0

# Automatic: YIN if available, otherwise torchaudio
f0 = compute_f0(wav, sr=16000, frame_period=10.0)

# Explicit backend selection
f0 = compute_f0(wav, sr=16000, frame_period=10.0, backend="yin")
f0 = compute_f0(wav, sr=16000, frame_period=10.0, backend="torchaudio")
```

### Migration from PyWorld
This replaces the previous PyWorld-based F0 extraction with significant improvements:

| Aspect | Previous (PyWorld) | Current (YIN/TorchAudio) |
|--------|-------------------|-------------------------|
| **Platform Issues** | macOS compatibility problems | ✅ Native PyTorch support |
| **High Frequencies** | Limited accuracy >300 Hz | ✅ Excellent YIN performance |
| **GPU Acceleration** | CPU-only processing | ✅ GPU tensor operations |
| **Dependencies** | External C library | ✅ Pure PyTorch ecosystem |
| **Sub-harmonics** | Frequent detection errors | ✅ YIN eliminates errors |

### Setup Requirements

#### Core Installation (TorchAudio Only):
```bash
uv sync  # Installs torchaudio backend automatically
```

#### Enhanced Installation (YIN + TorchAudio):
```bash
uv sync  # torch-yin is included in pyproject.toml dependencies
```

### Using TorchAudio Backend Only
If you prefer to use only the torchaudio backend (e.g., for minimal dependencies):

1. **Environment setup:** Uninstall torch-yin to force torchaudio fallback:
```bash
uv remove torch-yin
```

2. **Code usage:** The system will automatically fall back to torchaudio:
```python
from utils.f0_utils import compute_f0

# Will automatically use torchaudio when torch-yin unavailable
f0 = compute_f0(wav, sr=16000, frame_period=10.0)
```

3. **Force torchaudio:** Explicitly specify the backend:
```python
f0 = compute_f0(wav, sr=16000, frame_period=10.0, backend="torchaudio")
```

### Legacy Compatibility
The new system maintains full compatibility with existing processing pipelines:
- Same API as the previous PyWorld-based system
- Existing model checkpoints remain usable
- Configuration files unchanged
- Same F0 output format and frame timing

### Verification & Testing

Verify your F0 extraction setup:

```bash
# Check which backends are available
python -c "
try:
    from utils.f0_utils import compute_f0
    print('✅ Enhanced F0 utilities available')
    try:
        import torchyin
        print('✅ YIN backend available (recommended)')
    except ImportError:
        print('⚠️  YIN backend unavailable, using TorchAudio fallback')
except ImportError:
    print('❌ Enhanced F0 utilities unavailable')
"

# Test F0 extraction accuracy (compare YIN vs TorchAudio)
python test_f0_yin.py

# Test preprocessing script backend detection
python 2_compute_f0.py --help
```

Expected output for full setup:
```
✅ Enhanced F0 utilities available
✅ YIN backend available (recommended)
✅ Using enhanced F0 extraction with YIN/TorchAudio backends
```

### Data preprocessing
Activate the virtual env py `source tools/venv/bin/activate`, then:
- Please run `1_compute_ctc_att_bnf.py` to compute PPG features.
- Please run `2_compute_f0.py` to compute fundamental frequency (uses YIN by default).
- Please run `3_compute_spk_dvecs.py` to compute speaker d-vectors.

### Training
- Please refer to `run.sh`

### Monitoring Training with TensorBoard
This project now uses TensorBoard for experiment monitoring and visualization, replacing the legacy Visdom implementation.

To monitor training:
```bash
# Launch TensorBoard pointing to the log directory
tensorboard --logdir log/

# For remote access, specify host and port
tensorboard --logdir log/ --host 0.0.0.0 --port 6006
```

TensorBoard logs include:
- **Scalars**: Training and validation losses, learning rates, Equal Error Rates (EER)
- **Images**: Attention alignments, spectrograms, UMAP projections
- **Audio**: Sampled audio outputs during validation
- **Hyperparameters**: Model configuration parameters for experiment comparison
- **Graphs**: Model architecture visualization (coming soon)

All training scripts automatically log to TensorBoard when the `training` optional dependencies are installed:
```bash
uv add --optional-group training
```

## Citations
If you use this repo for your research, please consider of citing the following related papers.
```
@ARTICLE{liu2021any,
  author={Liu, Songxiang and Cao, Yuewen and Wang, Disong and Wu, Xixin and Liu, Xunying and Meng, Helen},
  journal={IEEE/ACM Transactions on Audio, Speech, and Language Processing}, 
  title={Any-to-Many Voice Conversion With Location-Relative Sequence-to-Sequence Modeling}, 
  year={2021},
  volume={29},
  number={},
  pages={1717-1728},
  doi={10.1109/TASLP.2021.3076867}
}

@inproceedings{Liu2018,
  author={Songxiang Liu and Jinghua Zhong and Lifa Sun and Xixin Wu and Xunying Liu and Helen Meng},
  title={Voice Conversion Across Arbitrary Speakers Based on a Single Target-Speaker Utterance},
  year=2018,
  booktitle={Proc. Interspeech 2018},
  pages={496--500},
  doi={10.21437/Interspeech.2018-1504},
  url={http://dx.doi.org/10.21437/Interspeech.2018-1504}
}
