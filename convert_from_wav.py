import argparse
import glob
import logging
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from conformer_ppg_model.build_ppg_model import load_ppg_model
from speaker_encoder.audio import preprocess_wav
from speaker_encoder.voice_encoder import SpeakerEncoder
from src import build_model
from src.audio_processing import AudioProcessor
from src.rnn_ppg2mel import BiRnnPpg2MelModel
from utils.f0_utils import get_cont_lf0
from utils.load_yaml import HpsYaml
from vocoders.hifigan_model import load_hifigan_generator

logger = logging.getLogger(__name__)


def compute_spk_dvec(
    wav_path,
    weights_fpath="speaker_encoder/ckpt/pretrained_bak_5805000.pt",
):
    fpath = Path(wav_path)
    wav = preprocess_wav(fpath)
    encoder = SpeakerEncoder(weights_fpath)
    spk_dvec = encoder.embed_utterance(wav)
    return spk_dvec


def diagnose_reference_audio(wav_path, min_duration=3.0):
    """Diagnose the reference audio for quality issues."""
    from speaker_encoder.audio import wav_to_frames

    fpath = Path(wav_path)
    wav = preprocess_wav(fpath)

    # Duration check
    duration = len(wav) / 16000  # assuming 16kHz
    if duration < min_duration:
        logger.warning(
            f"Reference audio is too short: {duration:.2f}s < {min_duration}s"
        )

    # Speech activity check
    try:
        from webrtcvad import Vad

        vad = Vad(2)  # Aggressiveness mode 2
        frames = wav_to_frames(wav, 30)  # 30ms frames
        speech_frames = sum(vad.is_speech(frame, 16000) for frame in frames)
        speech_ratio = speech_frames / len(frames) if len(frames) > 0 else 0
        if speech_ratio < 0.3:
            logger.warning(
                f"Low speech activity in reference audio: {speech_ratio:.2%}"
            )
    except ImportError:
        logger.warning("WebRTC VAD not available for speech activity detection")

    logger.info(
        f"Reference audio diagnosis - Duration: {duration:.2f}s, Speech ratio: {speech_ratio:.2%}"
    )


def visualize_precomputation(
    src_wav, ref_wav, ppg, lf0_uv, output_dir, src_fid, ref_fid
):
    """Visualize the pre-computation steps."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    # Plot PPG
    axes[0].imshow(ppg.T, aspect="auto", origin="lower")
    axes[0].set_title(f"PPG - {src_fid}")
    axes[0].set_ylabel("Phoneme")

    # Plot F0
    axes[1].plot(lf0_uv[:, 0], label="Source F0")
    axes[1].set_title(f"F0 Contour - {src_fid}")
    axes[1].set_ylabel("Log F0")
    axes[1].legend()

    # Plot reference d-vector (as heatmap)
    axes[2].imshow(ref_wav.reshape(1, -1), aspect="auto", cmap="viridis")
    axes[2].set_title(f"Reference Audio - {ref_fid}")
    axes[2].set_ylabel("Amplitude")

    plt.tight_layout()
    fig_path = os.path.join(output_dir, f"precomp_{src_fid}_ref_{ref_fid}.png")
    plt.savefig(fig_path)
    plt.close()
    logger.info(f"Pre-computation visualization saved to {fig_path}")


def compute_speaker_similarity(
    gen_wav_path,
    ref_dvec,
    weights_fpath="speaker_encoder/ckpt/pretrained_bak_5805000.pt",
):
    """Compute cosine similarity between generated and reference speaker embeddings."""
    gen_dvec = compute_spk_dvec(gen_wav_path, weights_fpath)
    similarity = np.dot(gen_dvec, ref_dvec) / (
        np.linalg.norm(gen_dvec) * np.linalg.norm(ref_dvec)
    )
    return similarity


def compute_f0_correlation(src_lf0_uv, gen_lf0_uv):
    """Compute Pearson correlation between source and generated F0."""
    from scipy.stats import pearsonr

    # Only consider voiced frames
    src_voiced = src_lf0_uv[:, 1] > 0  # uv == 1 means voiced
    gen_voiced = gen_lf0_uv[:, 1] > 0

    # Intersection of voiced frames
    both_voiced = src_voiced & gen_voiced

    if np.sum(both_voiced) > 1:
        corr, _ = pearsonr(src_lf0_uv[both_voiced, 0], gen_lf0_uv[both_voiced, 0])
        return corr
    else:
        return 0.0


def compute_f0(wav, sr=16000, frame_period=10.0):
    """Compute f0 from wav using torchaudio.functional.detect_pitch_frequency."""
    # Import here to use the updated function from utils
    from utils.f0_utils import compute_f0 as torchaudio_compute_f0

    return torchaudio_compute_f0(wav, sr, frame_period)


def compute_mean_std(lf0):
    nonzero_indices = np.nonzero(lf0)
    mean = np.mean(lf0[nonzero_indices])
    std = np.std(lf0[nonzero_indices])
    return mean, std


def f02lf0(f0):
    lf0 = f0.copy()
    nonzero_indices = np.nonzero(f0)
    lf0[nonzero_indices] = np.log(f0[nonzero_indices])
    return lf0


def get_converted_lf0uv(
    wav,
    lf0_mean_trg,
    lf0_std_trg,
    convert=True,
):
    f0_src = compute_f0(wav)
    if not convert:
        uv, cont_lf0 = get_cont_lf0(f0_src)
        lf0_uv = np.concatenate([cont_lf0[:, np.newaxis], uv[:, np.newaxis]], axis=1)
        return lf0_uv

    lf0_src = f02lf0(f0_src)
    lf0_mean_src, lf0_std_src = compute_mean_std(lf0_src)

    lf0_vc = lf0_src.copy()
    lf0_vc[lf0_src > 0.0] = (
        lf0_src[lf0_src > 0.0] - lf0_mean_src
    ) / lf0_std_src * lf0_std_trg + lf0_mean_trg
    f0_vc = lf0_vc.copy()
    f0_vc[lf0_src > 0.0] = np.exp(lf0_vc[lf0_src > 0.0])

    uv, cont_lf0_vc = get_cont_lf0(f0_vc)
    lf0_uv = np.concatenate([cont_lf0_vc[:, np.newaxis], uv[:, np.newaxis]], axis=1)
    return lf0_uv


def build_ppg2mel_model(model_config, model_file, device):
    model_class = build_model(model_config["model_name"])
    ppg2mel_model = model_class(**model_config["model"]).to(device)
    ckpt = torch.load(model_file, map_location=device, weights_only=True)
    ppg2mel_model.load_state_dict(ckpt["model"])
    ppg2mel_model.eval()
    return ppg2mel_model


@torch.no_grad()
def convert(args):
    device = "cuda"
    ppg2mel_config = HpsYaml(args.ppg2mel_model_train_config)
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    step = os.path.basename(args.ppg2mel_model_file)[:-4].split("_")[-1]

    # Build models
    print("Load PPG-model, PPG2Mel-model, Vocoder-model...")
    ppg_model = load_ppg_model(
        "./conformer_ppg_model/en_conformer_ctc_att/config.yaml",
        "./conformer_ppg_model/en_conformer_ctc_att/24epoch.pth",
        device,
    )
    ppg2mel_model = build_ppg2mel_model(ppg2mel_config, args.ppg2mel_model_file, device)
    hifigan_model = load_hifigan_generator(device)

    # Data related
    ref_wav_path = args.ref_wav_path
    ref_fid = os.path.basename(ref_wav_path)[:-4]

    # Diagnose reference audio
    diagnose_reference_audio(ref_wav_path)

    ref_spk_dvec = compute_spk_dvec(ref_wav_path)
    ref_spk_dvec_tensor = torch.from_numpy(ref_spk_dvec).unsqueeze(0).to(device)
    ref_wav_tensor, _ = AudioProcessor.load_audio(ref_wav_path, target_sr=16000)
    ref_wav = ref_wav_tensor.squeeze().cpu().numpy()
    ref_lf0_mean, ref_lf0_std = compute_mean_std(f02lf0(compute_f0(ref_wav)))

    source_file_list = sorted(glob.glob(f"{args.src_wav_dir}/*.wav"))
    print(f"Number of source utterances: {len(source_file_list)}.")

    total_rtf = 0.0
    cnt = 0
    for src_wav_path in tqdm(source_file_list):
        # Load the audio using AudioProcessor:
        src_wav_tensor, _ = AudioProcessor.load_audio(src_wav_path, target_sr=16000)
        src_wav = src_wav_tensor.squeeze().cpu().numpy()
        src_wav_tensor = src_wav_tensor.unsqueeze(0).float().to(device)
        src_wav_lengths = torch.LongTensor([len(src_wav)]).to(device)
        ppg = ppg_model(src_wav_tensor, src_wav_lengths)

        lf0_uv = get_converted_lf0uv(src_wav, ref_lf0_mean, ref_lf0_std, convert=True)
        min_len = min(ppg.shape[1], len(lf0_uv))

        ppg = ppg[:, :min_len]
        lf0_uv = lf0_uv[:min_len]

        start = time.time()
        if isinstance(ppg2mel_model, BiRnnPpg2MelModel):
            ppg_length = torch.LongTensor([ppg.shape[1]]).to(device)
            logf0_uv = torch.from_numpy(lf0_uv).unsqueeze(0).float().to(device)
            mel_pred = ppg2mel_model(ppg, ppg_length, logf0_uv, ref_spk_dvec_tensor)
        else:
            _, mel_pred, att_ws = ppg2mel_model.inference(
                ppg,
                logf0_uv=torch.from_numpy(lf0_uv).unsqueeze(0).float().to(device),
                spembs=ref_spk_dvec_tensor,
                use_stop_tokens=True,
            )
        # if ppg2mel_config.data.min_max_norm_mel:
        # mel_min = ppg2mel_config.data.mel_min
        # mel_max = ppg2mel_config.data.mel_max
        # mel_pred = (mel_pred + 4.0) / 8.0 * (mel_max - mel_min) + mel_min
        src_fid = os.path.basename(src_wav_path)[:-4]
        wav_fname = f"{output_dir}/vc_{src_fid}_ref_{ref_fid}_step{step}.wav"
        mel_len = mel_pred.shape[0]
        rtf = (time.time() - start) / (0.01 * mel_len)
        total_rtf += rtf
        cnt += 1
        # continue
        y = hifigan_model(mel_pred.view(1, -1, 80).transpose(1, 2))
        sf.write(wav_fname, y.squeeze().cpu().numpy(), 24000, "PCM_16")

        # Compute objective metrics
        speaker_sim = compute_speaker_similarity(wav_fname, ref_spk_dvec)
        logger.info(f"Speaker similarity for {src_fid}: {speaker_sim:.4f}")

        # Visualize pre-computation if requested
        if hasattr(args, "visualize") and args.visualize:
            visualize_precomputation(
                src_wav,
                ref_wav,
                ppg.cpu().numpy(),
                lf0_uv,
                output_dir,
                src_fid,
                ref_fid,
            )

    print("RTF:")
    print(total_rtf / cnt)


def get_parser():
    parser = argparse.ArgumentParser(description="Conversion from wave input")
    parser.add_argument(
        "--src_wav_dir",
        type=str,
        default=None,
        required=True,
        help="Source wave directory.",
    )
    parser.add_argument(
        "--ref_wav_path",
        type=str,
        required=True,
        help="Reference wave file path.",
    )
    parser.add_argument(
        "--ppg2mel_model_train_config",
        "-c",
        type=str,
        default=None,
        required=True,
        help="Training config file (yaml file)",
    )
    parser.add_argument(
        "--ppg2mel_model_file",
        "-m",
        type=str,
        default=None,
        required=True,
        help="ppg2mel model checkpoint file path",
    )
    parser.add_argument(
        "--output_dir",
        "-o",
        type=str,
        default="vc_gens_vctk_oneshot",
        help="Output folder to save the converted wave.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize pre-computation steps",
    )

    return parser


def main():
    parser = get_parser()
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
