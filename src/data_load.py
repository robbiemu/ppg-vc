import random

import numpy as np
import resampy
import torch

from utils.f0_utils import get_cont_lf0

from .audio_utils import MAX_WAV_VALUE, load_wav, mel_spectrogram, normalize


def read_fids(fid_list_f):
    with open(fid_list_f) as f:
        fids = [line.strip().split()[0] for line in f if line.strip()]
    return fids


class VcDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        meta_file: str,
        ppg_dir: str,
        f0_dir: str,
        mel_dir: str,
        ppg_file_ext: str = "ppg.npy",
        f0_file_ext: str = "f0.npy",
        mel_file_ext: str = "mel.npy",
    ):
        self.fid_list = read_fids(meta_file)
        self.ppg_dir = ppg_dir
        self.f0_dir = f0_dir
        self.mel_dir = mel_dir
        self.ppg_file_ext = ppg_file_ext
        self.f0_file_ext = f0_file_ext
        self.mel_file_ext = mel_file_ext

        random.seed(1234)
        random.shuffle(self.fid_list)
        print(f"[INFO] Got {len(self.fid_list)} samples.")

    def __getitem__(self, index):
        fid = self.fid_list[index]
        # 1. Load features
        ppg = np.load(f"{self.ppg_dir}/{fid}.{self.ppg_file_ext}")
        if ppg.shape[-1] == 75:
            ppg = ppg[:, 2:-1]  # drop <blank>, <unk> and <sos/eos> dims
        f0 = np.load(f"{self.f0_dir}/{fid}.{self.f0_file_ext}")
        mel = np.load(f"{self.mel_dir}/{fid}.{self.mel_file_ext}")

        # 2. Convert f0 to continuous log-f0 and u/v flags
        uv, cont_lf0 = get_cont_lf0(f0, 10.0, False)
        lf0_uv = np.concatenate([cont_lf0[:, np.newaxis], uv[:, np.newaxis]], axis=1)

        # 3. Convert numpy array to torch.tensor
        ppg = torch.from_numpy(ppg)
        lf0_uv = torch.from_numpy(lf0_uv)
        mel = torch.from_numpy(mel)

        return (ppg, lf0_uv, mel, fid)

    def __len__(self):
        return len(self.fid_list)


class OneshotVcDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        meta_file: str,
        vctk_ppg_dir: str,
        libri_ppg_dir: str,
        vctk_f0_dir: str,
        libri_f0_dir: str,
        vctk_wav_dir: str,
        libri_wav_dir: str,
        vctk_spk_dvec_dir: str,
        libri_spk_dvec_dir: str,
        min_max_norm_mel: bool = False,
        mel_min: float = None,
        mel_max: float = None,
        ppg_file_ext: str = "ling_feat.npy",
        f0_file_ext: str = "f0.npy",
        wav_file_ext: str = "wav",
    ):
        self.fid_list = read_fids(meta_file)
        self.vctk_ppg_dir = vctk_ppg_dir
        self.libri_ppg_dir = libri_ppg_dir
        self.vctk_f0_dir = vctk_f0_dir
        self.libri_f0_dir = libri_f0_dir
        self.vctk_wav_dir = vctk_wav_dir
        self.libri_wav_dir = libri_wav_dir
        self.vctk_spk_dvec_dir = vctk_spk_dvec_dir
        self.libri_spk_dvec_dir = libri_spk_dvec_dir

        self.ppg_file_ext = ppg_file_ext
        self.f0_file_ext = f0_file_ext
        self.wav_file_ext = wav_file_ext

        self.min_max_norm_mel = min_max_norm_mel
        if min_max_norm_mel:
            print("[INFO] Min-Max normalize Melspec.")
            assert mel_min is not None
            assert mel_max is not None
            self.mel_max = mel_max
            self.mel_min = mel_min

        random.seed(1234)
        random.shuffle(self.fid_list)
        print(f"[INFO] Got {len(self.fid_list)} samples.")

    def __len__(self):
        return len(self.fid_list)

    def get_spk_dvec(self, fid):
        spk_name = fid.split("_")[0]
        if spk_name.startswith("p"):
            spk_dvec_path = f"{self.vctk_spk_dvec_dir}/{spk_name}.npy"
        else:
            spk_dvec_path = f"{self.libri_spk_dvec_dir}/{spk_name}.npy"
        return torch.from_numpy(np.load(spk_dvec_path))

    def compute_mel(self, wav_path):
        audio, sr = load_wav(wav_path)
        if sr != 24000:
            audio = resampy.resample(audio, sr, 24000)
        audio = audio / MAX_WAV_VALUE
        audio = normalize(audio) * 0.95
        audio = torch.FloatTensor(audio).unsqueeze(0)
        melspec = mel_spectrogram(
            audio,
            n_fft=1024,
            num_mels=80,
            sampling_rate=24000,
            hop_size=240,
            win_size=1024,
            fmin=0,
            fmax=8000,
        )
        return melspec.squeeze(0).numpy().T

    def bin_level_min_max_norm(self, melspec):
        # frequency bin level min-max normalization to [-4, 4]
        mel = (melspec - self.mel_min) / (self.mel_max - self.mel_min) * 8.0 - 4.0
        return np.clip(mel, -4.0, 4.0)

    def __getitem__(self, index):
        fid = self.fid_list[index]

        # 1. Load features and immediately convert to tensors
        if fid.startswith("p"):
            # vctk
            ppg_np = np.load(f"{self.vctk_ppg_dir}/{fid}.{self.ppg_file_ext}")
            f0_np = np.load(f"{self.vctk_f0_dir}/{fid}.{self.f0_file_ext}")
            mel_np = self.compute_mel(f"{self.vctk_wav_dir}/{fid}.{self.wav_file_ext}")
        else:
            # libritts
            ppg_np = np.load(f"{self.libri_ppg_dir}/{fid}.{self.ppg_file_ext}")
            f0_np = np.load(f"{self.libri_f0_dir}/{fid}.{self.f0_file_ext}")
            mel_np = self.compute_mel(f"{self.libri_wav_dir}/{fid}.{self.wav_file_ext}")

        # Convert to tensors immediately after loading
        ppg_tensor = torch.from_numpy(ppg_np.astype(np.float32))
        f0_tensor = torch.from_numpy(f0_np.astype(np.float32))

        # Handle mel normalization before converting to tensor
        if self.min_max_norm_mel:
            mel_np = self.bin_level_min_max_norm(mel_np)
        mel_tensor = torch.from_numpy(mel_np.astype(np.float32))

        # 2. Adjust lengths using tensor-compatible function
        f0_tensor, ppg_tensor, mel_tensor = self._adjust_lengths(
            f0_tensor, ppg_tensor, mel_tensor
        )
        spk_dvec = self.get_spk_dvec(fid)

        # 3. Process F0 using tensor-native functions
        uv, cont_lf0 = get_cont_lf0(f0_tensor, 10.0, False)

        # Concatenate using torch.cat instead of np.concatenate
        lf0_uv = torch.cat([cont_lf0.unsqueeze(-1), uv.unsqueeze(-1)], dim=-1)

        # All data is already in tensor format - no conversions needed!
        return (ppg_tensor, lf0_uv, mel_tensor, spk_dvec, fid)

    def check_lengths(self, f0, ppg, mel):
        """Check lengths of features (works with both numpy arrays and tensors)."""
        LEN_THRESH = 10
        # Handle both numpy arrays and tensors
        f0_len = f0.shape[0] if hasattr(f0, "shape") else len(f0)
        ppg_len = ppg.shape[0] if hasattr(ppg, "shape") else len(ppg)
        mel_len = mel.shape[0] if hasattr(mel, "shape") else len(mel)

        assert (
            abs(ppg_len - f0_len) <= LEN_THRESH
        ), f"PPG-F0 length mismatch: {abs(ppg_len - f0_len)}"
        assert (
            abs(mel_len - f0_len) <= LEN_THRESH
        ), f"MEL-F0 length mismatch: {abs(mel_len - f0_len)}"

    def _adjust_lengths(self, f0, ppg, mel):
        """Adjust lengths of features (tensor-compatible)."""
        self.check_lengths(f0, ppg, mel)

        # Handle both numpy arrays and tensors
        f0_len = f0.shape[0] if hasattr(f0, "shape") else len(f0)
        ppg_len = ppg.shape[0] if hasattr(ppg, "shape") else len(ppg)
        mel_len = mel.shape[0] if hasattr(mel, "shape") else len(mel)

        min_len = min(f0_len, ppg_len, mel_len)

        # Slicing works the same for both numpy arrays and tensors
        f0 = f0[:min_len]
        ppg = ppg[:min_len]
        mel = mel[:min_len]
        return f0, ppg, mel


class MultiSpkVcDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        meta_file: str,
        ppg_dir: str,
        f0_dir: str,
        mel_dir: str,
        ppg_file_ext: str = "bnf.npy",
        f0_file_ext: str = "f0.npy",
        mel_file_ext: str = "mel.npy",
        scale_mel_to_4: bool = True,
    ):
        self.fid_list = read_fids(meta_file)
        self.ppg_dir = ppg_dir
        self.f0_dir = f0_dir
        self.mel_dir = mel_dir
        self.ppg_file_ext = ppg_file_ext
        self.f0_file_ext = f0_file_ext
        self.mel_file_ext = mel_file_ext
        self.scale_mel_to_4 = scale_mel_to_4
        self.spk2idx = self.get_spk2idx()
        random.seed(1234)
        random.shuffle(self.fid_list)
        print(f"[INFO] Got {len(self.fid_list)} samples.")

    def get_spk2idx(self, spk_list_file=None, verbose=False):
        if spk_list_file is None:
            spk_list_file = "/home/shaunxliu/data_96/vctk/spk_set_vctk_arctic.txt"
        with open(spk_list_file) as f:
            lines = [line.strip() for line in f]
        spk2idx = dict(zip(lines, range(len(lines)), strict=False))
        if verbose:
            print("Speaker-to-id mapping: \n\t", spk2idx)
        return spk2idx

    def __len__(self):
        return len(self.fid_list)

    def utt_mvn(self, cont_lf0):
        cont_lf0 = (cont_lf0 - np.mean(cont_lf0)) / (1e-8 + np.std(cont_lf0))
        return cont_lf0

    def __getitem__(self, index):
        fid = self.fid_list[index]
        spk_name = fid.split("_")[0]
        spk_id = int(self.spk2idx[spk_name])

        # 1. Load features
        ppg = np.load(f"{self.ppg_dir}/{fid}.{self.ppg_file_ext}")
        if ppg.shape[-1] == 75:
            ppg = ppg[:, 2:-1]  # drop <blank>, <unk> and <sos/eos> dims
        f0 = np.load(f"{self.f0_dir}/{fid}.{self.f0_file_ext}")
        mel = np.load(f"{self.mel_dir}/{fid}.{self.mel_file_ext}")

        if len(ppg) < len(f0) // 2:
            if f0.shape[0] < 4 * ppg.shape[0]:
                pads = 4 * ppg.shape[0] - f0.shape[0]
                f0 = np.pad(f0, (0, pads), mode="constant")
            else:
                f0 = f0[: 4 * ppg.shape[0]]
        else:
            if f0.shape[0] < ppg.shape[0]:
                pads = ppg.shape[0] - f0.shape[0]
                f0 = np.pad(f0, (0, pads), mode="constant")
            else:
                f0 = f0[: ppg.shape[0]]

        # 2. Convert f0 to continuous log-f0 and u/v flags
        uv, cont_lf0 = get_cont_lf0(f0, 10.0, False)
        # cont_lf0 = (cont_lf0 - np.amin(cont_lf0)) / (np.amax(cont_lf0) - np.amin(cont_lf0))
        # cont_lf0 = self.utt_mvn(cont_lf0)
        lf0_uv = np.concatenate([cont_lf0[:, np.newaxis], uv[:, np.newaxis]], axis=1)

        # uv, cont_f0 = convert_continuous_f0(f0)
        # cont_f0 = (cont_f0 - np.amin(cont_f0)) / (np.amax(cont_f0) - np.amin(cont_f0))
        # lf0_uv = np.concatenate([cont_f0[:, np.newaxis], uv[:, np.newaxis]], axis=1)

        # 3. Convert numpy array to torch.tensor
        ppg = torch.from_numpy(ppg)
        lf0_uv = torch.from_numpy(lf0_uv)
        mel = torch.from_numpy(mel)

        if self.scale_mel_to_4:
            mel = mel * 8.0 - 4.0

        return (ppg, lf0_uv, mel, spk_id, fid)


class MultiSpkVcCollate:
    """Zero-pads model inputs and targets based on number of frames per step"""

    def __init__(
        self,
        n_frames_per_step=1,
        give_uttids=False,
        f02ppg_length_ratio=1,
        use_spk_dvec=False,
    ):
        self.n_frames_per_step = n_frames_per_step
        self.give_uttids = give_uttids
        self.f02ppg_length_ratio = f02ppg_length_ratio
        self.use_spk_dvec = use_spk_dvec

    def __call__(self, batch):
        batch_size = len(batch)
        # Prepare different features
        ppgs = [x[0] for x in batch]
        lf0_uvs = [x[1] for x in batch]
        mels = [x[2] for x in batch]
        fids = [x[-1] for x in batch]
        if len(batch[0]) == 5:
            spk_ids = [x[3] for x in batch]
            if self.use_spk_dvec:
                # use d-vector
                spk_ids = torch.stack(spk_ids).float()
            else:
                # use one-hot ids
                spk_ids = torch.LongTensor(spk_ids)
        # Pad features into chunk
        ppg_lengths = [x.shape[0] for x in ppgs]
        mel_lengths = [x.shape[0] for x in mels]
        max_ppg_len = max(ppg_lengths)
        max_mel_len = max(mel_lengths)
        if max_mel_len % self.n_frames_per_step != 0:
            max_mel_len += self.n_frames_per_step - max_mel_len % self.n_frames_per_step
        ppg_dim = ppgs[0].shape[1]
        mel_dim = mels[0].shape[1]
        ppgs_padded = torch.FloatTensor(batch_size, max_ppg_len, ppg_dim).zero_()
        mels_padded = torch.FloatTensor(batch_size, max_mel_len, mel_dim).zero_()
        lf0_uvs_padded = torch.FloatTensor(
            batch_size, self.f02ppg_length_ratio * max_ppg_len, 2
        ).zero_()
        stop_tokens = torch.FloatTensor(batch_size, max_mel_len).zero_()
        for i in range(batch_size):
            cur_ppg_len = ppgs[i].shape[0]
            cur_mel_len = mels[i].shape[0]
            ppgs_padded[i, :cur_ppg_len, :] = ppgs[i]
            lf0_uvs_padded[i, : self.f02ppg_length_ratio * cur_ppg_len, :] = lf0_uvs[i]
            mels_padded[i, :cur_mel_len, :] = mels[i]
            stop_tokens[i, cur_ppg_len - self.n_frames_per_step :] = 1
        if len(batch[0]) == 5:
            ret_tup = (
                ppgs_padded,
                lf0_uvs_padded,
                mels_padded,
                torch.LongTensor(ppg_lengths),
                torch.LongTensor(mel_lengths),
                spk_ids,
                stop_tokens,
            )
            if self.give_uttids:
                return ret_tup + (fids,)
            else:
                return ret_tup
        else:
            ret_tup = (
                ppgs_padded,
                lf0_uvs_padded,
                mels_padded,
                torch.LongTensor(ppg_lengths),
                torch.LongTensor(mel_lengths),
                stop_tokens,
            )
            if self.give_uttids:
                return ret_tup + (fids,)
            else:
                return ret_tup


class VcCollate:
    """Zero-pads model inputs and targets based on number of frames per step"""

    def __init__(self, n_frames_per_step=1, give_uttids=False):
        self.n_frames_per_step = n_frames_per_step
        self.give_uttids = give_uttids

    def __call__(self, batch):
        batch_size = len(batch)
        # Prepare different features
        ppgs = [x[0] for x in batch]
        lf0_uvs = [x[1] for x in batch]
        mels = [x[2] for x in batch]
        fids = [x[-1] for x in batch]
        if len(batch[0]) == 5:
            [x[3] for x in batch]

        # Pad features into chunk
        ppg_lengths = [x.shape[0] for x in ppgs]
        max_ppg_len = max(ppg_lengths)
        if max_ppg_len % self.n_frames_per_step != 0:
            max_ppg_len += self.n_frames_per_step - max_ppg_len % self.n_frames_per_step
        ppg_dim = ppgs[0].shape[1]
        mel_dim = mels[0].shape[1]
        ppgs_padded = torch.FloatTensor(batch_size, max_ppg_len, ppg_dim).zero_()
        mels_padded = torch.FloatTensor(batch_size, max_ppg_len, mel_dim).zero_()
        lf0_uvs_padded = torch.FloatTensor(batch_size, max_ppg_len, 2).zero_()
        for i in range(batch_size):
            cur_len = ppgs[i].shape[0]
            ppgs_padded[i, :cur_len, :] = ppgs[i]
            lf0_uvs_padded[i, :cur_len, :] = lf0_uvs[i]
            mels_padded[i, :cur_len, :] = mels[i]
        if self.give_uttids:
            return (
                ppgs_padded,
                lf0_uvs_padded,
                mels_padded,
                torch.LongTensor(ppg_lengths),
                fids,
            )
        else:
            return (
                ppgs_padded,
                lf0_uvs_padded,
                mels_padded,
                torch.LongTensor(ppg_lengths),
            )
