"""DEMAND noise loading, SNR mixing and noise augmentation (Sections 6-8, 12)."""

import glob
import os
from functools import lru_cache

import librosa
import numpy as np


def mix_audio_with_noise(signal, noise, snr_db):
    """Scale `noise` so that 20*log10(RMS_signal / RMS_noise) == snr_db, then add it.

    If the mixture would clip, it is rescaled with a single gain.
    """
    signal_rms = np.sqrt(np.mean(signal ** 2))
    noise_rms = np.sqrt(np.mean(noise ** 2))
    if noise_rms < 1e-8:
        raise ValueError("Noise signal is silent!")

    desired_noise_rms = signal_rms / (10 ** (snr_db / 20))
    noise = noise * (desired_noise_rms / noise_rms)
    mixed_audio = signal + noise

    peak = np.max(np.abs(mixed_audio))
    if peak > 1.0:
        mixed_audio = mixed_audio * (0.99 / peak)
    return mixed_audio.astype(np.float32)


def training_noise_files(extracted_dir, environments, channel="ch01.wav"):
    """One channel per environment, as used for augmentation (Section 6)."""
    files = {}
    for env in environments:
        path = os.path.join(extracted_dir, env, channel)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing DEMAND file: {path}. Run scripts/download_data.py first.")
        files[env] = path
    return files


def load_training_noises(extracted_dir, environments, sample_rate, channel="ch01.wav"):
    """Load the familiar-noise recordings into memory, resampled to `sample_rate`."""
    return {
        env: librosa.load(path, sr=sample_rate, mono=True)[0]
        for env, path in training_noise_files(extracted_dir, environments, channel).items()
    }


def augment_audio(clean_audio, training_noises, audio_cfg, snr_choices=(0, 5, 10)):
    """Mix a random familiar environment, random 5-s segment and random SNR into a clip.

    Uses the global NumPy RNG in exactly the same order as the notebook
    (environment -> start position -> SNR), so seeded runs match.
    """
    environment = np.random.choice(list(training_noises.keys()))
    noise = training_noises[environment]

    target_length = audio_cfg["sample_rate"] * audio_cfg["duration_s"]
    max_start = len(noise) - target_length
    start = np.random.randint(0, max_start + 1)
    noise_segment = noise[start:start + target_length]

    snr_db = np.random.choice(list(snr_choices))
    return mix_audio_with_noise(clean_audio, noise_segment, snr_db).astype(np.float32)


# --- Repeated evaluation (Section 12) -------------------------------------------------

def all_channel_files(extracted_dir, environments):
    """All 16 DEMAND channels per environment, sorted by filename."""
    return {
        env: sorted(glob.glob(os.path.join(extracted_dir, env, "*.wav")))
        for env in environments
    }


class EvaluationNoiseSampler:
    """Seeded selection of a random channel and a random 5-s segment.

    The notebook used an LRU cache of size 2. The cache size only affects speed,
    not the audio returned, so a larger cache (default 16 = all channels of one
    environment) gives identical results much faster.
    """

    def __init__(self, channel_files, audio_cfg, cache_size=16):
        self.channel_files = channel_files
        self.sample_rate = audio_cfg["sample_rate"]
        self.required_length = audio_cfg["sample_rate"] * audio_cfg["duration_s"]
        self._load = lru_cache(maxsize=cache_size)(self._load_uncached)

    def _load_uncached(self, path):
        return librosa.load(path, sr=self.sample_rate, mono=True)[0]

    def segment(self, environment, rng):
        files = self.channel_files[environment]
        noise_path = files[int(rng.integers(0, len(files)))]
        noise_audio = self._load(noise_path)

        if len(noise_audio) > self.required_length:
            max_start = len(noise_audio) - self.required_length
            start = int(rng.integers(0, max_start + 1))
            seg = noise_audio[start:start + self.required_length]
        else:
            seg = librosa.util.fix_length(noise_audio, size=self.required_length)
        return seg.astype(np.float32)
