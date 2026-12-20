"""Local audio embeddings from a short decoded clip. Missing files stay unavailable."""

from __future__ import annotations

import subprocess
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from jellyfy_sr.embeddings.vector import l2_normalize, pad_or_trim

AUDIO_MODEL = "jellyfy-audio"
AUDIO_VERSION = "v1"
AUDIO_DIMS = 64
AUDIO_HASH_KEY = "audioEmbedHash"
AUDIO_MODEL_KEY = "audioEmbedModel"

# Packed scalars used for FeatureBuilder component similarities.
IDX_ENERGY = 52
IDX_TEMPO = 54
MEL_BANDS = 20


def audio_model_id(model: str = AUDIO_MODEL, version: str = AUDIO_VERSION) -> str:
    return f"{model}:{version}"


def needs_audio_recompute(extra_metadata: dict, media_hash: str | None, *, model_id: str) -> bool:
    if not media_hash:
        return True
    meta = extra_metadata or {}
    return not (meta.get(AUDIO_MODEL_KEY) == model_id and meta.get(AUDIO_HASH_KEY) == media_hash)


def mark_audio_computed(extra_metadata: dict, media_hash: str, *, model_id: str) -> dict:
    updated = dict(extra_metadata or {})
    updated[AUDIO_HASH_KEY] = media_hash
    updated[AUDIO_MODEL_KEY] = model_id
    return updated


def decode_mono(path: Path, *, sample_rate: int = 22050, seconds: int = 30) -> np.ndarray | None:
    """Return a mono float32 clip, or None if the file cannot be decoded."""
    if not path.is_file():
        return None
    samples = _read_soundfile(path, sample_rate, seconds)
    if samples is None and path.suffix.lower() == ".wav":
        samples = _read_wav(path, sample_rate, seconds)
    if samples is None:
        samples = _read_ffmpeg(path, sample_rate, seconds)
    if samples is None or samples.size < sample_rate // 4:
        return None
    return samples


def embed_samples(samples: np.ndarray, sample_rate: int, *, dims: int = AUDIO_DIMS) -> np.ndarray:
    if samples.size == 0:
        return np.zeros(dims, dtype=np.float64)
    peak = float(np.max(np.abs(samples)))
    if peak > 0:
        samples = samples / peak
    hop = 512
    n_fft = 2048
    window = np.hanning(n_fft)
    frames = []
    if samples.size < n_fft:
        padded = np.zeros(n_fft, dtype=np.float64)
        padded[: samples.size] = samples
        frames.append(np.abs(np.fft.rfft(padded * window)))
    else:
        for start in range(0, samples.size - n_fft + 1, hop):
            frame = samples[start : start + n_fft] * window
            frames.append(np.abs(np.fft.rfft(frame)))
    magnitude = np.stack(frames, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    log_mel = _log_mel(magnitude, freqs, sample_rate, MEL_BANDS)
    mel_mean = log_mel.mean(axis=0)
    mel_std = log_mel.std(axis=0)
    chroma = _chroma(magnitude, freqs)
    energy = np.sqrt((samples**2).mean()) if samples.size else 0.0
    frame_energy = np.sqrt((magnitude**2).mean(axis=1))
    centroid = _spectral_centroid(magnitude, freqs)
    rolloff = _spectral_rolloff(magnitude, freqs)
    bandwidth = _spectral_bandwidth(magnitude, freqs, centroid)
    zcr = _zero_crossing_rate(samples)
    tempo = _tempo_norm(samples, sample_rate)
    contrast = float(np.clip((np.percentile(log_mel, 90) - np.percentile(log_mel, 10)) / 20.0, 0.0, 1.0))
    packed = np.concatenate(
        [
            mel_mean,
            mel_std,
            chroma,
            np.array(
                [
                    energy,
                    float(frame_energy.std()) if frame_energy.size else 0.0,
                    tempo,
                    float(np.clip(centroid / max(sample_rate / 2.0, 1.0), 0.0, 1.0)),
                    zcr,
                    float(np.clip(rolloff / max(sample_rate / 2.0, 1.0), 0.0, 1.0)),
                    float(np.clip(bandwidth / max(sample_rate / 2.0, 1.0), 0.0, 1.0)),
                    contrast,
                ],
                dtype=np.float64,
            ),
        ]
    )
    return l2_normalize(pad_or_trim(packed, dims))


def embed_file(path: Path, *, sample_rate: int = 22050, seconds: int = 30, dims: int = AUDIO_DIMS) -> np.ndarray | None:
    samples = decode_mono(path, sample_rate=sample_rate, seconds=seconds)
    if samples is None:
        return None
    return embed_samples(samples, sample_rate, dims=dims)


def component(vector: Sequence[float] | np.ndarray, index: int) -> float | None:
    if index >= len(vector):
        return None
    return float(vector[index])


def _read_soundfile(path: Path, sample_rate: int, seconds: int) -> np.ndarray | None:
    try:
        import soundfile as sf
    except ImportError:
        return None
    try:
        data, file_sr = sf.read(str(path), always_2d=True, dtype="float32")
    except Exception:
        return None
    mono = data.mean(axis=1)
    return _resample_and_trim(mono, int(file_sr), sample_rate, seconds)


def _read_wav(path: Path, sample_rate: int, seconds: int) -> np.ndarray | None:
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            file_sr = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except Exception:
        return None
    if width == 2:
        values = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 1:
        values = (np.frombuffer(frames, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 4:
        values = np.frombuffer(frames, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        return None
    if channels > 1:
        values = values.reshape(-1, channels).mean(axis=1)
    return _resample_and_trim(values, file_sr, sample_rate, seconds)


def _read_ffmpeg(path: Path, sample_rate: int, seconds: int) -> np.ndarray | None:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-t",
        str(seconds),
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        completed = subprocess.run(command, check=False, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        return None
    if completed.returncode != 0 or not completed.stdout:
        return None
    samples = np.frombuffer(completed.stdout, dtype="<f4").astype(np.float64)
    return samples if samples.size else None


def _resample_and_trim(samples: np.ndarray, source_sr: int, target_sr: int, seconds: int) -> np.ndarray:
    if source_sr != target_sr and samples.size > 1:
        duration = samples.size / max(source_sr, 1)
        target_n = max(1, int(duration * target_sr))
        samples = np.interp(np.linspace(0, samples.size - 1, target_n), np.arange(samples.size), samples)
    limit = target_sr * seconds
    if samples.size > limit:
        samples = samples[:limit]
    return samples.astype(np.float64, copy=False)


def _log_mel(magnitude: np.ndarray, freqs: np.ndarray, sample_rate: int, bands: int) -> np.ndarray:
    filters = _mel_filterbank(freqs, sample_rate, bands)
    mel = np.maximum(magnitude @ filters.T, 1e-10)
    return np.log(mel)


def _mel_filterbank(freqs: np.ndarray, sample_rate: int, bands: int) -> np.ndarray:
    def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10 ** (mel / 2595.0) - 1.0)

    low, high = hz_to_mel(0.0), hz_to_mel(sample_rate / 2.0)
    points = mel_to_hz(np.linspace(low, high, bands + 2))
    filters = np.zeros((bands, freqs.size), dtype=np.float64)
    for index in range(bands):
        left, center, right = points[index], points[index + 1], points[index + 2]
        rising = (freqs - left) / max(center - left, 1e-6)
        falling = (right - freqs) / max(right - center, 1e-6)
        filters[index] = np.clip(np.minimum(rising, falling), 0.0, 1.0)
    return filters


def _chroma(magnitude: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    chroma = np.zeros(12, dtype=np.float64)
    positive = freqs > 20.0
    if not np.any(positive):
        return chroma
    midi = 12.0 * np.log2(np.clip(freqs[positive], 20.0, None) / 440.0) + 69.0
    bins = np.mod(np.rint(midi).astype(int), 12)
    spectrum = magnitude[:, positive].mean(axis=0)
    for pitch in range(12):
        chroma[pitch] = float(spectrum[bins == pitch].sum())
    total = float(chroma.sum())
    if total > 0:
        chroma /= total
    return chroma


def _spectral_centroid(magnitude: np.ndarray, freqs: np.ndarray) -> float:
    weights = magnitude.sum(axis=0)
    denom = float(weights.sum())
    if denom <= 0:
        return 0.0
    return float(np.dot(freqs, weights) / denom)


def _spectral_rolloff(magnitude: np.ndarray, freqs: np.ndarray, percentile: float = 0.85) -> float:
    weights = magnitude.sum(axis=0)
    total = float(weights.sum())
    if total <= 0:
        return 0.0
    threshold = total * percentile
    cumulative = np.cumsum(weights)
    index = int(np.searchsorted(cumulative, threshold))
    index = min(index, freqs.size - 1)
    return float(freqs[index])


def _spectral_bandwidth(magnitude: np.ndarray, freqs: np.ndarray, centroid: float) -> float:
    weights = magnitude.sum(axis=0)
    denom = float(weights.sum())
    if denom <= 0:
        return 0.0
    return float(np.sqrt(np.dot(weights, (freqs - centroid) ** 2) / denom))


def _zero_crossing_rate(samples: np.ndarray) -> float:
    if samples.size < 2:
        return 0.0
    signs = np.sign(samples)
    signs[signs == 0] = 1
    return float(np.mean(signs[1:] != signs[:-1]))


def _tempo_norm(samples: np.ndarray, sample_rate: int) -> float:
    hop = 512
    n_fft = 1024
    if samples.size < n_fft * 2:
        return 0.0
    window = np.hanning(n_fft)
    onset = []
    previous = None
    for start in range(0, samples.size - n_fft + 1, hop):
        spectrum = np.abs(np.fft.rfft(samples[start : start + n_fft] * window))
        if previous is not None:
            onset.append(float(np.maximum(spectrum - previous, 0.0).sum()))
        previous = spectrum
    if len(onset) < 8:
        return 0.0
    onset_arr = np.asarray(onset, dtype=np.float64)
    onset_arr -= onset_arr.mean()
    if float(np.linalg.norm(onset_arr)) < 1e-9:
        return 0.0
    corr = np.correlate(onset_arr, onset_arr, mode="full")[len(onset_arr) - 1 :]
    min_lag = max(1, int(0.25 * sample_rate / hop))
    max_lag = min(len(corr) - 1, int(2.0 * sample_rate / hop))
    if max_lag <= min_lag:
        return 0.0
    lag = int(np.argmax(corr[min_lag:max_lag]) + min_lag)
    bpm = 60.0 * sample_rate / (lag * hop)
    return float(np.clip(bpm / 200.0, 0.0, 1.0))
