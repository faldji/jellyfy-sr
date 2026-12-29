"""CLAP audio embeddings: evenly spaced windows, mean-pooled and L2-normalised."""

from __future__ import annotations

import math
import subprocess
import wave
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from jellyfy_sr.embeddings.vector import l2_normalize

CLAP_SAMPLE_RATE = 48_000
CLAP_DIMS = 512


@lru_cache(maxsize=1)
def load_clap(model_name: str, revision: str):
    try:
        import torch  # noqa: F401
        from transformers import ClapModel, ClapProcessor
    except ImportError as exc:
        raise RuntimeError("CLAP audio embeddings require the pretrained-audio dependencies") from exc
    processor = ClapProcessor.from_pretrained(model_name, revision=revision)
    model = ClapModel.from_pretrained(model_name, revision=revision, use_safetensors=True)
    model.eval()
    return processor, model


def preflight_clap(model_name: str, revision: str) -> None:
    """Fail before a long build if the model cannot be loaded or does not match the schema."""
    processor, model = load_clap(model_name, revision)
    if processor.feature_extractor.sampling_rate != CLAP_SAMPLE_RATE:
        raise ValueError(f"{model_name} does not take {CLAP_SAMPLE_RATE} Hz audio")
    if model.config.projection_dim != CLAP_DIMS:
        raise ValueError(f"{model_name} does not produce {CLAP_DIMS} dimensions")


def embed_file(
    path: Path,
    *,
    model_name: str,
    revision: str,
    seconds: int = 10,
    windows: int = 5,
) -> np.ndarray | None:
    """Return the track vector, or None when the file cannot be decoded."""
    clips = [
        clip.astype(np.float32)
        for clip in read_audio_windows(path, CLAP_SAMPLE_RATE, seconds, windows)
        if clip.size >= CLAP_SAMPLE_RATE // 4
    ]
    if not clips:
        return None
    processor, model = load_clap(model_name, revision)
    import torch

    inputs = processor(audio=clips, sampling_rate=CLAP_SAMPLE_RATE, return_tensors="pt")
    with torch.no_grad():
        features = model.get_audio_features(**inputs).cpu().numpy().astype(np.float64)
    if features.shape[-1] != CLAP_DIMS:
        raise ValueError(f"CLAP returned {features.shape[-1]} dimensions; expected {CLAP_DIMS}")
    return l2_normalize(np.mean(np.stack([l2_normalize(row) for row in features]), axis=0))


def read_audio_windows(path: Path, sample_rate: int, seconds: int, windows: int) -> list[np.ndarray]:
    if not path.is_file():
        return []
    clips = _read_soundfile_windows(path, sample_rate, seconds, windows)
    if clips is not None:
        return clips
    if path.suffix.lower() == ".wav":
        clips = _read_wav_windows(path, sample_rate, seconds, windows)
        if clips is not None:
            return clips
    return _read_ffmpeg_windows(path, sample_rate, seconds, windows)


def _window_start_frames(total_frames: int, sample_rate: int, seconds: int, windows: int) -> list[int]:
    window_frames = max(1, sample_rate * seconds)
    if total_frames <= window_frames:
        return [0]
    return sorted(
        {
            int(round(value))
            for value in np.linspace(0, total_frames - window_frames, num=max(1, windows))
        }
    )


def _read_soundfile_windows(
    path: Path, sample_rate: int, seconds: int, windows: int
) -> list[np.ndarray] | None:
    try:
        import soundfile as sf
    except ImportError:
        return None
    try:
        with sf.SoundFile(str(path)) as handle:
            source_rate = int(handle.samplerate)
            frames = int(handle.frames)
            clips = []
            for start in _window_start_frames(frames, source_rate, seconds, windows):
                handle.seek(start)
                data = handle.read(
                    frames=min(source_rate * seconds, frames - start),
                    dtype="float32",
                    always_2d=True,
                )
                if data.size:
                    mono = data.mean(axis=1, dtype=np.float64)
                    clips.append(_resample(mono, source_rate, sample_rate))
            return clips
    except (OSError, RuntimeError, ValueError):
        return None


def _read_wav_windows(
    path: Path, sample_rate: int, seconds: int, windows: int
) -> list[np.ndarray] | None:
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            source_rate = handle.getframerate()
            total_frames = handle.getnframes()
            clips = []
            for start in _window_start_frames(total_frames, source_rate, seconds, windows):
                handle.setpos(start)
                raw = handle.readframes(min(source_rate * seconds, total_frames - start))
                values = _decode_pcm(raw, width)
                if values is None:
                    return None
                if channels > 1:
                    values = values.reshape(-1, channels).mean(axis=1)
                clips.append(_resample(values, source_rate, sample_rate))
            return clips
    except (OSError, RuntimeError, ValueError, wave.Error):
        return None


def _read_ffmpeg_windows(path: Path, sample_rate: int, seconds: int, windows: int) -> list[np.ndarray]:
    probe = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        completed = subprocess.run(
            probe, check=False, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
        )
        duration = float(completed.stdout.strip()) if completed.returncode == 0 else 0.0
    except (FileNotFoundError, ValueError):
        return []
    if not math.isfinite(duration) or duration <= 0:
        return []

    clips = []
    total = int(round(duration * sample_rate))
    for start in _window_start_frames(total, sample_rate, seconds, windows):
        command = [
            "ffmpeg", "-v", "error",
            "-ss", str(start / sample_rate),
            "-t", str(seconds),
            "-i", str(path),
            "-ac", "1",
            "-ar", str(sample_rate),
            "-f", "f32le",
            "pipe:1",
        ]
        try:
            decoded = subprocess.run(
                command, check=False, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
            )
        except FileNotFoundError:
            return []
        if decoded.returncode == 0 and decoded.stdout:
            clips.append(np.frombuffer(decoded.stdout, dtype="<f4").astype(np.float64))
    return clips


def _decode_pcm(frames: bytes, width: int) -> np.ndarray | None:
    try:
        if width == 2:
            return np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
        if width == 1:
            return (np.frombuffer(frames, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        if width == 4:
            return np.frombuffer(frames, dtype="<i4").astype(np.float64) / 2147483648.0
    except ValueError:
        return None
    return None


def _resample(samples: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float64)
    if source_sr <= 0 or target_sr <= 0:
        raise ValueError("audio sample rates must be positive")
    if source_sr == target_sr or samples.size < 2:
        return samples
    divisor = gcd(source_sr, target_sr)
    converted = resample_poly(
        samples, target_sr // divisor, source_sr // divisor, window=("kaiser", 5.0)
    )
    target_size = max(1, int(round(samples.size * target_sr / source_sr)))
    if converted.size >= target_size:
        return converted[:target_size]
    return np.pad(converted, (0, target_size - converted.size))
