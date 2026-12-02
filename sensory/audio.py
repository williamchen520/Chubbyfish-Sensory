"""Audio capture and lightweight descriptors.

Primary ASR is deliberately external: no model is bundled.  Use
``--asr-command "whisper {audio} ..."`` or any local CLI that prints text.

The built-in voice descriptor is a spectral fallback for plumbing/demo tests.
It is not a production speaker-recognition model.
"""

from __future__ import annotations

import math
import shlex
import subprocess
import tempfile
import wave
from array import array
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .vectors import normalize

TARGET_RATE = 16000


def read_wav(path: str | Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError("only 16-bit PCM WAV is supported")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != TARGET_RATE and len(samples):
        duration = len(samples) / float(rate)
        count = int(round(duration * TARGET_RATE))
        samples = np.interp(
            np.linspace(0.0, len(samples) - 1, count, dtype=np.float32),
            np.arange(len(samples), dtype=np.float32),
            samples,
        ).astype(np.float32)
        rate = TARGET_RATE
    return samples, rate


def write_wav(path: str | Path, samples: np.ndarray, rate: int = TARGET_RATE) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())


def vad_segments(samples: np.ndarray, rate: int = TARGET_RATE,
                 frame_ms: int = 30, threshold: float = 0.012) -> List[Tuple[float, float]]:
    frame = max(1, int(rate * frame_ms / 1000))
    count = len(samples) // frame
    if count == 0:
        return []
    energies = []
    for i in range(count):
        chunk = samples[i * frame:(i + 1) * frame]
        energies.append(float(np.sqrt(np.mean(chunk * chunk))))
    noise = float(np.percentile(energies, 20))
    gate = max(threshold, noise * 2.0)
    segments: List[Tuple[float, float]] = []
    start: Optional[int] = None
    for i, energy in enumerate(energies):
        if energy >= gate and start is None:
            start = i
        elif energy < gate and start is not None:
            if i - start >= 2:
                segments.append((start * frame / rate, i * frame / rate))
            start = None
    if start is not None and count - start >= 2:
        segments.append((start * frame / rate, count * frame / rate))
    return segments


def _mel_filterbank(rate: int, n_fft: int, mels: int = 40) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    low, high = hz_to_mel(0.0), hz_to_mel(rate / 2.0)
    points = np.linspace(low, high, mels + 2)
    hz = np.array([mel_to_hz(x) for x in points])
    bins = np.floor((n_fft + 1) * hz / rate).astype(int)
    filters = np.zeros((mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(mels):
        left, center, right = bins[i], bins[i + 1], bins[i + 2]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for j in range(left, min(center, filters.shape[1])):
            filters[i, j] = (j - left) / max(1, center - left)
        for j in range(center, min(right, filters.shape[1])):
            filters[i, j] = (right - j) / max(1, right - center)
    return filters


def spectral_descriptor(samples: np.ndarray, rate: int = TARGET_RATE) -> List[float]:
    if len(samples) < 512:
        return []
    n_fft = 512
    hop = 160
    window = np.hanning(n_fft).astype(np.float32)
    filters = _mel_filterbank(rate, n_fft)
    rows = []
    for start in range(0, len(samples) - n_fft + 1, hop):
        frame = samples[start:start + n_fft] * window
        power = np.abs(np.fft.rfft(frame)) ** 2
        mel = filters @ power
        rows.append(np.log(mel + 1e-8))
    if not rows:
        return []
    matrix = np.asarray(rows, dtype=np.float32)
    vector = np.concatenate([matrix.mean(axis=0), matrix.std(axis=0)])
    return normalize(vector.tolist())


_RESEMBLYZER = None


def _resemblyzer_vector(path: str | Path) -> List[float]:
    global _RESEMBLYZER
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav  # type: ignore
    except ImportError:
        return []
    try:
        if _RESEMBLYZER is None:
            _RESEMBLYZER = VoiceEncoder()
        wav = preprocess_wav(Path(path))
        vector = _RESEMBLYZER.embed_utterance(wav)
        return normalize([float(x) for x in vector])
    except Exception:
        return []


def describe_wav(path: str | Path) -> Dict[str, Any]:
    samples, rate = read_wav(path)
    segments = vad_segments(samples, rate)
    speech = samples
    if segments:
        speech = np.concatenate([
            samples[int(start * rate):int(end * rate)] for start, end in segments
        ])
    duration = len(samples) / float(rate or TARGET_RATE)
    speech_seconds = sum(end - start for start, end in segments)
    ratio = speech_seconds / duration if duration else 0.0
    vector = _resemblyzer_vector(path)
    backend = "resemblyzer"
    quality = 0.85
    if not vector:
        vector = spectral_descriptor(speech, rate)
        backend = "spectral-fallback"
        quality = round(min(0.55, 0.25 + ratio * 0.3), 4)
    if not vector:
        raise ValueError("audio is too short or silent")
    return {
        "vector": vector,
        "backend": backend,
        "quality": quality,
        "duration_s": round(duration, 3),
        "speech_ratio": round(ratio, 3),
        "segments": [[round(s, 2), round(e, 2)] for s, e in segments],
    }


def record_microphone(seconds: float = 3.0, rate: int = TARGET_RATE) -> str:
    try:
        import sounddevice as sd  # type: ignore
    except ImportError as exc:
        raise RuntimeError("microphone capture requires sounddevice") from exc
    frames = max(1, int(seconds * rate))
    recording = sd.rec(frames, samplerate=rate, channels=1, dtype="float32")
    sd.wait()
    handle, path = tempfile.mkstemp(prefix="sensory-mic-", suffix=".wav")
    import os
    os.close(handle)
    write_wav(path, np.asarray(recording).reshape(-1), rate)
    return path


def run_asr(audio_path: str, command: str, timeout_s: float = 60.0) -> str:
    if not command.strip():
        return ""
    rendered = command.replace("{audio}", audio_path)
    result = subprocess.run(rendered, shell=True, capture_output=True, text=True,
                            timeout=max(1.0, float(timeout_s)))
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[:300] or f"asr exited {result.returncode}")
    return result.stdout.strip()
