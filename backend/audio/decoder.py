"""Audio decoding, WAV encoding, and test-tone synthesis utilities."""

from __future__ import annotations

import io
import wave

import numpy as np


def decode_audio_to_pcm16(audio_bytes: bytes, target_rate: int = 16000) -> bytes:
    """Decode WAV/MP3/OGG/FLAC/AAC audio bytes to 16-bit mono signed PCM."""
    if not audio_bytes:
        return b""

    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return _decode_wav_to_pcm16(audio_bytes, target_rate)

    return _decode_with_pyav(audio_bytes, target_rate)


def _decode_wav_to_pcm16(wav_bytes: bytes, target_rate: int) -> bytes:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        src_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if not raw:
        return b""

    if sampwidth == 2 and channels == 1 and src_rate == target_rate:
        return raw

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return _decode_with_pyav(wav_bytes, target_rate)

    if channels > 1:
        usable = (len(samples) // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)

    if src_rate != target_rate and len(samples) > 1:
        out_len = max(1, int(round(len(samples) * target_rate / src_rate)))
        x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)

    pcm16 = np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2")
    return pcm16.tobytes()


def _decode_with_pyav(audio_bytes: bytes, target_rate: int) -> bytes:
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=target_rate)
    chunks: list[bytes] = []

    with av.open(io.BytesIO(audio_bytes)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("Audio container has no audio stream")
        stream = audio_streams[0]

        for frame in container.decode(stream):
            resampled = resampler.resample(frame)
            _collect_resampled(resampled, chunks)

        flushed = resampler.resample(None)
        _collect_resampled(flushed, chunks)

    return b"".join(chunks)


def _collect_resampled(resampled: object, chunks: list[bytes]) -> None:
    if resampled is None:
        return
    frames = resampled if isinstance(resampled, list) else [resampled]
    for frame in frames:
        arr = frame.to_ndarray()
        if arr.ndim > 1:
            arr = arr.reshape(-1)
        chunks.append(arr.astype("<i2", copy=False).tobytes())


class StreamingMp3Decoder:
    """Incremental MP3-to-16kHz-mono-s16le decoder using PyAV CodecContext."""

    def __init__(self, target_rate: int = 16000) -> None:
        import av

        self._av = av
        self._codec = av.CodecContext.create("mp3", "r")
        self._resampler = av.AudioResampler(format="s16", layout="mono", rate=target_rate)

    def feed(self, mp3_chunk: bytes) -> bytes:
        if not mp3_chunk:
            return b""
        out: list[bytes] = []
        for pkt in self._codec.parse(mp3_chunk):
            try:
                frames = self._codec.decode(pkt)
            except self._av.error.InvalidDataError:
                continue
            for frame in frames:
                _collect_resampled(self._resampler.resample(frame), out)
        return b"".join(out)

    def flush(self) -> bytes:
        out: list[bytes] = []
        for pkt in self._codec.parse(b""):
            try:
                frames = self._codec.decode(pkt)
            except self._av.error.InvalidDataError:
                continue
            for frame in frames:
                _collect_resampled(self._resampler.resample(frame), out)
        _collect_resampled(self._resampler.resample(None), out)
        return b"".join(out)


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw 16kHz mono s16le PCM bytes in a standard RIFF WAV header."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def generate_test_tone_pcm(
    freq: float = 440.0,
    duration_sec: float = 0.8,
    sample_rate: int = 16000,
    amplitude: float = 0.25,
) -> bytes:
    """Generate a smooth dual-chime sine tone in 16-bit mono PCM."""
    n_samples = max(1, int(sample_rate * duration_sec))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)

    half = n_samples // 2
    freqs = np.empty(n_samples, dtype=np.float32)
    freqs[:half] = freq
    freqs[half:] = freq * 1.25  # pleasant major third chime

    phase = 2.0 * np.pi * np.cumsum(freqs) / float(sample_rate)
    wave_f = np.sin(phase) * amplitude

    # 20ms fade-in/fade-out envelope to avoid clicks
    fade_len = min(int(sample_rate * 0.02), n_samples // 4)
    if fade_len > 0:
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        wave_f[:fade_len] *= fade_in
        wave_f[-fade_len:] *= fade_out

    pcm16 = np.clip(wave_f * 32767.0, -32768.0, 32767.0).astype("<i2")
    return pcm16.tobytes()
