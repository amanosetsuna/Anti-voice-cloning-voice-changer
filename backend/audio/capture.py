"""Real-time PCM audio capture and neural/energy Voice Activity Detection (VAD)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from typing import Awaitable, Callable

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHANNELS = 1
FRAME_SAMPLES = 512  # 32ms @ 16kHz — matches Silero VAD v6 native window
FRAME_BYTES = FRAME_SAMPLES * 2  # 1024 bytes (s16le)
FRAME_DURATION_SEC = FRAME_SAMPLES / float(SAMPLE_RATE)


def compute_rms(pcm_chunk: bytes) -> float:
    """Compute normalized RMS amplitude in [0.0, 1.0] for int16 PCM."""
    if len(pcm_chunk) < 2:
        return 0.0
    usable = (len(pcm_chunk) // 2) * 2
    samples = np.frombuffer(pcm_chunk[:usable], dtype="<i2").astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


class EnergyVAD:
    """Stateful energy VAD with pre-roll ring buffer and hangover silence timer."""

    def __init__(
        self,
        threshold: float = 0.003,
        silence_sec: float = 0.55,
        min_speech_sec: float = 0.12,
        max_speech_sec: float = 20.0,
        pre_roll_sec: float = 0.75,
        frame_duration_sec: float = FRAME_DURATION_SEC,
        chunk_soft_sec: float = 3.5,
        chunk_pause_sec: float = 0.30,
        chunk_hard_sec: float = 8.5,
    ) -> None:
        self.frame_duration_sec = frame_duration_sec
        self.threshold = threshold
        self.silence_sec = silence_sec
        self.min_speech_sec = min_speech_sec
        self.max_speech_sec = max_speech_sec
        self.pre_roll_sec = pre_roll_sec
        self.chunk_soft_sec = chunk_soft_sec
        self.chunk_pause_sec = chunk_pause_sec
        self.chunk_hard_sec = chunk_hard_sec

        self._pre_roll: deque[tuple[bytes, float]] = deque(
            maxlen=self._frames_for(pre_roll_sec, minimum=1)
        )
        self._active = False
        self._speech_frames: list[bytes] = []
        self._speech_rms: list[float] = []
        self._speech_probs: list[float] = []
        self._pre_roll_len = 0
        self._active_frame_count = 0
        self._voiced_frame_count = 0
        self._silence_frame_count = 0

    def _frames_for(self, seconds: float, minimum: int = 1) -> int:
        return max(minimum, int(round(seconds / self.frame_duration_sec)))

    def update_params(
        self,
        threshold: float | None = None,
        silence_sec: float | None = None,
        min_speech_sec: float | None = None,
        speech_prob: float | None = None,
        chunk_soft_sec: float | None = None,
        chunk_pause_sec: float | None = None,
        chunk_hard_sec: float | None = None,
    ) -> None:
        if threshold is not None:
            self.threshold = threshold
        if silence_sec is not None:
            self.silence_sec = silence_sec
        if min_speech_sec is not None:
            self.min_speech_sec = min_speech_sec
        if chunk_soft_sec is not None:
            self.chunk_soft_sec = chunk_soft_sec
        if chunk_pause_sec is not None:
            self.chunk_pause_sec = chunk_pause_sec
        if chunk_hard_sec is not None:
            self.chunk_hard_sec = chunk_hard_sec

    def _reset_utterance(self) -> None:
        self._pre_roll.clear()
        self._active = False
        self._speech_frames.clear()
        self._speech_rms.clear()
        self._speech_probs.clear()
        self._pre_roll_len = 0
        self._active_frame_count = 0
        self._voiced_frame_count = 0
        self._silence_frame_count = 0

    def reset(self) -> None:
        self._reset_utterance()

    def _evaluate_frame(self, frame: bytes, currently_active: bool = False) -> tuple[bool, float]:
        rms = compute_rms(frame)
        thresh = self.threshold * (0.6 if currently_active else 1.0)
        is_speech = rms >= thresh
        prob = min(1.0, rms / max(thresh, 1e-6)) if is_speech else 0.0
        return (is_speech, prob)

    def _is_speech_frame(self, frame: bytes, currently_active: bool = False) -> bool:
        return self._evaluate_frame(frame, currently_active=currently_active)[0]

    def process_frame(self, frame: bytes) -> bytes | None:
        """Feed one 32ms frame; returns utterance PCM on silence or smart mid-sentence split."""
        rms = compute_rms(frame)
        is_speech, prob = self._evaluate_frame(frame, currently_active=self._active)

        if not self._active:
            self._pre_roll.append((frame, rms))
            if is_speech:
                self._active = True
                self._pre_roll_len = max(0, len(self._pre_roll) - 1)
                self._speech_frames = [f for f, _ in self._pre_roll]
                self._speech_rms = [r for _, r in self._pre_roll]
                self._speech_probs = [0.0] * self._pre_roll_len + [prob]
                self._active_frame_count = 1
                self._voiced_frame_count = 1
                self._silence_frame_count = 0
            return None

        self._speech_frames.append(frame)
        self._speech_rms.append(rms)
        self._speech_probs.append(prob)
        self._active_frame_count += 1
        if is_speech:
            self._voiced_frame_count += 1
            self._silence_frame_count = 0
        else:
            self._silence_frame_count += 1

        max_frames = self._frames_for(self.max_speech_sec, minimum=10)
        silence_frames = self._frames_for(self.silence_sec, minimum=1)
        min_voiced_frames = self._frames_for(self.min_speech_sec, minimum=1)

        # 1. Full sentence end
        if self._silence_frame_count >= silence_frames:
            voiced = self._voiced_frame_count
            keep = min(
                self._pre_roll.maxlen or 1,
                self._silence_frame_count if voiced >= min_voiced_frames else len(self._speech_frames),
            )
            preserved = [
                (self._speech_frames[i], self._speech_rms[i])
                for i in range(len(self._speech_frames) - keep, len(self._speech_frames))
            ]
            utterance = b"".join(self._speech_frames)
            self._reset_utterance()
            self._pre_roll.extend(preserved)
            return utterance if voiced >= min_voiced_frames else None

        # 2. Smart soft split on a natural micro-pause after speaking >= chunk_soft_sec
        if self.chunk_soft_sec > 0:
            soft_frames = self._frames_for(self.chunk_soft_sec, minimum=10)
            chunk_pause_frames = self._frames_for(self.chunk_pause_sec, minimum=2)
            if (
                self._active_frame_count >= soft_frames
                and self._voiced_frame_count >= min_voiced_frames
                and self._silence_frame_count >= chunk_pause_frames
            ):
                keep = min(self._pre_roll.maxlen or 1, self._silence_frame_count)
                preserved = [
                    (self._speech_frames[i], self._speech_rms[i])
                    for i in range(len(self._speech_frames) - keep, len(self._speech_frames))
                ]
                utterance = b"".join(self._speech_frames)
                self._reset_utterance()
                self._pre_roll.extend(preserved)
                return utterance

        # 3. Smart hard split at smoothed low-prob/energy valley without cutting pre-roll
        hard_cap = max_frames
        if self.chunk_hard_sec > 0:
            hard_cap = min(max_frames, self._frames_for(self.chunk_hard_sec, minimum=15))
        if self._active_frame_count >= hard_cap:
            search_len = min(48, max(4, self._active_frame_count // 3))
            start_idx = max(self._pre_roll_len + 4, len(self._speech_frames) - search_len)
            if start_idx >= len(self._speech_frames):
                start_idx = max(0, len(self._speech_frames) - search_len)

            def _valley_score(i: int) -> float:
                lo = max(start_idx, i - 1)
                hi = min(len(self._speech_frames), i + 2)
                n = hi - lo
                avg_prob = sum(self._speech_probs[lo:hi]) / n
                avg_rms = sum(self._speech_rms[lo:hi]) / n
                return avg_prob + 0.5 * min(1.0, avg_rms / 0.08)

            split_idx = min(range(start_idx, len(self._speech_frames)), key=_valley_score)
            utterance = b"".join(self._speech_frames[: split_idx + 1])
            voiced = self._voiced_frame_count
            tail_frames = self._speech_frames[split_idx + 1 :]
            tail_rms = self._speech_rms[split_idx + 1 :]
            tail_probs = self._speech_probs[split_idx + 1 :]
            self._reset_utterance()
            if tail_frames:
                self._active = True
                self._speech_frames = tail_frames
                self._speech_rms = tail_rms
                self._speech_probs = tail_probs
                self._pre_roll_len = 0
                self._active_frame_count = len(tail_frames)
                self._voiced_frame_count = sum(
                    1
                    for p, r in zip(tail_probs, tail_rms)
                    if p >= 0.15 and r >= self.threshold * 0.6
                )
                self._silence_frame_count = 0
            return utterance if voiced >= min_voiced_frames else None

        return None


class SileroStreamingVAD(EnergyVAD):
    """Neural Silero VAD v6 with hysteresis and warm-LSTM splits for continuous speech."""

    def __init__(
        self,
        threshold: float = 0.003,
        speech_prob: float = 0.35,
        silence_sec: float = 0.55,
        min_speech_sec: float = 0.12,
        max_speech_sec: float = 20.0,
        pre_roll_sec: float = 0.75,
        chunk_soft_sec: float = 3.5,
        chunk_pause_sec: float = 0.30,
        chunk_hard_sec: float = 8.5,
    ) -> None:
        super().__init__(
            threshold=threshold,
            silence_sec=silence_sec,
            min_speech_sec=min_speech_sec,
            max_speech_sec=max_speech_sec,
            pre_roll_sec=pre_roll_sec,
            frame_duration_sec=FRAME_DURATION_SEC,
            chunk_soft_sec=chunk_soft_sec,
            chunk_pause_sec=chunk_pause_sec,
            chunk_hard_sec=chunk_hard_sec,
        )
        from faster_whisper.vad import get_vad_model

        self.speech_prob = speech_prob
        self._session = get_vad_model().session
        self._h = np.zeros((1, 1, 128), dtype="float32")
        self._c = np.zeros((1, 1, 128), dtype="float32")
        self._ctx = np.zeros(64, dtype="float32")

    def update_params(
        self,
        threshold: float | None = None,
        silence_sec: float | None = None,
        min_speech_sec: float | None = None,
        speech_prob: float | None = None,
        chunk_soft_sec: float | None = None,
        chunk_pause_sec: float | None = None,
        chunk_hard_sec: float | None = None,
    ) -> None:
        super().update_params(
            threshold=threshold,
            silence_sec=silence_sec,
            min_speech_sec=min_speech_sec,
            chunk_soft_sec=chunk_soft_sec,
            chunk_pause_sec=chunk_pause_sec,
            chunk_hard_sec=chunk_hard_sec,
        )
        if speech_prob is not None:
            self.speech_prob = speech_prob

    def reset(self) -> None:
        super().reset()
        self._h = np.zeros((1, 1, 128), dtype="float32")
        self._c = np.zeros((1, 1, 128), dtype="float32")
        self._ctx = np.zeros(64, dtype="float32")

    def _evaluate_frame(self, frame: bytes, currently_active: bool = False) -> tuple[bool, float]:
        if len(frame) < FRAME_BYTES:
            return (False, 0.0)
        samples = np.frombuffer(frame[:FRAME_BYTES], dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))

        inp = np.concatenate([self._ctx, samples])[None, :]
        probs, self._h, self._c = self._session.run(
            None, {"input": inp, "h": self._h, "c": self._c}
        )
        self._ctx = samples[-64:]
        prob = float(np.asarray(probs).reshape(-1)[0])
        if currently_active:
            is_speech = rms >= (self.threshold * 0.6) and prob >= max(0.15, self.speech_prob - 0.15)
        else:
            is_speech = rms >= self.threshold and prob >= self.speech_prob
        return (is_speech, prob)


class PcmCaptureStream:
    """Async `parec` subprocess reader supporting manual recording, VAD, and VU meters."""

    def __init__(
        self,
        device: str = "",
        on_level: Callable[[float], Awaitable[None]] | None = None,
        on_vad_utterance: Callable[[bytes], Awaitable[None]] | None = None,
        vad_enabled: bool = False,
        vad_threshold: float = 0.003,
        vad_speech_prob: float = 0.35,
        vad_silence_sec: float = 0.55,
        vad_min_speech_sec: float = 0.12,
        vad_chunk_soft_sec: float = 3.5,
        vad_chunk_pause_sec: float = 0.30,
        vad_chunk_hard_sec: float = 8.5,
        use_silero_vad: bool = True,
        monitor_stream_index: int | None = None,
    ) -> None:
        self.device = device
        self.monitor_stream_index = monitor_stream_index
        self.on_level = on_level
        self.on_vad_utterance = on_vad_utterance
        self.vad_enabled = vad_enabled
        self.vad: EnergyVAD
        if use_silero_vad:
            try:
                self.vad = SileroStreamingVAD(
                    threshold=vad_threshold,
                    speech_prob=vad_speech_prob,
                    silence_sec=vad_silence_sec,
                    min_speech_sec=vad_min_speech_sec,
                    chunk_soft_sec=vad_chunk_soft_sec,
                    chunk_pause_sec=vad_chunk_pause_sec,
                    chunk_hard_sec=vad_chunk_hard_sec,
                )
            except Exception as exc:
                logger.warning("Silero VAD unavailable (%s); falling back to EnergyVAD", exc)
                self.vad = EnergyVAD(
                    threshold=vad_threshold,
                    silence_sec=vad_silence_sec,
                    min_speech_sec=vad_min_speech_sec,
                    chunk_soft_sec=vad_chunk_soft_sec,
                    chunk_pause_sec=vad_chunk_pause_sec,
                    chunk_hard_sec=vad_chunk_hard_sec,
                )
        else:
            self.vad = EnergyVAD(
                threshold=vad_threshold,
                silence_sec=vad_silence_sec,
                min_speech_sec=vad_min_speech_sec,
                chunk_soft_sec=vad_chunk_soft_sec,
                chunk_pause_sec=vad_chunk_pause_sec,
                chunk_hard_sec=vad_chunk_hard_sec,
            )

        self._manual_recording = False
        self._manual_chunks: list[bytes] = []
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._proc: asyncio.subprocess.Process | None = None

    @property
    def is_manual_recording(self) -> bool:
        return self._manual_recording

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._read_loop())

    async def stop(self) -> None:
        self._running = False
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                self._proc.kill()
        self._proc = None
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def set_device(self, device: str) -> None:
        if device == self.device and self._running:
            return
        self.device = device
        if self._running:
            await self.stop()
            await self.start()

    async def set_monitor_stream(self, stream_index: int | None) -> None:
        if stream_index == self.monitor_stream_index:
            return
        self.monitor_stream_index = stream_index
        if self._running:
            await self.stop()
            await self.start()

    def reset_vad(self) -> None:
        self.vad.reset()

    def set_vad(
        self,
        enabled: bool,
        threshold: float | None = None,
        speech_prob: float | None = None,
        silence_sec: float | None = None,
        min_speech_sec: float | None = None,
        chunk_soft_sec: float | None = None,
        chunk_pause_sec: float | None = None,
        chunk_hard_sec: float | None = None,
    ) -> None:
        self.vad_enabled = enabled
        self.vad.update_params(
            threshold=threshold,
            speech_prob=speech_prob,
            silence_sec=silence_sec,
            min_speech_sec=min_speech_sec,
            chunk_soft_sec=chunk_soft_sec,
            chunk_pause_sec=chunk_pause_sec,
            chunk_hard_sec=chunk_hard_sec,
        )
        if not enabled:
            self.vad.reset()

    def start_manual_recording(self) -> None:
        self._manual_chunks.clear()
        self._manual_recording = True
        self.vad.reset()

    def stop_manual_recording(self) -> bytes:
        self._manual_recording = False
        pcm = b"".join(self._manual_chunks)
        self._manual_chunks.clear()
        return pcm

    async def _read_loop(self) -> None:
        last_level_ts = 0.0
        while self._running:
            src_flag = (
                f"--monitor-stream={self.monitor_stream_index}"
                if self.monitor_stream_index is not None
                else f"--device={self.device or '@DEFAULT_SOURCE@'}"
            )
            cmd = [
                "parec",
                src_flag,
                "--format=s16le",
                f"--rate={SAMPLE_RATE}",
                f"--channels={CHANNELS}",
                "--raw",
                "--latency-msec=20",
            ]
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                assert self._proc.stdout is not None
                while self._running:
                    try:
                        chunk = await self._proc.stdout.readexactly(FRAME_BYTES)
                    except asyncio.IncompleteReadError as exc:
                        chunk = exc.partial
                        if not chunk:
                            break

                    if self._manual_recording:
                        self._manual_chunks.append(chunk)
                    elif self.vad_enabled and self.on_vad_utterance and len(chunk) == FRAME_BYTES:
                        utterance = self.vad.process_frame(chunk)
                        if utterance:
                            asyncio.create_task(self.on_vad_utterance(utterance))

                    now = time.monotonic()
                    if self.on_level and now - last_level_ts >= 0.065:
                        last_level_ts = now
                        rms = compute_rms(chunk)
                        asyncio.create_task(self.on_level(rms))

                    if len(chunk) < FRAME_BYTES:
                        break
            except asyncio.CancelledError:
                break
            except FileNotFoundError:
                logger.warning("parec not found; capture disabled")
                break
            except Exception:
                logger.exception("Capture loop error on device %s", self.device)

            if self._running:
                await asyncio.sleep(1.5)
