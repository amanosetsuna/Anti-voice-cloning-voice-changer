"""PCM audio playback: separated local headphone preview and streaming phone sink playback."""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator, Awaitable, Callable

import numpy as np

from backend.audio.capture import CHANNELS, SAMPLE_RATE
from backend.audio.pipewire_bridge import TO_PHONE_SINK

logger = logging.getLogger(__name__)


def scale_pcm16(pcm_bytes: bytes, volume_percent: int) -> bytes:
    """Scale 16-bit PCM amplitude (0..300%) with soft-knee tanh limiting above 100%."""
    if not pcm_bytes:
        return b""
    if volume_percent == 100:
        return pcm_bytes
    usable = (len(pcm_bytes) // 2) * 2
    factor = max(0.0, min(3.0, volume_percent / 100.0))
    arr = (
        np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
    ) * factor
    if factor > 1.0:
        knee = 0.80
        headroom = 1.0 - knee
        pos = arr > knee
        neg = arr < -knee
        if np.any(pos):
            arr[pos] = knee + headroom * np.tanh((arr[pos] - knee) / headroom)
        if np.any(neg):
            arr[neg] = -knee - headroom * np.tanh((-arr[neg] - knee) / headroom)
    return np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()


class AudioPlayer:
    """Plays 16kHz mono s16le PCM to local headphones (preview) and/or Bluetooth phone sink."""

    def __init__(
        self,
        on_speaking_change: Callable[[bool], Awaitable[None]] | None = None,
    ) -> None:
        self.on_speaking_change = on_speaking_change
        self.is_speaking: bool = False
        self.is_previewing: bool = False
        self.phone_volume: int = 180
        self.sidetone_enabled: bool = True
        self.sidetone_volume: int = 50
        self._phone_procs: list[asyncio.subprocess.Process] = []
        self._preview_proc: asyncio.subprocess.Process | None = None
        self._phone_lock = asyncio.Lock()
        self._preview_lock = asyncio.Lock()

    def set_volumes(
        self,
        phone_volume: int | None = None,
        sidetone_enabled: bool | None = None,
        sidetone_volume: int | None = None,
    ) -> None:
        """Update playback gains live (takes effect on the next 32ms audio chunk)."""
        if phone_volume is not None:
            self.phone_volume = max(20, min(300, int(phone_volume)))
        if sidetone_enabled is not None:
            self.sidetone_enabled = bool(sidetone_enabled)
        if sidetone_volume is not None:
            self.sidetone_volume = max(0, min(150, int(sidetone_volume)))

    async def _set_speaking(self, value: bool) -> None:
        if self.is_speaking == value:
            return
        self.is_speaking = value
        if self.on_speaking_change:
            try:
                await self.on_speaking_change(value)
            except Exception:
                logger.exception("on_speaking_change callback failed")

    async def _spawn_pacat(self, device: str) -> asyncio.subprocess.Process:
        return await asyncio.create_subprocess_exec(
            "pacat",
            "--playback",
            f"--device={device}",
            "--format=s16le",
            f"--rate={SAMPLE_RATE}",
            f"--channels={CHANNELS}",
            "--raw",
            "--latency-msec=20",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )

    async def play_preview_pcm(
        self,
        pcm_bytes: bytes,
        headphone_sink: str = "",
        volume: int = 80,
    ) -> None:
        """Play TTS preview to user's local headphones without disturbing phone playback."""
        if not pcm_bytes or volume <= 0:
            return

        await self.stop_preview()

        async with self._preview_lock:
            self.is_previewing = True
            try:
                scaled = scale_pcm16(pcm_bytes, volume)
                proc = await self._spawn_pacat(headphone_sink or "@DEFAULT_SINK@")
                self._preview_proc = proc
                await self._feed_and_wait(proc, scaled)
            finally:
                self._preview_proc = None
                self.is_previewing = False

    async def play_pcm(
        self,
        pcm_bytes: bytes,
        sidetone_enabled: bool | None = None,
        sidetone_volume: int | None = None,
        headphone_sink: str = "",
        interrupt: bool = False,
        phone_volume: int | None = None,
    ) -> None:
        """Play PCM audio into `voicechanger_to_phone` and optional sidetone."""
        if not pcm_bytes:
            return

        async def _single_chunk() -> AsyncIterator[bytes]:
            yield pcm_bytes

        await self.play_pcm_stream(
            _single_chunk(),
            sidetone_enabled=sidetone_enabled,
            sidetone_volume=sidetone_volume,
            headphone_sink=headphone_sink,
            interrupt=interrupt,
            phone_volume=phone_volume,
        )

    async def play_pcm_stream(
        self,
        pcm_iter: AsyncIterator[bytes],
        sidetone_enabled: bool | None = None,
        sidetone_volume: int | None = None,
        headphone_sink: str = "",
        on_first_chunk: Callable[[], Awaitable[None]] | None = None,
        interrupt: bool = False,
        phone_volume: int | None = None,
    ) -> None:
        """Stream PCM chunks into `voicechanger_to_phone` and optional sidetone as they arrive."""
        if interrupt:
            await self.stop_phone()

        if phone_volume is not None or sidetone_enabled is not None or sidetone_volume is not None:
            self.set_volumes(
                phone_volume=phone_volume,
                sidetone_enabled=sidetone_enabled,
                sidetone_volume=sidetone_volume,
            )

        async with self._phone_lock:
            await self._set_speaking(True)
            phone_proc: asyncio.subprocess.Process | None = None
            side_proc: asyncio.subprocess.Process | None = None
            try:
                async for chunk in pcm_iter:
                    if not chunk:
                        continue
                    if phone_proc is None:
                        phone_proc = await self._spawn_pacat(TO_PHONE_SINK)
                        self._phone_procs.append(phone_proc)
                        if self.sidetone_enabled and self.sidetone_volume > 0:
                            side_proc = await self._spawn_pacat(headphone_sink or "@DEFAULT_SINK@")
                            self._phone_procs.append(side_proc)
                        if on_first_chunk is not None:
                            await on_first_chunk()

                    if phone_proc.returncode is not None:
                        break

                    if phone_proc.stdin is not None:
                        phone_proc.stdin.write(scale_pcm16(chunk, self.phone_volume))
                        await phone_proc.stdin.drain()
                    if side_proc is not None and side_proc.returncode is None and side_proc.stdin is not None:
                        live_side_vol = self.sidetone_volume if self.sidetone_enabled else 0
                        side_proc.stdin.write(scale_pcm16(chunk, live_side_vol))
                        await side_proc.stdin.drain()

                wait_tasks = []
                for proc in (phone_proc, side_proc):
                    if proc is None:
                        continue
                    if proc.stdin is not None and not proc.stdin.is_closing():
                        proc.stdin.close()
                    wait_tasks.append(asyncio.create_task(proc.communicate()))
                if wait_tasks:
                    await asyncio.gather(*wait_tasks, return_exceptions=True)
            except BrokenPipeError:
                pass
            except asyncio.CancelledError:
                for proc in (phone_proc, side_proc):
                    await self._terminate_proc(proc)
                raise
            finally:
                self._phone_procs.clear()
                await self._set_speaking(False)

    async def _feed_and_wait(
        self, proc: asyncio.subprocess.Process, data: bytes
    ) -> None:
        try:
            if proc.stdin is not None:
                proc.stdin.write(data)
                await proc.stdin.drain()
                proc.stdin.close()
            _, stderr_b = await proc.communicate()
            if proc.returncode not in (0, -15, -9, None):
                logger.warning(
                    "pacat exited with %s: %s",
                    proc.returncode,
                    stderr_b.decode("utf-8", errors="replace").strip(),
                )
        except BrokenPipeError:
            pass
        except asyncio.CancelledError:
            if proc.returncode is None:
                proc.terminate()
            raise

    @staticmethod
    async def _terminate_proc(proc: asyncio.subprocess.Process | None) -> None:
        if proc is None or proc.returncode is not None:
            return
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        except asyncio.TimeoutError:
            proc.kill()

    async def stop_preview(self) -> None:
        """Immediately stop active local headphone preview."""
        proc = self._preview_proc
        self._preview_proc = None
        await self._terminate_proc(proc)
        self.is_previewing = False

    async def stop_phone(self) -> None:
        """Immediately stop active phone sink playback."""
        procs = list(self._phone_procs)
        self._phone_procs.clear()
        for proc in procs:
            await self._terminate_proc(proc)
        await self._set_speaking(False)

    async def stop(self) -> None:
        """Stop both local preview and phone playback."""
        await self.stop_preview()
        await self.stop_phone()
