"""FastAPI application and WebSocket hub for VoiceChanger2."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.audio.capture import PcmCaptureStream
from backend.audio.decoder import generate_test_tone_pcm
from backend.audio.pipewire_bridge import FROM_PHONE_MONITOR, PipeWireBridge
from backend.audio.player import AudioPlayer
from backend.config import (
    DEFAULT_CONFIG_PATH,
    AppConfig,
    apply_config_update,
    load_config,
    save_config,
)
from backend.engines.asr import ASRManager
from backend.engines.tts import EDGE_VOICES, TTSManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class SpeakRequest(BaseModel):
    text: str
    immediate: bool = False
    language: str | None = None


@dataclass
class PendingPreview:
    id: str
    text: str
    language: str | None
    pcm_bytes: bytes
    delay_sec: float
    send_at: float
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    send_now_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[Any] | None = None


@dataclass
class QueuedTTSItem:
    text: str
    language: str | None
    done_future: asyncio.Future[dict[str, Any]] | None = None
    t0: float = field(default_factory=time.monotonic)
    chunk_queue: asyncio.Queue[bytes | Exception | None] = field(
        default_factory=asyncio.Queue
    )
    producer_task: asyncio.Task[None] | None = None


class VoiceChangerService:
    """Coordinates PipeWire bridge, capture streams, ASR, TTS, and WebSocket clients."""

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        self.config_path = Path(config_path)
        self.config: AppConfig = load_config(self.config_path)
        self.messages: list[dict[str, Any]] = []
        self.ws_clients: set[WebSocket] = set()
        self.mic_level: float = 0.0
        self.caller_level: float = 0.0
        self.asr_stage: str = "idle"
        self.asr_detail: str = ""
        self.last_asr_ms: int | None = None
        self.last_tts_ms: int | None = None
        self.last_detected_lang: str | None = None
        self.bypass_active: bool = False
        self._pending_preview: PendingPreview | None = None
        self._last_level_broadcast = 0.0
        self._speak_lock = asyncio.Lock()
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._asr_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._tts_queue: asyncio.Queue[QueuedTTSItem] = asyncio.Queue()
        self._asr_worker_task: asyncio.Task[None] | None = None
        self._tts_worker_task: asyncio.Task[None] | None = None

        self.bridge = PipeWireBridge(on_status_change=self._on_bt_status_change)
        self.player = AudioPlayer(on_speaking_change=self._on_speaking_change)
        self.player.set_volumes(
            phone_volume=self.config.phone_output_volume,
            sidetone_enabled=self.config.sidetone_enabled,
            sidetone_volume=self.config.sidetone_volume,
        )
        self.asr = ASRManager()
        self.tts = TTSManager()

        self.mic_capture = PcmCaptureStream(
            device=self.config.mic_source,
            on_level=self._on_mic_level,
            on_vad_utterance=self._on_mic_vad_utterance,
            vad_enabled=self.config.capture_mode == "vad",
            vad_threshold=self.config.vad_threshold,
            vad_speech_prob=self.config.vad_speech_prob,
            vad_silence_sec=self.config.vad_silence_sec,
            vad_min_speech_sec=self.config.vad_min_speech_sec,
            vad_chunk_soft_sec=self.config.vad_chunk_soft_sec,
            vad_chunk_pause_sec=self.config.vad_chunk_pause_sec,
            vad_chunk_hard_sec=self.config.vad_chunk_hard_sec,
        )
        self.caller_capture = PcmCaptureStream(
            device=FROM_PHONE_MONITOR,
            on_level=self._on_caller_level,
            on_vad_utterance=self._on_caller_vad_utterance,
            vad_enabled=self.config.caller_asr_enabled,
            vad_threshold=self.config.vad_threshold,
            vad_speech_prob=self.config.vad_speech_prob,
            vad_silence_sec=self.config.vad_silence_sec,
            vad_min_speech_sec=self.config.vad_min_speech_sec,
            vad_chunk_soft_sec=0.0,
            vad_chunk_hard_sec=0.0,
        )

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    def _ensure_workers(self) -> None:
        if self._asr_worker_task is None or self._asr_worker_task.done():
            self._asr_worker_task = asyncio.create_task(self._asr_worker())
        if self._tts_worker_task is None or self._tts_worker_task.done():
            self._tts_worker_task = asyncio.create_task(self._tts_worker())

    def _drain_queues(self) -> None:
        while not self._asr_queue.empty():
            try:
                self._asr_queue.get_nowait()
                self._asr_queue.task_done()
            except asyncio.QueueEmpty:
                break
        while not self._tts_queue.empty():
            try:
                item = self._tts_queue.get_nowait()
                if item.producer_task and not item.producer_task.done():
                    item.producer_task.cancel()
                if item.done_future is not None and not item.done_future.done():
                    item.done_future.set_exception(
                        HTTPException(status_code=409, detail="播报已被中止")
                    )
                self._tts_queue.task_done()
            except asyncio.QueueEmpty:
                break

    async def startup(self) -> None:
        self._ensure_workers()
        status = await self.bridge.start(
            monitor_caller_audio=self.config.monitor_caller_audio,
            headphone_sink=self.config.headphone_sink,
            caller_volume=self.config.caller_volume,
            include_a2dp=self.config.route_a2dp_media,
        )
        if self.bridge.available:
            await self.mic_capture.start()
            await self._sync_caller_capture(status)
            if self.config.asr_provider in ("sensevoice", "qwen3_asr", "faster_whisper"):
                self._spawn(self._preload_asr())

    async def _sync_caller_capture(self, bt_status: dict[str, Any]) -> None:
        if not self.bridge.available:
            return
        in_ids = bt_status.get("routed_incoming_ids") or []
        if in_ids:
            await self.caller_capture.set_monitor_stream(int(in_ids[0]))
            await self.caller_capture.start()
        else:
            await self.caller_capture.stop()
            self.caller_level = 0.0

    async def _preload_asr(self) -> None:
        try:
            await self._set_asr_status("loading", "正在预热本地 ASR 模型...")
            await self.asr.preload(self.config)
            await self._set_asr_status("idle", "")
        except Exception as exc:
            logger.warning("ASR preload failed: %s", exc)
            await self._set_asr_status("idle", "")

    async def shutdown(self) -> None:
        await self.cancel_pending_preview(reason="shutdown")
        self._drain_queues()
        for worker in (self._asr_worker_task, self._tts_worker_task):
            if worker and not worker.done():
                worker.cancel()
        self._asr_worker_task = None
        self._tts_worker_task = None
        for task in list(self._bg_tasks):
            task.cancel()
        await self.player.stop()
        await self.mic_capture.stop()
        await self.caller_capture.stop()
        await self.bridge.stop()

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        message = {"type": event_type, **payload}
        dead: list[WebSocket] = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    async def _on_bt_status_change(self, status: dict[str, Any]) -> None:
        await self._sync_caller_capture(status)
        await self.broadcast("bt_status", {"data": status})

    async def _on_speaking_change(self, is_speaking: bool) -> None:
        if self.config.pause_mic_while_speaking:
            self.mic_capture.reset_vad()
        await self.broadcast("speaking", {"is_speaking": is_speaking})

    async def _on_mic_level(self, level: float) -> None:
        self.mic_level = level
        await self._maybe_broadcast_levels()

    async def _on_caller_level(self, level: float) -> None:
        self.caller_level = level
        await self._maybe_broadcast_levels()

    async def _maybe_broadcast_levels(self) -> None:
        now = time.monotonic()
        if now - self._last_level_broadcast >= 0.065:
            self._last_level_broadcast = now
            await self.broadcast(
                "levels",
                {"mic": round(self.mic_level, 4), "caller": round(self.caller_level, 4)},
            )

    async def _set_asr_status(self, stage: str, detail: str = "") -> None:
        self.asr_stage = stage
        self.asr_detail = detail
        await self.broadcast(
            "asr_status",
            {
                "stage": stage,
                "detail": detail,
                "last_asr_ms": self.last_asr_ms,
                "last_tts_ms": self.last_tts_ms,
                "last_detected_lang": self.last_detected_lang,
                "tts_queue_size": self._tts_queue.qsize(),
                "engine": self.asr.status(self.config),
            },
        )

    async def _on_mic_vad_utterance(self, pcm_bytes: bytes) -> None:
        if self.bypass_active:
            return
        if self.config.pause_mic_while_speaking and self.player.is_speaking:
            return
        self._ensure_workers()
        await self._asr_queue.put(pcm_bytes)

    async def _asr_worker(self) -> None:
        while True:
            pcm_bytes = await self._asr_queue.get()
            try:
                await self._process_my_utterance(pcm_bytes)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("ASR worker error")
            finally:
                self._asr_queue.task_done()

    async def _prefetch_tts_stream(self, item: QueuedTTSItem) -> None:
        try:
            async for chunk in self.tts.synthesize_stream(
                item.text, self.config, language=item.language
            ):
                if chunk:
                    await item.chunk_queue.put(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await item.chunk_queue.put(exc)
        finally:
            await item.chunk_queue.put(None)

    async def enqueue_tts(
        self,
        text: str,
        language: str | None = None,
        done_future: asyncio.Future[dict[str, Any]] | None = None,
    ) -> QueuedTTSItem:
        """Queue a clause for playback and immediately start pre-synthesizing its audio."""
        self._ensure_workers()
        item = QueuedTTSItem(text=text, language=language, done_future=done_future)
        if self.bridge.available:
            item.producer_task = self._spawn(self._prefetch_tts_stream(item))
        await self._tts_queue.put(item)
        return item

    async def _tts_worker(self) -> None:
        while True:
            item = await self._tts_queue.get()
            try:
                if self.bypass_active:
                    if item.producer_task and not item.producer_task.done():
                        item.producer_task.cancel()
                    raise HTTPException(
                        status_code=409,
                        detail="当前处于原声直通（已暂停变声）状态，恢复变声后再发送 TTS",
                    )
                msg = await self._play_tts_item(item)
                if item.done_future is not None and not item.done_future.done():
                    item.done_future.set_result(msg)
            except asyncio.CancelledError:
                if item.producer_task and not item.producer_task.done():
                    item.producer_task.cancel()
                if item.done_future is not None and not item.done_future.done():
                    item.done_future.set_exception(
                        HTTPException(status_code=409, detail="播报已被中止")
                    )
                raise
            except Exception as exc:
                if item.done_future is not None and not item.done_future.done():
                    item.done_future.set_exception(exc)
                elif not isinstance(exc, HTTPException):
                    logger.exception("TTS worker failed")
            finally:
                self._tts_queue.task_done()

    async def _on_caller_vad_utterance(self, pcm_bytes: bytes) -> None:
        if not self.config.caller_asr_enabled:
            return
        try:
            text = await self.asr.transcribe(pcm_bytes, self.config)
            if text:
                await self._append_message("caller", text)
        except Exception as exc:
            logger.warning("Caller ASR failed: %s", exc)
            await self.broadcast("error", {"message": f"来电识别失败: {exc}"})

    async def _process_my_utterance(self, pcm_bytes: bytes) -> None:
        if self.bypass_active or len(pcm_bytes) < 1600:
            return
        await self._set_asr_status("transcribing", "正在识别语音...")
        t0 = time.monotonic()
        try:
            text, detected_lang = await self.asr.transcribe_with_meta(pcm_bytes, self.config)
            self.last_asr_ms = int((time.monotonic() - t0) * 1000)
            self.last_detected_lang = detected_lang
            if not text:
                await self._set_asr_status("idle", "未检测到有效语音")
                return
            await self.broadcast(
                "draft_text",
                {
                    "text": text,
                    "language": detected_lang,
                    "asr_ms": self.last_asr_ms,
                    "auto_send": self.config.auto_send_after_asr,
                },
            )
            if self.config.auto_send_after_asr and not self.bypass_active:
                use_preview = (
                    self.config.preview_before_send and self.config.preview_delay_sec > 0
                )
                if use_preview:
                    await self.speak_text(text, language=detected_lang)
                else:
                    await self.enqueue_tts(text, language=detected_lang)
            await self._set_asr_status("idle", "")
        except Exception as exc:
            logger.exception("ASR failed")
            await self._set_asr_status("error", str(exc))
            await self.broadcast("error", {"message": f"语音识别失败: {exc}"})

    async def _append_message(self, role: str, text: str) -> dict[str, Any]:
        msg = {
            "id": uuid.uuid4().hex[:10],
            "role": role,
            "text": text,
            "timestamp": time.strftime("%H:%M:%S"),
        }
        self.messages.append(msg)
        if len(self.messages) > 200:
            self.messages = self.messages[-200:]
        await self.broadcast("message", {"data": msg})
        return msg

    async def cancel_pending_preview(self, reason: str = "cancelled") -> bool:
        """Cancel any waiting preview-before-send item and stop local preview audio."""
        pending = self._pending_preview
        if pending is None:
            return False
        self._pending_preview = None
        pending.cancel_event.set()
        await self.player.stop_preview()
        await self.broadcast("preview_cleared", {"id": pending.id, "reason": reason})
        return True

    async def send_pending_preview_now(self) -> bool:
        """Skip the remaining countdown and send the pending preview to phone immediately."""
        pending = self._pending_preview
        if pending is None:
            return False
        pending.send_now_event.set()
        return True

    async def _synthesize_preview_and_send(self, pending: PendingPreview) -> None:
        """Synthesize TTS in parallel with the 2s preview countdown, preview, then send."""
        t0 = time.monotonic()
        tts_task = asyncio.create_task(
            self.tts.synthesize(pending.text, self.config, language=pending.language)
        )
        cancel_task = asyncio.create_task(pending.cancel_event.wait())
        try:
            await asyncio.wait(
                {tts_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not cancel_task.done():
                cancel_task.cancel()

        if pending.cancel_event.is_set() or self.bypass_active or self._pending_preview is not pending:
            if not tts_task.done():
                tts_task.cancel()
            if self._pending_preview is pending:
                self._pending_preview = None
                await self.broadcast("preview_cleared", {"id": pending.id, "reason": "cancelled"})
            return

        try:
            pcm_bytes = await tts_task
        except asyncio.CancelledError:
            if self._pending_preview is pending:
                self._pending_preview = None
                await self.broadcast("preview_cleared", {"id": pending.id, "reason": "cancelled"})
            return
        except Exception as exc:
            logger.exception("TTS synthesis failed during preview")
            if self._pending_preview is pending:
                self._pending_preview = None
            await self.broadcast("preview_cleared", {"id": pending.id, "reason": "error"})
            await self._set_asr_status("error", str(exc))
            await self.broadcast("error", {"message": f"TTS 合成失败: {exc}"})
            return

        self.last_tts_ms = int((time.monotonic() - t0) * 1000)
        pending.pcm_bytes = pcm_bytes
        await self._set_asr_status("idle", "")
        await self.broadcast(
            "preview_audio_ready",
            {"id": pending.id, "tts_ms": self.last_tts_ms, "language": pending.language},
        )

        if self.bridge.available and not pending.send_now_event.is_set():
            self._spawn(
                self.player.play_preview_pcm(
                    pcm_bytes,
                    headphone_sink=self.config.headphone_sink,
                    volume=self.config.preview_volume,
                )
            )

        remaining = max(0.0, pending.send_at - time.monotonic())
        if remaining > 0 and not pending.send_now_event.is_set() and not pending.cancel_event.is_set():
            c_wait = asyncio.create_task(pending.cancel_event.wait())
            s_wait = asyncio.create_task(pending.send_now_event.wait())
            try:
                await asyncio.wait(
                    {c_wait, s_wait},
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for t in (c_wait, s_wait):
                    if not t.done():
                        t.cancel()

        if pending.cancel_event.is_set() or self.bypass_active:
            if self._pending_preview is pending:
                self._pending_preview = None
                await self.player.stop_preview()
                await self.broadcast(
                    "preview_cleared", {"id": pending.id, "reason": "cancelled"}
                )
            return

        if self._pending_preview is pending:
            self._pending_preview = None
        await self.broadcast("preview_cleared", {"id": pending.id, "reason": "sent"})
        await self._append_message("me", pending.text)
        if self.bridge.available:
            await self.player.play_pcm(
                pending.pcm_bytes,
                sidetone_enabled=False,
                sidetone_volume=0,
                headphone_sink=self.config.headphone_sink,
                phone_volume=self.config.phone_output_volume,
            )

    async def start_bypass(self) -> dict[str, Any]:
        """Temporarily switch phone mic to raw user mic and cancel pending TTS."""
        self.bypass_active = True
        self._drain_queues()
        await self.cancel_pending_preview(reason="cancelled")
        await self.player.stop()
        self.mic_capture.set_vad(enabled=False)
        bt_status = await self.bridge.set_bypass(True, mic_source=self.config.mic_source)
        await self.broadcast("bypass", {"active": True})
        await self.broadcast("bt_status", {"data": bt_status})
        return {"bypass_active": True, "bt_status": bt_status}

    async def stop_bypass(self) -> dict[str, Any]:
        """Restore VoiceChanger TTS sink routing and VAD capture."""
        self.bypass_active = False
        bt_status = await self.bridge.set_bypass(False)
        self.mic_capture.set_vad(
            enabled=self.config.capture_mode == "vad",
            threshold=self.config.vad_threshold,
            speech_prob=self.config.vad_speech_prob,
            silence_sec=self.config.vad_silence_sec,
            min_speech_sec=self.config.vad_min_speech_sec,
            chunk_soft_sec=self.config.vad_chunk_soft_sec,
            chunk_pause_sec=self.config.vad_chunk_pause_sec,
            chunk_hard_sec=self.config.vad_chunk_hard_sec,
        )
        await self.broadcast("bypass", {"active": False})
        await self.broadcast("bt_status", {"data": bt_status})
        return {"bypass_active": False, "bt_status": bt_status}

    async def toggle_bypass(self) -> dict[str, Any]:
        """Toggle persistent raw-voice passthrough (Voice Changer OFF/ON)."""
        if self.bypass_active:
            return await self.stop_bypass()
        return await self.start_bypass()

    async def _play_tts_item(self, item: QueuedTTSItem) -> dict[str, Any]:
        async with self._speak_lock:
            await self._set_asr_status("synthesizing", "正在流式合成并播报...")
            try:
                if self.bypass_active:
                    if item.producer_task and not item.producer_task.done():
                        item.producer_task.cancel()
                    await self._set_asr_status("idle", "")
                    raise HTTPException(
                        status_code=409,
                        detail="当前处于原声直通（已暂停变声）状态，恢复变声后再发送 TTS",
                    )

                msg = await self._append_message("me", item.text)

                async def _on_first_chunk() -> None:
                    self.last_tts_ms = int((time.monotonic() - item.t0) * 1000)
                    await self._set_asr_status("idle", "")

                if self.bridge.available:
                    async def _iter_prefetched() -> AsyncIterator[bytes]:
                        while True:
                            part = await item.chunk_queue.get()
                            if part is None:
                                break
                            if isinstance(part, Exception):
                                raise part
                            yield part

                    await self.player.play_pcm_stream(
                        _iter_prefetched(),
                        sidetone_enabled=self.config.sidetone_enabled,
                        sidetone_volume=self.config.sidetone_volume,
                        headphone_sink=self.config.headphone_sink,
                        on_first_chunk=_on_first_chunk,
                        interrupt=False,
                        phone_volume=self.config.phone_output_volume,
                    )
                    if self.asr_stage == "synthesizing":
                        await self._set_asr_status("idle", "")
                else:
                    await self.tts.synthesize(
                        item.text, self.config, language=item.language
                    )
                    await _on_first_chunk()
                return msg
            except HTTPException:
                await self._set_asr_status("idle", "")
                raise
            except Exception as exc:
                logger.exception("TTS speak failed")
                await self._set_asr_status("error", str(exc))
                await self.broadcast("error", {"message": f"TTS 播报失败: {exc}"})
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            finally:
                if item.producer_task and not item.producer_task.done():
                    item.producer_task.cancel()

    async def speak_text(
        self,
        text: str,
        immediate: bool = False,
        language: str | None = None,
    ) -> dict[str, Any]:
        cleaned = text.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="发送内容不能为空")
        if self.bypass_active:
            raise HTTPException(
                status_code=409,
                detail="当前处于按住取消变声（原声直通）状态，松开后再发送 TTS",
            )

        use_preview = (
            not immediate
            and self.config.preview_before_send
            and self.config.preview_delay_sec > 0
        )
        if use_preview:
            await self.cancel_pending_preview(reason="replaced")
            delay_sec = float(self.config.preview_delay_sec)
            pending = PendingPreview(
                id=uuid.uuid4().hex[:10],
                text=cleaned,
                language=language,
                pcm_bytes=b"",
                delay_sec=delay_sec,
                send_at=time.monotonic() + delay_sec,
            )
            self._pending_preview = pending
            await self._set_asr_status("synthesizing", "正在合成预览音频...")
            await self.broadcast(
                "preview_pending",
                {
                    "id": pending.id,
                    "text": cleaned,
                    "delay_sec": delay_sec,
                    "language": language,
                    "synthesizing": True,
                },
            )
            pending.task = self._spawn(self._synthesize_preview_and_send(pending))
            return {
                "ok": True,
                "queued": True,
                "preview_id": pending.id,
                "delay_sec": delay_sec,
                "text": cleaned,
                "language": language,
            }

        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        await self.enqueue_tts(cleaned, language=language, done_future=fut)
        msg = await fut
        return {"ok": True, "queued": False, "message": msg}

    async def play_test_tone(self) -> None:
        if not self.bridge.available:
            raise HTTPException(status_code=503, detail="PipeWire 服务不可用")
        pcm = generate_test_tone_pcm()
        await self.player.play_pcm(
            pcm,
            sidetone_enabled=self.config.sidetone_enabled,
            sidetone_volume=max(30, self.config.sidetone_volume),
            headphone_sink=self.config.headphone_sink,
        )

    async def get_snapshot(self) -> dict[str, Any]:
        devices = await self.bridge.list_devices()
        pending_info: dict[str, Any] | None = None
        if self._pending_preview is not None:
            pending_info = {
                "id": self._pending_preview.id,
                "text": self._pending_preview.text,
                "delay_sec": self._pending_preview.delay_sec,
                "remaining_sec": max(0.0, self._pending_preview.send_at - time.monotonic()),
            }
        return {
            "config": self.config.to_public_dict(),
            "devices": devices,
            "bt_status": self.bridge.get_status(),
            "edge_voices": EDGE_VOICES,
            "is_recording": self.mic_capture.is_manual_recording,
            "is_speaking": self.player.is_speaking,
            "bypass_active": self.bypass_active,
            "pending_preview": pending_info,
            "asr_status": {
                "stage": self.asr_stage,
                "detail": self.asr_detail,
                "last_asr_ms": self.last_asr_ms,
                "last_tts_ms": self.last_tts_ms,
                "last_detected_lang": self.last_detected_lang,
                "tts_queue_size": self._tts_queue.qsize(),
                "engine": self.asr.status(self.config),
            },
            "messages": list(self.messages),
        }

    async def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        prev = self.config
        new_cfg = apply_config_update(prev, updates)
        self.config = new_cfg
        save_config(new_cfg, self.config_path)

        self.player.set_volumes(
            phone_volume=new_cfg.phone_output_volume,
            sidetone_enabled=new_cfg.sidetone_enabled,
            sidetone_volume=new_cfg.sidetone_volume,
        )

        if (
            new_cfg.monitor_caller_audio != prev.monitor_caller_audio
            or new_cfg.headphone_sink != prev.headphone_sink
            or new_cfg.caller_volume != prev.caller_volume
        ):
            await self.bridge.update_monitor_loopback(
                enabled=new_cfg.monitor_caller_audio,
                headphone_sink=new_cfg.headphone_sink,
                volume=new_cfg.caller_volume,
            )

        if new_cfg.route_a2dp_media != prev.route_a2dp_media:
            status = await self.bridge.rebind_bluetooth_streams(
                include_a2dp=new_cfg.route_a2dp_media
            )
            await self._sync_caller_capture(status)
            await self.broadcast("bt_status", {"data": status})

        if new_cfg.mic_source != prev.mic_source and self.bridge.available:
            await self.mic_capture.set_device(new_cfg.mic_source)
            if self.bypass_active:
                await self.bridge.set_bypass(True, mic_source=new_cfg.mic_source)

        self.mic_capture.set_vad(
            enabled=(new_cfg.capture_mode == "vad" and not self.bypass_active),
            threshold=new_cfg.vad_threshold,
            speech_prob=new_cfg.vad_speech_prob,
            silence_sec=new_cfg.vad_silence_sec,
            min_speech_sec=new_cfg.vad_min_speech_sec,
            chunk_soft_sec=new_cfg.vad_chunk_soft_sec,
            chunk_pause_sec=new_cfg.vad_chunk_pause_sec,
            chunk_hard_sec=new_cfg.vad_chunk_hard_sec,
        )
        self.caller_capture.set_vad(
            enabled=new_cfg.caller_asr_enabled,
            threshold=new_cfg.vad_threshold,
            speech_prob=new_cfg.vad_speech_prob,
            silence_sec=new_cfg.vad_silence_sec,
            min_speech_sec=new_cfg.vad_min_speech_sec,
            chunk_soft_sec=0.0,
            chunk_hard_sec=0.0,
        )

        if (
            self.bridge.available
            and new_cfg.asr_provider in ("sensevoice", "qwen3_asr", "faster_whisper")
            and (
                new_cfg.asr_provider != prev.asr_provider
                or new_cfg.whisper_model != prev.whisper_model
                or new_cfg.whisper_language != prev.whisper_language
                or new_cfg.sensevoice_use_itn != prev.sensevoice_use_itn
            )
        ):
            self._spawn(self._preload_asr())

        public_cfg = new_cfg.to_public_dict()
        await self.broadcast("config", {"data": public_cfg})
        return public_cfg


def create_app(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    service: VoiceChangerService | None = None,
) -> FastAPI:
    """Create configured FastAPI application."""
    svc = service or VoiceChangerService(config_path=config_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await svc.startup()
        try:
            yield
        finally:
            await svc.shutdown()

    fastapi_app = FastAPI(title="VoiceChanger2", lifespan=lifespan)
    fastapi_app.state.service = svc

    @fastapi_app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "pipewire_available": svc.bridge.available,
            "bt_status": svc.bridge.get_status(),
        }

    @fastapi_app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return await svc.get_snapshot()

    @fastapi_app.post("/api/config")
    async def post_config(payload: dict[str, Any]) -> dict[str, Any]:
        return {"config": await svc.update_config(payload)}

    @fastapi_app.get("/api/devices")
    async def get_devices() -> dict[str, Any]:
        devices = await svc.bridge.list_devices()
        bt_status = await svc.bridge.rebind_bluetooth_streams()
        return {"devices": devices, "bt_status": bt_status}

    @fastapi_app.post("/api/bt/rebind")
    async def rebind_bt() -> dict[str, Any]:
        bt_status = await svc.bridge.rebind_bluetooth_streams()
        await svc._sync_caller_capture(bt_status)
        await svc.broadcast("bt_status", {"data": bt_status})
        return {"bt_status": bt_status}

    @fastapi_app.post("/api/record/start")
    async def start_record() -> dict[str, Any]:
        if not svc.bridge.available:
            raise HTTPException(status_code=503, detail="PipeWire 录音服务不可用")
        svc.mic_capture.start_manual_recording()
        await svc.broadcast("recording", {"is_recording": True})
        return {"is_recording": True}

    @fastapi_app.post("/api/record/stop")
    async def stop_record() -> dict[str, Any]:
        pcm = svc.mic_capture.stop_manual_recording()
        await svc.broadcast("recording", {"is_recording": False})
        if len(pcm) >= 1600:
            svc._ensure_workers()
            await svc._asr_queue.put(pcm)
        return {"is_recording": False, "captured_bytes": len(pcm)}

    @fastapi_app.post("/api/speak")
    async def speak(req: SpeakRequest) -> dict[str, Any]:
        return await svc.speak_text(req.text, immediate=req.immediate, language=req.language)

    @fastapi_app.post("/api/stop-speaking")
    async def stop_speaking() -> dict[str, Any]:
        svc._drain_queues()
        await svc.cancel_pending_preview(reason="cancelled")
        await svc.player.stop()
        return {"ok": True}

    @fastapi_app.post("/api/bypass/start")
    async def start_bypass() -> dict[str, Any]:
        return await svc.start_bypass()

    @fastapi_app.post("/api/bypass/stop")
    async def stop_bypass() -> dict[str, Any]:
        return await svc.stop_bypass()

    @fastapi_app.post("/api/bypass/toggle")
    async def toggle_bypass() -> dict[str, Any]:
        return await svc.toggle_bypass()

    @fastapi_app.post("/api/preview/cancel")
    async def cancel_preview() -> dict[str, Any]:
        cancelled = await svc.cancel_pending_preview(reason="cancelled")
        return {"ok": True, "cancelled": cancelled}

    @fastapi_app.post("/api/preview/send-now")
    async def send_preview_now() -> dict[str, Any]:
        triggered = await svc.send_pending_preview_now()
        return {"ok": True, "triggered": triggered}

    @fastapi_app.post("/api/test-tone")
    async def test_tone() -> dict[str, Any]:
        svc._spawn(svc.play_test_tone())
        return {"ok": True}

    @fastapi_app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        svc.ws_clients.add(ws)
        try:
            snapshot = await svc.get_snapshot()
            await ws.send_json({"type": "state", "data": snapshot})
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.debug("WebSocket connection closed", exc_info=True)
        finally:
            svc.ws_clients.discard(ws)

    if FRONTEND_DIR.is_dir():
        fastapi_app.mount(
            "/",
            StaticFiles(directory=str(FRONTEND_DIR), html=True),
            name="frontend",
        )

    return fastapi_app


app = create_app()
