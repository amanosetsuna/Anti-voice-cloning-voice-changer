"""Automatic Speech Recognition (ASR) manager: SenseVoice-Small (CTC), Faster-Whisper, and OpenAI APIs."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

import httpx
import numpy as np

from backend.audio.capture import SAMPLE_RATE
from backend.audio.decoder import pcm16_to_wav_bytes
from backend.config import AppConfig

logger = logging.getLogger(__name__)

_NO_SPACE_LANGS = {"zh", "ja", "yue"}
_SENSEVOICE_SUPPORTED_LANGS = {"zh", "en", "ja", "ko", "yue"}

SENSEVOICE_MODEL_DIR = (
    Path(__file__).resolve().parent.parent.parent / "models" / "sensevoice-small-int8"
)
SENSEVOICE_BASE_URLS = [
    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main",
    "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main",
]
QWEN3_ASR_MODEL_DIR = (
    Path(__file__).resolve().parent.parent.parent / "models" / "qwen3-asr-0.6b-int8"
)
QWEN3_ASR_ARCHIVE_URLS = [
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
    "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
]


def resolve_sensevoice_language(language_cfg: str) -> str:
    """Map UI language configuration to SenseVoice's supported language code."""
    norm = (language_cfg or "").strip().lower().replace("_", "-")
    if norm in ("", "auto"):
        return "auto"
    if norm in ("zh", "zh-cn", "zh-tw"):
        return "zh"
    if norm in ("yue", "zh-hk"):
        return "yue"
    base = norm.split("-")[0]
    if base in _SENSEVOICE_SUPPORTED_LANGS:
        return base
    return "auto"


_NON_SPEECH_EVENTS = {
    "nospeech",
    "bgm",
    "breath",
    "cough",
    "sneeze",
    "applause",
    "laughter",
    "crying",
}

_CJK_CHAR_CLASS = r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\u3000-\u303f\uff01-\uff60]"
_CJK_INTER_SPACE_RE = re.compile(rf"(?<={_CJK_CHAR_CLASS})\s+(?={_CJK_CHAR_CLASS})")


def clean_cjk_spaces(text: str) -> str:
    """Collapse spurious ASCII spaces between Japanese/Chinese characters while keeping English spaces."""
    return _CJK_INTER_SPACE_RE.sub("", (text or "").strip())


def _normalize_asr_audio(audio_f32: np.ndarray) -> np.ndarray:
    """Gently boost quiet microphone utterances (e.g. -20dB USB mics) without amplifying silence."""
    if audio_f32.size == 0:
        return audio_f32
    peak = float(np.max(np.abs(audio_f32)))
    if 0.008 < peak < 0.35:
        gain = min(8.0, 0.5 / peak)
        return np.clip(audio_f32 * gain, -1.0, 1.0).astype(np.float32)
    return audio_f32


def _pad_trailing_ctc_silence(audio_f32: np.ndarray) -> np.ndarray:
    """Append 160ms of trailing silence when utterance ends loudly so tail syllables aren't truncated."""
    if audio_f32.size >= 1600:
        tail = audio_f32[-1600:]
        tail_rms = float(np.sqrt(np.mean(tail * tail)))
        if tail_rms > 0.01:
            return np.concatenate([audio_f32, np.zeros(2560, dtype=np.float32)])
    return audio_f32


def clean_sensevoice_output(
    raw_text: str,
    raw_lang: str | None = None,
    raw_event: str | None = None,
) -> tuple[str, str | None]:
    """Strip SenseVoice `<|...|>` tokens, reject non-speech events, normalize language."""
    if raw_event:
        norm_event = re.sub(r"[<|>]", "", raw_event).strip().lower()
        if norm_event in _NON_SPEECH_EVENTS:
            return ("", None)

    detected: str | None = None
    if raw_lang:
        cleaned_lang = re.sub(r"[<|>]", "", raw_lang).strip().lower()
        if cleaned_lang:
            detected = cleaned_lang

    if raw_text:
        for tag in re.findall(r"<\|([^|]+)\|>", raw_text):
            low = tag.strip().lower()
            if low in _NON_SPEECH_EVENTS:
                return ("", None)
            if not detected and low in _SENSEVOICE_SUPPORTED_LANGS:
                detected = low

    text = clean_cjk_spaces(re.sub(r"<\|[^|]+\|>", "", raw_text or ""))
    return (text, detected)


def ensure_sensevoice_model(model_dir: Path = SENSEVOICE_MODEL_DIR) -> tuple[Path, Path]:
    """Ensure SenseVoice-Small int8 ONNX model and tokens.txt exist locally."""
    model_path = model_dir / "model.int8.onnx"
    tokens_path = model_dir / "tokens.txt"

    if (
        model_path.is_file()
        and model_path.stat().st_size > 1_000_000
        and tokens_path.is_file()
        and tokens_path.stat().st_size > 100
    ):
        return (model_path, tokens_path)


def _locate_qwen3_files(model_dir: Path) -> tuple[Path, Path, Path, Path] | None:
    candidates = [model_dir]
    if model_dir.is_dir():
        candidates.extend(p for p in model_dir.iterdir() if p.is_dir())
    for base in candidates:
        conv = base / "conv_frontend.onnx"
        enc = base / "encoder.int8.onnx"
        dec = base / "decoder.int8.onnx"
        tok = base / "tokenizer"
        if (
            conv.is_file()
            and conv.stat().st_size > 100_000
            and enc.is_file()
            and enc.stat().st_size > 1_000_000
            and dec.is_file()
            and dec.stat().st_size > 1_000_000
            and tok.is_dir()
            and any(tok.iterdir())
        ):
            return (conv, enc, dec, tok)
    return None


def ensure_qwen3_asr_model(
    model_dir: Path = QWEN3_ASR_MODEL_DIR,
) -> tuple[Path, Path, Path, Path]:
    """Ensure Qwen3-ASR-0.6B int8 ONNX files & tokenizer exist locally."""
    found = _locate_qwen3_files(model_dir)
    if found is not None:
        return found

    model_dir.mkdir(parents=True, exist_ok=True)
    archive_part = model_dir / "qwen3-asr.tar.bz2.part"
    archive_path = model_dir / "qwen3-asr.tar.bz2"

    last_err: Exception | None = None
    downloaded = False
    with httpx.Client(follow_redirects=True, timeout=300.0) as client:
        for url in QWEN3_ASR_ARCHIVE_URLS:
            try:
                logger.info("Downloading Qwen3-ASR-0.6B-int8 from %s", url)
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with archive_part.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                            if chunk:
                                fh.write(chunk)
                if archive_part.stat().st_size < 50_000_000:
                    raise RuntimeError("Downloaded Qwen3-ASR archive looks incomplete")
                archive_part.replace(archive_path)
                downloaded = True
                break
            except Exception as exc:
                last_err = exc
                archive_part.unlink(missing_ok=True)
                logger.warning("Failed downloading Qwen3-ASR from %s: %s", url, exc)

    if not downloaded:
        raise RuntimeError(f"Qwen3-ASR 模型下载失败，请检查网络: {last_err}")

    try:
        resolved_root = model_dir.resolve()
        with tarfile.open(archive_path, "r:bz2") as tf:
            for member in tf.getmembers():
                if not member.name or member.issym() or member.islnk():
                    continue
                parts = PurePosixPath(member.name).parts
                if len(parts) <= 1 or ".." in parts:
                    continue
                rel_path = Path(*parts[1:])
                dest = (resolved_root / rel_path).resolve()
                if not str(dest).startswith(str(resolved_root)):
                    continue
                if member.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        with src_f, dest.open("wb") as dst_f:
                            dst_f.write(src_f.read())
    finally:
        archive_path.unlink(missing_ok=True)

    found = _locate_qwen3_files(model_dir)
    if found is None:
        raise RuntimeError("Qwen3-ASR 模型解压后缺少必要文件")
    return found

    model_dir.mkdir(parents=True, exist_ok=True)
    files_to_fetch = [
        ("tokens.txt", tokens_path, 100),
        ("model.int8.onnx", model_path, 1_000_000),
    ]

    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        for filename, dest, min_bytes in files_to_fetch:
            if dest.is_file() and dest.stat().st_size > min_bytes:
                continue
            last_err: Exception | None = None
            downloaded = False
            for base_url in SENSEVOICE_BASE_URLS:
                url = f"{base_url}/{filename}"
                part = dest.with_suffix(dest.suffix + ".part")
                try:
                    logger.info("Downloading SenseVoice %s from %s", filename, url)
                    with client.stream("GET", url) as resp:
                        resp.raise_for_status()
                        with part.open("wb") as fh:
                            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                                if chunk:
                                    fh.write(chunk)
                    if part.stat().st_size <= min_bytes:
                        raise RuntimeError(f"Downloaded {filename} looks incomplete")
                    part.replace(dest)
                    downloaded = True
                    break
                except Exception as exc:
                    last_err = exc
                    if part.exists():
                        part.unlink(missing_ok=True)
                    logger.warning("Failed downloading %s from %s: %s", filename, url, exc)
            if not downloaded:
                raise RuntimeError(
                    f"SenseVoice 模型文件 {filename} 下载失败，请检查网络或代理: {last_err}"
                )

    return (model_path, tokens_path)


def _locate_qwen3_files(model_dir: Path) -> tuple[Path, Path, Path, Path] | None:
    candidates = [model_dir]
    if model_dir.is_dir():
        candidates.extend(p for p in model_dir.iterdir() if p.is_dir())
    for base in candidates:
        conv = base / "conv_frontend.onnx"
        enc = base / "encoder.int8.onnx"
        dec = base / "decoder.int8.onnx"
        tok = base / "tokenizer"
        if (
            conv.is_file()
            and conv.stat().st_size > 100_000
            and enc.is_file()
            and enc.stat().st_size > 1_000_000
            and dec.is_file()
            and dec.stat().st_size > 1_000_000
            and tok.is_dir()
            and any(tok.iterdir())
        ):
            return (conv, enc, dec, tok)
    return None


def ensure_qwen3_asr_model(
    model_dir: Path = QWEN3_ASR_MODEL_DIR,
) -> tuple[Path, Path, Path, Path]:
    """Ensure Qwen3-ASR-0.6B int8 ONNX files & tokenizer exist locally."""
    found = _locate_qwen3_files(model_dir)
    if found is not None:
        return found

    model_dir.mkdir(parents=True, exist_ok=True)
    archive_part = model_dir / "qwen3-asr.tar.bz2.part"
    archive_path = model_dir / "qwen3-asr.tar.bz2"

    last_err: Exception | None = None
    downloaded = False
    with httpx.Client(follow_redirects=True, timeout=300.0) as client:
        for url in QWEN3_ASR_ARCHIVE_URLS:
            try:
                logger.info("Downloading Qwen3-ASR-0.6B-int8 from %s", url)
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with archive_part.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                            if chunk:
                                fh.write(chunk)
                if archive_part.stat().st_size < 50_000_000:
                    raise RuntimeError("Downloaded Qwen3-ASR archive looks incomplete")
                archive_part.replace(archive_path)
                downloaded = True
                break
            except Exception as exc:
                last_err = exc
                archive_part.unlink(missing_ok=True)
                logger.warning("Failed downloading Qwen3-ASR from %s: %s", url, exc)

    if not downloaded:
        raise RuntimeError(f"Qwen3-ASR 模型下载失败，请检查网络: {last_err}")

    try:
        resolved_root = model_dir.resolve()
        with tarfile.open(archive_path, "r:bz2") as tf:
            for member in tf.getmembers():
                if not member.name or member.issym() or member.islnk():
                    continue
                parts = PurePosixPath(member.name).parts
                if len(parts) <= 1 or ".." in parts:
                    continue
                rel_path = Path(*parts[1:])
                dest = (resolved_root / rel_path).resolve()
                if not str(dest).startswith(str(resolved_root)):
                    continue
                if member.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        with src_f, dest.open("wb") as dst_f:
                            dst_f.write(src_f.read())
    finally:
        archive_path.unlink(missing_ok=True)

    found = _locate_qwen3_files(model_dir)
    if found is None:
        raise RuntimeError("Qwen3-ASR 模型解压后缺少必要文件")
    return found


def resolve_whisper_params(language_cfg: str) -> tuple[str | None, str | None]:
    """Return `(whisper_language, initial_prompt)` without forcing Simplified Chinese on auto."""
    norm = (language_cfg or "").strip().lower()
    if norm in ("", "auto"):
        return (None, None)
    if norm in ("zh", "zh-cn", "zh_cn"):
        return ("zh", "以下是简体中文通话内容。")
    if norm in ("zh-tw", "zh_tw", "zh-hk", "zh_hk"):
        return ("zh", "以下是繁體中文通話內容。")
    if norm == "yue":
        return ("yue", None)
    return (norm.split("-")[0], None)


class ASRManager:
    """Lazy/preloading ASR dispatcher with SenseVoice-Small, Qwen3-ASR, and Faster-Whisper caching."""

    def __init__(self) -> None:
        self._sv_cache: dict[tuple[str, bool], Any] = {}
        self._qwen3_recognizer: Any = None
        self._model_cache: dict[tuple[str, str], Any] = {}
        self._model_lock = asyncio.Lock()
        self.active_device: str = "cpu"
        self.loading: bool = False

    def status(self, cfg: AppConfig) -> dict[str, Any]:
        if cfg.asr_provider == "sensevoice":
            model_name = "sensevoice-small-int8"
            loaded = len(self._sv_cache) > 0
        elif cfg.asr_provider == "qwen3_asr":
            model_name = "qwen3-asr-0.6b-int8"
            loaded = self._qwen3_recognizer is not None
        elif cfg.asr_provider == "faster_whisper":
            model_name = cfg.whisper_model
            loaded = any(k[0] == cfg.whisper_model for k in self._model_cache)
        else:
            model_name = cfg.asr_api_model
            loaded = True

        return {
            "provider": cfg.asr_provider,
            "model": model_name,
            "loaded": loaded,
            "loading": self.loading,
            "active_device": self.active_device,
        }

    async def preload(self, cfg: AppConfig) -> None:
        """Warm up local ASR recognizer/model in background to eliminate cold-start delay."""
        if cfg.asr_provider == "sensevoice":
            sv_lang = resolve_sensevoice_language(cfg.whisper_language)
            await self._get_sensevoice_recognizer(sv_lang, cfg.sensevoice_use_itn)
        elif cfg.asr_provider == "qwen3_asr":
            await self._get_qwen3_recognizer()
        elif cfg.asr_provider == "faster_whisper":
            await self._get_whisper_model(cfg.whisper_model, cfg.whisper_device)

    async def transcribe(self, pcm16_bytes: bytes, cfg: AppConfig) -> str:
        """Transcribe 16kHz mono s16le PCM bytes into text."""
        text, _ = await self.transcribe_with_meta(pcm16_bytes, cfg)
        return text

    async def transcribe_with_meta(
        self, pcm16_bytes: bytes, cfg: AppConfig
    ) -> tuple[str, str | None]:
        """Transcribe PCM bytes and return `(text, detected_language)`."""
        if len(pcm16_bytes) < 1600:
            return ("", None)
        if cfg.asr_provider == "openai_compatible":
            return await self._transcribe_openai_api(pcm16_bytes, cfg)
        if cfg.asr_provider == "qwen3_asr":
            return await self._transcribe_qwen3_asr(pcm16_bytes, cfg)
        if cfg.asr_provider == "sensevoice":
            return await self._transcribe_sensevoice(pcm16_bytes, cfg)
        return await self._transcribe_faster_whisper(pcm16_bytes, cfg)

    async def _get_sensevoice_recognizer(self, sv_lang: str, use_itn: bool) -> Any:
        key = (sv_lang, use_itn)
        if key in self._sv_cache:
            return self._sv_cache[key]

        async with self._model_lock:
            if key in self._sv_cache:
                return self._sv_cache[key]

            self.loading = True
            try:
                recognizer = await asyncio.to_thread(
                    self._load_sensevoice_sync, sv_lang, use_itn
                )
                self.active_device = "cpu"
                self._sv_cache[key] = recognizer
                return recognizer
            finally:
                self.loading = False

    @staticmethod
    def _load_sensevoice_sync(sv_lang: str, use_itn: bool) -> Any:
        import sherpa_onnx

        model_path, tokens_path = ensure_sensevoice_model()
        num_threads = min(4, os.cpu_count() or 4)
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            num_threads=num_threads,
            use_itn=use_itn,
            language=sv_lang,
            provider="cpu",
        )

    @staticmethod
    def _run_sensevoice_sync(
        recognizer: Any,
        audio_f32: np.ndarray,
        configured_lang: str,
    ) -> tuple[str, str | None]:
        padded = _pad_trailing_ctc_silence(_normalize_asr_audio(audio_f32))
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, padded)
        recognizer.decode_stream(stream)
        res = stream.result
        raw_text = getattr(res, "text", "") or ""
        raw_lang = getattr(res, "lang", None)
        raw_event = getattr(res, "event", None)
        text, detected_lang = clean_sensevoice_output(raw_text, raw_lang, raw_event)

        norm_cfg = (configured_lang or "").strip().lower()
        if norm_cfg in ("zh-tw", "zh_tw"):
            effective_lang = "zh-TW"
        elif norm_cfg in ("zh-hk", "zh_hk", "yue"):
            effective_lang = "yue"
        else:
            effective_lang = detected_lang
        return (text, effective_lang)

    async def _get_qwen3_recognizer(self) -> Any:
        if self._qwen3_recognizer is not None:
            return self._qwen3_recognizer

        async with self._model_lock:
            if self._qwen3_recognizer is not None:
                return self._qwen3_recognizer

            self.loading = True
            try:
                recognizer = await asyncio.to_thread(self._load_qwen3_sync)
                self.active_device = "cpu"
                self._qwen3_recognizer = recognizer
                return recognizer
            finally:
                self.loading = False

    @staticmethod
    def _load_qwen3_sync() -> Any:
        import sherpa_onnx

        conv, enc, dec, tok = ensure_qwen3_asr_model()
        num_threads = min(4, os.cpu_count() or 4)
        return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(conv),
            encoder=str(enc),
            decoder=str(dec),
            tokenizer=str(tok),
            num_threads=num_threads,
            provider="cpu",
            max_new_tokens=128,
        )

    @staticmethod
    def _run_qwen3_sync(
        recognizer: Any,
        audio_f32: np.ndarray,
        configured_lang: str,
    ) -> tuple[str, str | None]:
        padded = _pad_trailing_ctc_silence(_normalize_asr_audio(audio_f32))
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, padded)
        recognizer.decode_stream(stream)
        res = stream.result
        raw_text = getattr(res, "text", "") or ""
        raw_lang = getattr(res, "lang", None)
        text, detected_lang = clean_sensevoice_output(raw_text, raw_lang, None)

        norm_cfg = (configured_lang or "").strip().lower()
        if norm_cfg in ("zh-tw", "zh_tw"):
            effective_lang = "zh-TW"
        elif norm_cfg in ("zh-hk", "zh_hk", "yue"):
            effective_lang = "yue"
        elif norm_cfg and norm_cfg != "auto":
            effective_lang = norm_cfg.split("-")[0]
        else:
            effective_lang = detected_lang
        return (text, effective_lang)

    async def _transcribe_qwen3_asr(
        self, pcm16_bytes: bytes, cfg: AppConfig
    ) -> tuple[str, str | None]:
        recognizer = await self._get_qwen3_recognizer()
        usable = (len(pcm16_bytes) // 2) * 2
        audio_f32 = (
            np.frombuffer(pcm16_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        )
        return await asyncio.to_thread(
            self._run_qwen3_sync,
            recognizer,
            audio_f32,
            cfg.whisper_language,
        )

    async def _transcribe_sensevoice(
        self, pcm16_bytes: bytes, cfg: AppConfig
    ) -> tuple[str, str | None]:
        sv_lang = resolve_sensevoice_language(cfg.whisper_language)
        recognizer = await self._get_sensevoice_recognizer(sv_lang, cfg.sensevoice_use_itn)
        usable = (len(pcm16_bytes) // 2) * 2
        audio_f32 = (
            np.frombuffer(pcm16_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        )
        return await asyncio.to_thread(
            self._run_sensevoice_sync,
            recognizer,
            audio_f32,
            cfg.whisper_language,
        )

    async def _get_whisper_model(self, model_name: str, preferred_device: str) -> Any:
        key = (model_name, preferred_device)
        if key in self._model_cache:
            return self._model_cache[key]

        async with self._model_lock:
            if key in self._model_cache:
                return self._model_cache[key]

            self.loading = True
            try:
                model, resolved_device = await asyncio.to_thread(
                    self._load_whisper_sync, model_name, preferred_device
                )
                self.active_device = resolved_device
                self._model_cache[key] = model
                self._model_cache[(model_name, resolved_device)] = model
                return model
            finally:
                self.loading = False

    @staticmethod
    def _load_whisper_sync(model_name: str, preferred_device: str) -> tuple[Any, str]:
        from faster_whisper import WhisperModel

        cpu_threads = min(8, os.cpu_count() or 4)
        if preferred_device in ("cuda", "auto"):
            try:
                model = WhisperModel(
                    model_name,
                    device=preferred_device,
                    compute_type="int8",
                    cpu_threads=cpu_threads,
                )
                return model, preferred_device
            except Exception as exc:
                logger.warning(
                    "Faster-Whisper device=%s unavailable (%s); falling back to CPU int8",
                    preferred_device,
                    exc,
                )

        model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
        )
        return model, "cpu"

    @staticmethod
    def _run_whisper_sync(
        model: Any,
        audio_f32: np.ndarray,
        whisper_lang: str | None,
        prompt: str | None,
        configured_lang: str,
    ) -> tuple[str, str | None]:
        normalized = _normalize_asr_audio(audio_f32)
        segments, info = model.transcribe(
            normalized,
            language=whisper_lang,
            beam_size=1,
            best_of=1,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt=prompt,
        )
        detected_lang = getattr(info, "language", None) or whisper_lang
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        base_lang = (detected_lang or "").lower().split("-")[0]
        sep = "" if base_lang in _NO_SPACE_LANGS else " "
        text = sep.join(parts).strip()

        norm_cfg = (configured_lang or "").strip().lower()
        if norm_cfg in ("zh-tw", "zh_tw"):
            effective_lang = "zh-TW"
        elif norm_cfg in ("zh-hk", "zh_hk", "yue"):
            effective_lang = "yue"
        else:
            effective_lang = detected_lang
        return (text, effective_lang)

    async def _transcribe_faster_whisper(
        self, pcm16_bytes: bytes, cfg: AppConfig
    ) -> tuple[str, str | None]:
        model = await self._get_whisper_model(cfg.whisper_model, cfg.whisper_device)
        usable = (len(pcm16_bytes) // 2) * 2
        audio_f32 = (
            np.frombuffer(pcm16_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        )
        whisper_lang, prompt = resolve_whisper_params(cfg.whisper_language)

        try:
            return await asyncio.to_thread(
                self._run_whisper_sync,
                model,
                audio_f32,
                whisper_lang,
                prompt,
                cfg.whisper_language,
            )
        except Exception as exc:
            if self.active_device != "cpu":
                logger.warning(
                    "Whisper inference failed on %s (%s); retrying on CPU int8",
                    self.active_device,
                    exc,
                )
                self._model_cache.pop((cfg.whisper_model, cfg.whisper_device), None)
                cpu_model = await self._get_whisper_model(cfg.whisper_model, "cpu")
                return await asyncio.to_thread(
                    self._run_whisper_sync,
                    cpu_model,
                    audio_f32,
                    whisper_lang,
                    prompt,
                    cfg.whisper_language,
                )
            raise

    async def _transcribe_openai_api(
        self, pcm16_bytes: bytes, cfg: AppConfig
    ) -> tuple[str, str | None]:
        if not cfg.asr_api_key:
            raise ValueError("请先在设置中填写在线 ASR API Key")

        wav_bytes = pcm16_to_wav_bytes(pcm16_bytes, sample_rate=SAMPLE_RATE)
        base_url = cfg.asr_api_base_url.rstrip("/")
        url = f"{base_url}/audio/transcriptions"
        data: dict[str, str] = {"model": cfg.asr_api_model}
        whisper_lang, _ = resolve_whisper_params(cfg.whisper_language)
        if whisper_lang:
            data["language"] = whisper_lang

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {cfg.asr_api_key}"},
                data=data,
                files={"file": ("speech.wav", wav_bytes, "audio/wav")},
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"ASR API 请求失败 ({resp.status_code}): {resp.text[:240]}"
                )
            payload = resp.json()
            text = str(payload.get("text", "")).strip()
            detected = payload.get("language") or cfg.whisper_language.strip() or None
            return (text, detected)
