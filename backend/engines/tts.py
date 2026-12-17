"""Text-to-Speech (TTS) manager: streaming multilingual Edge-TTS and OpenAI-compatible APIs."""

from __future__ import annotations

import re
from typing import AsyncIterator

import edge_tts
import httpx

from backend.audio.capture import SAMPLE_RATE
from backend.audio.decoder import StreamingMp3Decoder, decode_audio_to_pcm16
from backend.config import AppConfig

EDGE_VOICES: list[dict[str, str]] = [
    # Multilingual V2（跨中/日/英/韩统一音色，自然拟真）
    {
        "id": "en-US-AvaMultilingualNeural",
        "label": "Ava 多语种 V2 (女声 · 拟真推荐 · 中/日/英/韩统一音色)",
    },
    {
        "id": "en-US-AndrewMultilingualNeural",
        "label": "Andrew 多语种 V2 (男声 · 拟真推荐 · 中/日/英/韩统一音色)",
    },
    {
        "id": "en-US-EmmaMultilingualNeural",
        "label": "Emma 多语种 V2 (女声 · 温和清晰 · 跨语种统一)",
    },
    {
        "id": "en-US-BrianMultilingualNeural",
        "label": "Brian 多语种 V2 (男声 · 沉稳自然 · 跨语种统一)",
    },
    {
        "id": "ko-KR-HyunsuMultilingualNeural",
        "label": "Hyunsu 多语种 V2 (男声 · 亚洲声线 · 跨语种统一)",
    },
    {
        "id": "en-AU-WilliamMultilingualNeural",
        "label": "William 多语种 V2 (男声 · 柔和 · 跨语种统一)",
    },
    # 普通话
    {"id": "zh-CN-XiaoxiaoNeural", "label": "晓晓 (女声 · 普通话)"},
    {"id": "zh-CN-YunxiNeural", "label": "云希 (男声 · 普通话)"},
    {"id": "zh-CN-YunjianNeural", "label": "云健 (男声 · 沉稳播音 · 普通话)"},
    {"id": "zh-CN-XiaoyiNeural", "label": "晓伊 (女声 · 活泼 · 普通话)"},
    {"id": "zh-CN-YunyangNeural", "label": "云扬 (男声 · 客服 · 普通话)"},
    # 繁体中文 & 粤语
    {"id": "zh-TW-HsiaoChenNeural", "label": "曉臻 (女声 · 繁體國語)"},
    {"id": "zh-TW-YunJheNeural", "label": "雲哲 (男聲 · 繁體國語)"},
    {"id": "zh-HK-HiuGaaiNeural", "label": "曉佳 (女聲 · 粵語)"},
    {"id": "zh-HK-WanLungNeural", "label": "雲龍 (男聲 · 粵語)"},
    # 日语 / 韩语 / 英语 / 欧洲语言
    {"id": "ja-JP-NanamiNeural", "label": "Nanami (女声 · 日语)"},
    {"id": "ja-JP-KeitaNeural", "label": "Keita (男声 · 日语)"},
    {"id": "ko-KR-SunHiNeural", "label": "SunHi (女声 · 韩语)"},
    {"id": "ko-KR-InJoonNeural", "label": "InJoon (男声 · 韩语)"},
    {"id": "en-US-JennyNeural", "label": "Jenny (女声 · 美式英语)"},
    {"id": "en-US-GuyNeural", "label": "Guy (男声 · 美式英语)"},
    {"id": "fr-FR-DeniseNeural", "label": "Denise (女声 · 法语)"},
    {"id": "de-DE-KatjaNeural", "label": "Katja (女声 · 德语)"},
    {"id": "es-ES-ElviraNeural", "label": "Elvira (女声 · 西班牙语)"},
]

AUTO_LANG_VOICE_MAP: dict[str, str] = {
    "zh": "zh-CN-XiaoxiaoNeural",
    "zh-tw": "zh-TW-HsiaoChenNeural",
    "yue": "zh-HK-HiuGaaiNeural",
    "en": "en-US-AvaMultilingualNeural",
    "ja": "ja-JP-NanamiNeural",
    "ko": "ko-KR-SunHiNeural",
    "fr": "fr-FR-DeniseNeural",
    "de": "de-DE-KatjaNeural",
    "es": "es-ES-ElviraNeural",
}

_JA_TTS_READING_OVERRIDES: dict[str, str] = {
    "愛子": "あいこ",
}


def apply_tts_pronunciation_rules(
    text: str,
    custom_rules: str = "",
    detected_lang: str | None = None,
    explicit_language: str = "",
) -> str:
    """Apply user custom pronunciation rules and Japanese kanji reading fixes before TTS."""
    result = text
    pairs: list[tuple[str, str]] = []
    for raw_line in (custom_rules or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        sep = "=>" if "=>" in line else ("=" if "=" in line else "")
        if not sep:
            continue
        src, dst = line.split(sep, 1)
        src_s = src.strip()
        dst_s = dst.strip()
        if src_s and dst_s:
            pairs.append((src_s, dst_s))

    for src_s, dst_s in sorted(pairs, key=lambda item: len(item[0]), reverse=True):
        result = result.replace(src_s, dst_s)

    effective = (
        _normalize_lang(detected_lang)
        or _normalize_lang(explicit_language)
        or detect_text_language(result)
    )
    if effective == "ja" or _normalize_lang(explicit_language) == "ja":
        for word, reading in _JA_TTS_READING_OVERRIDES.items():
            if word in result:
                result = result.replace(word, reading)
    return result


def detect_text_language(text: str) -> str | None:
    """Lightweight Unicode script heuristic to infer text language when ASR lang is absent."""
    if re.search(r"[\u3040-\u309f\u30a0-\u30ff]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7af\u1100-\u11ff]", text):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    if re.search(r"[A-Za-z]", text):
        return "en"
    return None


def _normalize_lang(lang: str | None) -> str | None:
    if not lang:
        return None
    norm = lang.strip().lower().replace("_", "-")
    if not norm:
        return None
    if norm in ("zh-tw", "zh-hant"):
        return "zh-tw"
    if norm in ("zh-hk", "yue"):
        return "yue"
    return norm.split("-")[0]


def resolve_edge_voice(
    configured_voice: str,
    detected_lang: str | None,
    text: str,
    auto_match: bool = True,
    explicit_language: str = "",
) -> str:
    """Select an Edge-TTS voice matching the spoken/typed language unless disabled or Multilingual."""
    if not auto_match or "Multilingual" in configured_voice:
        return configured_voice

    effective = _normalize_lang(detected_lang) or detect_text_language(text)
    if not effective:
        return configured_voice

    # Guard against auto-detected `<|yue|>` misclassifying short Mandarin into Hong Kong Cantonese
    if effective == "yue" and _normalize_lang(explicit_language) != "yue":
        effective = "zh"

    v_lower = configured_voice.lower()
    if effective == "zh" and v_lower.startswith("zh-cn-"):
        return configured_voice
    if effective == "zh-tw" and v_lower.startswith("zh-tw-"):
        return configured_voice
    if effective == "yue" and v_lower.startswith("zh-hk-"):
        return configured_voice
    if effective not in ("zh", "zh-tw", "yue") and v_lower.startswith(f"{effective}-"):
        return configured_voice

    return AUTO_LANG_VOICE_MAP.get(effective, configured_voice)


class TTSManager:
    """Synthesize text into 16kHz mono s16le PCM (streaming or buffered)."""

    async def synthesize(
        self,
        text: str,
        cfg: AppConfig,
        language: str | None = None,
    ) -> bytes:
        cleaned = text.strip()
        if not cleaned:
            return b""
        spoken = apply_tts_pronunciation_rules(
            cleaned,
            custom_rules=cfg.tts_pronunciation_rules,
            detected_lang=language,
            explicit_language=cfg.whisper_language,
        )
        if cfg.tts_provider == "openai_compatible":
            return await self._synthesize_openai_api(spoken, cfg)
        return await self._synthesize_edge_tts(spoken, cfg, language=language)

    async def synthesize_stream(
        self,
        text: str,
        cfg: AppConfig,
        language: str | None = None,
    ) -> AsyncIterator[bytes]:
        """Yield 16kHz mono s16le PCM chunks incrementally as audio arrives."""
        cleaned = text.strip()
        if not cleaned:
            return
        spoken = apply_tts_pronunciation_rules(
            cleaned,
            custom_rules=cfg.tts_pronunciation_rules,
            detected_lang=language,
            explicit_language=cfg.whisper_language,
        )
        if cfg.tts_provider == "openai_compatible":
            async for chunk in self._stream_openai_api(spoken, cfg):
                yield chunk
            return
        async for chunk in self._stream_edge_tts(spoken, cfg, language=language):
            yield chunk

    async def _stream_edge_tts(
        self,
        text: str,
        cfg: AppConfig,
        language: str | None = None,
    ) -> AsyncIterator[bytes]:
        voice = resolve_edge_voice(
            configured_voice=cfg.edge_voice,
            detected_lang=language,
            text=text,
            auto_match=cfg.auto_match_tts_voice,
            explicit_language=cfg.whisper_language,
        )
        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=cfg.edge_rate,
            pitch=cfg.edge_pitch,
        )
        decoder = StreamingMp3Decoder(target_rate=SAMPLE_RATE)
        got_audio = False
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                data = chunk.get("data")
                if data:
                    got_audio = True
                    pcm = decoder.feed(data)
                    if pcm:
                        yield pcm

        if not got_audio:
            raise RuntimeError("Edge-TTS 未返回音频数据，请检查网络连接或音色设置")
        tail = decoder.flush()
        if tail:
            yield tail

    async def _synthesize_edge_tts(
        self,
        text: str,
        cfg: AppConfig,
        language: str | None = None,
    ) -> bytes:
        voice = resolve_edge_voice(
            configured_voice=cfg.edge_voice,
            detected_lang=language,
            text=text,
            auto_match=cfg.auto_match_tts_voice,
            explicit_language=cfg.whisper_language,
        )
        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=cfg.edge_rate,
            pitch=cfg.edge_pitch,
        )
        chunks: list[bytes] = []
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                data = chunk.get("data")
                if data:
                    chunks.append(data)

        audio_bytes = b"".join(chunks)
        if not audio_bytes:
            raise RuntimeError("Edge-TTS 未返回音频数据，请检查网络连接或音色设置")
        return decode_audio_to_pcm16(audio_bytes, target_rate=SAMPLE_RATE)

    async def _stream_openai_api(
        self, text: str, cfg: AppConfig
    ) -> AsyncIterator[bytes]:
        if not cfg.tts_api_key:
            raise ValueError("请先在设置中填写在线 TTS API Key")

        base_url = cfg.tts_api_base_url.rstrip("/")
        url = f"{base_url}/audio/speech"
        body = {
            "model": cfg.tts_api_model,
            "input": text,
            "voice": cfg.tts_api_voice,
            "response_format": "mp3",
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream(
                "POST",
                url,
                headers={"Authorization": f"Bearer {cfg.tts_api_key}"},
                json=body,
            ) as resp:
                if resp.status_code >= 400:
                    err_text = (await resp.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"TTS API 请求失败 ({resp.status_code}): {err_text[:240]}"
                    )
                ctype = (resp.headers.get("content-type") or "").lower()
                if "wav" in ctype or "pcm" in ctype:
                    raw = await resp.aread()
                    if raw:
                        yield decode_audio_to_pcm16(raw, target_rate=SAMPLE_RATE)
                    return

                decoder = StreamingMp3Decoder(target_rate=SAMPLE_RATE)
                got_audio = False
                async for chunk in resp.aiter_bytes(chunk_size=4096):
                    if chunk:
                        got_audio = True
                        pcm = decoder.feed(chunk)
                        if pcm:
                            yield pcm
                if not got_audio:
                    raise RuntimeError("TTS API 返回空音频")
                tail = decoder.flush()
                if tail:
                    yield tail

    async def _synthesize_openai_api(self, text: str, cfg: AppConfig) -> bytes:
        if not cfg.tts_api_key:
            raise ValueError("请先在设置中填写在线 TTS API Key")

        base_url = cfg.tts_api_base_url.rstrip("/")
        url = f"{base_url}/audio/speech"
        body = {
            "model": cfg.tts_api_model,
            "input": text,
            "voice": cfg.tts_api_voice,
            "response_format": "mp3",
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {cfg.tts_api_key}"},
                json=body,
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"TTS API 请求失败 ({resp.status_code}): {resp.text[:240]}"
                )
            audio_bytes = resp.content
        if not audio_bytes:
            raise RuntimeError("TTS API 返回空音频")
        return decode_audio_to_pcm16(audio_bytes, target_rate=SAMPLE_RATE)
