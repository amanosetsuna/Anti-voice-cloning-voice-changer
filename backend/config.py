"""Application configuration management with secret-preserving updates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"

DEFAULT_QUICK_REPLIES = [
    "你好，请问哪位？",
    "我现在不太方便直接说话，请稍等一下。",
    "好的，我明白了，谢谢。",
    "麻烦再说一遍，刚才没有听清楚。",
    "请发微信或者短信联系我，谢谢。",
]

_MASK_SENTINEL = "********"


class AppConfig(BaseModel):
    """Persistent configuration for audio routing, capture, ASR, and TTS."""

    config_version: int = 11

    # Audio routing & levels
    mic_source: str = ""
    headphone_sink: str = ""
    monitor_caller_audio: bool = True
    caller_volume: int = Field(default=100, ge=0, le=150)
    phone_output_volume: int = Field(default=180, ge=20, le=300)
    sidetone_enabled: bool = True
    sidetone_volume: int = Field(default=50, ge=0, le=150)
    route_a2dp_media: bool = False

    # Capture & interaction
    capture_mode: Literal["ptt", "toggle", "vad"] = "vad"
    auto_send_after_asr: bool = True
    preview_before_send: bool = False
    preview_delay_sec: float = Field(default=0.0, ge=0.0, le=10.0)
    preview_volume: int = Field(default=80, ge=0, le=100)
    caller_asr_enabled: bool = False
    vad_threshold: float = Field(default=0.003, ge=0.001, le=0.5)
    vad_speech_prob: float = Field(default=0.35, ge=0.1, le=0.95)
    vad_silence_sec: float = Field(default=0.55, ge=0.15, le=5.0)
    vad_min_speech_sec: float = Field(default=0.12, ge=0.06, le=3.0)
    vad_chunk_soft_sec: float = Field(default=3.5, ge=0.0, le=15.0)
    vad_chunk_pause_sec: float = Field(default=0.30, ge=0.06, le=1.0)
    vad_chunk_hard_sec: float = Field(default=8.5, ge=0.0, le=20.0)
    pause_mic_while_speaking: bool = False

    # ASR
    asr_provider: Literal["sensevoice", "qwen3_asr", "faster_whisper", "openai_compatible"] = "sensevoice"
    sensevoice_use_itn: bool = True
    whisper_model: str = "base"
    whisper_device: Literal["cpu", "auto", "cuda"] = "cpu"
    whisper_language: str = ""
    asr_api_base_url: str = "https://api.siliconflow.cn/v1"
    asr_api_key: str = ""
    asr_api_model: str = "FunAudioLLM/SenseVoiceSmall"

    # TTS
    tts_provider: Literal["edge_tts", "openai_compatible"] = "edge_tts"
    edge_voice: str = "en-US-AvaMultilingualNeural"
    auto_match_tts_voice: bool = True
    edge_rate: str = "+0%"
    edge_pitch: str = "+0Hz"
    tts_pronunciation_rules: str = ""
    tts_api_base_url: str = "https://api.openai.com/v1"
    tts_api_key: str = ""
    tts_api_model: str = "tts-1"
    tts_api_voice: str = "alloy"

    # Quick replies
    quick_replies: list[str] = Field(default_factory=lambda: list(DEFAULT_QUICK_REPLIES))

    def to_public_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict with API keys redacted."""
        data = self.model_dump()
        data["asr_api_key_set"] = bool(self.asr_api_key)
        data["tts_api_key_set"] = bool(self.tts_api_key)
        data["asr_api_key_masked"] = _mask_secret(self.asr_api_key)
        data["tts_api_key_masked"] = _mask_secret(self.tts_api_key)
        data["asr_api_key"] = ""
        data["tts_api_key"] = ""
        return data


def _mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 4:
        return "••••"
    return f"••••{secret[-4:]}"


def _resolve_secret(
    updates: dict[str, Any],
    key_field: str,
    clear_field: str,
    existing_value: str,
) -> str:
    if updates.get(clear_field):
        return ""
    if key_field not in updates:
        return existing_value
    incoming = updates[key_field]
    if incoming is None:
        return existing_value
    incoming_str = str(incoming).strip()
    if not incoming_str or incoming_str == _MASK_SENTINEL or incoming_str.startswith("••••"):
        return existing_value
    return incoming_str


def apply_config_update(cfg: AppConfig, updates: dict[str, Any]) -> AppConfig:
    """Return a validated AppConfig with partial updates, preserving secrets."""
    merged = cfg.model_dump()
    clean_updates = dict(updates)

    resolved_asr_key = _resolve_secret(
        clean_updates, "asr_api_key", "clear_asr_api_key", cfg.asr_api_key
    )
    resolved_tts_key = _resolve_secret(
        clean_updates, "tts_api_key", "clear_tts_api_key", cfg.tts_api_key
    )

    for ignored in (
        "asr_api_key",
        "tts_api_key",
        "clear_asr_api_key",
        "clear_tts_api_key",
        "asr_api_key_set",
        "tts_api_key_set",
        "asr_api_key_masked",
        "tts_api_key_masked",
    ):
        clean_updates.pop(ignored, None)

    for field, value in clean_updates.items():
        if field in merged:
            merged[field] = value

    merged["asr_api_key"] = resolved_asr_key
    merged["tts_api_key"] = resolved_tts_key
    return AppConfig.model_validate(merged)


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load config from JSON file, migrating older configs to current defaults."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return AppConfig()
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            migrated = False
            ver = int(raw.get("config_version", 1))
            if ver < 2:
                raw["capture_mode"] = "vad"
                raw["auto_send_after_asr"] = True
                raw.setdefault("preview_before_send", True)
                raw.setdefault("preview_delay_sec", 2.0)
                raw.setdefault("preview_volume", 80)
                migrated = True
            if ver < 3:
                if raw.get("whisper_language") == "zh":
                    raw["whisper_language"] = ""
                if raw.get("vad_silence_sec") == 0.9:
                    raw["vad_silence_sec"] = 0.5
                if raw.get("vad_min_speech_sec") == 0.35:
                    raw["vad_min_speech_sec"] = 0.25
                raw.setdefault("auto_match_tts_voice", True)
                migrated = True
            if ver < 4:
                if raw.get("asr_provider", "faster_whisper") == "faster_whisper":
                    raw["asr_provider"] = "sensevoice"
                raw.setdefault("sensevoice_use_itn", True)
                migrated = True
            if ver < 5:
                raw["preview_before_send"] = False
                raw["preview_delay_sec"] = 0.0
                if float(raw.get("vad_silence_sec", 0.5)) >= 0.5:
                    raw["vad_silence_sec"] = 0.35
                raw.setdefault("vad_speech_prob", 0.5)
                migrated = True
            if ver < 6:
                if abs(float(raw.get("vad_silence_sec", 0.35)) - 0.35) < 1e-6:
                    raw["vad_silence_sec"] = 0.55
                raw.setdefault("pause_mic_while_speaking", False)
                migrated = True
            if ver < 7:
                if abs(float(raw.get("vad_silence_sec", 0.55)) - 0.55) < 1e-6:
                    raw["vad_silence_sec"] = 0.45
                raw.setdefault("vad_chunk_soft_sec", 2.2)
                raw.setdefault("vad_chunk_pause_sec", 0.18)
                raw.setdefault("vad_chunk_hard_sec", 4.5)
                migrated = True
            if ver < 8:
                raw.setdefault("phone_output_volume", 180)
                if raw.get("sidetone_volume", 40) == 40:
                    raw["sidetone_volume"] = 50
                if raw.get("edge_voice", "zh-CN-XiaoxiaoNeural") == "zh-CN-XiaoxiaoNeural":
                    raw["edge_voice"] = "en-US-AvaMultilingualNeural"
                migrated = True
            if ver < 9:
                if abs(float(raw.get("vad_threshold", 0.02)) - 0.02) < 1e-6:
                    raw["vad_threshold"] = 0.008
                migrated = True
            if ver < 10:
                if abs(float(raw.get("vad_silence_sec", 0.45)) - 0.45) < 1e-6:
                    raw["vad_silence_sec"] = 0.55
                if abs(float(raw.get("vad_chunk_soft_sec", 2.2)) - 2.2) < 1e-6:
                    raw["vad_chunk_soft_sec"] = 3.5
                if abs(float(raw.get("vad_chunk_pause_sec", 0.18)) - 0.18) < 1e-6:
                    raw["vad_chunk_pause_sec"] = 0.30
                if abs(float(raw.get("vad_chunk_hard_sec", 4.5)) - 4.5) < 1e-6:
                    raw["vad_chunk_hard_sec"] = 8.5
                migrated = True
            if ver < 11:
                raw["config_version"] = 11
                if abs(float(raw.get("vad_threshold", 0.008)) - 0.008) < 1e-6:
                    raw["vad_threshold"] = 0.003
                if abs(float(raw.get("vad_speech_prob", 0.5)) - 0.5) < 1e-6:
                    raw["vad_speech_prob"] = 0.35
                if abs(float(raw.get("vad_min_speech_sec", 0.25)) - 0.25) < 1e-6:
                    raw["vad_min_speech_sec"] = 0.12
                raw.setdefault("tts_pronunciation_rules", "")
                migrated = True
            cfg = AppConfig.model_validate(raw)
            if migrated:
                save_config(cfg, cfg_path)
            return cfg
    except Exception:
        pass
    return AppConfig()


def save_config(cfg: AppConfig, path: Path | str = DEFAULT_CONFIG_PATH) -> None:
    """Persist configuration as formatted JSON."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(cfg.model_dump(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
