"""Unit tests for audio decoding, VAD, volume scaling, and config persistence."""

from __future__ import annotations

import io
import wave

import av
import numpy as np

from backend.audio.capture import FRAME_SAMPLES, EnergyVAD, SileroStreamingVAD, compute_rms
from backend.audio.decoder import (
    StreamingMp3Decoder,
    decode_audio_to_pcm16,
    generate_test_tone_pcm,
    pcm16_to_wav_bytes,
)
from backend.audio.player import scale_pcm16
from backend.config import AppConfig, apply_config_update, load_config, save_config
from backend.engines.asr import (
    ASRManager,
    _normalize_asr_audio,
    clean_sensevoice_output,
    resolve_sensevoice_language,
    resolve_whisper_params,
)
from backend.engines.tts import (
    apply_tts_pronunciation_rules,
    detect_text_language,
    resolve_edge_voice,
)


def test_wav_decode_stereo_44k_to_mono_16k() -> None:
    rate = 44100
    t = np.arange(rate // 4, dtype=np.float32) / rate
    tone = (np.sin(2.0 * np.pi * 440.0 * t) * 16000).astype("<i2")
    stereo = np.column_stack([tone, tone]).reshape(-1)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(stereo.tobytes())

    pcm16 = decode_audio_to_pcm16(buf.getvalue(), target_rate=16000)
    # 0.25s at 16kHz -> ~4000 samples -> ~8000 bytes
    assert 7800 <= len(pcm16) <= 8200
    assert compute_rms(pcm16) > 0.25


def test_pyav_decode_mp3_to_pcm16() -> None:
    # Encode 0.2s sine wave to MP3 using PyAV, then verify decode_audio_to_pcm16 handles it.
    pcm_src = generate_test_tone_pcm(duration_sec=0.25, sample_rate=24000, amplitude=0.3)
    samples = np.frombuffer(pcm_src, dtype="<i2").reshape(1, -1)

    out_buf = io.BytesIO()
    with av.open(out_buf, mode="w", format="mp3") as container:
        stream = container.add_stream("mp3", rate=24000, layout="mono")
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = 24000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)

    decoded = decode_audio_to_pcm16(out_buf.getvalue(), target_rate=16000)
    assert len(decoded) > 3000
    assert compute_rms(decoded) > 0.05

    # Incremental streaming MP3 decode must produce matching PCM
    mp3_bytes = out_buf.getvalue()
    stream_dec = StreamingMp3Decoder(target_rate=16000)
    streamed = bytearray()
    for i in range(0, len(mp3_bytes), 400):
        streamed.extend(stream_dec.feed(mp3_bytes[i : i + 400]))
    streamed.extend(stream_dec.flush())
    assert len(streamed) > 3000
    assert compute_rms(bytes(streamed)) > 0.05


def test_pcm16_to_wav_roundtrip_and_scale() -> None:
    tone = generate_test_tone_pcm(duration_sec=0.1, sample_rate=16000, amplitude=0.5)
    wav_bytes = pcm16_to_wav_bytes(tone, sample_rate=16000)
    assert wav_bytes[:4] == b"RIFF"
    assert decode_audio_to_pcm16(wav_bytes, target_rate=16000) == tone

    half = scale_pcm16(tone, 50)
    assert abs(compute_rms(half) - compute_rms(tone) * 0.5) < 0.02

    boosted = scale_pcm16(tone, 200)
    assert compute_rms(boosted) > compute_rms(tone) * 1.4
    peak = int(np.max(np.abs(np.frombuffer(boosted, dtype="<i2"))))
    assert peak <= 32767


def test_energy_vad_detects_speech_and_ignores_short_click() -> None:
    vad = EnergyVAD(
        threshold=0.05,
        silence_sec=0.12,  # 4 frames
        min_speech_sec=0.09,  # 3 frames
        pre_roll_sec=0.06,  # 2 frames
    )
    silence = b"\x00\x00" * FRAME_SAMPLES
    loud_sample = np.full(FRAME_SAMPLES, 6000, dtype="<i2").tobytes()

    # Short 1-frame click followed by silence should be discarded
    assert vad.process_frame(loud_sample) is None
    for _ in range(5):
        assert vad.process_frame(silence) is None

    # Valid speech (4 loud frames) + hangover silence (4 frames) -> emits utterance
    for _ in range(4):
        assert vad.process_frame(loud_sample) is None

    utterance = None
    for _ in range(4):
        utterance = vad.process_frame(silence)
    assert utterance is not None
    assert len(utterance) >= 8 * FRAME_SAMPLES * 2


def test_config_roundtrip_and_secret_preservation(tmp_path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(asr_api_key="sk-secret-1234", tts_api_key="sk-tts-9999")
    save_config(cfg, cfg_path)

    loaded = load_config(cfg_path)
    assert loaded.asr_api_key == "sk-secret-1234"
    pub = loaded.to_public_dict()
    assert pub["asr_api_key"] == ""
    assert pub["asr_api_key_set"] is True
    assert pub["asr_api_key_masked"] == "••••1234"

    # Blank or masked API keys in partial update must NOT wipe existing secrets
    updated = apply_config_update(
        loaded,
        {
            "whisper_model": "small",
            "asr_api_key": "",
            "tts_api_key": "••••9999",
        },
    )
    assert updated.whisper_model == "small"
    assert updated.asr_api_key == "sk-secret-1234"
    assert updated.tts_api_key == "sk-tts-9999"

    # Explicit new key replaces old key
    updated2 = apply_config_update(updated, {"asr_api_key": "sk-new-5678"})
    assert updated2.asr_api_key == "sk-new-5678"


def test_silero_vad_rejects_silence_hum_and_white_noise() -> None:
    vad = SileroStreamingVAD(
        threshold=0.003,
        speech_prob=0.35,
        silence_sec=0.55,
        min_speech_sec=0.12,
        pre_roll_sec=0.75,
    )
    silence = b"\x00\x00" * FRAME_SAMPLES
    rng = np.random.default_rng(42)
    t = np.arange(FRAME_SAMPLES, dtype=np.float32) / 16000.0
    hum = (np.sin(2.0 * np.pi * 60.0 * t) * 1300).astype("<i2").tobytes()

    for _ in range(40):
        assert vad.process_frame(silence) is None
    for _ in range(40):
        assert vad.process_frame(hum) is None
    for _ in range(40):
        noise = (rng.normal(0, 0.03, FRAME_SAMPLES) * 32767.0).astype("<i2").tobytes()
        assert vad.process_frame(noise) is None


def test_vad_pre_roll_preserves_soft_onset_before_trigger() -> None:
    vad = EnergyVAD(
        threshold=0.05,
        silence_sec=0.10,
        min_speech_sec=0.09,
    )
    silence = b"\x00\x00" * FRAME_SAMPLES
    soft_onset = np.full(FRAME_SAMPLES, 300, dtype="<i2").tobytes()
    loud = np.full(FRAME_SAMPLES, 6000, dtype="<i2").tobytes()

    for _ in range(10):
        assert vad.process_frame(silence) is None
    for _ in range(10):
        assert vad.process_frame(soft_onset) is None
    for _ in range(4):
        assert vad.process_frame(loud) is None

    utterance = None
    for _ in range(4):
        out = vad.process_frame(silence)
        if out is not None:
            utterance = out
    assert utterance is not None
    assert (soft_onset * 10) in utterance
    assert len(utterance) >= 18 * FRAME_SAMPLES * 2


def test_vad_hysteresis_and_back_to_back_utterances(monkeypatch) -> None:
    vad = EnergyVAD(
        threshold=0.05,
        silence_sec=0.10,  # ~3 frames
        min_speech_sec=0.09,  # ~3 frames
        pre_roll_sec=0.06,
    )
    silence = b"\x00\x00" * FRAME_SAMPLES
    # Entry frame >= 0.05 (~0.10), soft continuation frame >= 0.03 (~0.035)
    entry = np.full(FRAME_SAMPLES, 3300, dtype="<i2").tobytes()
    soft = np.full(FRAME_SAMPLES, 1150, dtype="<i2").tobytes()

    # Soft frame alone does not trigger entry
    assert vad.process_frame(soft) is None

    # Clause 1: entry + soft continuation (held active by hysteresis) + silence
    assert vad.process_frame(entry) is None
    for _ in range(4):
        assert vad.process_frame(soft) is None
    clause1 = None
    for _ in range(4):
        out = vad.process_frame(silence)
        if out is not None:
            clause1 = out
    assert clause1 is not None

    # Clause 2 immediately follows
    assert vad.process_frame(entry) is None
    for _ in range(3):
        assert vad.process_frame(entry) is None
    clause2 = None
    for _ in range(4):
        out = vad.process_frame(silence)
        if out is not None:
            clause2 = out
    assert clause2 is not None

    # SileroStreamingVAD preserves LSTM _h/_c across splits (only reset() clears them)
    svad = SileroStreamingVAD(threshold=0.02, speech_prob=0.5, silence_sec=0.10, min_speech_sec=0.09)
    svad._h.fill(0.42)
    svad._reset_utterance()
    assert float(svad._h.max()) > 0.4
    svad.reset()
    assert float(svad._h.max()) == 0.0


def test_vad_smart_soft_and_hard_chunking() -> None:
    # 1. Soft split at micro-pause (0.16s) after chunk_soft_sec (0.64s), before full silence (0.45s)
    vad = EnergyVAD(
        threshold=0.04,
        silence_sec=0.45,
        min_speech_sec=0.16,
        pre_roll_sec=0.16,
        chunk_soft_sec=0.64,
        chunk_pause_sec=0.16,
        chunk_hard_sec=1.28,
    )
    loud = np.full(FRAME_SAMPLES, 4000, dtype="<i2").tobytes()
    valley = np.full(FRAME_SAMPLES, 1100, dtype="<i2").tobytes()
    silence = b"\x00\x00" * FRAME_SAMPLES

    for _ in range(20):
        assert vad.process_frame(loud) is None

    soft_clause = None
    for i in range(5):
        out = vad.process_frame(silence)
        if out is not None:
            soft_clause = out
            assert i == 4  # triggered right on chunk_pause_sec (5 frames < 14 full silence)
    assert soft_clause is not None

    # 2. Hard split at lowest-energy syllable valley with zero lost trailing frames
    vad.reset()
    emitted: list[bytes] = []
    # Feed 34 loud frames, 3 quiet valley frames, then 4 loud frames (41 >= 40 hard_cap)
    for f in ([loud] * 34) + ([valley] * 3) + ([loud] * 4):
        out = vad.process_frame(f)
        if out is not None:
            emitted.append(out)
    assert len(emitted) == 1
    # Trailing loud frames after the valley must be carried into the next clause!
    assert len(vad._speech_frames) >= 3
    for _ in range(15):
        out = vad.process_frame(silence)
        if out is not None:
            emitted.append(out)
    assert len(emitted) == 2


def test_vad_soft_and_hard_chunking_exclude_pre_roll_and_use_prob_valley() -> None:
    vad = EnergyVAD(
        threshold=0.04,
        silence_sec=0.80,  # 25 frames
        min_speech_sec=0.16,  # 5 frames
        pre_roll_sec=0.50,  # 16 frames (512ms)
        chunk_soft_sec=1.20,  # 38 active frames
        chunk_pause_sec=0.25,  # 8 silence frames
        chunk_hard_sec=2.00,  # 62 active frames
    )
    silence = b"\x00\x00" * FRAME_SAMPLES
    loud = np.full(FRAME_SAMPLES, 4500, dtype="<i2").tobytes()
    valley = np.full(FRAME_SAMPLES, 500, dtype="<i2").tobytes()

    # Fill pre-roll with 16 silence frames, then 25 loud frames (< 38 active frames)
    # Even though len(_speech_frames) reaches 49 (> 38), _active_frame_count is 34 < 38,
    # so 9 pause frames must NOT trigger a premature soft split!
    for _ in range(16):
        assert vad.process_frame(silence) is None
    for _ in range(25):
        assert vad.process_frame(loud) is None
    for _ in range(9):
        assert vad.process_frame(silence) is None

    # Resume speaking for 10 more loud frames (_active_frame_count > 38), then 8 silence frames -> soft split
    for _ in range(10):
        assert vad.process_frame(loud) is None
    soft_out = None
    for _ in range(8):
        out = vad.process_frame(silence)
        if out is not None:
            soft_out = out
    assert soft_out is not None

    # Hard split chooses the 3-frame valley and preserves trailing loud frames
    vad.reset()
    hard_emitted: list[bytes] = []
    for f in ([silence] * 16) + ([loud] * 50) + ([valley] * 4) + ([loud] * 9):
        out = vad.process_frame(f)
        if out is not None:
            hard_emitted.append(out)
    assert len(hard_emitted) == 1
    assert len(vad._speech_frames) >= 8


def test_qwen3_asr_manager_status() -> None:
    mgr = ASRManager()
    st = mgr.status(AppConfig(asr_provider="qwen3_asr"))
    assert st["provider"] == "qwen3_asr"
    assert st["model"] == "qwen3-asr-0.6b-int8"
    assert st["loaded"] is False


def test_vad_discarded_short_burst_preserves_pre_roll() -> None:
    vad = EnergyVAD(
        threshold=0.05,
        silence_sec=0.10,  # 3 frames
        min_speech_sec=0.16,  # 5 voiced frames required
        pre_roll_sec=0.32,  # 10 frames
    )
    silence = b"\x00\x00" * FRAME_SAMPLES
    click = np.full(FRAME_SAMPLES, 4000, dtype="<i2").tobytes()
    soft = np.full(FRAME_SAMPLES, 400, dtype="<i2").tobytes()

    assert vad.process_frame(click) is None
    for _ in range(3):
        assert vad.process_frame(silence) is None
    # Discarded 1-frame click must NOT leave _pre_roll empty
    assert len(vad._pre_roll) >= 3

    # Soft onset followed later by speech stays intact too
    for _ in range(4):
        assert vad.process_frame(soft) is None
    assert len(vad._pre_roll) >= 7


def test_normalize_asr_audio_boosts_quiet_not_silence() -> None:
    quiet = np.full(1600, 0.04, dtype=np.float32)
    boosted = _normalize_asr_audio(quiet)
    assert float(np.max(np.abs(boosted))) > 0.3

    loud = np.full(1600, 0.7, dtype=np.float32)
    assert np.allclose(_normalize_asr_audio(loud), loud)

    silence = np.full(1600, 0.003, dtype=np.float32)
    assert np.allclose(_normalize_asr_audio(silence), silence)


def test_tts_pronunciation_rules_and_japanese_aiko() -> None:
    assert apply_tts_pronunciation_rules("小笠原愛子", detected_lang="ja") == "小笠原あいこ"
    assert apply_tts_pronunciation_rules("愛子", detected_lang="zh-TW") == "愛子"
    assert (
        apply_tts_pronunciation_rules(
            "小笠原愛子、EdgeTTS",
            custom_rules="# ignore comment\n小笠原愛子=おがさわらあいこ\nEdgeTTS => Edge T T S",
            detected_lang="ja",
        )
        == "おがさわらあいこ、Edge T T S"
    )


def test_app_config_defaults_voicechanger_mode() -> None:
    cfg = AppConfig()
    assert cfg.config_version == 11
    assert cfg.asr_provider == "sensevoice"
    assert cfg.sensevoice_use_itn is True
    assert cfg.capture_mode == "vad"
    assert cfg.auto_send_after_asr is True
    assert cfg.preview_before_send is False
    assert cfg.preview_delay_sec == 0.0
    assert cfg.preview_volume == 80
    assert cfg.phone_output_volume == 180
    assert cfg.sidetone_volume == 50
    assert cfg.edge_voice == "en-US-AvaMultilingualNeural"
    assert cfg.whisper_language == ""
    assert cfg.vad_threshold == 0.003
    assert cfg.vad_silence_sec == 0.55
    assert cfg.vad_speech_prob == 0.35
    assert cfg.vad_min_speech_sec == 0.12
    assert cfg.vad_chunk_soft_sec == 3.5
    assert cfg.vad_chunk_pause_sec == 0.30
    assert cfg.vad_chunk_hard_sec == 8.5
    assert cfg.pause_mic_while_speaking is False
    assert cfg.auto_match_tts_voice is True
    assert cfg.tts_pronunciation_rules == ""


def test_v1_through_v10_configs_migrate_to_v11_while_preserving_secrets(tmp_path) -> None:
    import json

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "config_version": 2,
                "capture_mode": "vad",
                "auto_send_after_asr": True,
                "preview_before_send": True,
                "preview_delay_sec": 2.0,
                "sidetone_volume": 40,
                "edge_voice": "zh-CN-XiaoxiaoNeural",
                "asr_provider": "faster_whisper",
                "whisper_language": "zh",
                "vad_silence_sec": 0.9,
                "vad_min_speech_sec": 0.35,
                "asr_api_key": "sk-keep-me",
            }
        ),
        encoding="utf-8",
    )
    migrated = load_config(cfg_path)
    assert migrated.config_version == 11
    assert migrated.asr_provider == "sensevoice"
    assert migrated.sensevoice_use_itn is True
    assert migrated.preview_before_send is False
    assert migrated.preview_delay_sec == 0.0
    assert migrated.phone_output_volume == 180
    assert migrated.sidetone_volume == 50
    assert migrated.edge_voice == "en-US-AvaMultilingualNeural"
    assert migrated.whisper_language == ""
    assert migrated.vad_threshold == 0.003
    assert migrated.vad_silence_sec == 0.55
    assert migrated.vad_speech_prob == 0.35
    assert migrated.vad_min_speech_sec == 0.12
    assert migrated.vad_chunk_soft_sec == 3.5
    assert migrated.vad_chunk_pause_sec == 0.30
    assert migrated.vad_chunk_hard_sec == 8.5
    assert migrated.pause_mic_while_speaking is False
    assert migrated.auto_match_tts_voice is True
    assert migrated.tts_pronunciation_rules == ""
    assert migrated.asr_api_key == "sk-keep-me"

    # Cloud API provider, custom voice, and custom vad_threshold stay untouched across migration
    cloud_path = tmp_path / "cloud.json"
    cloud_path.write_text(
        json.dumps(
            {
                "config_version": 8,
                "asr_provider": "openai_compatible",
                "edge_voice": "zh-CN-YunxiNeural",
                "vad_threshold": 0.045,
            }
        ),
        encoding="utf-8",
    )
    cloud_migrated = load_config(cloud_path)
    assert cloud_migrated.config_version == 11
    assert cloud_migrated.asr_provider == "openai_compatible"
    assert cloud_migrated.edge_voice == "zh-CN-YunxiNeural"
    assert cloud_migrated.phone_output_volume == 180
    assert cloud_migrated.vad_threshold == 0.045

    # Untouched v10 defaults migrate to v11
    v10_default_path = tmp_path / "v10_default.json"
    v10_default_path.write_text(
        json.dumps(
            {
                "config_version": 10,
                "vad_threshold": 0.008,
                "vad_speech_prob": 0.5,
                "vad_silence_sec": 0.55,
                "vad_min_speech_sec": 0.25,
                "vad_chunk_soft_sec": 3.5,
                "vad_chunk_pause_sec": 0.30,
                "vad_chunk_hard_sec": 8.5,
            }
        ),
        encoding="utf-8",
    )
    v10_migrated = load_config(v10_default_path)
    assert v10_migrated.config_version == 11
    assert v10_migrated.vad_threshold == 0.003
    assert v10_migrated.vad_speech_prob == 0.35
    assert v10_migrated.vad_min_speech_sec == 0.12

    # A v11 config intentionally setting custom values stays as configured
    migrated.capture_mode = "ptt"
    migrated.preview_before_send = True
    migrated.preview_delay_sec = 1.5
    migrated.phone_output_volume = 220
    migrated.vad_threshold = 0.02
    migrated.vad_chunk_soft_sec = 0.0
    migrated.pause_mic_while_speaking = True
    migrated.asr_provider = "qwen3_asr"
    migrated.whisper_language = "zh"
    migrated.tts_pronunciation_rules = "愛子=あいこ"
    save_config(migrated, cfg_path)
    reloaded = load_config(cfg_path)
    assert reloaded.capture_mode == "ptt"
    assert reloaded.preview_before_send is True
    assert reloaded.preview_delay_sec == 1.5
    assert reloaded.phone_output_volume == 220
    assert reloaded.vad_threshold == 0.02
    assert reloaded.vad_chunk_soft_sec == 0.0
    assert reloaded.pause_mic_while_speaking is True
    assert reloaded.asr_provider == "qwen3_asr"
    assert reloaded.whisper_language == "zh"
    assert reloaded.tts_pronunciation_rules == "愛子=あいこ"


def test_multilingual_asr_and_tts_helpers() -> None:
    assert resolve_whisper_params("") == (None, None)
    assert resolve_whisper_params("auto") == (None, None)
    assert resolve_whisper_params("en") == ("en", None)
    assert resolve_whisper_params("ja") == ("ja", None)
    assert resolve_whisper_params("zh")[0] == "zh"
    assert "繁體" in (resolve_whisper_params("zh-TW")[1] or "")

    assert detect_text_language("こんにちは") == "ja"
    assert detect_text_language("안녕하세요") == "ko"
    assert detect_text_language("Hello world") == "en"
    assert detect_text_language("你好世界") == "zh"

    assert (
        resolve_edge_voice("zh-CN-XiaoxiaoNeural", "en", "Hello", auto_match=True)
        == "en-US-AvaMultilingualNeural"
    )
    assert (
        resolve_edge_voice("zh-CN-XiaoxiaoNeural", "ja", "こんにちは", auto_match=True)
        == "ja-JP-NanamiNeural"
    )
    assert (
        resolve_edge_voice("zh-CN-XiaoxiaoNeural", "zh-TW", "繁體中文", auto_match=True)
        == "zh-TW-HsiaoChenNeural"
    )
    assert (
        resolve_edge_voice("en-US-AvaMultilingualNeural", "zh", "你好", auto_match=True)
        == "en-US-AvaMultilingualNeural"
    )
    assert (
        resolve_edge_voice("en-US-AvaMultilingualNeural", "ja", "こんにちは", auto_match=True)
        == "en-US-AvaMultilingualNeural"
    )
    assert (
        resolve_edge_voice("en-US-AvaMultilingualNeural", "en", "Hello", auto_match=True)
        == "en-US-AvaMultilingualNeural"
    )
    assert (
        resolve_edge_voice("en-US-AvaMultilingualNeural", "ko", "안녕하세요", auto_match=True)
        == "en-US-AvaMultilingualNeural"
    )
    assert (
        resolve_edge_voice("zh-CN-YunxiNeural", "zh", "你好", auto_match=True)
        == "zh-CN-YunxiNeural"
    )
    assert (
        resolve_edge_voice("zh-CN-YunxiNeural", "en", "Hello", auto_match=False)
        == "zh-CN-YunxiNeural"
    )

    assert resolve_sensevoice_language("") == "auto"
    assert resolve_sensevoice_language("auto") == "auto"
    assert resolve_sensevoice_language("zh") == "zh"
    assert resolve_sensevoice_language("zh-TW") == "zh"
    assert resolve_sensevoice_language("zh-HK") == "yue"
    assert resolve_sensevoice_language("yue") == "yue"
    assert resolve_sensevoice_language("ja") == "ja"
    assert resolve_sensevoice_language("fr") == "auto"

    assert clean_sensevoice_output("<|zh|><|NEUTRAL|><|Speech|>你好世界。", "<|zh|>") == (
        "你好世界。",
        "zh",
    )
    assert clean_sensevoice_output("<|ja|><|EMO_UNKNOWN|>こんにちは", None) == (
        "こんにちは",
        "ja",
    )
    assert clean_sensevoice_output("<|zh|><|NOSPEECH|>我", "<|zh|>", "<|NOSPEECH|>") == (
        "",
        None,
    )
    assert clean_sensevoice_output("<|zh|><|BGM|>啦啦", None, None) == ("", None)
    assert clean_sensevoice_output("<|ja|><|NEUTRAL|><|Speech|>全く 同じ じゃん", "<|ja|>") == (
        "全く同じじゃん",
        "ja",
    )
    assert clean_sensevoice_output("<|en|><|NEUTRAL|>Hello world", "<|en|>") == (
        "Hello world",
        "en",
    )
    assert clean_sensevoice_output("<|ja|>日本語 と English の test", "<|ja|>") == (
        "日本語と English の test",
        "ja",
    )

    # Guard against auto-detected Cantonese switching away from Mandarin
    assert (
        resolve_edge_voice(
            "zh-CN-XiaoxiaoNeural", "yue", "我", auto_match=True, explicit_language=""
        )
        == "zh-CN-XiaoxiaoNeural"
    )
    assert (
        resolve_edge_voice(
            "zh-CN-XiaoxiaoNeural", "yue", "你好", auto_match=True, explicit_language="yue"
        )
        == "zh-HK-HiuGaaiNeural"
    )
