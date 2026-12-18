"""Integration tests for FastAPI REST endpoints, 2s preview, bypass, and WebSocket."""

from __future__ import annotations

import asyncio
import time

from fastapi.testclient import TestClient

from backend.audio.decoder import generate_test_tone_pcm
from backend.main import VoiceChangerService, create_app


def _make_test_app(tmp_path, monkeypatch):
    svc = VoiceChangerService(config_path=tmp_path / "config.json")
    calls = {
        "preview_pcm": [],
        "phone_pcm": [],
        "stream_pcm": [],
        "stop_preview": 0,
        "set_bypass": [],
        "tts_languages": [],
    }

    async def fake_start(**_kwargs):
        svc.bridge.available = True
        return svc.bridge.get_status()

    async def fake_stop():
        return None

    async def fake_list_devices():
        return {
            "mics": [{"name": "usb_mic", "description": "USB Mic", "is_bluetooth": False}],
            "headphones": [
                {"name": "usb_hp", "description": "USB Headphones", "is_bluetooth": False}
            ],
        }

    async def fake_rebind(**_kwargs):
        return {
            "pipewire_available": True,
            "wireplumber_hfp_configured": True,
            "bt_cards": [],
            "incoming_stream_active": True,
            "outgoing_stream_active": True,
            "routed_incoming_ids": [11],
            "routed_outgoing_ids": [22],
            "bypass_active": svc.bridge.bypass_active,
        }

    async def fake_set_bypass(active: bool, mic_source: str = ""):
        svc.bridge.bypass_active = active
        calls["set_bypass"].append((active, mic_source))
        return await fake_rebind()

    async def fake_update_loopback(**_kwargs):
        return None

    async def fake_synthesize(text: str, _cfg, language: str | None = None):
        calls["tts_languages"].append((text, language))
        return generate_test_tone_pcm(duration_sec=0.05)

    async def fake_synthesize_stream(text: str, _cfg, language: str | None = None):
        calls["tts_languages"].append((text, language))
        yield generate_test_tone_pcm(duration_sec=0.05)

    async def fake_play_preview_pcm(pcm_bytes, **_kwargs):
        calls["preview_pcm"].append(pcm_bytes)

    async def fake_play_pcm(pcm_bytes, **kwargs):
        calls["phone_pcm"].append((pcm_bytes, kwargs))

    async def fake_play_pcm_stream(pcm_iter, on_first_chunk=None, **kwargs):
        collected = bytearray()
        first = True
        async for chunk in pcm_iter:
            if chunk:
                if first:
                    first = False
                    if on_first_chunk is not None:
                        await on_first_chunk()
                collected.extend(chunk)
        calls["stream_pcm"].append((bytes(collected), kwargs))

    async def fake_stop_preview():
        calls["stop_preview"] += 1

    async def fake_stop_phone():
        return None

    async def fake_capture_start():
        return None

    async def fake_capture_stop():
        return None

    monkeypatch.setattr(svc.bridge, "start", fake_start)
    monkeypatch.setattr(svc.bridge, "stop", fake_stop)
    monkeypatch.setattr(svc.bridge, "list_devices", fake_list_devices)
    monkeypatch.setattr(svc.bridge, "rebind_bluetooth_streams", fake_rebind)
    monkeypatch.setattr(svc.bridge, "set_bypass", fake_set_bypass)
    monkeypatch.setattr(svc.bridge, "update_monitor_loopback", fake_update_loopback)
    monkeypatch.setattr(svc.tts, "synthesize", fake_synthesize)
    monkeypatch.setattr(svc.tts, "synthesize_stream", fake_synthesize_stream)
    monkeypatch.setattr(svc.player, "play_preview_pcm", fake_play_preview_pcm)
    monkeypatch.setattr(svc.player, "play_pcm", fake_play_pcm)
    monkeypatch.setattr(svc.player, "play_pcm_stream", fake_play_pcm_stream)
    monkeypatch.setattr(svc.player, "stop_preview", fake_stop_preview)
    monkeypatch.setattr(svc.player, "stop_phone", fake_stop_phone)
    monkeypatch.setattr(svc.mic_capture, "start", fake_capture_start)
    monkeypatch.setattr(svc.mic_capture, "stop", fake_capture_stop)
    monkeypatch.setattr(svc.caller_capture, "start", fake_capture_start)
    monkeypatch.setattr(svc.caller_capture, "stop", fake_capture_stop)

    return create_app(service=svc), svc, calls


def test_frontend_and_rest_endpoints(tmp_path, monkeypatch) -> None:
    app, svc, calls = _make_test_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "VoiceChanger2" in root.text

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        cfg_res = client.post(
            "/api/config",
            json={
                "asr_api_key": "sk-test-abc",
                "capture_mode": "toggle",
                "phone_output_volume": 240,
                "sidetone_volume": 75,
            },
        )
        assert cfg_res.status_code == 200
        assert cfg_res.json()["config"]["asr_api_key_set"] is True
        assert cfg_res.json()["config"]["asr_api_key"] == ""
        assert svc.player.phone_volume == 240
        assert svc.player.sidetone_volume == 75

        speak_res = client.post("/api/speak", json={"text": "你好，请问哪位？"})
        assert speak_res.status_code == 200
        assert speak_res.json()["queued"] is False
        assert speak_res.json()["message"]["text"] == "你好，请问哪位？"
        assert len(calls["stream_pcm"]) == 1

        rec_start = client.post("/api/record/start")
        assert rec_start.status_code == 200
        assert rec_start.json()["is_recording"] is True

        rec_stop = client.post("/api/record/stop")
        assert rec_stop.status_code == 200
        assert rec_stop.json()["is_recording"] is False


def test_preview_before_send_delays_then_plays_to_phone(tmp_path, monkeypatch) -> None:
    app, svc, calls = _make_test_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        client.post("/api/config", json={"preview_before_send": True, "preview_delay_sec": 0.15})

        res = client.post("/api/speak", json={"text": "稍等两秒发送"})
        assert res.status_code == 200
        body = res.json()
        assert body["queued"] is True
        assert body["delay_sec"] == 0.15
        # Immediately after /api/speak, phone playback has not happened yet
        assert len(calls["phone_pcm"]) == 0

        # Poll briefly until background countdown finishes (~0.15s)
        deadline = time.monotonic() + 1.0
        while len(calls["phone_pcm"]) == 0 and time.monotonic() < deadline:
            time.sleep(0.03)

        assert len(calls["preview_pcm"]) == 1
        assert len(calls["phone_pcm"]) == 1
        assert calls["phone_pcm"][0][1]["sidetone_enabled"] is False
        assert svc.messages[-1]["text"] == "稍等两秒发送"


def test_preview_cancel_and_send_now(tmp_path, monkeypatch) -> None:
    app, svc, calls = _make_test_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        client.post("/api/config", json={"preview_before_send": True, "preview_delay_sec": 0.25})

        # 1. Cancel during preview prevents phone send
        res = client.post("/api/speak", json={"text": "不要发出去"})
        assert res.json()["queued"] is True
        cancel_res = client.post("/api/preview/cancel")
        assert cancel_res.status_code == 200
        assert cancel_res.json()["cancelled"] is True
        time.sleep(0.32)
        assert len(calls["phone_pcm"]) == 0
        assert calls["stop_preview"] >= 1
        assert len(svc.messages) == 0

        # 2. Send-now skips remaining long delay
        client.post("/api/config", json={"preview_delay_sec": 5.0})
        res2 = client.post("/api/speak", json={"text": "立刻发出去"})
        assert res2.json()["queued"] is True
        now_res = client.post("/api/preview/send-now")
        assert now_res.status_code == 200
        assert now_res.json()["triggered"] is True

        deadline = time.monotonic() + 1.0
        while len(calls["phone_pcm"]) == 0 and time.monotonic() < deadline:
            time.sleep(0.03)
        assert len(calls["phone_pcm"]) == 1
        assert svc.messages[-1]["text"] == "立刻发出去"


def test_bypass_start_cancels_preview_and_restores_vad(tmp_path, monkeypatch) -> None:
    app, svc, calls = _make_test_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        assert svc.mic_capture.vad_enabled is True
        client.post(
            "/api/config", json={"preview_before_send": True, "preview_delay_sec": 2.0}
        )
        client.post("/api/speak", json={"text": "待取消预览"})

        b_start = client.post("/api/bypass/start")
        assert b_start.status_code == 200
        assert b_start.json()["bypass_active"] is True
        assert svc.bypass_active is True
        assert svc.mic_capture.vad_enabled is False
        assert svc._pending_preview is None

        blocked = client.post("/api/speak", json={"text": "直通期间禁止TTS"})
        assert blocked.status_code == 409

        b_stop = client.post("/api/bypass/stop")
        assert b_stop.status_code == 200
        assert b_stop.json()["bypass_active"] is False
        assert svc.bypass_active is False
        assert svc.mic_capture.vad_enabled is True
        assert len(calls["phone_pcm"]) == 0


def test_bypass_toggle_endpoint(tmp_path, monkeypatch) -> None:
    app, svc, _calls = _make_test_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        assert svc.bypass_active is False
        assert svc.mic_capture.vad_enabled is True

        # Toggle ON -> persistent raw-voice passthrough
        t1 = client.post("/api/bypass/toggle")
        assert t1.status_code == 200
        assert t1.json()["bypass_active"] is True
        assert svc.bypass_active is True
        assert svc.mic_capture.vad_enabled is False

        blocked = client.post("/api/speak", json={"text": "开关直通期间禁止TTS"})
        assert blocked.status_code == 409

        # Toggle OFF -> restore voice changer mode & VAD
        t2 = client.post("/api/bypass/toggle")
        assert t2.status_code == 200
        assert t2.json()["bypass_active"] is False
        assert svc.bypass_active is False
        assert svc.mic_capture.vad_enabled is True


def test_websocket_receives_initial_state(tmp_path, monkeypatch) -> None:
    app, _svc, _calls = _make_test_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            event = ws.receive_json()
            assert event["type"] == "state"
            assert event["data"]["config"]["capture_mode"] == "vad"
            assert event["data"]["config"]["preview_before_send"] is False
            assert event["data"]["config"]["preview_delay_sec"] == 0.0
            assert event["data"]["config"]["phone_output_volume"] == 180
            assert event["data"]["config"]["sidetone_volume"] == 50
            assert event["data"]["config"]["edge_voice"] == "en-US-AvaMultilingualNeural"
            assert event["data"]["config"]["vad_silence_sec"] == 0.55
            assert event["data"]["config"]["vad_chunk_soft_sec"] == 3.5
            assert event["data"]["config"]["vad_chunk_hard_sec"] == 8.5
            assert event["data"]["config"]["vad_speech_prob"] == 0.35
            assert event["data"]["config"]["pause_mic_while_speaking"] is False
            assert event["data"]["bypass_active"] is False
            assert "edge_voices" in event["data"]


def test_overlapped_tts_cancel_during_slow_synthesis_and_language_passthrough(
    tmp_path, monkeypatch
) -> None:
    app, svc, calls = _make_test_app(tmp_path, monkeypatch)

    async def slow_synthesize(text: str, _cfg, language: str | None = None):
        calls["tts_languages"].append((text, language))
        await asyncio.sleep(0.3)
        return generate_test_tone_pcm(duration_sec=0.05)

    monkeypatch.setattr(svc.tts, "synthesize", slow_synthesize)

    with TestClient(app) as client:
        client.post("/api/config", json={"preview_before_send": True, "preview_delay_sec": 0.4})

        t0 = time.monotonic()
        res = client.post("/api/speak", json={"text": "Hello world", "language": "en"})
        elapsed = time.monotonic() - t0
        assert res.status_code == 200
        # Overlapped /api/speak returns immediately without waiting for slow TTS
        assert elapsed < 0.15
        assert res.json()["queued"] is True

        # Cancel mid-synthesis -> phone playback must never run
        cancel = client.post("/api/preview/cancel")
        assert cancel.status_code == 200
        assert cancel.json()["cancelled"] is True

        time.sleep(0.45)
        assert len(calls["phone_pcm"]) == 0
        assert calls["tts_languages"][-1] == ("Hello world", "en")


def test_continuous_multi_clause_speech_never_drops_second_clause(
    tmp_path, monkeypatch
) -> None:
    _app, svc, calls = _make_test_app(tmp_path, monkeypatch)
    played_texts: list[str] = []
    clause1_started = asyncio.Event()
    clause2_prefetched_while_speaking = False

    async def fake_transcribe_with_meta(pcm_bytes: bytes, _cfg):
        if pcm_bytes.startswith(b"\x01"):
            return ("第一句长话的前半部分，", "zh")
        return ("紧接着说出的后半部分。", "zh")

    async def slow_stream(text: str, _cfg, language: str | None = None):
        nonlocal clause2_prefetched_while_speaking
        if text == "紧接着说出的后半部分。" and svc.player.is_speaking:
            clause2_prefetched_while_speaking = True
        calls["tts_languages"].append((text, language))
        yield generate_test_tone_pcm(duration_sec=0.05)

    async def slow_play_stream(pcm_iter, on_first_chunk=None, interrupt=False, **_kwargs):
        assert interrupt is False
        svc.player.is_speaking = True
        try:
            async for _chunk in pcm_iter:
                if on_first_chunk is not None:
                    await on_first_chunk()
                clause1_started.set()
                await asyncio.sleep(0.15)
        finally:
            svc.player.is_speaking = False

    monkeypatch.setattr(svc.asr, "transcribe_with_meta", fake_transcribe_with_meta)
    monkeypatch.setattr(svc.tts, "synthesize_stream", slow_stream)
    monkeypatch.setattr(svc.player, "play_pcm_stream", slow_play_stream)

    async def _run():
        await svc.startup()
        try:
            # Clause 1 arrives and begins slow TTS playback
            await svc._on_mic_vad_utterance(b"\x01" * 3200)
            await asyncio.wait_for(clause1_started.wait(), timeout=1.0)
            assert svc.player.is_speaking is True

            # Clause 2 arrives WHILE Clause 1 TTS is still playing!
            await svc._on_mic_vad_utterance(b"\x02" * 3200)

            await asyncio.wait_for(svc._asr_queue.join(), timeout=2.0)
            await asyncio.wait_for(svc._tts_queue.join(), timeout=2.0)
            played_texts.extend(m["text"] for m in svc.messages)
        finally:
            await svc.shutdown()

    asyncio.run(_run())
    assert clause2_prefetched_while_speaking is True
    assert played_texts == ["第一句长话的前半部分，", "紧接着说出的后半部分。"]
    assert [t for t, _ in calls["tts_languages"]] == [
        "第一句长话的前半部分，",
        "紧接着说出的后半部分。",
    ]


def test_stop_speaking_and_bypass_drain_queued_tts(tmp_path, monkeypatch) -> None:
    _app, svc, _calls = _make_test_app(tmp_path, monkeypatch)
    gate = asyncio.Event()
    first_playing = asyncio.Event()

    async def blocked_play_stream(pcm_iter, on_first_chunk=None, **_kwargs):
        async for _chunk in pcm_iter:
            if on_first_chunk is not None:
                await on_first_chunk()
            first_playing.set()
            await gate.wait()

    monkeypatch.setattr(svc.player, "play_pcm_stream", blocked_play_stream)

    async def _run():
        await svc.startup()
        try:
            item1 = await svc.enqueue_tts("句子一", "zh")
            item2 = await svc.enqueue_tts("句子二", "zh")
            item3 = await svc.enqueue_tts("句子三", "zh")
            await asyncio.wait_for(first_playing.wait(), timeout=1.0)
            assert svc._tts_queue.qsize() == 2

            await svc.start_bypass()
            await asyncio.sleep(0.02)
            assert svc._tts_queue.qsize() == 0
            assert svc._asr_queue.qsize() == 0
            assert item1.producer_task is not None
            assert item2.producer_task is not None and item2.producer_task.done()
            assert item3.producer_task is not None and item3.producer_task.done()
        finally:
            gate.set()
            await svc.shutdown()

    asyncio.run(_run())
    assert [m["text"] for m in svc.messages] == ["句子一"]
