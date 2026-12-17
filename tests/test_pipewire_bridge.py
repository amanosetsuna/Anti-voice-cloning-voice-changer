"""Unit tests for PipeWire & BlueZ HFP stream parsing and routing."""

from __future__ import annotations

import asyncio

from backend.audio.pipewire_bridge import (
    FROM_PHONE_SINK,
    TO_PHONE_MONITOR,
    TO_PHONE_SINK,
    PipeWireBridge,
    _is_incoming_phone_profile,
    find_bt_hfp_streams,
    find_bt_phone_cards,
    parse_devices,
    resolve_bypass_mic_source,
    resolve_headphone_sink,
)


def test_parse_devices_filters_internal_sinks_and_monitors() -> None:
    sinks = [
        {"name": TO_PHONE_SINK, "description": "VoiceChanger_To_Phone", "properties": {}},
        {"name": FROM_PHONE_SINK, "description": "VoiceChanger_From_Phone", "properties": {}},
        {
            "name": "alsa_output.usb-headset",
            "description": "USB Headphones",
            "state": "RUNNING",
            "properties": {},
        },
        {
            "name": "bluez_output.AA_BB_CC_DD_EE_FF.1",
            "description": "Pixel 8",
            "state": "IDLE",
            "properties": {"device.api": "bluez5"},
        },
    ]
    sources = [
        {"name": f"{TO_PHONE_SINK}.monitor", "description": "Monitor", "properties": {}},
        {
            "name": "alsa_input.usb-mic",
            "description": "USB Microphone",
            "state": "RUNNING",
            "properties": {},
        },
    ]

    parsed = parse_devices(sinks, sources)
    assert [d["name"] for d in parsed["headphones"]] == [
        "alsa_output.usb-headset",
        "bluez_output.AA_BB_CC_DD_EE_FF.1",
    ]
    assert parsed["headphones"][1]["is_bluetooth"] is True
    assert [d["name"] for d in parsed["mics"]] == ["alsa_input.usb-mic"]


def test_find_bt_phone_cards_and_hfp_streams() -> None:
    cards = [
        {"name": "alsa_card.pci-0000", "properties": {}, "profiles": {"output:analog": {}}},
        {
            "name": "bluez_card.AA_BB_CC_DD_EE_FF",
            "active_profile": "headset-audio-gateway",
            "profiles": {"off": {}, "a2dp-source": {}, "headset-audio-gateway": {}},
            "properties": {"device.description": "Redmi K70", "device.api": "bluez5"},
        },
    ]
    bt_cards = find_bt_phone_cards(cards)
    assert len(bt_cards) == 1
    assert bt_cards[0]["description"] == "Redmi K70"
    assert bt_cards[0]["has_hfp_ag"] is True
    assert bt_cards[0]["is_hfp_ag_active"] is True

    sink_inputs = [
        {
            "index": 41,
            "sink": 99,
            "properties": {
                "node.name": "bluez_input.AA_BB_CC_DD_EE_FF.2",
                "api.bluez5.profile": "headset-audio-gateway",
            },
        },
        {
            "index": 42,
            "sink": 99,
            "properties": {
                "node.name": "bluez_input.AA_BB_CC_DD_EE_FF.3",
                "api.bluez5.profile": "a2dp-source",
            },
        },
    ]
    source_outputs = [
        {
            "index": 55,
            "source": 88,
            "properties": {
                "node.name": "bluez_output.AA_BB_CC_DD_EE_FF.2",
                "api.bluez5.profile": "headset-audio-gateway",
            },
        }
    ]

    hfp_only = find_bt_hfp_streams(sink_inputs, source_outputs, include_a2dp=False)
    assert [s["index"] for s in hfp_only["incoming"]] == [41]
    assert [s["index"] for s in hfp_only["outgoing"]] == [55]

    with_a2dp = find_bt_hfp_streams(sink_inputs, source_outputs, include_a2dp=True)
    assert [s["index"] for s in with_a2dp["incoming"]] == [41, 42]


def test_pipewire_bridge_rebind_moves_streams(monkeypatch) -> None:
    bridge = PipeWireBridge()
    bridge.available = True
    moved_commands: list[tuple[str, ...]] = []

    async def fake_run_pactl(*args: str):
        moved_commands.append(args)
        return (0, "", "")

    async def fake_run_pactl_json(*args: str):
        if args == ("list", "sinks"):
            return [
                {"index": 10, "name": FROM_PHONE_SINK},
                {"index": 57, "name": "alsa_output.usb-headset"},
            ]
        if args == ("list", "sources"):
            return [{"index": 20, "name": TO_PHONE_MONITOR}]
        if args == ("list", "cards"):
            return [
                {
                    "name": "bluez_card.11_22",
                    "active_profile": "headset-audio-gateway",
                    "profiles": {"headset-audio-gateway": {}},
                    "properties": {"device.description": "Android Phone"},
                }
            ]
        if args == ("list", "sink-inputs"):
            return [
                {
                    "index": 101,
                    "sink": 5,
                    "properties": {
                        "node.name": "bluez_input.11_22.0",
                        "api.bluez5.profile": "headset-audio-gateway",
                    },
                }
            ]
        if args == ("list", "source-outputs"):
            return [
                {
                    "index": 202,
                    "source": 6,
                    "properties": {
                        "node.name": "bluez_output.11_22.0",
                        "api.bluez5.profile": "headset-audio-gateway",
                    },
                }
            ]
        return []

    async def fake_run_pactl_with_default(*args: str):
        if args == ("get-default-sink",):
            return (0, "alsa_output.usb-headset", "")
        return await fake_run_pactl(*args)

    monkeypatch.setattr(bridge, "_run_pactl", fake_run_pactl_with_default)
    monkeypatch.setattr(bridge, "_run_pactl_json", fake_run_pactl_json)

    status = asyncio.run(bridge.rebind_bluetooth_streams())
    assert status["incoming_stream_active"] is True
    assert status["outgoing_stream_active"] is True
    assert status["bypass_active"] is False
    assert ("move-sink-input", "101", "alsa_output.usb-headset") in moved_commands
    assert ("set-sink-input-mute", "101", "0") in moved_commands
    assert ("set-sink-input-volume", "101", "100%") in moved_commands
    assert ("move-source-output", "202", TO_PHONE_MONITOR) in moved_commands
    assert ("set-source-output-mute", "202", "0") in moved_commands
    assert ("set-source-output-volume", "202", "100%") in moved_commands


def test_resolve_bypass_mic_source_and_set_bypass(monkeypatch) -> None:
    sources = [
        {"index": 20, "name": TO_PHONE_MONITOR},
        {"index": 30, "name": "alsa_input.usb-mic"},
        {"index": 31, "name": "alsa_input.pci-mic"},
    ]
    assert resolve_bypass_mic_source(sources, configured_mic="alsa_input.pci-mic") == (
        "alsa_input.pci-mic",
        31,
    )
    assert resolve_bypass_mic_source(
        sources, configured_mic="", default_source="alsa_input.usb-mic"
    ) == ("alsa_input.usb-mic", 30)

    bridge = PipeWireBridge()
    bridge.available = True
    moved_commands: list[tuple[str, ...]] = []
    current_source = 20

    async def fake_run_pactl(*args: str):
        nonlocal current_source
        moved_commands.append(args)
        if args == ("get-default-source",):
            return (0, "alsa_input.usb-mic", "")
        if len(args) == 3 and args[0] == "move-source-output":
            for src in sources:
                if src["name"] == args[2]:
                    current_source = src["index"]
        return (0, "", "")

    async def fake_run_pactl_json(*args: str):
        if args == ("list", "sinks"):
            return [{"index": 10, "name": FROM_PHONE_SINK}]
        if args == ("list", "sources"):
            return sources
        if args == ("list", "cards"):
            return []
        if args == ("list", "sink-inputs"):
            return []
        if args == ("list", "source-outputs"):
            return [
                {
                    "index": 202,
                    "source": current_source,
                    "properties": {
                        "node.name": "bluez_output.11_22.0",
                        "api.bluez5.profile": "headset-audio-gateway",
                    },
                }
            ]
        return []

    monkeypatch.setattr(bridge, "_run_pactl", fake_run_pactl)
    monkeypatch.setattr(bridge, "_run_pactl_json", fake_run_pactl_json)

    bypass_status = asyncio.run(bridge.set_bypass(True, mic_source="alsa_input.pci-mic"))
    assert bypass_status["bypass_active"] is True
    assert ("move-source-output", "202", "alsa_input.pci-mic") in moved_commands

    moved_commands.clear()
    restored_status = asyncio.run(bridge.set_bypass(False))
    assert restored_status["bypass_active"] is False
    assert ("move-source-output", "202", TO_PHONE_MONITOR) in moved_commands


def test_resolve_headphone_sink_and_incoming_profile_fallback(monkeypatch) -> None:
    sinks = [
        {"index": 10, "name": FROM_PHONE_SINK, "properties": {}},
        {"index": 11, "name": TO_PHONE_SINK, "properties": {}},
        {"index": 57, "name": "alsa_output.usb-headset", "properties": {}},
        {"index": 61, "name": "alsa_output.pci-analog", "properties": {}},
        {"index": 99, "name": "bluez_output.bt-speaker", "properties": {"device.api": "bluez5"}},
    ]
    assert resolve_headphone_sink(
        sinks, configured_headphone="alsa_output.pci-analog", default_sink="alsa_output.usb-headset"
    ) == ("alsa_output.pci-analog", 61)
    assert resolve_headphone_sink(
        sinks, configured_headphone="", default_sink="alsa_output.usb-headset"
    ) == ("alsa_output.usb-headset", 57)
    assert resolve_headphone_sink(sinks, configured_headphone="", default_sink=FROM_PHONE_SINK) == (
        "alsa_output.usb-headset",
        57,
    )

    assert _is_incoming_phone_profile({"device.api": "bluez5"}, include_a2dp=False) is True
    assert (
        _is_incoming_phone_profile(
            {"api.bluez5.profile": "a2dp-source", "device.api": "bluez5"},
            include_a2dp=False,
        )
        is False
    )
    assert (
        _is_incoming_phone_profile(
            {"api.bluez5.profile": "a2dp-source", "device.api": "bluez5"},
            include_a2dp=True,
        )
        is True
    )

    bridge = PipeWireBridge()
    bridge.available = True
    cmds: list[tuple[str, ...]] = []

    async def fake_run_pactl(*args: str):
        cmds.append(args)
        if args == ("get-default-sink",):
            return (0, "alsa_output.usb-headset", "")
        return (0, "", "")

    async def fake_run_pactl_json(*args: str):
        if args == ("list", "sinks"):
            return sinks
        if args == ("list", "sink-inputs"):
            return [
                {
                    "index": 101,
                    "sink": 57,
                    "properties": {
                        "node.name": "bluez_input.11_22.0",
                        "api.bluez5.profile": "headset-audio-gateway",
                    },
                }
            ]
        return []

    monkeypatch.setattr(bridge, "_run_pactl", fake_run_pactl)
    monkeypatch.setattr(bridge, "_run_pactl_json", fake_run_pactl_json)
    asyncio.run(bridge.update_monitor_loopback(enabled=False, volume=65))
    assert ("set-sink-input-mute", "101", "1") in cmds
    assert ("set-sink-input-volume", "101", "65%") in cmds
