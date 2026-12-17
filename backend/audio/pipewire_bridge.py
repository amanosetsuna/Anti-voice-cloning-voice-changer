"""PipeWire & BlueZ HFP virtual sink bridge for two-way Android phone call audio."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

TO_PHONE_SINK = "voicechanger_to_phone"
FROM_PHONE_SINK = "voicechanger_from_phone"
TO_PHONE_MONITOR = f"{TO_PHONE_SINK}.monitor"
FROM_PHONE_MONITOR = f"{FROM_PHONE_SINK}.monitor"

_INTERNAL_SINKS = {TO_PHONE_SINK, FROM_PHONE_SINK}


def is_wireplumber_hfp_configured() -> bool:
    """Return True if our WirePlumber BlueZ HFP drop-in config exists."""
    candidates = [
        Path.home() / ".config/wireplumber/wireplumber.conf.d/51-voicechanger-hfp.conf",
        Path("/etc/wireplumber/wireplumber.conf.d/51-voicechanger-hfp.conf"),
    ]
    return any(p.is_file() for p in candidates)


def parse_devices(
    sinks_json: list[dict[str, Any]],
    sources_json: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Extract user-facing microphones and headphones from `pactl -f json` outputs."""
    headphones: list[dict[str, Any]] = []
    for item in sinks_json:
        name = item.get("name") or ""
        if not name or name in _INTERNAL_SINKS:
            continue
        props = item.get("properties") or {}
        desc = item.get("description") or props.get("node.description") or name
        is_bt = "bluez" in name or props.get("device.api") == "bluez5"
        headphones.append(
            {
                "name": name,
                "description": desc,
                "is_bluetooth": is_bt,
                "state": item.get("state", "UNKNOWN"),
            }
        )

    mics: list[dict[str, Any]] = []
    for item in sources_json:
        name = item.get("name") or ""
        if not name or name.endswith(".monitor"):
            continue
        props = item.get("properties") or {}
        desc = item.get("description") or props.get("node.description") or name
        is_bt = "bluez" in name or props.get("device.api") == "bluez5"
        mics.append(
            {
                "name": name,
                "description": desc,
                "is_bluetooth": is_bt,
                "state": item.get("state", "UNKNOWN"),
            }
        )

    return {"mics": mics, "headphones": headphones}


def find_bt_phone_cards(cards_json: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return connected Bluetooth audio cards and whether HFP Audio Gateway is available."""
    cards: list[dict[str, Any]] = []
    for item in cards_json:
        name = item.get("name") or ""
        props = item.get("properties") or {}
        if not name.startswith("bluez_card.") and props.get("device.api") != "bluez5":
            continue
        profiles = list((item.get("profiles") or {}).keys())
        active_profile = item.get("active_profile") or ""
        desc = (
            props.get("device.description")
            or props.get("device.alias")
            or props.get("device.nick")
            or name
        )
        has_hfp_ag = any(
            "headset-audio-gateway" in p or "audio-gateway" in p or "hfp_ag" in p
            for p in profiles
        )
        cards.append(
            {
                "name": name,
                "description": desc,
                "active_profile": active_profile,
                "profiles": profiles,
                "has_hfp_ag": has_hfp_ag,
                "is_hfp_ag_active": (
                    "headset-audio-gateway" in active_profile
                    or "audio-gateway" in active_profile
                ),
            }
        )
    return cards


def _is_incoming_phone_profile(props: dict[str, Any], include_a2dp: bool) -> bool:
    profile = (props.get("api.bluez5.profile") or props.get("bluetooth.protocol") or "").lower()
    factory = (props.get("factory.name") or "").lower()
    if any(tok in profile for tok in ("headset-audio-gateway", "audio-gateway", "hfp", "hsp")):
        return True
    if "sco" in factory:
        return True
    if not profile and props.get("device.api") == "bluez5":
        return True
    if include_a2dp and "a2dp" in profile:
        return True
    return False


def _is_outgoing_phone_profile(props: dict[str, Any]) -> bool:
    profile = (props.get("api.bluez5.profile") or props.get("bluetooth.protocol") or "").lower()
    factory = (props.get("factory.name") or "").lower()
    if any(tok in profile for tok in ("headset-audio-gateway", "audio-gateway", "hfp", "hsp")):
        return True
    if "sco" in factory:
        return True
    if not profile and props.get("device.api") == "bluez5":
        return True
    return False


def find_bt_hfp_streams(
    sink_inputs_json: list[dict[str, Any]],
    source_outputs_json: list[dict[str, Any]],
    include_a2dp: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Identify BlueZ phone incoming (sink-inputs) and outgoing (source-outputs) streams."""
    incoming: list[dict[str, Any]] = []
    for item in sink_inputs_json:
        props = item.get("properties") or {}
        node_name = props.get("node.name") or ""
        if not node_name.startswith("bluez_input."):
            continue
        if not _is_incoming_phone_profile(props, include_a2dp=include_a2dp):
            continue
        incoming.append(
            {
                "index": int(item["index"]),
                "node_name": node_name,
                "profile": props.get("api.bluez5.profile") or "",
                "sink": item.get("sink"),
            }
        )

    outgoing: list[dict[str, Any]] = []
    for item in source_outputs_json:
        props = item.get("properties") or {}
        node_name = props.get("node.name") or ""
        if not node_name.startswith("bluez_output."):
            continue
        if not _is_outgoing_phone_profile(props):
            continue
        outgoing.append(
            {
                "index": int(item["index"]),
                "node_name": node_name,
                "profile": props.get("api.bluez5.profile") or "",
                "source": item.get("source"),
            }
        )

    return {"incoming": incoming, "outgoing": outgoing}


def resolve_bypass_mic_source(
    sources_json: list[dict[str, Any]],
    configured_mic: str = "",
    default_source: str = "",
) -> tuple[str, int | None]:
    """Choose the physical microphone source name & index for raw-voice bypass."""
    by_name = {
        str(s.get("name")): s
        for s in sources_json
        if s.get("name") and not str(s.get("name")).endswith(".monitor")
    }
    for candidate in (configured_mic.strip(), default_source.strip()):
        if candidate and not candidate.endswith(".monitor"):
            matched = by_name.get(candidate)
            if matched is not None:
                return (candidate, matched.get("index"))
            if candidate == configured_mic.strip():
                return (candidate, None)

    for name, src in by_name.items():
        return (name, src.get("index"))

    if default_source and not default_source.endswith(".monitor"):
        return (default_source, None)
    return ("@DEFAULT_SOURCE@", None)


def resolve_headphone_sink(
    sinks_json: list[dict[str, Any]],
    configured_headphone: str = "",
    default_sink: str = "",
) -> tuple[str, int | None]:
    """Choose the real hardware headphone sink (never an internal null sink) for caller audio."""
    by_name = {
        str(s.get("name")): s
        for s in sinks_json
        if s.get("name") and str(s.get("name")) not in _INTERNAL_SINKS
    }
    for candidate in (configured_headphone.strip(), default_sink.strip()):
        if candidate and candidate not in _INTERNAL_SINKS:
            matched = by_name.get(candidate)
            if matched is not None:
                return (candidate, matched.get("index"))
            if candidate == configured_headphone.strip():
                return (candidate, None)

    for name, sink in by_name.items():
        props = sink.get("properties") or {}
        if "bluez" not in name and props.get("device.api") != "bluez5":
            return (name, sink.get("index"))

    for name, sink in by_name.items():
        return (name, sink.get("index"))

    if default_sink and default_sink not in _INTERNAL_SINKS:
        return (default_sink, None)
    return ("@DEFAULT_SINK@", None)


class PipeWireBridge:
    """Manages PipeWire null sinks, headphone loopback, and automatic BlueZ HFP stream routing."""

    def __init__(
        self,
        on_status_change: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> None:
        self.available: bool = False
        self.include_a2dp: bool = False
        self.bypass_active: bool = False
        self.bypass_mic_source: str = ""
        self.on_status_change = on_status_change
        self._lock = asyncio.Lock()
        self._loaded_sink_modules: list[int] = []
        self._loopback_module_id: int | None = None
        self._monitor_enabled: bool = True
        self._monitor_headphone_sink: str = ""
        self._monitor_volume: int = 100
        self._subscribe_task: asyncio.Task[None] | None = None
        self._subscribe_proc: asyncio.subprocess.Process | None = None
        self._last_status: dict[str, Any] = {
            "pipewire_available": False,
            "wireplumber_hfp_configured": is_wireplumber_hfp_configured(),
            "bt_cards": [],
            "incoming_stream_active": False,
            "outgoing_stream_active": False,
            "routed_incoming_ids": [],
            "routed_outgoing_ids": [],
            "bypass_active": False,
        }

    async def _run_pactl(self, *args: str) -> tuple[int, str, str]:
        try:
            proc = await asyncio.create_subprocess_exec(
                "pactl",
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await proc.communicate()
            return (
                proc.returncode or 0,
                stdout_b.decode("utf-8", errors="replace").strip(),
                stderr_b.decode("utf-8", errors="replace").strip(),
            )
        except FileNotFoundError:
            return (127, "", "pactl not found")
        except Exception as exc:
            return (1, "", str(exc))

    async def _run_pactl_json(self, *args: str) -> list[dict[str, Any]]:
        rc, out, _ = await self._run_pactl("-f", "json", *args)
        if rc != 0 or not out:
            return []
        try:
            data = json.loads(out)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    async def start(
        self,
        monitor_caller_audio: bool = True,
        headphone_sink: str = "",
        caller_volume: int = 100,
        include_a2dp: bool = False,
    ) -> dict[str, Any]:
        """Initialize virtual PipeWire sinks and start Bluetooth HFP stream watcher."""
        self.include_a2dp = include_a2dp
        rc, _, err = await self._run_pactl("info")
        if rc != 0:
            logger.warning("PipeWire/Pulse server unavailable: %s", err)
            self.available = False
            self._last_status = {
                "pipewire_available": False,
                "wireplumber_hfp_configured": is_wireplumber_hfp_configured(),
                "bt_cards": [],
                "incoming_stream_active": False,
                "outgoing_stream_active": False,
                "routed_incoming_ids": [],
                "routed_outgoing_ids": [],
                "bypass_active": self.bypass_active,
            }
            return dict(self._last_status)

        self.available = True
        self._monitor_enabled = bool(monitor_caller_audio)
        self._monitor_headphone_sink = headphone_sink
        self._monitor_volume = max(0, min(150, int(caller_volume)))
        await self._ensure_virtual_sinks()
        await self._unload_stale_loopbacks()
        status = await self.rebind_bluetooth_streams(include_a2dp=include_a2dp)

        if self._subscribe_task is None or self._subscribe_task.done():
            self._subscribe_task = asyncio.create_task(self._subscribe_loop())
        return status

    async def _unload_stale_loopbacks(self) -> None:
        if self._loopback_module_id is not None:
            await self._run_pactl("unload-module", str(self._loopback_module_id))
            self._loopback_module_id = None

        modules = await self._run_pactl_json("list", "modules")
        for mod in modules:
            if mod.get("name") == "module-loopback":
                arg = str(mod.get("argument") or "")
                if f"source={FROM_PHONE_MONITOR}" in arg:
                    await self._run_pactl("unload-module", str(mod["index"]))

    async def _ensure_virtual_sinks(self) -> None:
        sinks = await self._run_pactl_json("list", "sinks")
        existing = {item.get("name") for item in sinks}

        if TO_PHONE_SINK not in existing:
            rc, out, err = await self._run_pactl(
                "load-module",
                "module-null-sink",
                f"sink_name={TO_PHONE_SINK}",
                "sink_properties=device.description=VoiceChanger_To_Phone",
            )
            if rc == 0 and out.strip().isdigit():
                self._loaded_sink_modules.append(int(out.strip()))
            else:
                logger.warning("Failed to load null sink %s: %s", TO_PHONE_SINK, err)

        await self._run_pactl("set-sink-mute", TO_PHONE_SINK, "0")
        await self._run_pactl("set-sink-volume", TO_PHONE_SINK, "100%")
        await self._run_pactl("set-source-mute", TO_PHONE_MONITOR, "0")
        await self._run_pactl("set-source-volume", TO_PHONE_MONITOR, "100%")

    async def update_monitor_loopback(
        self,
        enabled: bool,
        headphone_sink: str = "",
        volume: int = 100,
    ) -> None:
        """Route incoming Bluetooth audio directly to user's hardware headphones with mute/volume control."""
        self._monitor_enabled = bool(enabled)
        self._monitor_headphone_sink = headphone_sink
        self._monitor_volume = max(0, min(150, int(volume)))
        if not self.available:
            return

        async with self._lock:
            await self._unload_stale_loopbacks()

        await self.rebind_bluetooth_streams()

    async def list_devices(self) -> dict[str, list[dict[str, Any]]]:
        """Return filtered microphones and headphones."""
        if not self.available:
            return {"mics": [], "headphones": []}
        sinks, sources = await asyncio.gather(
            self._run_pactl_json("list", "sinks"),
            self._run_pactl_json("list", "sources"),
        )
        return parse_devices(sinks, sources)

    async def set_bypass(self, active: bool, mic_source: str = "") -> dict[str, Any]:
        """Switch outgoing phone mic between VoiceChanger TTS sink and physical mic."""
        self.bypass_active = active
        if mic_source:
            self.bypass_mic_source = mic_source
        if not self.available:
            self._last_status = {**self._last_status, "bypass_active": active}
            return dict(self._last_status)
        return await self.rebind_bluetooth_streams()

    async def rebind_bluetooth_streams(
        self, include_a2dp: bool | None = None
    ) -> dict[str, Any]:
        """Find active BlueZ phone call streams and route them to VoiceChanger or bypass mic."""
        if include_a2dp is not None:
            self.include_a2dp = include_a2dp

        if not self.available:
            return dict(self._last_status)

        async with self._lock:
            sinks, sources, cards, sink_inputs, source_outputs = await asyncio.gather(
                self._run_pactl_json("list", "sinks"),
                self._run_pactl_json("list", "sources"),
                self._run_pactl_json("list", "cards"),
                self._run_pactl_json("list", "sink-inputs"),
                self._run_pactl_json("list", "source-outputs"),
            )

            from_sink_idx = next(
                (s.get("index") for s in sinks if s.get("name") == FROM_PHONE_SINK),
                None,
            )

            default_sink = ""
            if not self._monitor_headphone_sink:
                rc, out, _ = await self._run_pactl("get-default-sink")
                if rc == 0:
                    default_sink = out.strip()
            target_hp_name, target_hp_idx = resolve_headphone_sink(
                sinks,
                configured_headphone=self._monitor_headphone_sink,
                default_sink=default_sink,
            )

            target_source_name = TO_PHONE_MONITOR
            target_source_idx = next(
                (s.get("index") for s in sources if s.get("name") == TO_PHONE_MONITOR),
                None,
            )
            if self.bypass_active:
                default_source = ""
                if not self.bypass_mic_source:
                    rc, out, _ = await self._run_pactl("get-default-source")
                    if rc == 0:
                        default_source = out.strip()
                target_source_name, target_source_idx = resolve_bypass_mic_source(
                    sources,
                    configured_mic=self.bypass_mic_source,
                    default_source=default_source,
                )

            bt_cards = find_bt_phone_cards(cards)
            streams = find_bt_hfp_streams(
                sink_inputs,
                source_outputs,
                include_a2dp=self.include_a2dp,
            )

            routed_in: list[int] = []
            matched_in_ids: set[int] = set()
            for s_in in streams["incoming"]:
                idx = s_in["index"]
                matched_in_ids.add(idx)
                if target_hp_idx is None or s_in.get("sink") != target_hp_idx:
                    rc, _, err = await self._run_pactl(
                        "move-sink-input", str(idx), target_hp_name
                    )
                    if rc != 0:
                        logger.debug("move-sink-input %s failed: %s", idx, err)
                await self._run_pactl(
                    "set-sink-input-mute", str(idx), "0" if self._monitor_enabled else "1"
                )
                await self._run_pactl(
                    "set-sink-input-volume", str(idx), f"{self._monitor_volume}%"
                )
                routed_in.append(idx)

            # Evacuate any BlueZ stream stranded on a legacy dead null-sink
            if from_sink_idx is not None:
                for item in sink_inputs:
                    idx = int(item["index"])
                    if idx in matched_in_ids or item.get("sink") != from_sink_idx:
                        continue
                    props = item.get("properties") or {}
                    node_name = props.get("node.name") or ""
                    if node_name.startswith("bluez_input."):
                        await self._run_pactl("move-sink-input", str(idx), target_hp_name)

            routed_out: list[int] = []
            for s_out in streams["outgoing"]:
                idx = s_out["index"]
                if target_source_idx is None or s_out.get("source") != target_source_idx:
                    rc, _, err = await self._run_pactl(
                        "move-source-output", str(idx), target_source_name
                    )
                    if rc != 0:
                        logger.debug("move-source-output %s failed: %s", idx, err)
                await self._run_pactl("set-source-output-mute", str(idx), "0")
                await self._run_pactl("set-source-output-volume", str(idx), "100%")
                routed_out.append(idx)

            status = {
                "pipewire_available": True,
                "wireplumber_hfp_configured": is_wireplumber_hfp_configured(),
                "bt_cards": bt_cards,
                "incoming_stream_active": len(routed_in) > 0,
                "outgoing_stream_active": len(routed_out) > 0,
                "routed_incoming_ids": routed_in,
                "routed_outgoing_ids": routed_out,
                "bypass_active": self.bypass_active,
            }
            self._last_status = status
            return dict(status)

    def get_status(self) -> dict[str, Any]:
        return dict(self._last_status)

    async def _subscribe_loop(self) -> None:
        """Listen to `pactl subscribe` and re-route BlueZ HFP streams automatically."""
        debounce_task: asyncio.Task[None] | None = None

        async def _debounced_rebind() -> None:
            await asyncio.sleep(0.25)
            prev = self._last_status
            status = await self.rebind_bluetooth_streams()
            if self.on_status_change and status != prev:
                try:
                    await self.on_status_change(status)
                except Exception:
                    logger.exception("on_status_change callback failed")

        while self.available:
            try:
                self._subscribe_proc = await asyncio.create_subprocess_exec(
                    "pactl",
                    "subscribe",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                assert self._subscribe_proc.stdout is not None
                while True:
                    line_b = await self._subscribe_proc.stdout.readline()
                    if not line_b:
                        break
                    line = line_b.decode("utf-8", errors="replace").lower()
                    if any(
                        kw in line
                        for kw in ("sink-input", "source-output", "card", "sink", "source")
                    ):
                        if debounce_task and not debounce_task.done():
                            debounce_task.cancel()
                        debounce_task = asyncio.create_task(_debounced_rebind())
            except asyncio.CancelledError:
                if debounce_task and not debounce_task.done():
                    debounce_task.cancel()
                break
            except Exception:
                logger.exception("pactl subscribe loop error")
                await asyncio.sleep(2.0)

    async def stop(self) -> None:
        """Stop background watcher and unload PipeWire modules created by this session."""
        if self._subscribe_task and not self._subscribe_task.done():
            self._subscribe_task.cancel()
            try:
                await self._subscribe_task
            except asyncio.CancelledError:
                pass
        self._subscribe_task = None

        if self._subscribe_proc and self._subscribe_proc.returncode is None:
            self._subscribe_proc.terminate()
            try:
                await asyncio.wait_for(self._subscribe_proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                self._subscribe_proc.kill()
        self._subscribe_proc = None

        if self.available:
            if self._loopback_module_id is not None:
                await self._run_pactl("unload-module", str(self._loopback_module_id))
                self._loopback_module_id = None
            for mod_id in reversed(self._loaded_sink_modules):
                await self._run_pactl("unload-module", str(mod_id))
            self._loaded_sink_modules.clear()
