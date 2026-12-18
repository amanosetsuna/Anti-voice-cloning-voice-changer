(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    config: null,
    devices: { mics: [], headphones: [] },
    btStatus: null,
    edgeVoices: [],
    isRecording: false,
    isSpeaking: false,
    bypassActive: false,
    bypassLocked: false,
    pendingPreview: null,
    previewTimer: null,
    messages: [],
    spaceBypassHeld: false,
    pointerBypassHeld: false,
    ws: null,
  };

  // --- Toast Notifications ---
  let toastTimer = null;
  function showToast(msg, isError = false) {
    const el = $("toast-banner");
    el.textContent = msg;
    el.classList.remove("hidden", "toast-error");
    if (isError) el.classList.add("toast-error");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 4500);
  }

  // --- API Helper ---
  async function api(path, options = {}) {
    const resp = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || `HTTP ${resp.status}`);
    }
    return data;
  }

  // --- WebSocket Connection ---
  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws`);
    state.ws = ws;

    ws.onopen = () => {
      const pill = $("pill-ws");
      pill.textContent = "WS 已连接";
      pill.className = "pill pill-ok";
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      switch (msg.type) {
        case "state":
          applySnapshot(msg.data);
          break;
        case "levels":
          updateLevels(msg.mic || 0, msg.caller || 0);
          break;
        case "bt_status":
          state.btStatus = msg.data;
          renderStatusPills();
          break;
        case "asr_status":
          renderAsrStage(msg.stage, msg.detail, msg);
          break;
        case "recording":
          state.isRecording = Boolean(msg.is_recording);
          renderPttButton();
          break;
        case "speaking":
          state.isSpeaking = Boolean(msg.is_speaking);
          $("btn-stop-speak").disabled = !state.isSpeaking && !state.pendingPreview;
          break;
        case "bypass":
          state.bypassActive = Boolean(msg.active);
          if (!state.bypassActive) {
            state.bypassLocked = false;
            state.spaceBypassHeld = false;
            state.pointerBypassHeld = false;
          } else if (!state.spaceBypassHeld && !state.pointerBypassHeld) {
            state.bypassLocked = true;
          }
          renderBypassState();
          break;
        case "preview_pending":
          startPreviewCountdown(
            msg.id,
            msg.text,
            msg.delay_sec,
            msg.delay_sec,
            Boolean(msg.synthesizing)
          );
          break;
        case "preview_audio_ready":
          if (state.pendingPreview && state.pendingPreview.id === msg.id) {
            $("preview-badge").textContent = msg.tts_ms
              ? `耳机预览中 (TTS ${msg.tts_ms}ms)`
              : "耳机预览中";
          }
          break;
        case "preview_cleared":
          clearPreviewCountdown();
          break;
        case "draft_text":
          $("txt-composer").value = msg.text || "";
          break;
        case "message":
          appendMessage(msg.data);
          break;
        case "config":
          state.config = msg.data;
          syncControlsFromConfig();
          break;
        case "error":
          showToast(msg.message || "发生错误", true);
          break;
      }
    };

    ws.onclose = () => {
      const pill = $("pill-ws");
      pill.textContent = "WS 已断开，重连中...";
      pill.className = "pill pill-bad";
      setTimeout(connectWebSocket, 1500);
    };
  }

  function applySnapshot(snap) {
    state.config = snap.config;
    state.devices = snap.devices || { mics: [], headphones: [] };
    state.btStatus = snap.bt_status;
    state.edgeVoices = snap.edge_voices || [];
    state.isRecording = Boolean(snap.is_recording);
    state.isSpeaking = Boolean(snap.is_speaking);
    state.bypassActive = Boolean(snap.bypass_active);
    state.bypassLocked = Boolean(snap.bypass_active);
    state.messages = snap.messages || [];

    renderStatusPills();
    renderBypassState();
    renderDevices();
    renderVoices();
    syncControlsFromConfig();
    renderMessages();
    renderPttButton();

    if (snap.pending_preview) {
      startPreviewCountdown(
        snap.pending_preview.id,
        snap.pending_preview.text,
        snap.pending_preview.delay_sec,
        snap.pending_preview.remaining_sec
      );
    } else {
      clearPreviewCountdown();
    }

    $("btn-stop-speak").disabled = !state.isSpeaking && !state.pendingPreview;
    if (snap.asr_status) {
      renderAsrStage(snap.asr_status.stage, snap.asr_status.detail, snap.asr_status);
    }
  }

  // --- Preview Countdown ---
  function startPreviewCountdown(id, text, totalSec, remainingSec, synthesizing = false) {
    clearPreviewCountdown();
    const totalMs = Math.max(100, Number(totalSec || 2.0) * 1000);
    const remMs = Math.max(0, Number(remainingSec ?? totalSec ?? 2.0) * 1000);
    const deadline = performance.now() + remMs;

    state.pendingPreview = { id, text, totalMs, deadline };
    $("preview-badge").textContent = synthesizing ? "合成预览中..." : "耳机预览中";
    $("preview-text").textContent = text;
    $("preview-banner").classList.remove("hidden");
    $("btn-stop-speak").disabled = false;

    const tick = () => {
      if (!state.pendingPreview) return;
      const leftMs = Math.max(0, state.pendingPreview.deadline - performance.now());
      const leftSec = (leftMs / 1000).toFixed(1);
      const pct = Math.max(0, Math.min(100, (leftMs / state.pendingPreview.totalMs) * 100));
      $("preview-countdown").textContent = `将在 ${leftSec}s 后发往手机`;
      $("preview-progress-bar").style.width = `${pct}%`;
      if (leftMs <= 0) {
        clearInterval(state.previewTimer);
        state.previewTimer = null;
      }
    };

    tick();
    state.previewTimer = setInterval(tick, 50);
  }

  function clearPreviewCountdown() {
    if (state.previewTimer) {
      clearInterval(state.previewTimer);
      state.previewTimer = null;
    }
    state.pendingPreview = null;
    $("preview-banner").classList.add("hidden");
    $("btn-stop-speak").disabled = !state.isSpeaking;
  }

  // --- Rendering ---
  function renderBypassState() {
    const modePill = $("pill-mode");
    const btn = $("btn-bypass");
    const label = $("bypass-label");
    const sub = $("bypass-sub");
    const lockBar = $("bypass-lock-bar");
    const vcToggle = $("chk-voicechanger-enabled");
    const vcTitle = $("switch-vc-title");
    const vcHint = $("switch-vc-hint");

    const locked = Boolean(state.bypassLocked && state.bypassActive);
    vcToggle.checked = !state.bypassLocked;
    lockBar.classList.toggle("bypass-locked", state.bypassLocked);

    if (state.bypassLocked) {
      vcTitle.textContent = "变声总开关（已关闭 · 原声直通中）";
      vcHint.textContent = "当前持续原声直通，可自由切换窗口，无需按住空格";
    } else {
      vcTitle.textContent = "变声总开关（已开启）";
      vcHint.textContent = "关闭后持续保持原声直通，无需一直按住空格键";
    }

    if (state.bypassActive) {
      btn.classList.add("bypass-active");
      if (locked) {
        modePill.textContent = "原声直通（已暂停变声）";
        modePill.className = "pill pill-bad";
        label.textContent = "原声直通已锁定 — 点击恢复变声模式";
        sub.textContent = "当前你的真实麦克风持续直通手机（可切窗口），点击此按钮或打开上方总开关恢复变声";
      } else {
        modePill.textContent = "原声直通（临时按住）";
        modePill.className = "pill pill-bad";
        label.textContent = "正在临时原声直通 — 松开恢复变声";
        sub.textContent = "当前你的真实麦克风直接连通手机，松开即恢复变声模式";
      }
    } else {
      modePill.textContent = "变声模式中";
      modePill.className = "pill pill-ok";
      btn.classList.remove("bypass-active");
      label.textContent = "变声模式已开启 — 按住临时原声直通（空格键）";
      sub.textContent = "按住期间临时直通原声，松开即恢复；需长时间原声请直接关闭上方总开关";
    }
  }

  function renderStatusPills() {
    const bt = state.btStatus;
    if (!bt) return;

    const pwPill = $("pill-pw");
    if (bt.pipewire_available) {
      pwPill.textContent = "PipeWire 就绪";
      pwPill.className = "pill pill-ok";
    } else {
      pwPill.textContent = "PipeWire 未连接";
      pwPill.className = "pill pill-bad";
    }

    const btPill = $("pill-bt");
    const streamTag = $("caller-stream-tag");
    const cards = bt.bt_cards || [];
    const cardLabel = cards.length > 0 ? cards[0].description : "未发现蓝牙手机";

    if (bt.incoming_stream_active && bt.outgoing_stream_active) {
      btPill.textContent = `通话已接管 · ${cardLabel}`;
      btPill.className = "pill pill-ok";
      streamTag.textContent = bt.bypass_active ? "来电已接管 / 上行原声直通" : "双向变声通道已接管";
    } else if (bt.incoming_stream_active || bt.outgoing_stream_active) {
      btPill.textContent = `部分接管 · ${cardLabel}`;
      btPill.className = "pill pill-warn";
      streamTag.textContent = bt.incoming_stream_active ? "已捕获来电音频" : "已接管上行麦";
    } else if (cards.length > 0) {
      const hfpReady = cards.some((c) => c.has_hfp_ag || c.is_hfp_ag_active);
      btPill.textContent = hfpReady
        ? `已连蓝牙 (${cardLabel}) · 等待通话`
        : `已连蓝牙 (${cardLabel}) · 缺 HFP 网关`;
      btPill.className = hfpReady ? "pill pill-ok" : "pill pill-warn";
      streamTag.textContent = "等待电话接通";
    } else {
      btPill.textContent = "未连接蓝牙手机";
      btPill.className = "pill pill-warn";
      streamTag.textContent = "等待蓝牙连接";
    }

    const hfpWarn = $("pill-hfp-warn");
    if (bt.wireplumber_hfp_configured === false) {
      hfpWarn.classList.remove("hidden");
    } else {
      hfpWarn.classList.add("hidden");
    }
  }

  function updateLevels(micRms, callerRms) {
    const toPct = (rms) => Math.min(100, Math.round(Math.pow(rms * 5.5, 0.7) * 100));
    $("vu-mic").style.width = `${toPct(micRms)}%`;
    $("vu-caller").style.width = `${toPct(callerRms)}%`;
  }

  function renderAsrStage(stage, detail, meta = null) {
    const tag = $("asr-stage-tag");
    const defaultLabel =
      state.config && state.config.capture_mode === "vad" ? "自动检测中" : "就绪";
    const metrics = [];
    if (meta && meta.last_detected_lang) metrics.push(meta.last_detected_lang);
    if (meta && typeof meta.last_asr_ms === "number") metrics.push(`ASR ${meta.last_asr_ms}ms`);
    if (meta && typeof meta.last_tts_ms === "number") metrics.push(`TTS ${meta.last_tts_ms}ms`);
    if (meta && meta.tts_queue_size > 0) metrics.push(`队列中 ${meta.tts_queue_size} 条`);
    const suffix = metrics.length ? ` · ${metrics.join(" | ")}` : "";
    const map = {
      idle: `${detail || defaultLabel}${suffix}`,
      loading: detail || "正在预热本地 ASR 模型...",
      transcribing: detail || "正在识别语音...",
      synthesizing: detail || "正在合成预览音频...",
      error: detail || "引擎错误",
    };
    tag.textContent = map[stage] || `${defaultLabel}${suffix}`;
  }

  function syncControlsFromConfig() {
    const c = state.config;
    if (!c) return;

    $("chk-monitor-caller").checked = Boolean(c.monitor_caller_audio);
    $("chk-caller-asr").checked = Boolean(c.caller_asr_enabled);
    $("chk-auto-send").checked = Boolean(c.auto_send_after_asr);

    const phoneVol = c.phone_output_volume ?? 180;
    const sideVol = c.sidetone_volume ?? 50;
    $("quick-phone-vol").value = phoneVol;
    $("lbl-quick-phone-vol").textContent = `${phoneVol}%`;
    $("quick-sidetone").checked = Boolean(c.sidetone_enabled);
    $("quick-sidetone-vol").value = sideVol;
    $("lbl-quick-sidetone-vol").textContent = `${sideVol}%`;
    $("quick-voice-select").value = c.edge_voice;

    const previewOn = Boolean(c.preview_before_send) && Number(c.preview_delay_sec) > 0;
    $("btn-speak").textContent = previewOn
      ? "预览并发送到手机 (Ctrl+Enter)"
      : "发送到手机 (Ctrl+Enter)";
    $("btn-speak-immediate").classList.toggle("hidden", !previewOn);

    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === c.capture_mode);
    });
    renderPttButton();
    renderQuickReplies();
    populateSettingsForm();
  }

  function renderPttButton() {
    const btn = $("btn-ptt");
    const label = $("ptt-label");
    const mode = state.config ? state.config.capture_mode : "vad";

    btn.classList.remove("recording", "hidden");

    if (mode === "vad") {
      btn.classList.add("hidden");
      return;
    }

    if (state.isRecording) {
      btn.classList.add("recording");
      label.textContent =
        mode === "ptt" ? "正在录音... 松开结束并识别" : "正在录音... 点击停止并识别";
      return;
    }

    label.textContent = mode === "ptt" ? "按住这里手动录音" : "点击开始手动录音";
  }

  function renderQuickReplies() {
    const container = $("quick-replies");
    container.innerHTML = "";
    const list = (state.config && state.config.quick_replies) || [];
    list.forEach((text) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quick-chip";
      btn.textContent = text;
      btn.onclick = () => speakText(text, false);
      container.appendChild(btn);
    });
  }

  function renderMessages() {
    const feed = $("chat-feed");
    feed.innerHTML = "";
    if (!state.messages.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent =
        "当前默认处于「边说边播变声模式」：长句说到约 2.2 秒会在换气停顿处（或最长 4.5 秒音谷处）自动分段识别并并行预合成 TTS，你继续往下说无需等待；按住大按钮或空格键可随时切换为原声直通。";
      feed.appendChild(empty);
      return;
    }
    state.messages.forEach((m) => feed.appendChild(buildMessageEl(m)));
    feed.scrollTop = feed.scrollHeight;
  }

  function appendMessage(msg) {
    state.messages.push(msg);
    const feed = $("chat-feed");
    const empty = feed.querySelector(".empty-state");
    if (empty) empty.remove();
    feed.appendChild(buildMessageEl(msg));
    feed.scrollTop = feed.scrollHeight;
  }

  function buildMessageEl(msg) {
    const row = document.createElement("div");
    row.className = `bubble-row ${msg.role}`;

    const meta = document.createElement("div");
    meta.className = "bubble-meta";
    const who = msg.role === "caller" ? "对方来电" : "我 (TTS 已发往手机)";
    meta.textContent = `${who} · ${msg.timestamp || ""}`;

    if (msg.role === "me") {
      const replay = document.createElement("button");
      replay.type = "button";
      replay.className = "replay-btn";
      replay.textContent = "重播";
      replay.onclick = () => speakText(msg.text, false);
      meta.appendChild(replay);
    }

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = msg.text;

    row.appendChild(meta);
    row.appendChild(bubble);
    return row;
  }

  function renderDevices() {
    const micSel = $("cfg-mic");
    const hpSel = $("cfg-headphone");
    micSel.innerHTML = '<option value="">系统默认麦克风 (@DEFAULT_SOURCE@)</option>';
    hpSel.innerHTML = '<option value="">系统默认耳机/扬声器 (@DEFAULT_SINK@)</option>';

    (state.devices.mics || []).forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d.name;
      opt.textContent = d.is_bluetooth ? `[蓝牙] ${d.description}` : d.description;
      micSel.appendChild(opt);
    });
    (state.devices.headphones || []).forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d.name;
      opt.textContent = d.is_bluetooth ? `[蓝牙] ${d.description}` : d.description;
      hpSel.appendChild(opt);
    });
  }

  function renderVoices() {
    [$("cfg-edge-voice"), $("quick-voice-select")].forEach((sel) => {
      sel.innerHTML = "";
      state.edgeVoices.forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = v.label;
        sel.appendChild(opt);
      });
    });
  }

  function populateSettingsForm() {
    const c = state.config;
    if (!c) return;
    $("cfg-preview-before-send").checked = Boolean(c.preview_before_send);
    $("cfg-preview-delay").value = c.preview_delay_sec;
    $("cfg-preview-vol").value = c.preview_volume;
    $("lbl-preview-vol").textContent = c.preview_volume;

    $("cfg-mic").value = c.mic_source || "";
    $("cfg-headphone").value = c.headphone_sink || "";
    $("cfg-phone-vol").value = c.phone_output_volume ?? 180;
    $("lbl-phone-vol").textContent = c.phone_output_volume ?? 180;
    $("cfg-caller-vol").value = c.caller_volume;
    $("lbl-caller-vol").textContent = c.caller_volume;
    $("cfg-sidetone-vol").value = c.sidetone_volume;
    $("lbl-sidetone-vol").textContent = c.sidetone_volume;
    $("cfg-sidetone").checked = Boolean(c.sidetone_enabled);
    $("cfg-route-a2dp").checked = Boolean(c.route_a2dp_media);
    $("cfg-pause-mic-speaking").checked = Boolean(c.pause_mic_while_speaking);
    $("cfg-vad-threshold").value = c.vad_threshold;
    $("cfg-vad-prob").value = c.vad_speech_prob ?? 0.5;
    $("cfg-vad-silence").value = c.vad_silence_sec;
    $("cfg-chunk-soft").value = c.vad_chunk_soft_sec ?? 3.5;
    $("cfg-chunk-hard").value = c.vad_chunk_hard_sec ?? 8.5;

    $("cfg-asr-provider").value = c.asr_provider;
    $("cfg-sv-itn").checked = c.sensevoice_use_itn !== false;
    $("cfg-whisper-model").value = c.whisper_model;
    $("cfg-whisper-device").value = c.whisper_device;
    $("cfg-whisper-lang").value = c.whisper_language || "";
    $("cfg-asr-url").value = c.asr_api_base_url;
    $("cfg-asr-key").value = "";
    $("cfg-asr-key").placeholder = c.asr_api_key_set
      ? `已设置 (${c.asr_api_key_masked})，留空保留`
      : "sk-...";
    $("cfg-asr-model").value = c.asr_api_model;

    $("cfg-tts-provider").value = c.tts_provider;
    $("cfg-edge-voice").value = c.edge_voice;
    $("cfg-auto-match-voice").checked = Boolean(c.auto_match_tts_voice);
    $("cfg-edge-rate").value = c.edge_rate;
    $("cfg-edge-pitch").value = c.edge_pitch;
    $("cfg-tts-pronunciation").value = c.tts_pronunciation_rules || "";
    $("cfg-tts-url").value = c.tts_api_base_url;
    $("cfg-tts-key").value = "";
    $("cfg-tts-key").placeholder = c.tts_api_key_set
      ? `已设置 (${c.tts_api_key_masked})，留空保留`
      : "sk-...";
    $("cfg-tts-model").value = c.tts_api_model;
    $("cfg-tts-voice").value = c.tts_api_voice;

    toggleProviderFields();
  }

  function toggleProviderFields() {
    const asrProvider = $("cfg-asr-provider").value;
    $("asr-sensevoice-fields").classList.toggle("hidden", asrProvider !== "sensevoice");
    $("asr-qwen3-fields").classList.toggle("hidden", asrProvider !== "qwen3_asr");
    $("asr-local-fields").classList.toggle("hidden", asrProvider !== "faster_whisper");
    $("asr-api-fields").classList.toggle("hidden", asrProvider !== "openai_compatible");

    const isEdgeTts = $("cfg-tts-provider").value === "edge_tts";
    $("tts-edge-fields").classList.toggle("hidden", !isEdgeTts);
    $("tts-api-fields").classList.toggle("hidden", isEdgeTts);
  }

  // --- Actions ---
  async function updateConfigPartial(patch) {
    try {
      const res = await api("/api/config", {
        method: "POST",
        body: JSON.stringify(patch),
      });
      state.config = res.config;
      syncControlsFromConfig();
    } catch (err) {
      showToast(`保存配置失败: ${err.message}`, true);
    }
  }

  async function startBypass() {
    if (state.bypassActive) return;
    state.bypassActive = true;
    renderBypassState();
    clearPreviewCountdown();
    try {
      const res = await api("/api/bypass/start", { method: "POST" });
      state.btStatus = res.bt_status;
      renderStatusPills();
    } catch (err) {
      state.bypassActive = false;
      state.bypassLocked = false;
      renderBypassState();
      showToast(err.message, true);
    }
  }

  async function stopBypass() {
    if (!state.bypassActive) {
      state.bypassLocked = false;
      renderBypassState();
      return;
    }
    state.bypassActive = false;
    state.bypassLocked = false;
    renderBypassState();
    try {
      const res = await api("/api/bypass/stop", { method: "POST" });
      state.btStatus = res.bt_status;
      renderStatusPills();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function startRecording() {
    if (state.isRecording) return;
    try {
      await api("/api/record/start", { method: "POST" });
      state.isRecording = true;
      renderPttButton();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function stopRecording() {
    if (!state.isRecording) return;
    try {
      await api("/api/record/stop", { method: "POST" });
      state.isRecording = false;
      renderPttButton();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function speakText(rawText, immediate = false) {
    const text = (rawText || "").trim();
    if (!text) {
      showToast("请先输入或录下要发送的文字", true);
      return;
    }
    try {
      await api("/api/speak", {
        method: "POST",
        body: JSON.stringify({ text, immediate }),
      });
    } catch (err) {
      showToast(`发送失败: ${err.message}`, true);
    }
  }

  // --- Event Listeners ---
  $("btn-rebind").onclick = async () => {
    try {
      const res = await api("/api/bt/rebind", { method: "POST" });
      state.btStatus = res.bt_status;
      renderStatusPills();
      showToast("已刷新蓝牙通话音频路由");
    } catch (err) {
      showToast(err.message, true);
    }
  };

  $("btn-test-tone").onclick = async () => {
    try {
      await api("/api/test-tone", { method: "POST" });
      showToast("已向手机通道播放测试提示音");
    } catch (err) {
      showToast(err.message, true);
    }
  };

  $("chk-monitor-caller").onchange = (e) =>
    updateConfigPartial({ monitor_caller_audio: e.target.checked });
  $("chk-caller-asr").onchange = (e) =>
    updateConfigPartial({ caller_asr_enabled: e.target.checked });
  $("chk-auto-send").onchange = (e) =>
    updateConfigPartial({ auto_send_after_asr: e.target.checked });

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.onclick = () => updateConfigPartial({ capture_mode: btn.dataset.mode });
  });

  // Persistent Voice Changer master toggle switch
  $("chk-voicechanger-enabled").onchange = (e) => {
    if (!e.target.checked) {
      state.bypassLocked = true;
      renderBypassState();
      if (!state.bypassActive) {
        startBypass();
      }
      showToast("已关闭变声总开关：当前持续原声直通");
    } else {
      state.bypassLocked = false;
      state.spaceBypassHeld = false;
      state.pointerBypassHeld = false;
      stopBypass();
      showToast("已开启变声模式");
    }
  };

  // Hold-to-bypass button (mouse/touch) or one-click restore when locked
  const bypassBtn = $("btn-bypass");
  bypassBtn.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    if (state.bypassLocked) {
      state.bypassLocked = false;
      state.spaceBypassHeld = false;
      state.pointerBypassHeld = false;
      stopBypass();
      return;
    }
    state.pointerBypassHeld = true;
    startBypass();
  });
  window.addEventListener("pointerup", () => {
    if (state.pointerBypassHeld) {
      state.pointerBypassHeld = false;
      if (!state.bypassLocked && !state.spaceBypassHeld && state.bypassActive) {
        stopBypass();
      }
    }
    const mode = state.config ? state.config.capture_mode : "vad";
    if (mode === "ptt" && state.isRecording) {
      stopRecording();
    }
  });
  window.addEventListener("pointercancel", () => {
    if (state.pointerBypassHeld) {
      state.pointerBypassHeld = false;
      if (!state.bypassLocked && !state.spaceBypassHeld && state.bypassActive) {
        stopBypass();
      }
    }
  });
  window.addEventListener("blur", () => {
    if (state.spaceBypassHeld || state.pointerBypassHeld) {
      state.spaceBypassHeld = false;
      state.pointerBypassHeld = false;
      if (!state.bypassLocked && state.bypassActive) {
        stopBypass();
      }
    }
  });

  // Compact manual PTT / Toggle button
  const pttBtn = $("btn-ptt");
  pttBtn.addEventListener("pointerdown", (e) => {
    const mode = state.config ? state.config.capture_mode : "vad";
    if (mode === "ptt") {
      e.preventDefault();
      startRecording();
    } else if (mode === "toggle") {
      e.preventDefault();
      if (state.isRecording) stopRecording();
      else startRecording();
    }
  });

  // Spacebar hold-to-bypass (when not latched) + Esc to cancel preview
  window.addEventListener("keydown", (e) => {
    if (e.code === "Escape" && state.pendingPreview) {
      e.preventDefault();
      api("/api/preview/cancel", { method: "POST" }).catch(() => {});
      return;
    }
    if (e.code === "Space" && !e.repeat) {
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;
      if (state.bypassLocked) return;
      e.preventDefault();
      state.spaceBypassHeld = true;
      startBypass();
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.code === "Space" && state.spaceBypassHeld) {
      state.spaceBypassHeld = false;
      if (!state.bypassLocked && !state.pointerBypassHeld && state.bypassActive) {
        stopBypass();
      }
    }
  });

  $("btn-preview-cancel").onclick = () =>
    api("/api/preview/cancel", { method: "POST" }).catch((err) =>
      showToast(err.message, true)
    );
  $("btn-preview-send-now").onclick = () =>
    api("/api/preview/send-now", { method: "POST" }).catch((err) =>
      showToast(err.message, true)
    );

  $("txt-composer").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      speakText($("txt-composer").value, false);
    }
  });

  $("btn-speak").onclick = () => speakText($("txt-composer").value, false);
  $("btn-speak-immediate").onclick = () => speakText($("txt-composer").value, true);
  $("btn-stop-speak").onclick = async () => {
    await api("/api/stop-speaking", { method: "POST" }).catch(() => {});
  };
  $("btn-clear-chat").onclick = () => {
    state.messages = [];
    renderMessages();
  };

  // Settings modal handlers
  $("btn-open-settings").onclick = () => $("settings-backdrop").classList.remove("hidden");
  $("btn-close-settings").onclick = () => $("settings-backdrop").classList.add("hidden");
  $("settings-backdrop").onclick = (e) => {
    if (e.target === $("settings-backdrop")) $("settings-backdrop").classList.add("hidden");
  };

  $("cfg-asr-provider").onchange = toggleProviderFields;
  $("cfg-asr-api-preset").onchange = (e) => {
    const presets = {
      "openai-mini": ["https://api.openai.com/v1", "gpt-4o-mini-transcribe"],
      "openai-4o": ["https://api.openai.com/v1", "gpt-4o-transcribe"],
      siliconflow: ["https://api.siliconflow.cn/v1", "FunAudioLLM/SenseVoiceSmall"],
      groq: ["https://api.groq.com/openai/v1", "whisper-large-v3-turbo"],
    };
    const picked = presets[e.target.value];
    if (picked) {
      $("cfg-asr-url").value = picked[0];
      $("cfg-asr-model").value = picked[1];
      showToast(`已填入 ${picked[1]} 预设，填写 API Key 后保存即可使用`);
    }
  };
  $("cfg-tts-provider").onchange = toggleProviderFields;
  $("cfg-preview-vol").oninput = (e) => ($("lbl-preview-vol").textContent = e.target.value);
  $("cfg-phone-vol").oninput = (e) => ($("lbl-phone-vol").textContent = e.target.value);
  $("cfg-caller-vol").oninput = (e) => ($("lbl-caller-vol").textContent = e.target.value);
  $("cfg-sidetone-vol").oninput = (e) => ($("lbl-sidetone-vol").textContent = e.target.value);

  // Main-page live volume & voice controls (debounced save -> takes effect mid-stream)
  let volSaveTimer = null;
  function scheduleVolumePatch(patch) {
    clearTimeout(volSaveTimer);
    volSaveTimer = setTimeout(() => updateConfigPartial(patch), 120);
  }
  $("quick-phone-vol").oninput = (e) => {
    const val = Number(e.target.value);
    $("lbl-quick-phone-vol").textContent = `${val}%`;
    scheduleVolumePatch({ phone_output_volume: val });
  };
  $("quick-sidetone-vol").oninput = (e) => {
    const val = Number(e.target.value);
    $("lbl-quick-sidetone-vol").textContent = `${val}%`;
    scheduleVolumePatch({ sidetone_volume: val });
  };
  $("quick-sidetone").onchange = (e) =>
    updateConfigPartial({ sidetone_enabled: e.target.checked });
  $("quick-voice-select").onchange = (e) =>
    updateConfigPartial({ edge_voice: e.target.value });

  $("btn-preset-cosyvoice").onclick = () => {
    $("cfg-tts-url").value = "https://api.siliconflow.cn/v1";
    $("cfg-tts-model").value = "FunAudioLLM/CosyVoice2-0.5B";
    $("cfg-tts-voice").value = "FunAudioLLM/CosyVoice2-0.5B:alex";
    showToast("已填入 CosyVoice2 预设，填写 API Key 后保存即可使用");
  };
  $("btn-preset-openai").onclick = () => {
    $("cfg-tts-url").value = "https://api.openai.com/v1";
    $("cfg-tts-model").value = "gpt-4o-mini-tts";
    $("cfg-tts-voice").value = "coral";
    showToast("已填入 OpenAI gpt-4o-mini-tts 预设，填写 API Key 后保存即可使用");
  };

  $("btn-refresh-devices").onclick = async () => {
    try {
      const res = await api("/api/devices");
      state.devices = res.devices;
      state.btStatus = res.bt_status;
      renderDevices();
      populateSettingsForm();
      renderStatusPills();
      showToast("设备列表已刷新");
    } catch (err) {
      showToast(err.message, true);
    }
  };

  $("settings-form").onsubmit = async (e) => {
    e.preventDefault();
    const patch = {
      preview_before_send: $("cfg-preview-before-send").checked,
      preview_delay_sec: Number($("cfg-preview-delay").value),
      preview_volume: Number($("cfg-preview-vol").value),
      mic_source: $("cfg-mic").value,
      headphone_sink: $("cfg-headphone").value,
      phone_output_volume: Number($("cfg-phone-vol").value),
      caller_volume: Number($("cfg-caller-vol").value),
      sidetone_volume: Number($("cfg-sidetone-vol").value),
      sidetone_enabled: $("cfg-sidetone").checked,
      route_a2dp_media: $("cfg-route-a2dp").checked,
      pause_mic_while_speaking: $("cfg-pause-mic-speaking").checked,
      vad_threshold: Number($("cfg-vad-threshold").value),
      vad_speech_prob: Number($("cfg-vad-prob").value),
      vad_silence_sec: Number($("cfg-vad-silence").value),
      vad_chunk_soft_sec: Number($("cfg-chunk-soft").value),
      vad_chunk_hard_sec: Number($("cfg-chunk-hard").value),
      asr_provider: $("cfg-asr-provider").value,
      sensevoice_use_itn: $("cfg-sv-itn").checked,
      whisper_model: $("cfg-whisper-model").value,
      whisper_device: $("cfg-whisper-device").value,
      whisper_language: $("cfg-whisper-lang").value,
      asr_api_base_url: $("cfg-asr-url").value.trim(),
      asr_api_key: $("cfg-asr-key").value.trim(),
      asr_api_model: $("cfg-asr-model").value.trim(),
      tts_provider: $("cfg-tts-provider").value,
      edge_voice: $("cfg-edge-voice").value,
      auto_match_tts_voice: $("cfg-auto-match-voice").checked,
      edge_rate: $("cfg-edge-rate").value.trim() || "+0%",
      edge_pitch: $("cfg-edge-pitch").value.trim() || "+0Hz",
      tts_pronunciation_rules: $("cfg-tts-pronunciation").value,
      tts_api_base_url: $("cfg-tts-url").value.trim(),
      tts_api_key: $("cfg-tts-key").value.trim(),
      tts_api_model: $("cfg-tts-model").value.trim(),
      tts_api_voice: $("cfg-tts-voice").value.trim(),
    };
    await updateConfigPartial(patch);
    $("settings-backdrop").classList.add("hidden");
    showToast("设置已保存并生效");
  };

  connectWebSocket();
})();
