# Anti-voice-cloning-voice-changer (VoiceChanger2)

[English](#english) | [中文](#中文)

---

## English

A Linux (`PipeWire` + `WirePlumber` + `BlueZ` HFP/A2DP) Bluetooth phone call audio bridge and **anti-voice-cloning** anonymization console for Android phones.

Unlike traditional acoustic pitch-shifters or neural voice-conversion tools that preserve vocal tract dynamics, speaking cadence, or breathing cues, VoiceChanger2 intentionally uses an **ASR → Text → Neutral Multilingual TTS** pipeline. This completely strips biometric voiceprints, prosody habits, and even masks slight stuttering—preventing phone recordings from being used for voiceprint matching or AI voice cloning.

### Key Features

- **Two-Way Bluetooth HFP / A2DP Bridge (`PipeWireBridge`)**:
  - **Incoming Phone Audio**: Routes incoming Bluetooth HFP calls (and optional A2DP media streams) directly to your physical headphones (clocked by the sound card to avoid virtual null-sink clock deadlocks), with an independent `parec --monitor-stream` tap for live VU levels and optional caller speech-to-text.
  - **Outgoing Replies**: Streams synthesized TTS audio through virtual sink `voicechanger_to_phone` (with soft-knee limiter gain control) directly into the phone's Bluetooth call microphone (`bluez_output.*`), with adjustable phone gain and headphone sidetone monitoring.
  - **Pixel / Android Codec Compatibility**: `scripts/setup_bluetooth_hfp.sh` enables `hfp_ag` / `hfp_hf` roles and configures `bluez5.codecs = [ sbc sbc_xq ldac aptx aptx_hd ]`, disabling vendor `opus_g` so PipeWire 1.4.2 does not produce silent decoded frames on Pixel A2DP streams.
- **Full-Duplex Streaming Pipeline & Controls**:
  - **Voice Changer Master Switch & Momentary Hold**: Latch the **Voice Changer Master Switch** OFF when talking to people who do not require anonymization (keeps raw microphone passthrough active across window switches without holding Spacebar), or hold **Spacebar** / the big button for momentary raw-mic passthrough.
  - **Silero VAD v6 Long-Sentence Splitting**: Uses `0.75s` pre-roll (`vad_threshold=0.003`, `vad_speech_prob=0.35`, `vad_min_speech_sec=0.12s`) to preserve soft onsets on low-gain USB mics, plus smart soft splits (`3.5s` / `0.30s` pause) and smoothed probability-valley hard splits (`8.5s`) with parallel background TTS pre-fetching.
  - **Flexible Capture Modes**: Auto-VAD, Push-to-Talk, Click-to-Toggle, editable text composer, quick replies, and optional local headphone preview with cancel countdown.
- **Multi-Engine ASR**:
  - **SenseVoice-Small (`int8`, default)**: Local CPU inference via `sherpa-onnx` (fast non-autoregressive CTC, CJK/Kana spacing cleanup, quiet-mic gain normalization, and trailing CTC silence padding) supporting Mandarin, Cantonese, Japanese, English, and Korean.
  - **Qwen3-ASR-0.6B (`int8`, optional)**: Local LLM-based multilingual ASR.
  - **Faster-Whisper (`int8`, optional)**: 99 languages.
  - **OpenAI-Compatible Cloud API**: Built-in presets for `gpt-4o-mini-transcribe`, `gpt-4o-transcribe` (recommended for intra-sentence Chinese/Japanese/English code-switching), SiliconFlow `SenseVoiceSmall`, and Groq `whisper-large-v3-turbo`.
- **Unified Multilingual TTS & Pronunciation Dictionary**:
  - **Edge-TTS Multilingual V2 (default)**: Consistent voice timbre across Chinese, Japanese, English, and Korean (e.g. `en-US-AvaMultilingualNeural`), plus single-language voices and OpenAI `/v1/audio/speech` compatible APIs (CosyVoice2, `gpt-4o-mini-tts`).
  - **TTS Pronunciation Overrides**: Built-in Japanese kanji name fix (`愛子 -> あいこ`) and an editable **TTS Pronunciation Dictionary** (`original=reading` per line) that adjusts spoken pronunciation without altering chat transcripts.

### 1. Prerequisites & Bluetooth HFP Setup

- **OS**: Linux with `PipeWire`, `WirePlumber`, `BlueZ`, and `pactl` / `parec` / `pacat`
- **Python**: 3.11+ (verified on Python 3.13)

Run the one-time setup script to enable BlueZ HFP Audio Gateway roles and safe A2DP codecs:

```bash
chmod +x scripts/setup_bluetooth_hfp.sh scripts/start.sh
./scripts/setup_bluetooth_hfp.sh
```

This writes `~/.config/wireplumber/wireplumber.conf.d/51-voicechanger-hfp.conf` and restarts `wireplumber`.

#### Android Pairing Notes
1. Pair and connect your Android phone with your Linux PC after running `./scripts/setup_bluetooth_hfp.sh` (if paired beforehand without HFP enabled, unpair/forget on Android and re-pair once so the **Phone calls / Call audio** toggle appears).
2. Ensure **Phone calls** is enabled in Android Bluetooth settings for your PC (enable **Route Bluetooth Media (A2DP)** in Web Console settings if testing media playback).

### 2. Install & Start

```bash
./scripts/start.sh
```

Open the Web Console at: **http://127.0.0.1:8765**

### 3. Running Tests

```bash
.venv/bin/pytest -v
```

---

## 中文

基于 Linux（`PipeWire` + `WirePlumber` + `BlueZ`）的蓝牙 HFP / A2DP 手机语音桥接与**抗声纹克隆 / 去声纹匿名化**控制台。

与传统声学变声（音高平移、实时音色转换）不同，本项目采用 **「本地语音识别（ASR）→ 文本 → 中性多语种语音合成（TTS）」** 架构：彻底剥离真实声纹、发音共鸣特征、说话语气习惯，甚至自然掩盖轻微口吃与卡顿，防止通话录音被用于声纹识别或 AI 声音克隆。

### 核心特性

- **蓝牙免提 / 媒体音频双向桥接（PipeWire 原生路由）**：
  - **接听对方**：通过 `PipeWireBridge` 将手机蓝牙来电（HFP）及可选媒体音频（A2DP）直接路由到电脑硬件耳机输出（由声卡硬件时钟驱动，避免虚拟空接收器时钟死锁），并通过 `parec --monitor-stream` 独立采集来电电平与可选来电转文字。
  - **发送己方回复**：TTS 合成声音通过虚拟接收器 `voicechanger_to_phone`（带软限幅增益控制）注入手机蓝牙通话麦克风（`bluez_output.*`），支持主页实时调节发往手机增益与耳机返听音量。
  - **Pixel / Android 编码兼容**：`scripts/setup_bluetooth_hfp.sh` 启用 `hfp_ag` / `hfp_hf` 并显式配置 `bluez5.codecs = [ sbc sbc_xq ldac aptx aptx_hd ]`，禁用容易在 PipeWire 1.4.2 解码静音的私有 `opus_g`。
- **低延迟全双工流水线与直通开关**：
  - **变声总开关 + 按住临时直通**：面对不需要变声的对象时，可直接关闭右侧 **「变声总开关」** 持续保持原声直通（自由切窗口，无需一直按住空格）；变声开启状态下，仍支持按住 **空格键** 或大按钮临时原声直通、松开即恢复。
  - **Silero VAD v6 神经网络断句**：支持 `0.75s` 句首前置缓冲（防止轻起音/日语促音丢字）、`threshold=0.003` / `speech_prob=0.35` / `min_speech_sec=0.12s` 低增益麦克风友好配置，以及 `3.5s`（`0.30s` 自然停顿）软切分 + `8.5s` 概率谷值硬切分，长句边说边后台并行预合成。
  - **多种采集交互**：支持全自动 VAD、手动按住说话（PTT）、点击开关（Toggle）、文本编辑发送与快捷回复，并可选「发送前耳机预览 + 延时撤回」。
- **多引擎语音识别 (ASR)**：
  - **SenseVoice-Small (int8 · 默认)**：`sherpa-onnx` CPU 本地推理，CTC 架构音准高、延迟低，原生支持中文 / 粤语 / 日语 / 英语 / 韩语，内置低音量柔和增益归一化、句尾 CTC 静音补齐与中日文多余空格清理。
  - **Qwen3-ASR-0.6B (int8 · 可选)**：本地 LLM 解码多语种模型。
  - **Faster-Whisper (int8 · 可选)**：支持 99 种语言。
  - **在线 OpenAI 兼容 API**：内置 `gpt-4o-mini-transcribe`、`gpt-4o-transcribe`（句内中/日/英混说推荐）、SiliconFlow `SenseVoiceSmall`、`Groq whisper-large-v3-turbo` 一键预设，填入 Key 即用。
- **统一跨语种语音合成 (TTS) 与发音纠错**：
  - 默认采用 **Edge-TTS Multilingual V2**（如 `en-US-AvaMultilingualNeural`），中/日/英/韩切换时音色统一；亦支持单语种音色与 OpenAI `/v1/audio/speech` 兼容 API（如 CosyVoice2、`gpt-4o-mini-tts`）。
  - 内置日语汉字人名纠错（如 `愛子 → あいこ`）与可在设置界面编辑的 **TTS 发音纠错词典**（每行 `原文=读音`，仅改朗读不影响文字记录）。

### 1. 环境要求与首次蓝牙配置

- **系统**：Linux（需 PipeWire + WirePlumber + BlueZ + `pactl` / `parec` / `pacat`）
- **Python**：3.11+（已在 Python 3.13 验证）

首次使用前运行蓝牙配置脚本：

```bash
chmod +x scripts/setup_bluetooth_hfp.sh scripts/start.sh
./scripts/setup_bluetooth_hfp.sh
```

脚本会写入 `~/.config/wireplumber/wireplumber.conf.d/51-voicechanger-hfp.conf` 并重启 `wireplumber`。

#### Android 手机端配对提示
1. 运行完上述脚本后，将手机与电脑完成蓝牙配对并连接（若之前未启用 HFP 就已配对过，建议在手机上先「取消配对」再重连一次以刷新通话音频开关）。
2. 在手机「蓝牙 → 电脑设备详情」中确认开启 **通话音频**（如需测试手机播放媒体声音，可在网页设置里勾选 **同时接管蓝牙媒体音频 (A2DP)**）。

### 2. 安装与启动

```bash
./scripts/start.sh
```

浏览器访问：**http://127.0.0.1:8765**

### 3. 运行测试

```bash
.venv/bin/pytest -v
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
