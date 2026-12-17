# Anti-voice-cloning-voice-changer (VoiceChanger2)

基于 Linux（PipeWire + WirePlumber + BlueZ）的蓝牙 HFP / A2DP 手机语音桥接与**去声纹匿名化**控制台。

与传统的声学变声（音高平移、实时音色转换）不同，本项目故意采用 **「本地语音识别（ASR）→ 文本 → 中性多语种语音合成（TTS）」** 架构：彻底剥离真实声纹、发音共鸣特征、说话语气习惯，甚至自然掩盖轻微口吃与卡顿，防止通话录音被用于声纹识别或语音克隆。

---

## 核心特性

- **蓝牙免提 / 媒体音频双向桥接（PipeWire 原生路由）**：
  - **接听对方**：通过 `PipeWireBridge` 将手机蓝牙来电（HFP）及可选媒体音频（A2DP）直接路由到电脑硬件耳机输出（由硬件时钟驱动，避免虚拟空接收器时钟死锁），并通过 `parec --monitor-stream` 独立采集来电电平与可选来电转文字。
  - **发送己方回复**：TTS 合成声音通过虚拟接收器 `voicechanger_to_phone`（带软限幅增益控制）无缝注入手机蓝牙通话麦克风（`bluez_output.*`），并支持耳机低延迟返听与主页实时音量调节。
  - **Pixel / Android 编码兼容**：`scripts/setup_bluetooth_hfp.sh` 启用 `hfp_ag` / `hfp_hf` 并显式配置 `bluez5.codecs = [ sbc sbc_xq ldac aptx aptx_hd ]`，禁用容易在 PipeWire 1.4.2 解码静音的私有 `opus_g`。
- **低延迟全双工流水线**：
  - **Silero VAD v6 神经网络断句**：支持 `0.75s` 句首前置缓冲（防止轻起音/日语促音丢字）、`threshold=0.003` / `speech_prob=0.35` / `min_speech_sec=0.12s` 低增益麦克风友好配置，以及 `3.5s`（`0.30s` 自然停顿）软切分 + `8.5s` 概率谷值硬切分，长句可边说边合成、队列顺序无间隙播报。
  - **按住取消变声（原声直通）**：按住页面大按钮或键盘 **空格键** 立即中止 TTS 播报，将手机上行麦直切为物理麦克风原声；松开即恢复变声模式。
  - **多种采集交互**：支持全自动 VAD、手动按住说话（PTT）、点击开关（Toggle）、手动文本输入与快捷回复，并可选开启「发送前耳机预览 + 延时撤回」。
- **多引擎语音识别 (ASR)**：
  - **SenseVoice-Small (int8 · 默认)**：`sherpa-onnx` CPU 本地推理，CTC 架构音准高、延迟低，原生支持中文 / 粤语 / 日语 / 英语 / 韩语，内置低音量柔和增益归一化（`_normalize_asr_audio`）、句尾 CTC 静音补齐与中日文多余空格清理。
  - **Qwen3-ASR-0.6B (int8 · 可选)**：本地 LLM 解码模型，适合跨语种混说场景。
  - **Faster-Whisper (int8 · 可选)**：支持 99 种语言。
  - **在线 OpenAI 兼容 API**：内置 `gpt-4o-mini-transcribe`、`gpt-4o-transcribe`、SiliconFlow `SenseVoiceSmall`、`Groq whisper-large-v3-turbo` 一键预设，填入 Key 即可使用（适用于高频句内多语种混说）。
- **统一跨语种语音合成 (TTS) 与发音纠错**：
  - 默认采用 **Edge-TTS Multilingual V2**（如 `en-US-AvaMultilingualNeural`），中/日/英/韩切换时音色保持统一；亦支持标准单语种音色与 OpenAI `/v1/audio/speech` 兼容 API（如 CosyVoice2、`gpt-4o-mini-tts`）。
  - 内置日语汉字人名纠错（如 `愛子 → あいこ`）与可在设置界面自由编辑的 **TTS 发音纠错词典**（每行 `原文=读音`，仅改朗读不影响文字记录）。

---

## 1. 环境要求与首次蓝牙配置

- **系统**：Linux（需 PipeWire + WirePlumber + BlueZ + `pactl` / `parec` / `pacat`）
- **Python**：3.11+（已在 Python 3.13 验证）

首次使用前需在系统启用蓝牙 HFP Audio Gateway 角色并规避 `opus_g`：

```bash
chmod +x scripts/setup_bluetooth_hfp.sh scripts/start.sh
./scripts/setup_bluetooth_hfp.sh
```

脚本会写入 `~/.config/wireplumber/wireplumber.conf.d/51-voicechanger-hfp.conf` 并重启 `wireplumber`。

### Android 手机端配对提示
1. 运行完上述脚本后，将手机与电脑完成蓝牙配对并连接（若之前在未启用 HFP 前配对过，建议在手机上先「取消配对」再重新配对以刷新通话音频开关）。
2. 在手机「蓝牙 → 电脑设备详情」中确认开启 **通话音频**（如需测试手机播放视频/音乐，可在网页设置里勾选 **同时接管蓝牙媒体音频 (A2DP)**）。

---

## 2. 安装与启动

```bash
./scripts/start.sh
```

`scripts/start.sh` 会自动检查/创建 `.venv`、安装 `requirements.txt` 中的依赖，并启动 Web 控制台：

- 浏览器访问：http://127.0.0.1:8765

---

## 3. 日常使用流程

1. **佩戴耳机与选定设备**：打开网页右上角「系统设置」，分别选好你的电脑麦克风与有线/USB 耳机（建议佩戴耳机避免外放引起回声识别）。
2. **接通电话**：手机来电或拨出后，顶栏会显示 **通话已接管**；如需手动刷新可点击 **重新接管蓝牙路由**，点击 **测试提示音** 可检验对方通道。
3. **实时调节音量与音色**：在主面板可直接滑动调节 **发往手机音量增益（默认 180%）**、**己方 TTS 返听音量（默认 50%）** 与 **当前变声音色**，实时生效无需重启。
4. **临时切回原声**：按住 **按住取消变声** 按钮或键盘 **空格键** 即可原声直通，松开恢复变声。

---

## 4. 运行测试

```bash
.venv/bin/pytest -v
```

---

## License

本项目采用 [Apache License 2.0](LICENSE) 开源许可协议。
