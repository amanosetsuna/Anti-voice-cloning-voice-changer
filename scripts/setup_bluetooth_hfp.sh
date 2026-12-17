#!/usr/bin/env bash
set -euo pipefail

CONF_DIR="${HOME}/.config/wireplumber/wireplumber.conf.d"
CONF_FILE="${CONF_DIR}/51-voicechanger-hfp.conf"

mkdir -p "${CONF_DIR}"

cat > "${CONF_FILE}" <<'EOF'
# VoiceChanger2: 允许 Linux 电脑作为手机的蓝牙免提/耳机设备 (HFP Audio Gateway)
# 禁用 Google 私有 opus_g/opus_05 A2DP 编码，避免 PipeWire 1.4.2 接收 Pixel 媒体流时解码静音
monitor.bluez.properties = {
  bluez5.roles = [ a2dp_sink a2dp_source hsp_hs hsp_ag hfp_hf hfp_ag ]
  bluez5.codecs = [ sbc sbc_xq ldac aptx aptx_hd ]
  bluez5.enable-msbc = true
  bluez5.enable-sbc-xq = true
  bluez5.hfphsp-backend = "native"
}
EOF

echo "已写入 WirePlumber 蓝牙配置: ${CONF_FILE}"

if systemctl --user is-active --quiet wireplumber 2>/dev/null; then
  systemctl --user restart wireplumber
  echo "已重启 wireplumber 服务。"
else
  echo "提示：未能通过 systemctl --user 重启 wireplumber，请手动重启桌面音频服务或重新登录。"
fi

echo ""
echo "当前已配对的蓝牙设备："
bluetoothctl devices 2>/dev/null || echo "（未能查询 bluetoothctl，请确认蓝牙服务已启动）"
echo ""
echo "下一步："
echo "1. 手机与本机完成蓝牙配对并连接。"
echo "2. 在手机「蓝牙 -> 本机名称 -> 设置」中确认已打开【通话音频】。"
echo "3. 运行 ./scripts/start.sh 并打开 http://127.0.0.1:8765"
