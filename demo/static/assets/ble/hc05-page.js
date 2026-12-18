/* 将BLE接入现有聊天页面，保留USB和Python后端串口功能。 */
(function () {
  "use strict";
  const link = window.ArduinoLink;
  const motion = window.WhaleCompanion?.motion;
  if (!link || !window.HC05BleTransport) throw new Error("BLE脚本未加载，请同时部署assets/ble中的两个脚本。");
  const usbButton = document.getElementById("btnArduinoConnect");
  const stopButton = document.getElementById("btnArduinoStop");
  const logElement = document.getElementById("arduinoLog");
  const badge = document.getElementById("arduinoBadge");
  const badgeText = document.getElementById("arduinoBadgeText");
  const hwDot = document.getElementById("hwDot");
  const auto = document.getElementById("chkArduinoAuto");
  const original = {
    sendCommand: link.sendCommand.bind(link), sendStop: link.sendStop.bind(link),
    dispatchEmotion: link.dispatchEmotion.bind(link), isConnected: link.isConnected.bind(link),
    disconnect: link.disconnect.bind(link), refreshUI: link.refreshUI.bind(link),
    syncFromBackendStatus: link.syncFromBackendStatus.bind(link)
  };
  let selected = false;
  let connecting = false;
  let refreshing = false;
  let session = 0;
  let recovery = null;
  let heartbeatTimer = null;
  let heartbeatBusy = false;
  const pendingAcks = new Map();
  const button = document.createElement("button");
  button.id = "btnHC05BleConnect";
  button.type = "button";
  button.className = "glass-btn primary";
  button.style.justifyContent = "center";
  usbButton.parentElement.insertBefore(button, stopButton);
  usbButton.parentElement.style.gridTemplateColumns = "1fr 1fr";
  stopButton.style.gridColumn = "1 / -1";
  const hint = document.createElement("div");
  hint.style.cssText = "font-size:11.5px;color:var(--ink-muted);line-height:1.6";
  hint.textContent = "先用“急停放气(0)”检查ACK 0回执。掉线会自动重连；自动反馈的间隔由右上角所选性格决定。";
  usbButton.parentElement.after(hint);

  function log(direction, text) {
    logElement.classList.add("show");
    const entry = document.createElement("div");
    entry.className = direction === "rx" ? "log-rx" : direction === "tx" ? "log-tx" : "log-sys";
    entry.textContent = new Date().toLocaleTimeString("zh-CN", { hour12: false }) + " " +
      (direction === "rx" ? "UNO ← " : direction === "tx" ? "BLE → " : "• ") + text;
    logElement.appendChild(entry);
    while (logElement.children.length > 40) logElement.firstElementChild.remove();
    logElement.scrollTop = logElement.scrollHeight;
  }

  function clearAcks() {
    pendingAcks.forEach(timer => clearTimeout(timer));
    pendingAcks.clear();
  }

  function stopHeartbeat() {
    clearInterval(heartbeatTimer);
    heartbeatTimer = null;
  }

  function startHeartbeat() {
    stopHeartbeat();
    // 定时发送不启动气泵的帮助查询，检查空闲期间的链路；失联时仍依靠重连。
    heartbeatTimer = setInterval(async () => {
      if (!selected || !ble.connected || heartbeatBusy) return;
      heartbeatBusy = true;
      try { await ble.send("?"); }
      catch (error) { log("sys", "空闲通信检查失败：" + error.message); }
      finally { heartbeatBusy = false; }
    }, 10000);
  }

  const ble = new window.HC05BleTransport({
    onLine: line => {
      motion?.receive(line);
      log("rx", line);
      const ack = /^ACK ([0-5])$/.exec(line);
      if (ack) { clearTimeout(pendingAcks.get(ack[1])); pendingAcks.delete(ack[1]); }
      if (line === "READY") log("sys", "收到UNO启动标记；若动作时反复出现，请检查UNO/蓝牙供电是否重启。");
    },
    onDisconnect: error => {
      motion?.stop();
      clearAcks();
      stopHeartbeat();
      log("sys", "HC-05蓝牙已断开" + (error ? "：" + error.message : ""));
      updateUI();
      // 保留选中的设备，重新发现服务和通知；不重放掉线前的动作。
      if (selected) queueMicrotask(() => reconnectBLE());
    }
  });

  function updateUI() {
    if (refreshing) return;
    refreshing = true;
    try {
      if (!selected) original.refreshUI();
      if (selected) {
        badge.classList.toggle("connected", ble.connected);
        hwDot.classList.toggle("on", ble.connected);
        badgeText.textContent = ble.connected ? "HC-05 · BLE已连接" : connecting ? "HC-05 · 正在重连…" : "HC-05 · 蓝牙已断开";
        stopButton.disabled = !ble.connected;
        document.getElementById("arduinoPortRow").classList.remove("show");
      }
      usbButton.disabled = connecting || (selected && ble.connected);
      usbButton.textContent = original.isConnected() ? "断开USB/串口" : "USB/串口连接";
      button.textContent = connecting ? "取消蓝牙连接" : ble.connected ? "断开HC-05蓝牙" : selected ? "重连HC-05蓝牙" : "连接HC-05蓝牙";
      button.classList.toggle("primary", !ble.connected);
      button.disabled = !selected && !connecting && original.isConnected();
    } finally { refreshing = false; }
  }

  async function reconnectBLE() {
    if (!selected) return false;
    if (ble.connected) return true;
    if (recovery) return recovery;
    const token = session;
    connecting = true;
    updateUI();
    const operation = (async () => {
      try {
        for (const delay of [500, 1500, 3000]) {
          await new Promise(resolve => setTimeout(resolve, delay));
          if (!selected || token !== session) return false;
          try {
            await ble.reconnect();
            if (!selected || token !== session) return false;
            log("sys", "HC-05蓝牙已恢复；旧动作未重发，可以继续下一轮对话。");
            await ble.send("?"); // 只查询帮助，不启动气泵。
            startHeartbeat();
            return true;
          } catch (error) {
            if (token !== session) return false;
            log("sys", "蓝牙重连未成功：" + error.message);
          }
        }
        log("sys", "三次重连未成功。确认模块仍供电，再点“重连HC-05蓝牙”；也可切换USB。");
        return false;
      } finally {
        if (token === session) { connecting = false; updateUI(); }
      }
    })();
    recovery = operation;
    const result = await operation;
    if (recovery === operation) recovery = null;
    return result;
  }

  async function connectBLE() {
    if (connecting || ble.connected) return;
    if (original.isConnected()) { window.toast("请先断开当前USB/串口连接，再连接HC-05蓝牙"); return; }
    if (selected) return reconnectBLE();
    const token = ++session;
    connecting = true;
    updateUI();
    try {
      await ble.connect();
      if (token !== session) return;
      selected = true;
      log("sys", "HC-05的BLE已连接，正在查询UNO帮助回执…");
      window.toast("HC-05蓝牙已连接");
      await ble.send("?");
      startHeartbeat();
    } catch (error) {
      if (token === session && error.name !== "NotFoundError") {
        log("sys", "蓝牙连接/查询失败：" + error.message);
        window.toast("蓝牙连接/查询失败：" + error.message);
      }
      if (!selected && token === session) ble.disconnect();
    } finally {
      if (token === session) { connecting = false; updateUI(); }
    }
  }

  function disconnectBLE() {
    motion?.stop();
    ++session;
    selected = false;
    connecting = false;
    recovery = null;
    clearAcks();
    stopHeartbeat();
    ble.disconnect();
    log("sys", "已断开HC-05蓝牙，自动重连已取消。");
    updateUI();
  }

  link.sendCommand = async function (command, emotionId = null) {
    if (!selected) return original.sendCommand(command, emotionId);
    const cmd = String(command ?? "").trim();
    if (!/^[0-5]$/.test(cmd)) return { sent: false, cmd, reason: "invalid_cmd" };
    // 新一轮可以等重连完成后发送；已经发送失败的旧动作不会自动重发。
    const token = session;
    if (!ble.connected && !await reconnectBLE()) return { sent: false, cmd, reason: "ble_disconnected" };
    if (token !== session) return { sent: false, cmd, reason: "ble_disconnected" };
    clearTimeout(pendingAcks.get(cmd));
    pendingAcks.set(cmd, setTimeout(() => {
      pendingAcks.delete(cmd);
      log("sys", "CMD " + cmd + "未收到UNO的ACK；GATT写入成功不代表UNO已执行，请检查UART接线/波特率/供电。");
    }, 3000));
    const abort = motion?.play(cmd);
    try {
      await ble.send(cmd + "\n");
      log("tx", "CMD " + cmd + "（已写入蓝牙，执行状态以UNO回执为准）");
      return { sent: true, cmd, emotion_id: emotionId, reason: "ok", transport: "ble" };
    } catch (error) {
      abort?.();
      clearTimeout(pendingAcks.get(cmd));
      pendingAcks.delete(cmd);
      log("sys", "蓝牙发送失败，未自动重发：" + error.message);
      return { sent: false, cmd, reason: "write_error", error: error.message };
    }
  };
  link.sendStop = async function () {
    if (!selected) return original.sendStop();
    const result = await link.sendCommand("0", "stop");
    if (result.sent) window.toast("已通过蓝牙发送急停放气(0)");
    return result;
  };
  link.dispatchEmotion = async function (emotion) {
    if (!selected) return original.dispatchEmotion(emotion);
    if (!emotion?.stable) return null;
    link.highlightMode(emotion.stable.cluster_id);
    if (emotion.arduino_dispatch?.sent) return original.dispatchEmotion(emotion);
    const cmd = link.resolveCmd(emotion.stable.cluster_id, emotion.stable_cluster);
    if (!auto.checked) {
      motion?.play(cmd, true);
      return { sent: false, cmd, reason: "auto_sync_disabled" };
    }
    if (!cmd) return null;
    // 网页已按性格汇总轮数；每个完整窗口都应反馈，包括连续相同的情绪。
    return link.sendCommand(cmd, emotion.stable.cluster_id);
  };
  link.isConnected = () => ble.connected || original.isConnected();
  link.disconnect = async () => { if (selected || connecting) disconnectBLE(); else await original.disconnect(); updateUI(); };
  link.refreshUI = updateUI;
  link.syncFromBackendStatus = status => { if (!selected) original.syncFromBackendStatus(status); updateUI(); };
  link.connectBLE = connectBLE;
  button.addEventListener("click", () => { if (ble.connected || connecting) disconnectBLE(); else connectBLE(); });
  usbButton.addEventListener("click", () => { if (selected && !ble.connected && !connecting) disconnectBLE(); }, true);
  stopButton.addEventListener("click", event => {
    if (!selected) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    link.sendStop();
  }, true);
  window.addEventListener("arduino-link-state", updateUI);
  updateUI();
})();
