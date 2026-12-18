const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');

// Exercise the real ArduinoLink closure and BLE adapter without pairing hardware.
class Element extends EventTarget {
  constructor() {
    super();
    this.style = {};
    this.children = [];
    this.textContent = '';
    this.checked = true;
    this.value = 'on_switch';
    const classes = new Set();
    this.classList = {
      add: name => classes.add(name),
      remove: name => classes.delete(name),
      toggle: (name, enabled) => enabled ? classes.add(name) : classes.delete(name),
    };
  }
  appendChild(child) { this.children.push(child); }
  insertBefore(child) { this.appendChild(child); }
  after() {}
  get firstElementChild() { return this.children[0]; }
}

function fixture({ serial = false, backend = false } = {}) {
  const root = path.join(__dirname, '../demo/static');
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, new Element());
      return elements.get(id);
    },
    querySelectorAll: () => [],
    createElement: () => new Element(),
  };
  const parent = new Element();
  document.getElementById('btnArduinoConnect').parentElement = parent;
  const window = new EventTarget();
  const writes = [];
  const requests = [];
  const transports = [];
  class FakeBle {
    constructor(options) {
      this.options = options;
      this.connected = false;
      this.reconnectCalls = 0;
      this.failReconnect = false;
      this.acks = true;
      transports.push(this);
    }
    async connect() { this.connected = true; }
    async reconnect() {
      ++this.reconnectCalls;
      if (this.failReconnect) throw new Error('Device unavailable');
      this.connected = true;
    }
    async send(command) {
      assert.equal(this.connected, true);
      writes.push(command);
      if (this.acks && /^[0-5]/.test(command)) queueMicrotask(() => this.options.onLine('ACK ' + command[0]));
    }
    disconnect() { this.connected = false; }
    drop() { this.connected = false; this.options.onDisconnect(); }
  }
  window.HC05BleTransport = FakeBle;
  window.toast = () => {};
  let cancelRead;
  const port = {
    open: async () => {}, close: async () => {},
    writable: { getWriter: () => ({ write: async () => {}, releaseLock() {} }) },
    readable: { getReader: () => ({
      read: () => new Promise(resolve => { cancelRead = resolve; }),
      cancel: async () => cancelRead?.({ done: true }), releaseLock() {},
    }) },
  };
  const navigator = serial ? { serial: { requestPort: async () => port } } : {};
  let clock = 0, timerId = 0;
  const timers = new Map();
  const schedule = (fn, delay, interval = 0) => {
    const id = ++timerId;
    timers.set(id, { fn, at: clock + delay, interval });
    return id;
  };
  const advance = async ms => {
    const target = clock + ms;
    while (true) {
      await new Promise(setImmediate);
      const next = [...timers].sort((a, b) => a[1].at - b[1].at)[0];
      if (!next || next[1].at > target) break;
      const [id, timer] = next;
      clock = timer.at;
      if (timer.interval) timer.at += timer.interval;
      else timers.delete(id);
      await timer.fn();
    }
    clock = target;
    await new Promise(setImmediate);
  };
  const { createPlayer } = require('../demo/static/assets/whale/mimic.js');
  window.WhaleCompanion = { motion: createPlayer(
    state => { window.pose = state; }, () => clock,
    fn => schedule(fn, 10), id => timers.delete(id)
  ) };
  const context = vm.createContext({
    window, document, navigator, CustomEvent, TextEncoder, TextDecoder,
    localStorage: { getItem: () => null, setItem() {} },
    setTimeout: (fn, ms) => schedule(fn, ms), clearTimeout: id => timers.delete(id),
    setInterval: (fn, ms) => schedule(fn, ms, ms), clearInterval: id => timers.delete(id),
    queueMicrotask, toast: window.toast,
    apiJson: async (url, options = {}) => {
      requests.push({ url, body: options.body ? JSON.parse(options.body) : null });
      return { sent: true, cmd: options.body ? JSON.parse(options.body).cmd : null };
    },
    escapeHtml: text => String(text).replaceAll('&', '&amp;').replaceAll('<', '&lt;'),
  });
  const start = html.indexOf('    let useBackend = false;');
  const endText = '    window.ArduinoLink = ArduinoLink;';
  const end = html.indexOf(endText, start);
  assert.ok(start > 0 && end > start);
  vm.runInContext(html.slice(start, end + endText.length), context);
  if (backend) vm.runInContext('useBackend = true;', context);
  vm.runInContext(fs.readFileSync(path.join(root, 'assets/ble/hc05-page.js'), 'utf8'), context);
  return { window, link: window.ArduinoLink, elements, writes, requests, button: parent.children[0], ble: transports[0], advance, timers };
}

test('ArduinoLink initializes when Web Serial is absent', () => {
  const f = fixture();
  assert.equal(f.link.isConnected(), false);
  assert.equal(f.button.disabled, false);
});

test('USB connection changes update the BLE button through the original private UI path', async () => {
  const f = fixture({ serial: true });
  const connecting = f.link.connect();
  await f.advance(1800);
  await connecting;
  assert.equal(f.link.isConnected(), true);
  assert.equal(f.button.disabled, true);
  await f.link.disconnect();
  assert.equal(f.link.isConnected(), false);
  assert.equal(f.button.disabled, false);
});

test('BLE routes help, calm breathing, mood changes and stop without touching USB', async () => {
  const f = fixture();
  await f.link.connectBLE();
  assert.equal(f.link.isConnected(), true);
  assert.deepEqual(f.writes, ['?']);
  assert.equal(f.elements.get('btnArduinoConnect').disabled, true);
  const emotion = id => ({ stable: { cluster_id: id, switched: false } });
  assert.equal((await f.link.dispatchEmotion(emotion('calm'))).sent, true);
  assert.equal((await f.link.dispatchEmotion(emotion('calm'))).sent, true);
  assert.equal((await f.link.dispatchEmotion(emotion('sadness'))).sent, true);
  f.elements.get('chkArduinoAuto').checked = false;
  assert.equal((await f.link.dispatchEmotion(emotion('anger'))).reason, 'auto_sync_disabled');
  await f.link.sendStop();
  assert.deepEqual(f.writes, ['?', '3\n', '3\n', '4\n', '0\n']);
  await f.link.disconnect();
  assert.equal(f.link.isConnected(), false);
  assert.equal(f.elements.get('btnArduinoConnect').disabled, false);
});

test('Idle checks send only help, and consecutive every-turn replies stay on BLE', async () => {
  const f = fixture();
  await f.link.connectBLE();
  const emotion = { stable: { cluster_id: 'warmth', switched: false } };
  await f.link.dispatchEmotion(emotion);
  await f.advance(30000);
  await f.link.dispatchEmotion(emotion);
  assert.deepEqual(f.writes, ['?', '2\n', '?', '?', '?', '2\n']);
  assert.equal(f.link.isConnected(), true);
  await f.link.disconnect();
  const count = f.writes.length;
  await f.advance(30000);
  assert.equal(f.writes.length, count);
  assert.equal(f.ble.reconnectCalls, 0);
});

test('An idle disconnect reconnects before the next reply without replaying the first', async () => {
  const f = fixture();
  await f.link.connectBLE();
  await f.link.dispatchEmotion({ stable: { cluster_id: 'joy', switched: true } });
  f.ble.drop();
  await f.advance(500);
  assert.equal(f.ble.reconnectCalls, 1);
  assert.equal(f.link.isConnected(), true);
  await f.link.dispatchEmotion({ stable: { cluster_id: 'sadness', switched: true } });
  assert.deepEqual(f.writes, ['?', '1\n', '?', '4\n']);
  await f.link.disconnect();
});

test('A new reply waits for recovery and is never silently sent over USB', async () => {
  const f = fixture();
  await f.link.connectBLE();
  f.ble.drop();
  const nextReply = f.link.dispatchEmotion({ stable: { cluster_id: 'calm', switched: false } });
  await f.advance(500);
  assert.equal((await nextReply).transport, 'ble');
  assert.deepEqual(f.writes, ['?', '?', '3\n']);
  await f.link.disconnect();
});

test('Recovery gives up after three attempts and manual disconnect cancels future retries', async () => {
  const f = fixture();
  await f.link.connectBLE();
  f.ble.failReconnect = true;
  f.ble.drop();
  await f.advance(5000);
  assert.equal(f.ble.reconnectCalls, 3);
  assert.match(f.elements.get('arduinoBadgeText').textContent, /已断开/);
  assert.equal(f.elements.get('btnArduinoConnect').disabled, false);
  const nextReply = f.link.dispatchEmotion({ stable: { cluster_id: 'joy', switched: true } });
  await f.link.disconnect();
  await f.advance(10000);
  assert.equal((await nextReply).reason, 'ble_disconnected');
  assert.equal(f.ble.reconnectCalls, 3);
  assert.deepEqual(f.writes, ['?']);
});

test('GATT success without UNO ACK produces a separate diagnostic message', async () => {
  const f = fixture();
  await f.link.connectBLE();
  f.ble.acks = false;
  assert.equal((await f.link.sendCommand('0')).sent, true);
  await f.advance(3000);
  assert.ok(f.elements.get('arduinoLog').children.some(entry => entry.textContent.includes('未收到UNO的ACK')));
  assert.equal(f.link.isConnected(), true);
  await f.link.disconnect();
});

test('one BLE dispatch keeps the same sad sprite through both pauses, then idles before DONE', async () => {
  const f = fixture();
  await f.link.connectBLE();
  const reply = { stable: { cluster_id: 'sadness', switched: false } };
  await f.link.dispatchEmotion(reply);
  await f.advance(2010);
  f.ble.options.onLine('START 4');
  await f.advance(100);
  assert.equal(f.window.pose.emotion, 'sad');
  await f.advance(3950);
  assert.equal(f.window.pose.step.phase, 'between');
  await f.advance(4850);
  assert.equal(f.window.pose.step.phase, 'between');
  await f.advance(4840);
  assert.equal(f.window.pose.step.phase, 'vent');
  await f.advance(10);
  assert.equal(f.window.pose, null);
  assert.deepEqual(f.writes.filter(cmd => cmd !== '?'), ['4\n']);
  f.ble.options.onLine('DONE');
  assert.equal(f.window.pose, null);
});

test('personality windows gate real BLE dispatch and rational mode sends no emotion commands', async () => {
  const { FeedbackWindow } = require('../demo/static/assets/personality/feedback.js');
  const taxonomy = { clusters: ['joy', 'calm', 'sadness'].map(id => ({ id, valence: 0, arousal: .5 })) };
  const f = fixture();
  await f.link.connectBLE();
  const window = new FeedbackWindow('playful');
  for (const id of ['joy', 'sadness', 'calm', 'calm']) {
    const output = window.accept({ raw: { cluster_id: id }, stable: { cluster_id: 'joy' } }, taxonomy);
    if (output) await f.link.dispatchEmotion(output);
  }
  assert.deepEqual(f.writes, ['?', '4\n', '3\n']);
  window.select('rational');
  for (let i = 0; i < 10; i++) {
    const output = window.accept({ raw: { cluster_id: 'joy' } }, taxonomy);
    if (output) await f.link.dispatchEmotion(output);
  }
  assert.deepEqual(f.writes, ['?', '4\n', '3\n']);
  await f.link.disconnect();
});

test('browser-managed backend windows send each aggregate once through the explicit serial endpoint', async () => {
  const f = fixture({ backend: true });
  f.link.syncFromBackendStatus({ connected: true, port: 'COM3', auto_sync: true });
  const aggregate = { stable: { cluster_id: 'sadness', switched: false }, feedback_window: { rounds: 2 } };
  assert.equal((await f.link.dispatchEmotion(aggregate)).sent, true);
  assert.equal((await f.link.dispatchEmotion(aggregate)).sent, true);
  assert.deepEqual(f.requests, [
    { url: '/api/arduino/send', body: { cmd: '4', emotion_id: 'sadness' } },
    { url: '/api/arduino/send', body: { cmd: '4', emotion_id: 'sadness' } }
  ]);
  assert.deepEqual(f.writes, []);
});
