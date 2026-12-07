/*
 * UNO R3, five active-LOW relay modules. USB Serial Monitor: 9600 baud.
 * 1 joy, 2 warmth, 3 calm, 4 sadness, 5 anger; 0 = stop and vent.
 * User confirmed: ALL THREE branch valves are normally OPEN (powered=CLOSED).
 * Common exhaust valve is also normally OPEN (powered=CLOSED).
 * TIMED DEMO ONLY: no calibrated pressure sensing or pressure cutoff.
 * First verify relay/valve logic with pump's 12 V supply DISCONNECTED.
 */
#include <Arduino.h>

const uint8_t PUMP_PIN = 2;
const uint8_t BRANCH_PINS[3] = {3, 4, 5}; // A/B/C
const uint8_t EXHAUST_PIN = 6;
const uint8_t PRESSURE_OUT_PIN = 7;
const uint8_t PRESSURE_SCK_PIN = 8;
const bool BRANCH_NORMALLY_OPEN[3] = {true, true, true};
const bool EXHAUST_NORMALLY_OPEN = true;

// Initial trial times ONLY. They are not validated safe limits or percentages.
const uint16_t VALVE_SETTLE_MS = 100;
const uint16_t RESET_VENT_MS = 2000;
const uint16_t JOY_FILL_MS = 180;
const uint16_t WARM_FILL_MS = 150;
const uint16_t SAD_FILL_MS = 100;
const uint16_t ANGER_FILL_MS = 220;
// Software timeout protects against stuck ON, NOT against overpressure.
const uint16_t MAX_PUMP_ON_MS = 500;
const uint32_t MAX_RUN_MS = 30000UL;
const uint8_t ALL_BAGS = 0x07;

struct Step {
  uint16_t ms;
  uint8_t openBags; // bit0=A, bit1=B, bit2=C
  bool pump;
  bool exhaustOpen;
};
const uint8_t MAX_STEPS = 60;
Step steps[MAX_STEPS];
uint8_t stepCount = 0;
uint8_t stepIndex = 0;
bool playing = false;
bool resetting = false;
bool pumpOn = false;
uint8_t pendingMode = 0;
uint32_t stepStarted = 0;
uint32_t resetStarted = 0;
uint32_t runStarted = 0;
uint32_t pumpStarted = 0;

void relayPower(uint8_t pin, bool energized) {
  digitalWrite(pin, energized ? LOW : HIGH);
}

void setPump(bool on) {
  if (on && !pumpOn) pumpStarted = millis();
  relayPower(PUMP_PIN, on);
  pumpOn = on;
}

void setBranch(uint8_t i, bool open) {
  const bool energize = BRANCH_NORMALLY_OPEN[i] ? !open : open;
  relayPower(BRANCH_PINS[i], energize);
}

void setExhaust(bool open) {
  const bool energize = EXHAUST_NORMALLY_OPEN ? !open : open;
  relayPower(EXHAUST_PIN, energize);
}

void ventAll() {
  setPump(false); // stop pump BEFORE opening exhaust
  setExhaust(true);
  for (uint8_t i = 0; i < 3; ++i) setBranch(i, true);
}

bool addStep(uint16_t ms, uint8_t bags, bool pump, bool exhaust) {
  if (stepCount >= MAX_STEPS || bags > ALL_BAGS ||
      (pump && (bags == 0 || exhaust || ms > MAX_PUMP_ON_MS))) {
    return false;
  }
  steps[stepCount++] = {ms, bags, pump, exhaust};
  return true;
}

bool fillBag(uint8_t bags, uint16_t fillMs, uint16_t holdMs) {
  // Pump remains OFF while valves change. Wait for physical valve motion.
  return addStep(VALVE_SETTLE_MS, bags, false, false) &&
         addStep(fillMs, bags, true, false) &&
         addStep(holdMs, bags, false, false);
}

bool buildMode(uint8_t mode) {
  stepCount = 0;
  bool ok = true;
  switch (mode) {
    case 1: // Joy: A -> B -> C, each rises then falls; repeat twice.
      for (uint8_t round = 0; round < 2; ++round) {
        for (uint8_t bag = 0; bag < 3; ++bag) {
          const uint8_t mask = 1U << bag;
          ok &= fillBag(mask, JOY_FILL_MS, 80);
          ok &= addStep(300, mask, false, true);
          ok &= addStep(100, 0, false, true);
        }
      }
      break;
    case 2: // Warmth: accumulate A, then B, then C; isolate filled bags.
      for (uint8_t bag = 0; bag < 3; ++bag) {
        ok &= fillBag(1U << bag, WARM_FILL_MS, 350);
      }
      ok &= addStep(1800, 0, false, false); // all branches closed, retain air
      break;
    case 3: // Calm: after reset vent, idle with no pumping.
      break;
    case 4: // Sadness: B only, gentle trial fill and longer release.
      ok &= fillBag(0x02, SAD_FILL_MS, 1200);
      ok &= addStep(1500, 0x02, false, true);
      break;
    case 5: // Anger: A+B+C together, three grouped pulses.
      for (uint8_t round = 0; round < 3; ++round) {
        ok &= fillBag(ALL_BAGS, ANGER_FILL_MS, 180);
        ok &= addStep(650, ALL_BAGS, false, true);
      }
      break;
    default:
      return false;
  }
  if (mode != 3) ok &= addStep(RESET_VENT_MS, ALL_BAGS, false, true);
  return ok;
}

void startStep() {
  const Step &s = steps[stepIndex];
  if (!s.pump) setPump(false);
  setExhaust(s.exhaustOpen);
  for (uint8_t i = 0; i < 3; ++i) setBranch(i, s.openBags & (1U << i));
  if (s.pump) setPump(true); // route already settled by preceding step
  stepStarted = millis();
}

void beginReset(uint8_t mode) {
  playing = false;
  pendingMode = mode;
  ventAll();
  resetting = true;
  resetStarted = millis();
  Serial.print(F("VENT / pending mode: "));
  Serial.println(mode);
}

void showHelp() {
  Serial.println(F("1=JOY 2=WARMTH 3=CALM 4=SADNESS 5=ANGER"));
  Serial.println(F("0=STOP+VENT; ?=HELP. USB serial 9600 baud."));
  Serial.println(F("Timed demo, NOT pressure controlled. No Bluetooth reader."));
}

void setup() {
  // Set inactive latch before OUTPUT. Reset/boot high-impedance is not covered.
  for (uint8_t pin = 2; pin <= 6; ++pin) {
    digitalWrite(pin, HIGH);
    pinMode(pin, OUTPUT);
  }
  // Keep unidentified pressure converter clock low; data is not interpreted.
  digitalWrite(PRESSURE_SCK_PIN, LOW);
  pinMode(PRESSURE_SCK_PIN, OUTPUT);
  pinMode(PRESSURE_OUT_PIN, INPUT);
  Serial.begin(9600);
  ventAll();
  showHelp();
}

void loop() {
  // Consume a burst once. STOP wins over all other commands in the burst.
  int8_t request = -1;
  bool stopRequested = false;
  while (Serial.available()) {
    const char c = Serial.read();
    if (c == '0') stopRequested = true;
    else if (c >= '1' && c <= '5') request = c - '0';
    else if (c == '?' || c == 'h' || c == 'H') showHelp();
    // CR/LF and other characters are ignored.
  }
  if (stopRequested) beginReset(0);
  else if (request >= 1) beginReset(request);

  const uint32_t now = millis();
  if (pumpOn && (uint32_t)(now - pumpStarted) >= MAX_PUMP_ON_MS) {
    beginReset(0);
    Serial.println(F("FAULT: continuous pump timeout; stopped and venting."));
    return;
  }
  if (playing && (uint32_t)(now - runStarted) >= MAX_RUN_MS) {
    beginReset(0);
    Serial.println(F("FAULT: sequence timeout; stopped and venting."));
    return;
  }
  if (resetting) {
    if ((uint32_t)(now - resetStarted) < RESET_VENT_MS) return;
    resetting = false;
    if (!pendingMode) {
      Serial.println(F("STOPPED: pump off; all air paths open."));
      return;
    }
    const uint8_t mode = pendingMode;
    pendingMode = 0;
    if (!buildMode(mode)) {
      ventAll();
      Serial.println(F("FAULT: invalid sequence."));
      return;
    }
    Serial.print(F("START mode "));
    Serial.println(mode);
    if (!stepCount) {
      ventAll();
      Serial.println(F("CALM: idle, no active inflation."));
      return;
    }
    stepIndex = 0;
    runStarted = millis();
    playing = true;
    startStep();
    return;
  }
  if (playing && (uint32_t)(now - stepStarted) >= steps[stepIndex].ms) {
    if (++stepIndex < stepCount) startStep();
    else {
      playing = false;
      ventAll();
      Serial.println(F("DONE: pump off; all air paths open."));
    }
  }
}
