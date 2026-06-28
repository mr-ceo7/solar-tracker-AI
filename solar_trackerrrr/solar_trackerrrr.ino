/*
 * ============================================================
 *  HELIOS-AI  —  Arduino Uno Slave Driver (DAQ & Actuators)
 * ============================================================
 *  Acts as a dedicated peripheral for the ESP-01. Handles:
 *    - 4 LDR Sensors: TL (A0), TR (A1), BL (A2), BR (A3)
 *    - 2 Servo Motors: Horizontal (Pin 10), Vertical (Pin 9)
 *    - I2C 16x2 LCD Display (0x3F I2C address)
 *    - Piezo Buzzer: Pin 6 (melodic beeps & resting pulse)
 *    - Responds to UART serial commands from the ESP-01 master.
 *
 *  YSK 2026  |   Kisii School  |  Predictive Solar Optimization
 * ============================================================
 */

#include <Wire.h>
#include <LCD-I2C.h>
#include <Servo.h>

// ─── Pin Definitions ────────────────────────────────────────
#define BUZZER_PIN 6
#define LDR_TL A0 // Top Left
#define LDR_TR A1 // Top Right
#define LDR_BL A2 // Bottom Left
#define LDR_BR A3 // Bottom Right

// ─── LCD Setup ──────────────────────────────────────────────
LCD_I2C lcd(0x3F, 16, 2);

// ─── Servos ─────────────────────────────────────────────────
Servo servoH, servoV;
int posH = 90;
int posV = 90;
int lastPosH = 90;
int lastPosV = 90;
int targetH = 90;
int targetV = 90;

// ─── System Modes ───────────────────────────────────────────
enum Mode { MODE_REACTIVE, MODE_AI, MODE_MANUAL };
Mode currentMode = MODE_REACTIVE;

// ─── Timing Variables (Non-blocking execution) ──────────────
unsigned long lastTelemetryTime = 0;
unsigned long lastLcdUpdateTime = 0;
unsigned long lastReactiveStepTime = 0;
unsigned long lastMoveTime = 0;
unsigned long lastRestingBeepTime = 0;

const unsigned long TELEMETRY_INTERVAL = 300;   // Send packet every 500ms
const unsigned long LCD_UPDATE_INTERVAL = 1000; // Refresh screen every 1s
const unsigned long REACTIVE_STEP_INTERVAL =
    70; // Step servos every 150ms in reactive mode
const unsigned long IDLE_TIMEOUT_MS =
    1000; // Play idle chime after 2.5s of no movement
const unsigned long RESTING_BEEP_INTERVAL =
    3000; // Chirp heartbeat every 4 seconds when resting

// ─── Movement Tracking State ────────────────────────────────
bool wasMoving = false;

// ─── Sudden Drop Detection Variables ────────────────────────
unsigned long lastDropCheckTime = 0;
int ldrHistory[3] = {800, 800, 800};
bool isCovered = false;

// ─── Serial Communication Buffer ─────────────────────────────
char rxBuf[48];
byte rxLen = 0;

// ─── Buzzer Melodies ────────────────────────────────────────
void playTone(unsigned int frequency, unsigned long duration_ms) {
  if (frequency == 0) {
    delay(duration_ms);
    return;
  }
  tone(BUZZER_PIN, frequency, duration_ms);
  delay(duration_ms);
  noTone(BUZZER_PIN);
}

void beepClick() { playTone(4000, 20); }

void beepWelcome() {
  playTone(523, 100);
  delay(20);
  playTone(659, 100);
  delay(20);
  playTone(784, 150);
}

void beepDone() {
  playTone(2000, 80);
  delay(40);
  playTone(2000, 80);
}

void beepError() {
  for (int i = 0; i < 3; i++) {
    playTone(200, 80);
    delay(20);
  }
}

void beepSuccess() {
  playTone(1000, 50);
  delay(30);
  playTone(1500, 50);
  delay(30);
  playTone(2000, 50);
  delay(30);
  playTone(2500, 100);
}

// Mode Transitions
void beepModeReactive() {
  playTone(800, 60);
  delay(30);
  playTone(1000, 80);
}

void beepModeAI() {
  playTone(1000, 50);
  delay(20);
  playTone(1300, 50);
  delay(20);
  playTone(1600, 80);
}

void beepModeManual() {
  playTone(600, 70);
  delay(30);
  playTone(800, 70);
}

void beepTracking() {
  // A micro-click (very short high-frequency tick) to indicate adjustment
  tone(BUZZER_PIN, 800, 40);
}

void beepIdle() {
  // A descending double tone when tracker settles
  playTone(800, 70);
  delay(40);
  playTone(550, 100);
}

// ─── Serial Command Handler ──────────────────────────────────
void handleCommand(char *cmd) {
  if (strncmp(cmd, "MODE:REACTIVE", 13) == 0) {
    currentMode = MODE_REACTIVE;
    beepModeReactive();
  } else if (strncmp(cmd, "MODE:AI", 7) == 0) {
    currentMode = MODE_AI;
    beepModeAI();
  } else if (strncmp(cmd, "MODE:MANUAL", 11) == 0) {
    currentMode = MODE_MANUAL;
    beepModeManual();
  } else if (strncmp(cmd, "MOVE:", 5) == 0) {
    // Parse format: MOVE:posH,posV
    char *comma = strchr(cmd + 5, ',');
    if (comma != NULL) {
      *comma = '\0';
      targetH = atoi(cmd + 5);
      targetV = atoi(comma + 1);

      // Constrain inputs
      targetH = constrain(targetH, 0, 180);
      targetV = constrain(targetV, 0, 150);

      if (currentMode == MODE_AI || currentMode == MODE_MANUAL) {
        posH = targetH;
        posV = targetV;
        servoH.write(posH);
        servoV.write(posV);
      }
    }
  } else if (strncmp(cmd, "BEEP:CLICK", 10) == 0) {
    beepClick();
  } else if (strncmp(cmd, "BEEP:WELCOME", 12) == 0) {
    beepWelcome();
  } else if (strncmp(cmd, "BEEP:DONE", 9) == 0) {
    beepDone();
  } else if (strncmp(cmd, "BEEP:ERROR", 10) == 0) {
    beepError();
  } else if (strncmp(cmd, "BEEP:SUCCESS", 12) == 0) {
    beepSuccess();
  }
}

// ─── Setup ──────────────────────────────────────────────────
void setup() {
  Serial.begin(9600);
  Wire.begin();
  lcd.begin(&Wire);
  lcd.display();
  lcd.backlight();

  pinMode(BUZZER_PIN, OUTPUT);

  servoH.attach(10);
  servoV.attach(9);

  servoH.write(posH);
  servoV.write(posV);

  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("Helios-AI Portal");
  lcd.setCursor(0, 1);
  lcd.print("Init System...");

  beepWelcome();
  delay(1000);
  lcd.clear();
}

// ─── Main Loop ──────────────────────────────────────────────
void loop() {
  unsigned long currentMillis = millis();

  // 1. Read LDR Sensors
  int tl = analogRead(LDR_TL);
  int tr = analogRead(LDR_TR);
  int bl = analogRead(LDR_BL);
  int br = analogRead(LDR_BR);

  // 2. Compute Simulated Voltage (Based on Average Light Intensity)
  float avgLdr = (tl + tr + bl + br) / 4.0;
  float simulatedVoltage =
      (avgLdr / 1023.0) * 5.0; // Scale 0-1023 LDR reading to 0-5V

  // 3. Handle Serial Communication (Non-blocking)
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (rxLen > 0) {
        rxBuf[rxLen] = '\0';
        handleCommand(rxBuf);
        rxLen = 0;
      }
    } else if (rxLen < sizeof(rxBuf) - 1) {
      rxBuf[rxLen++] = c;
    }
  }

  // 4. Execute Reactive Tracking (Only in REACTIVE mode)
  if (currentMode == MODE_REACTIVE) {
    if (currentMillis - lastReactiveStepTime >= REACTIVE_STEP_INTERVAL) {
      lastReactiveStepTime = currentMillis;

      int threshold = 15; // Noise rejection deadband
      int top = (tl + tr) / 2;
      int bottom = (bl + br) / 2;
      int left = (tl + bl) / 2;
      int right = (tr + br) / 2;

      // Adjust vertical servo
      if (abs(top - bottom) > threshold) {
        if (top > bottom && posV < 150)
          posV += 1;
        else if (bottom > top && posV > 0)
          posV -= 1;
        servoV.write(posV);
      }

      // Adjust horizontal servo
      if (abs(right - left) > threshold) {
        if (right > left && posH < 180)
          posH += 1;
        else if (left > right && posH > 0)
          posH -= 1;
        servoH.write(posH);
      }
    }
  }

  // 5. Detect and Audibly Signal Servo Movement
  if (posH != lastPosH || posV != lastPosV) {
    beepTracking();
    lastPosH = posH;
    lastPosV = posV;
    wasMoving = true;
    lastMoveTime = currentMillis;
  }

  // 6. Detect and Audibly Signal Idle Settle
  if (wasMoving && (currentMillis - lastMoveTime >= IDLE_TIMEOUT_MS)) {
    beepIdle();
    wasMoving = false;
    lastRestingBeepTime = currentMillis; // Sync heartbeat interval
  }

  // 7. Pulse Resting Heartbeat Beep (urgent double-beep if covered, standard heartbeat if resting)
  if (!wasMoving) {
    if (currentMillis - lastRestingBeepTime >= RESTING_BEEP_INTERVAL) {
      lastRestingBeepTime = currentMillis;
      if (isCovered) {
        // High urgency alert chirp when covered!
        tone(BUZZER_PIN, 850, 80);
        delay(120);
        tone(BUZZER_PIN, 850, 80);
      } else {
        tone(BUZZER_PIN, 800, 100);
        delay(40);
        tone(BUZZER_PIN, 500, 100);
      }
    }
  }

  // 8. Send Telemetry Packet to ESP-01 Master (appends covered flag as 8th field)
  if (currentMillis - lastTelemetryTime >= TELEMETRY_INTERVAL) {
    lastTelemetryTime = currentMillis;

    // Packet structure: DATA:tl,tr,bl,br,posH,posV,voltage,isCovered
    Serial.print(F("DATA:"));
    Serial.print(tl);
    Serial.print(F(","));
    Serial.print(tr);
    Serial.print(F(","));
    Serial.print(bl);
    Serial.print(F(","));
    Serial.print(br);
    Serial.print(F(","));
    Serial.print(posH);
    Serial.print(F(","));
    Serial.print(posV);
    Serial.print(F(","));
    Serial.print(simulatedVoltage, 2);
    Serial.print(F(","));
    Serial.println(isCovered ? 1 : 0);
  }

  // 9. Update local 16x2 LCD display (shows ALERT if covered)
  if (currentMillis - lastLcdUpdateTime >= LCD_UPDATE_INTERVAL) {
    lastLcdUpdateTime = currentMillis;

    lcd.setCursor(0, 0);
    if (isCovered) {
      lcd.print(F("ALERT: OCCLUDED "));
      lcd.setCursor(0, 1);
      lcd.print(F("CHECK PANEL CELL"));
    } else {
      lcd.print(F("MODE: "));
      if (currentMode == MODE_REACTIVE)
        lcd.print(F("REACTIVE"));
      else if (currentMode == MODE_AI)
        lcd.print(F("AI-EDGE "));
      else if (currentMode == MODE_MANUAL)
        lcd.print(F("MANUAL  "));

      lcd.setCursor(0, 1);
      lcd.print(F("H:"));
      lcd.print(posH);
      lcd.print(F(" V:"));
      lcd.print(posV);
      lcd.print(F(" "));
      lcd.print(simulatedVoltage, 1);
      lcd.print(F("V   ")); // extra spaces to clear previous text
    }
  }

  // 10. Perform Sudden Drop Detection (LDR drop of >50% in 2s)
  if (currentMillis - lastDropCheckTime >= 1000) {
    lastDropCheckTime = currentMillis;
    
    // Shift history
    ldrHistory[2] = ldrHistory[1];
    ldrHistory[1] = ldrHistory[0];
    ldrHistory[0] = (int)avgLdr;
    
    int prevVal = ldrHistory[2];
    int currVal = ldrHistory[0];
    
    if (prevVal > 300 && currVal < 185 && (prevVal - currVal) > (prevVal / 2)) {
      if (!isCovered) {
        isCovered = true;
        // Alarm chime
        tone(BUZZER_PIN, 850, 80);
        delay(120);
        tone(BUZZER_PIN, 850, 80);
      }
    } else if (currVal > 220) {
      isCovered = false;
    }
  }
}
