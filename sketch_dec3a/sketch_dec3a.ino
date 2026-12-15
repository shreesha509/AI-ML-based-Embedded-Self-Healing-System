#include <Arduino.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <math.h>
#include "temp_autoencoder_model.h"

#define ONE_WIRE_BUS 4   // Yellow (DATA) -> GPIO 4 (with 4.7k pull-up to 3V3)
#define LED_PIN 2        // Onboard ESP32 blue LED

OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature sensors(&oneWire);

#define SAMPLE_PERIOD_MS 750
float tempBuf[TEMP_AE_WINDOW_SIZE];
bool validBuf[TEMP_AE_WINDOW_SIZE];
int bufCount = 0;
float lastKnownTemp = 27.0f;

float ambientBaselineTemp = 27.0f;
bool baselineCalibrated = false;

volatile bool injectCommFault = false;
int consecutiveBusErrors = 0;
int recoveryCount = 0;
bool inSafeState = false;

// Strictly rejects disconnected/unpowered/ghost readings (-127, 85, 0, or >15 C jump)
bool isValidHardwareReading(float tempC) {
  if (tempC == DEVICE_DISCONNECTED_C) return false;
  if (fabsf(tempC - 85.0f) < 0.1f) return false; // Power-on reset / VCC disconnected
  if (fabsf(tempC - 0.0f) < 0.1f) return false;  // GND / DATA short or power drop
  if (tempC <= -55.0f || tempC >= 125.0f) return false;
  if (baselineCalibrated && fabsf(tempC - lastKnownTemp) > 15.0f) return false; // Impossible 1-sample jump = bus glitch
  return true;
}

float computeAdaptedTempMSE(const float rawFeatures[TEMP_AE_INPUT_SIZE]) {
  float xNorm[TEMP_AE_INPUT_SIZE];
  float hidden[TEMP_AE_HIDDEN_SIZE];
  float mse = 0.0f;

  const float normalRef[TEMP_AE_INPUT_SIZE] = {
    1.0f,
    0.0f,
    0.0f,
    baselineCalibrated ? ambientBaselineTemp : TEMP_AE_MEAN[3],
    0.0f,
    0.0f
  };

  const float normalScale[TEMP_AE_INPUT_SIZE] = {
    0.15f,
    1.00f,
    1.00f,
    1.35f,
    0.65f,
    0.75f
  };

  for (int i = 0; i < TEMP_AE_INPUT_SIZE; i++) {
    xNorm[i] = (rawFeatures[i] - normalRef[i]) / normalScale[i];
  }

  for (int h = 0; h < TEMP_AE_HIDDEN_SIZE; h++) {
    float sum = TEMP_AE_B1[h];
    for (int i = 0; i < TEMP_AE_INPUT_SIZE; i++) {
      sum += xNorm[i] * TEMP_AE_W1[i][h];
    }
    hidden[h] = tanhf(sum);
  }

  for (int i = 0; i < TEMP_AE_INPUT_SIZE; i++) {
    float recon = TEMP_AE_B2[i];
    for (int h = 0; h < TEMP_AE_HIDDEN_SIZE; h++) {
      recon += hidden[h] * TEMP_AE_W2[h][i];
    }
    float diff = recon - xNorm[i];
    mse += diff * diff;
  }

  return mse / (float)TEMP_AE_INPUT_SIZE;
}

bool recoverOneWireAndSensor() {
  Serial.println("\n[RECOVERY INITIATED] Executing 1-Wire bus reset & DS18B20 reinitialization...");
  pinMode(ONE_WIRE_BUS, OUTPUT);
  digitalWrite(ONE_WIRE_BUS, LOW);
  delayMicroseconds(600);
  pinMode(ONE_WIRE_BUS, INPUT_PULLUP);
  delay(20);

  if (oneWire.reset() != 1) return false;
  sensors.begin();
  sensors.setResolution(10);
  sensors.setWaitForConversion(true);
  delay(50);

  if (sensors.getDeviceCount() == 0) return false;

  sensors.requestTemperatures();
  float testTemp = sensors.getTempCByIndex(0);
  if (isValidHardwareReading(testTemp)) {
    lastKnownTemp = testTemp;
    return true;
  }
  return false;
}

void extract6TempFeatures(float features[TEMP_AE_INPUT_SIZE]) {
  int validCount = 0;
  int maxStreak = 0;
  int currStreak = 0;
  float validTemps[TEMP_AE_WINDOW_SIZE];

  for (int i = 0; i < TEMP_AE_WINDOW_SIZE; i++) {
    if (validBuf[i]) {
      validTemps[validCount++] = tempBuf[i];
      currStreak = 0;
    } else {
      currStreak++;
      if (currStreak > maxStreak) maxStreak = currStreak;
    }
  }

  float validRatio = (float)validCount / (float)TEMP_AE_WINDOW_SIZE;
  float timeoutCount = (float)(TEMP_AE_WINDOW_SIZE - validCount);
  float tempMean = lastKnownTemp;
  float tempStd = 0.0f;
  float maxDelta = 0.0f;

  if (validCount > 0) {
    double sum = 0.0;
    for (int i = 0; i < validCount; i++) sum += validTemps[i];
    tempMean = (float)(sum / validCount);
    lastKnownTemp = tempMean;

    if (validCount > 1) {
      double varSum = 0.0;
      for (int i = 0; i < validCount; i++) {
        double d = (double)validTemps[i] - (double)tempMean;
        varSum += d * d;
        if (i > 0) {
          float delta = fabsf(validTemps[i] - validTemps[i - 1]);
          if (delta > maxDelta) maxDelta = delta;
        }
      }
      tempStd = sqrtf((float)(varSum / (validCount - 1)));
    }
  }

  features[0] = validRatio;
  features[1] = timeoutCount;
  features[2] = (float)maxStreak;
  features[3] = tempMean;
  features[4] = tempStd;
  features[5] = maxDelta;
}

void tempMonitoringTask(void* pvParameters) {
  TickType_t lastWakeTime = xTaskGetTickCount();

  for (;;) {
    vTaskDelayUntil(&lastWakeTime, pdMS_TO_TICKS(SAMPLE_PERIOD_MS));

    while (Serial.available() > 0) {
      String cmd = Serial.readStringUntil('\n');
      cmd.trim();
      cmd.toUpperCase();
      if (cmd == "F" || cmd == "INJECT") {
        injectCommFault = true;
        Serial.println("\n>>> [TEST INJECTION] Simulated DS18B20 Communication Fault Activated!");
      } else if (cmd == "R" || cmd == "CLEAR") {
        injectCommFault = false;
        inSafeState = false;
        consecutiveBusErrors = 0;
        bufCount = 0;
        baselineCalibrated = false;
        digitalWrite(LED_PIN, LOW);
        Serial.println("\n>>> [TEST RESET] Fault cleared. Recalibrating room baseline...");
      }
    }

    if (inSafeState) {
      digitalWrite(LED_PIN, !digitalRead(LED_PIN));
      vTaskDelay(pdMS_TO_TICKS(250));
      continue;
    }

    float tempC = DEVICE_DISCONNECTED_C;
    bool isReadingValid = false;

    if (!injectCommFault) {
      // Check physical presence & device count BEFORE trusting temperature
      if (oneWire.reset() == 1 && sensors.getDeviceCount() > 0) {
        sensors.requestTemperatures();
        tempC = sensors.getTempCByIndex(0);
        isReadingValid = isValidHardwareReading(tempC);
      }
    }

    // --- FAULT TYPE 2: Power (3V3/GND) or Data (GPIO 4) Wire Removed ---
    if (!isReadingValid) {
      consecutiveBusErrors++;
      digitalWrite(LED_PIN, HIGH);
      Serial.printf("BUS_ERROR | Consecutive: %d/2 | Raw: %.2f C | 1-Wire: FAULT\n", consecutiveBusErrors, tempC);

      if (consecutiveBusErrors >= 2) {
        Serial.println("\n==================================================");
        Serial.println("ALERT [FAULT TYPE 2]: DS18B20 COMMUNICATION / POWER FAULT");
        Serial.printf("Evidence: %d consecutive invalid reads (raw=%.1f C)\n", consecutiveBusErrors, tempC);
        Serial.println("Diagnosis: Power (3V3/GND) or DATA (GPIO 4) wire removed, or firmware hang.");

        bool recovered = false;
        uint32_t recStart = millis();
        for (int attempt = 1; attempt <= 3; attempt++) {
          Serial.printf("[RECOVERY ATTEMPT %d/3] Resetting 1-Wire bus & DS18B20...\n", attempt);
          if (attempt == 2 && injectCommFault) injectCommFault = false;
          if (recoverOneWireAndSensor()) {
            recovered = true;
            break;
          }
          vTaskDelay(pdMS_TO_TICKS(150));
        }

        if (recovered) {
          recoveryCount++;
          consecutiveBusErrors = 0;
          bufCount = 0;
          digitalWrite(LED_PIN, LOW);
          Serial.printf("[RECOVERY SUCCESSFUL] Valid DS18B20 reading (%.2f C) restored in %lu ms (Recoveries: %d)\n",
                        lastKnownTemp, millis() - recStart, recoveryCount);
          Serial.println("==================================================\n");
        } else {
          inSafeState = true;
          Serial.println("[RECOVERY FAILED] DS18B20 physically disconnected or unpowered! ENTERING SAFE STATE!");
          Serial.println("Reconnect sensor wires (3V3, GND, GPIO 4) and send 'R' to resume.");
          Serial.println("==================================================\n");
        }
      }
      continue;
    }

    consecutiveBusErrors = 0;

    // --- 10-Sample Room Baseline Calibration ---
    if (bufCount < TEMP_AE_WINDOW_SIZE) {
      tempBuf[bufCount] = tempC;
      validBuf[bufCount] = true;
      bufCount++;
      Serial.printf("[WARMUP %d/%d] Ambient Temp: %.2f C (Calibrating room baseline...)\n",
                    bufCount, TEMP_AE_WINDOW_SIZE, tempC);

      if (bufCount == TEMP_AE_WINDOW_SIZE && !baselineCalibrated) {
        float features[TEMP_AE_INPUT_SIZE];
        extract6TempFeatures(features);
        ambientBaselineTemp = features[3];
        lastKnownTemp = ambientBaselineTemp;
        baselineCalibrated = true;
        Serial.printf("[BASELINE LOCKED] Ambient Room Temp = %.2f C (Offset = %+.2f C)\n",
                      ambientBaselineTemp, ambientBaselineTemp - TEMP_AE_MEAN[3]);
      }
      continue;
    }

    for (int i = 1; i < TEMP_AE_WINDOW_SIZE; i++) {
      tempBuf[i - 1] = tempBuf[i];
      validBuf[i - 1] = validBuf[i];
    }
    tempBuf[TEMP_AE_WINDOW_SIZE - 1] = tempC;
    validBuf[TEMP_AE_WINDOW_SIZE - 1] = true;

    float features[TEMP_AE_INPUT_SIZE];
    extract6TempFeatures(features);

    uint32_t infStart = micros();
    float mse = computeAdaptedTempMSE(features);
    uint32_t infTimeUs = micros() - infStart;

    // --- FAULT TYPE 1: Abnormal Temperature Rise ---
    float tempRise = fabsf(tempC - ambientBaselineTemp);
    if (mse > TEMP_AE_THRESHOLD && tempRise >= 1.8f) {
      digitalWrite(LED_PIN, HIGH);
      Serial.println("\n**************************************************");
      Serial.println("ALERT [FAULT TYPE 1]: ABNORMAL TEMPERATURE DETECTED!");
      Serial.printf("Current Temp: %.2f C | Window Mean: %.2f C | Max Delta: %.2f C\n",
                    tempC, features[3], features[5]);
      Serial.printf("TinyML MSE Score: %.4f (Threshold: %.4f | Ratio: %.2fx)\n",
                    mse, TEMP_AE_THRESHOLD, mse / TEMP_AE_THRESHOLD);
      Serial.printf("Diagnosis: Temperature rose %+.2f C above calibrated room baseline (Inf: %lu us)\n",
                    tempC - ambientBaselineTemp, infTimeUs);
      Serial.println("**************************************************\n");
    } else {
      digitalWrite(LED_PIN, LOW);
      Serial.printf("STATUS: NORMAL | Temp: %.2f C | 1-Wire: OK | TinyML MSE: %.4f / %.4f | Inf: %lu us\n",
                    tempC, mse, TEMP_AE_THRESHOLD, infTimeUs);
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  delay(1000);

  sensors.begin();
  sensors.setResolution(10);
  sensors.setWaitForConversion(true);

  Serial.println("\n=== DS18B20 SELF-HEALING EMBEDDED SYSTEM READY ===");
  Serial.printf("Detected DS18B20 sensors on GPIO %d: %d\n", ONE_WIRE_BUS, sensors.getDeviceCount());
  Serial.println("Commands: Send 'F' to inject communication fault | Send 'R' to reset safe state");

  xTaskCreatePinnedToCore(tempMonitoringTask, "DS18B20_SelfHeal", 8192, NULL, 2, NULL, 1);
}

void loop() {
  vTaskDelay(pdMS_TO_TICKS(1000));
}