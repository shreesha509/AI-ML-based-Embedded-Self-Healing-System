#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include "mpu_autoencoder_model.h"

// Hardware Pins & MPU6050 Address
#define SDA_PIN 21
#define SCL_PIN 22
#define MPU_ADDR 0x68
#define LED_PIN 2 // Built-in ESP32 blue LED for visual fault alert

// Sampling & Buffer Configuration (matches 100-sample MATLAB window @ 100 Hz)
#define SAMPLE_PERIOD_MS 10
float bufX[MPU_AE_WINDOW_SIZE];
float bufY[MPU_AE_WINDOW_SIZE];
float bufZ[MPU_AE_WINDOW_SIZE];
int sampleIdx = 0;

// Fault Injection & Self-Healing State
volatile bool injectCommFault = false;
int consecutiveI2CErrors = 0;
int recoveryCount = 0;
bool inSafeState = false;

// --- Low-Level MPU6050 Wake-up ---
bool initMPU6050() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B); // PWR_MGMT_1 register
  Wire.write(0x00); // Wake up MPU6050
  uint8_t err = Wire.endTransmission(true);
  delay(20);
  return (err == 0);
}

// --- Hardware I2C Bus Recovery (9 SCL Clock Pulses + Re-init) ---
bool recoverI2CBusAndSensor() {
  Serial.println("\n[RECOVERY INITIATED] Executing I2C bus recovery & sensor reinitialization...");
  Wire.end();

  pinMode(SDA_PIN, INPUT_PULLUP);
  pinMode(SCL_PIN, OUTPUT);

  // Toggle SCL 9 times to release any stuck slave device
  for (int i = 0; i < 9; i++) {
    digitalWrite(SCL_PIN, HIGH);
    delayMicroseconds(10);
    digitalWrite(SCL_PIN, LOW);
    delayMicroseconds(10);
  }
  digitalWrite(SCL_PIN, HIGH);
  delayMicroseconds(10);

  // Restart I2C peripheral with timeout protection
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);
  Wire.setTimeOut(50);

  // Re-initialize MPU6050 and verify WHO_AM_I (0x75)
  if (!initMPU6050()) return false;

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75);
  if (Wire.endTransmission(false) != 0) return false;

  uint8_t n = Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)1);
  if (n == 1) {
    uint8_t whoAmI = Wire.read();
    if (whoAmI == 0x68 || whoAmI == 0x70) {
      return true;
    }
  }
  return false;
}

// --- Exact 18-Feature Extraction (matches extract_motor_features.m) ---
void extract18Features(float features[MPU_AE_INPUT_SIZE]) {
  const float* axes[3] = { bufX, bufY, bufZ };
  const float eps = 1e-7f;
  int col = 0;

  for (int a = 0; a < 3; a++) {
    const float* x = axes[a];
    double sum = 0.0;
    double sumSq = 0.0;
    float minVal = x[0];
    float maxVal = x[0];
    float maxAbs = fabsf(x[0]);

    for (int i = 0; i < MPU_AE_WINDOW_SIZE; i++) {
      float v = x[i];
      sum += v;
      sumSq += (double)v * (double)v;
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
      float av = fabsf(v);
      if (av > maxAbs) maxAbs = av;
    }

    float meanVal = (float)(sum / MPU_AE_WINDOW_SIZE);
    float rmsVal = sqrtf((float)(sumSq / MPU_AE_WINDOW_SIZE));

    double varSum = 0.0;
    for (int i = 0; i < MPU_AE_WINDOW_SIZE; i++) {
      double d = (double)x[i] - (double)meanVal;
      varSum += d * d;
    }
    // Sample variance (N - 1), matching MATLAB var(x) and std(x)
    float varVal = (float)(varSum / (MPU_AE_WINDOW_SIZE - 1));
    float stdVal = sqrtf(varVal);
    float peakToPeak = maxVal - minVal;
    float crestFactor = maxAbs / (rmsVal + eps);

    features[col + 0] = rmsVal;
    features[col + 1] = stdVal;
    features[col + 2] = varVal;
    features[col + 3] = peakToPeak;
    features[col + 4] = maxAbs;
    features[col + 5] = crestFactor;
    col += 6;
  }
}

// --- FreeRTOS Task: Continuous Monitoring, TinyML Inference & Self-Healing ---
void monitoringTask(void* pvParameters) {
  TickType_t lastWakeTime = xTaskGetTickCount();

  for (;;) {
    vTaskDelayUntil(&lastWakeTime, pdMS_TO_TICKS(SAMPLE_PERIOD_MS));

    // Check Serial Monitor commands for fault injection / reset
    while (Serial.available() > 0) {
      String cmd = Serial.readStringUntil('\n');
      cmd.trim();
      cmd.toUpperCase();
      if (cmd == "INJECT" || cmd == "F") {
        injectCommFault = true;
        Serial.println("\n>>> [TEST INJECTION] Simulated I2C Communication Fault Activated!");
      } else if (cmd == "CLEAR" || cmd == "R") {
        injectCommFault = false;
        inSafeState = false;
        consecutiveI2CErrors = 0;
        digitalWrite(LED_PIN, LOW);
        Serial.println("\n>>> [TEST RESET] Fault injection cleared. Resuming normal monitoring.");
      }
    }

    if (inSafeState) {
      digitalWrite(LED_PIN, !digitalRead(LED_PIN));
      vTaskDelay(pdMS_TO_TICKS(250));
      continue;
    }

    // Attempt I2C read (or simulate corrupted address 0x6F when injected)
    uint8_t targetAddr = injectCommFault ? 0x6F : MPU_ADDR;
    uint32_t tStart = micros();

    Wire.beginTransmission(targetAddr);
    Wire.write(0x3B);
    uint8_t txErr = Wire.endTransmission(false);
    uint8_t bytesRead = 0;

    if (txErr == 0) {
      bytesRead = Wire.requestFrom((uint8_t)targetAddr, (uint8_t)6);
    }
    uint32_t latencyUs = micros() - tStart;

    // --- FAULT TYPE 2 CHECK: I2C Communication / Firmware Fault ---
    if (txErr != 0 || bytesRead != 6) {
      consecutiveI2CErrors++;
      digitalWrite(LED_PIN, HIGH);

      if (consecutiveI2CErrors >= 3) {
        Serial.println("\n==================================================");
        Serial.println("ALERT [FAULT TYPE 2]: I2C COMMUNICATION FAILURE");
        Serial.printf("Evidence: %d consecutive I2C errors (txErr=%d, bytes=%d, latency=%lu us)\n",
                      consecutiveI2CErrors, txErr, bytesRead, latencyUs);
        Serial.println("Diagnosis: Sensor bus unresponsive / firmware fault injected.");

        // Attempt autonomous recovery (up to 3 bounded retries)
        bool recovered = false;
        uint32_t recStart = millis();

        // Clear software fault flag on retry 2 to demonstrate self-healing verification
        for (int attempt = 1; attempt <= 3; attempt++) {
          Serial.printf("[RECOVERY ATTEMPT %d/3] Resetting I2C bus & MPU6050...\n", attempt);
          if (attempt == 2 && injectCommFault) {
            injectCommFault = false; // Auto-heal simulated firmware fault
          }
          if (recoverI2CBusAndSensor()) {
            recovered = true;
            break;
          }
          vTaskDelay(pdMS_TO_TICKS(100));
        }

        if (recovered) {
          uint32_t recTimeMs = millis() - recStart;
          recoveryCount++;
          consecutiveI2CErrors = 0;
          sampleIdx = 0; // Flush stale buffer for fresh verification
          digitalWrite(LED_PIN, LOW);
          Serial.printf("[RECOVERY SUCCESSFUL] Fresh sensor response verified in %lu ms (Total recoveries: %d)\n",
                        recTimeMs, recoveryCount);
          Serial.println("==================================================\n");
        } else {
          inSafeState = true;
          Serial.println("[RECOVERY FAILED] Sensor hardware disconnected or damaged. ENTERING SAFE STATE!");
          Serial.println("Send 'R' in Serial Monitor after reconnecting sensor to reset.");
          Serial.println("==================================================\n");
        }
      }
      continue;
    }

    // Valid I2C frame received
    consecutiveI2CErrors = 0;
    int16_t ax = (Wire.read() << 8) | Wire.read();
    int16_t ay = (Wire.read() << 8) | Wire.read();
    int16_t az = (Wire.read() << 8) | Wire.read();

    bufX[sampleIdx] = (float)ax;
    bufY[sampleIdx] = (float)ay;
    bufZ[sampleIdx] = (float)az;
    sampleIdx++;

    // Run TinyML Dense Autoencoder every 100 samples (1.0 second window)
    if (sampleIdx >= MPU_AE_WINDOW_SIZE) {
      sampleIdx = 0;

      float features[MPU_AE_INPUT_SIZE];
      extract18Features(features);

      uint32_t infStart = micros();
      float mse = computeMpuAnomalyMSE(features);
      uint32_t infTimeUs = micros() - infStart;

      // --- FAULT TYPE 1 CHECK: Physical Vibration Anomaly (TinyML) ---
      if (mse > MPU_AE_THRESHOLD) {
        digitalWrite(LED_PIN, HIGH);
        Serial.println("\n**************************************************");
        Serial.println("ALERT [FAULT TYPE 1]: ABNORMAL MOTOR VIBRATION DETECTED!");
        Serial.printf("TinyML MSE Score: %.4f (Threshold: %.4f | Ratio: %.2fx)\n",
                      mse, MPU_AE_THRESHOLD, mse / MPU_AE_THRESHOLD);
        Serial.printf("Evidence: RMS_X=%.1f, PeakToPeak_X=%.1f, Crest_X=%.2f | I2C Bus: HEALTHY\n",
                      features[0], features[3], features[5]);
        Serial.printf("Diagnosis: External mechanical/vibration fault (Inference time: %lu us)\n", infTimeUs);
        Serial.println("**************************************************\n");
      } else {
        digitalWrite(LED_PIN, LOW);
        Serial.printf("STATUS: NORMAL | I2C: OK | TinyML MSE: %.4f / %.4f | RMS_X: %.1f | Inf: %lu us\n",
                      mse, MPU_AE_THRESHOLD, features[0], infTimeUs);
      }
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  delay(1000);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);
  Wire.setTimeOut(50);

  if (!initMPU6050()) {
    Serial.println("[BOOT ERROR] MPU6050 not detected at 0x68! Check SDA(21), SCL(22), VCC(3.3V), GND.");
  } else {
    Serial.println("\n=== AI-DRIVEN SELF-HEALING EMBEDDED SYSTEM READY ===");
    Serial.println("Commands: Send 'F' to inject firmware/I2C fault | Send 'R' to reset safe state");
  }

  xTaskCreatePinnedToCore(
    monitoringTask,
    "SelfHealingTask",
    8192,
    NULL,
    2,
    NULL,
    1
  );
}

void loop() {
  vTaskDelay(pdMS_TO_TICKS(1000));
}