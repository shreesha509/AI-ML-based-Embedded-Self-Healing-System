#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include "mpu_autoencoder_model.h"

#define SDA_PIN 21
#define SCL_PIN 22
#define MPU_ADDR 0x68
#define LED_PIN 2

float baseX = 0.0f, baseY = 0.0f, baseZ = 0.0f;
bool firstSample = true;

float bufX[MPU_AE_WINDOW_SIZE];
float bufY[MPU_AE_WINDOW_SIZE];
float bufZ[MPU_AE_WINDOW_SIZE];
int sampleIdx = 0;

void writeMPURegister(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission(true);
}

bool readRawAccel(int16_t &ax, int16_t &ay, int16_t &az) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)6) != 6) return false;

  ax = (Wire.read() << 8) | Wire.read();
  ay = (Wire.read() << 8) | Wire.read();
  az = (Wire.read() << 8) | Wire.read();
  return true;
}

void extract18Features(float features[MPU_AE_INPUT_SIZE]) {
  const float* axes[3] = { bufX, bufY, bufZ };
  const float eps = 1e-7f;
  int col = 0;

  for (int a = 0; a < 3; a++) {
    const float* x = axes[a];
    double sum = 0.0, sumSq = 0.0;
    float minVal = x[0], maxVal = x[0], maxAbs = fabsf(x[0]);

    for (int i = 0; i < MPU_AE_WINDOW_SIZE; i++) {
      float v = x[i];
      sum += v;
      sumSq += (double)v * (double)v;
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
      if (fabsf(v) > maxAbs) maxAbs = fabsf(v);
    }

    float meanVal = (float)(sum / MPU_AE_WINDOW_SIZE);
    float rmsVal = sqrtf((float)(sumSq / MPU_AE_WINDOW_SIZE));

    double varSum = 0.0;
    for (int i = 0; i < MPU_AE_WINDOW_SIZE; i++) {
      double d = (double)x[i] - (double)meanVal;
      varSum += d * d;
    }
    float varVal = (float)(varSum / (MPU_AE_WINDOW_SIZE - 1));
    float stdVal = sqrtf(varVal);

    features[col + 0] = rmsVal;
    features[col + 1] = stdVal;
    features[col + 2] = varVal;
    features[col + 3] = maxVal - minVal;
    features[col + 4] = maxAbs;
    features[col + 5] = maxAbs / (rmsVal + eps);
    col += 6;
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  delay(1000);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);
  Wire.setTimeOut(50);

  writeMPURegister(0x6B, 0x01); // PLL clock
  delay(50);
  writeMPURegister(0x1A, 0x04); // ~21 Hz DLPF
  writeMPURegister(0x19, 0x09); // 100 Hz sample rate
  writeMPURegister(0x1C, 0x00); // +/- 2g
  delay(50);

  Serial.println("=== MPU6050 AC-VIBRATION + TINYML DIAGNOSTIC ===");
}

void loop() {
  int16_t ax, ay, az;
  if (readRawAccel(ax, ay, az)) {
    if (firstSample) {
      baseX = ax; baseY = ay; baseZ = az;
      firstSample = false;
    }

    baseX = 0.95f * baseX + 0.05f * (float)ax;
    baseY = 0.95f * baseY + 0.05f * (float)ay;
    baseZ = 0.95f * baseZ + 0.05f * (float)az;

    bufX[sampleIdx] = (float)ax - baseX;
    bufY[sampleIdx] = (float)ay - baseY;
    bufZ[sampleIdx] = (float)az - baseZ;
    sampleIdx++;

    if (sampleIdx >= MPU_AE_WINDOW_SIZE) {
      sampleIdx = 0;
      float features[MPU_AE_INPUT_SIZE];
      extract18Features(features);
      float mse = computeMpuAnomalyMSE(features);

      Serial.printf("RMS(X,Y,Z): %.1f, %.1f, %.1f | TinyML MSE: %.4f (Threshold: %.4f) -> %s\n",
                    features[0], features[6], features[12],
                    mse, MPU_AE_THRESHOLD,
                    (mse > MPU_AE_THRESHOLD) ? "FAULT" : "NORMAL");
    }
  } else {
    Serial.println("I2C_READ_ERROR");
  }
  delay(10); // 100 Hz (100 samples = 1 output per second)
}