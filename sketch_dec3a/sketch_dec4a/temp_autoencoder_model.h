#ifndef TEMP_AUTOENCODER_MODEL_H
#define TEMP_AUTOENCODER_MODEL_H

#include <math.h>

#define TEMP_AE_INPUT_SIZE 6
#define TEMP_AE_HIDDEN_SIZE 3
#define TEMP_AE_WINDOW_SIZE 10

const float TEMP_AE_THRESHOLD = 0.26667645f;

const float TEMP_AE_MEAN[TEMP_AE_INPUT_SIZE] = {
  1.00000000f, 0.00000000f, 0.00000000f, 32.66373266f, 0.17532180f, 0.40902425f
};

const float TEMP_AE_STD[TEMP_AE_INPUT_SIZE] = {
  1.00000000f, 1.00000000f, 1.00000000f, 0.92687197f, 0.31621042f, 0.75060247f
};

const float TEMP_AE_W1[TEMP_AE_INPUT_SIZE][TEMP_AE_HIDDEN_SIZE] = {
  { -0.05382439f, -0.12974475f, 0.18169222f },
  { 0.08672322f, 0.09173886f, -0.01238334f },
  { 0.09759865f, 0.01766016f, -0.11106014f },
  { 0.26929070f, -0.69788504f, 0.38819443f },
  { -0.29014557f, 0.08220529f, 0.44047803f },
  { -0.23048635f, 0.34434973f, 0.39179788f }
};

const float TEMP_AE_B1[TEMP_AE_HIDDEN_SIZE] = {
  0.07705843f, -0.06006348f, -0.15376806f
};

const float TEMP_AE_W2[TEMP_AE_HIDDEN_SIZE][TEMP_AE_INPUT_SIZE] = {
  { -0.04861048f, -0.10900466f, 0.05745818f, 0.41250141f, -0.63432584f, -0.44279622f },
  { -0.00126562f, -0.05213747f, -0.01505802f, -1.01937718f, 0.43316360f, 0.60825740f },
  { -0.03666066f, -0.02213429f, 0.02486133f, 0.27310654f, 0.98147490f, 0.83064178f }
};

const float TEMP_AE_B2[TEMP_AE_INPUT_SIZE] = {
  -0.00115531f, 0.00364642f, -0.00516408f, -0.10253394f, 0.26746871f, 0.23092263f
};

// Input features order: [validRatio, timeoutCount, maxStreak, tempMean, tempStd, maxDelta]
inline float computeTempAnomalyMSE(const float rawFeatures[TEMP_AE_INPUT_SIZE]) {
  float xNorm[TEMP_AE_INPUT_SIZE];
  float hidden[TEMP_AE_HIDDEN_SIZE];
  float mse = 0.0f;

  for (int i = 0; i < TEMP_AE_INPUT_SIZE; i++) {
    xNorm[i] = (rawFeatures[i] - TEMP_AE_MEAN[i]) / TEMP_AE_STD[i];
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

#endif // TEMP_AUTOENCODER_MODEL_H
