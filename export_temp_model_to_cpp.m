clc;
clear;

load('temp_autoencoder_model.mat');

fid = fopen('temp_autoencoder_model.h', 'w');

fprintf(fid, '#ifndef TEMP_AUTOENCODER_MODEL_H\n');
fprintf(fid, '#define TEMP_AUTOENCODER_MODEL_H\n\n');
fprintf(fid, '#include <math.h>\n\n');
fprintf(fid, '#define TEMP_AE_INPUT_SIZE 6\n');
fprintf(fid, '#define TEMP_AE_HIDDEN_SIZE 3\n');
fprintf(fid, '#define TEMP_AE_WINDOW_SIZE %d\n\n', windowSize);

fprintf(fid, 'const float TEMP_AE_THRESHOLD = %.8ff;\n\n', threshold);

% featureMean [6]
fprintf(fid, 'const float TEMP_AE_MEAN[TEMP_AE_INPUT_SIZE] = {\n  ');
fprintf(fid, '%.8ff, ', featureMean(1:end-1));
fprintf(fid, '%.8ff\n};\n\n', featureMean(end));

% featureStd [6]
fprintf(fid, 'const float TEMP_AE_STD[TEMP_AE_INPUT_SIZE] = {\n  ');
fprintf(fid, '%.8ff, ', featureStd(1:end-1));
fprintf(fid, '%.8ff\n};\n\n', featureStd(end));

% W1 [6][3]
fprintf(fid, 'const float TEMP_AE_W1[TEMP_AE_INPUT_SIZE][TEMP_AE_HIDDEN_SIZE] = {\n');
for r = 1:6
    fprintf(fid, '  { ');
    fprintf(fid, '%.8ff, ', W1(r, 1:end-1));
    fprintf(fid, '%.8ff }', W1(r, end));
    if r < 6, fprintf(fid, ','); end
    fprintf(fid, '\n');
end
fprintf(fid, '};\n\n');

% b1 [3]
fprintf(fid, 'const float TEMP_AE_B1[TEMP_AE_HIDDEN_SIZE] = {\n  ');
fprintf(fid, '%.8ff, ', b1(1:end-1));
fprintf(fid, '%.8ff\n};\n\n', b1(end));

% W2 [3][6]
fprintf(fid, 'const float TEMP_AE_W2[TEMP_AE_HIDDEN_SIZE][TEMP_AE_INPUT_SIZE] = {\n');
for r = 1:3
    fprintf(fid, '  { ');
    fprintf(fid, '%.8ff, ', W2(r, 1:end-1));
    fprintf(fid, '%.8ff }', W2(r, end));
    if r < 3, fprintf(fid, ','); end
    fprintf(fid, '\n');
end
fprintf(fid, '};\n\n');

% b2 [6]
fprintf(fid, 'const float TEMP_AE_B2[TEMP_AE_INPUT_SIZE] = {\n  ');
fprintf(fid, '%.8ff, ', b2(1:end-1));
fprintf(fid, '%.8ff\n};\n\n', b2(end));

% Ready-to-use C++ inference helper
fprintf(fid, '// Input features order: [validRatio, timeoutCount, maxStreak, tempMean, tempStd, maxDelta]\n');
fprintf(fid, 'inline float computeTempAnomalyMSE(const float rawFeatures[TEMP_AE_INPUT_SIZE]) {\n');
fprintf(fid, '  float xNorm[TEMP_AE_INPUT_SIZE];\n');
fprintf(fid, '  float hidden[TEMP_AE_HIDDEN_SIZE];\n');
fprintf(fid, '  float mse = 0.0f;\n\n');
fprintf(fid, '  for (int i = 0; i < TEMP_AE_INPUT_SIZE; i++) {\n');
fprintf(fid, '    xNorm[i] = (rawFeatures[i] - TEMP_AE_MEAN[i]) / TEMP_AE_STD[i];\n');
fprintf(fid, '  }\n\n');
fprintf(fid, '  for (int h = 0; h < TEMP_AE_HIDDEN_SIZE; h++) {\n');
fprintf(fid, '    float sum = TEMP_AE_B1[h];\n');
fprintf(fid, '    for (int i = 0; i < TEMP_AE_INPUT_SIZE; i++) {\n');
fprintf(fid, '      sum += xNorm[i] * TEMP_AE_W1[i][h];\n');
fprintf(fid, '    }\n');
fprintf(fid, '    hidden[h] = tanhf(sum);\n');
fprintf(fid, '  }\n\n');
fprintf(fid, '  for (int i = 0; i < TEMP_AE_INPUT_SIZE; i++) {\n');
fprintf(fid, '    float recon = TEMP_AE_B2[i];\n');
fprintf(fid, '    for (int h = 0; h < TEMP_AE_HIDDEN_SIZE; h++) {\n');
fprintf(fid, '      recon += hidden[h] * TEMP_AE_W2[h][i];\n');
fprintf(fid, '    }\n');
fprintf(fid, '    float diff = recon - xNorm[i];\n');
fprintf(fid, '    mse += diff * diff;\n');
fprintf(fid, '  }\n\n');
fprintf(fid, '  return mse / (float)TEMP_AE_INPUT_SIZE;\n');
fprintf(fid, '}\n\n');

fprintf(fid, '#endif // TEMP_AUTOENCODER_MODEL_H\n');
fclose(fid);

disp('Exported temp_autoencoder_model.h successfully!');