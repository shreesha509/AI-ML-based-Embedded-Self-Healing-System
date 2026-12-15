clc;
clear;

load('motor_autoencoder_model.mat');

fid = fopen('mpu_autoencoder_model.h', 'w');

fprintf(fid, '#ifndef MPU_AUTOENCODER_MODEL_H\n');
fprintf(fid, '#define MPU_AUTOENCODER_MODEL_H\n\n');
fprintf(fid, '#include <math.h>\n\n');
fprintf(fid, '#define MPU_AE_INPUT_SIZE 18\n');
fprintf(fid, '#define MPU_AE_HIDDEN_SIZE 9\n');
fprintf(fid, '#define MPU_AE_WINDOW_SIZE 100\n\n');

fprintf(fid, 'const float MPU_AE_THRESHOLD = %.8ff;\n\n', threshold);

% featureMean [18]
fprintf(fid, 'const float MPU_AE_MEAN[MPU_AE_INPUT_SIZE] = {\n  ');
fprintf(fid, '%.8ff, ', featureMean(1:end-1));
fprintf(fid, '%.8ff\n};\n\n', featureMean(end));

% featureStd [18]
fprintf(fid, 'const float MPU_AE_STD[MPU_AE_INPUT_SIZE] = {\n  ');
fprintf(fid, '%.8ff, ', featureStd(1:end-1));
fprintf(fid, '%.8ff\n};\n\n', featureStd(end));

% W1 [18][9]
fprintf(fid, 'const float MPU_AE_W1[MPU_AE_INPUT_SIZE][MPU_AE_HIDDEN_SIZE] = {\n');
for r = 1:18
    fprintf(fid, '  { ');
    fprintf(fid, '%.8ff, ', W1(r, 1:end-1));
    fprintf(fid, '%.8ff }', W1(r, end));
    if r < 18, fprintf(fid, ','); end
    fprintf(fid, '\n');
end
fprintf(fid, '};\n\n');

% b1 [9]
fprintf(fid, 'const float MPU_AE_B1[MPU_AE_HIDDEN_SIZE] = {\n  ');
fprintf(fid, '%.8ff, ', b1(1:end-1));
fprintf(fid, '%.8ff\n};\n\n', b1(end));

% W2 [9][18]
fprintf(fid, 'const float MPU_AE_W2[MPU_AE_HIDDEN_SIZE][MPU_AE_INPUT_SIZE] = {\n');
for r = 1:9
    fprintf(fid, '  { ');
    fprintf(fid, '%.8ff, ', W2(r, 1:end-1));
    fprintf(fid, '%.8ff }', W2(r, end));
    if r < 9, fprintf(fid, ','); end
    fprintf(fid, '\n');
end
fprintf(fid, '};\n\n');

% b2 [18]
fprintf(fid, 'const float MPU_AE_B2[MPU_AE_INPUT_SIZE] = {\n  ');
fprintf(fid, '%.8ff, ', b2(1:end-1));
fprintf(fid, '%.8ff\n};\n\n', b2(end));

% C++ Inference Function
fprintf(fid, 'inline float computeMpuAnomalyMSE(const float rawFeatures[MPU_AE_INPUT_SIZE]) {\n');
fprintf(fid, '  float xNorm[MPU_AE_INPUT_SIZE];\n');
fprintf(fid, '  float hidden[MPU_AE_HIDDEN_SIZE];\n');
fprintf(fid, '  float mse = 0.0f;\n\n');
fprintf(fid, '  for (int i = 0; i < MPU_AE_INPUT_SIZE; i++) {\n');
fprintf(fid, '    xNorm[i] = (rawFeatures[i] - MPU_AE_MEAN[i]) / MPU_AE_STD[i];\n');
fprintf(fid, '  }\n\n');
fprintf(fid, '  for (int h = 0; h < MPU_AE_HIDDEN_SIZE; h++) {\n');
fprintf(fid, '    float sum = MPU_AE_B1[h];\n');
fprintf(fid, '    for (int i = 0; i < MPU_AE_INPUT_SIZE; i++) {\n');
fprintf(fid, '      sum += xNorm[i] * MPU_AE_W1[i][h];\n');
fprintf(fid, '    }\n');
fprintf(fid, '    hidden[h] = tanhf(sum);\n');
fprintf(fid, '  }\n\n');
fprintf(fid, '  for (int i = 0; i < MPU_AE_INPUT_SIZE; i++) {\n');
fprintf(fid, '    float recon = MPU_AE_B2[i];\n');
fprintf(fid, '    for (int h = 0; h < MPU_AE_HIDDEN_SIZE; h++) {\n');
fprintf(fid, '      recon += hidden[h] * MPU_AE_W2[h][i];\n');
fprintf(fid, '    }\n');
fprintf(fid, '    float diff = recon - xNorm[i];\n');
fprintf(fid, '    mse += diff * diff;\n');
fprintf(fid, '  }\n\n');
fprintf(fid, '  return mse / (float)MPU_AE_INPUT_SIZE;\n');
fprintf(fid, '}\n\n');

fprintf(fid, '#endif // MPU_AUTOENCODER_MODEL_H\n');
fclose(fid);

disp('Exported mpu_autoencoder_model.h successfully!');