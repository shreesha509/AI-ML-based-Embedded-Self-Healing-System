clc;
clear;
close all;

%% Load data
normal = readtable('Data_2.csv');
abnormal = readtable('Data_1.csv');

normalData = [normal.Vibx, normal.Viby, normal.Vibz];
abnormalData = [abnormal.Vibx, abnormal.Viby, abnormal.Vibz];

%% Remove DC offset separately from each recording
normalClean = normalData - mean(normalData, 1);
abnormalClean = abnormalData - mean(abnormalData, 1);

%% Compare original and processed signals
figure;

subplot(2,1,1);
plot(normalData(:,3));
title('Normal Z Axis - Original');
grid on;

subplot(2,1,2);
plot(normalClean(:,3));
title('Normal Z Axis - After DC Offset Removal');
grid on;

figure;

subplot(2,1,1);
plot(abnormalData(:,3));
title('Abnormal Z Axis - Original');
grid on;

subplot(2,1,2);
plot(abnormalClean(:,3));
title('Abnormal Z Axis - After DC Offset Removal');
grid on;

%% Calculate RMS after preprocessing
normalRMS = sqrt(mean(normalClean.^2, 1));
abnormalRMS = sqrt(mean(abnormalClean.^2, 1));

fprintf('\nNORMAL RMS (X,Y,Z):\n');
disp(normalRMS);

fprintf('ABNORMAL RMS (X,Y,Z):\n');
disp(abnormalRMS);

%% Save processed signals
save('motor_clean_signals.mat', ...
    'normalClean', 'abnormalClean');

disp('Signal preprocessing completed!');
