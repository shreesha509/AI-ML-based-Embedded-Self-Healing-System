
clc;
clear;
close all;

%% Load trained model and data
load('motor_autoencoder_model.mat');
load('motor_features.mat');

%% Normalize abnormal features
XTest = (abnormalFeatures - featureMean) ./ featureStd;

%% Reconstruct using trained autoencoder
HTest = tanh(XTest * W1 + b1);
XTestPred = HTest * W2 + b2;

%% Calculate reconstruction error
testErrors = mean((XTestPred - XTest).^2,2);

%% Detect anomalies
predictedAnomaly = testErrors > threshold;

%% Display results
totalWindows = length(testErrors);
anomalyWindows = sum(predictedAnomaly);
normalWindows = totalWindows - anomalyWindows;

fprintf('\nABNORMAL DATA TEST RESULTS\n');
fprintf('Total test windows: %d\n',totalWindows);
fprintf('Detected abnormal windows: %d\n',anomalyWindows);
fprintf('Predicted normal windows: %d\n',normalWindows);
fprintf('Detection percentage: %.2f%%\n', ...
    100 * anomalyWindows / totalWindows);

%% Plot reconstruction errors
figure;

plot(testErrors,'b-o','LineWidth',1);
hold on;

yline(threshold,'r--','Anomaly Threshold','LineWidth',2);

xlabel('Abnormal Test Window');
ylabel('Reconstruction Error');
title('Autoencoder Abnormal Vibration Detection');
legend('Reconstruction Error','Threshold');
grid on;
