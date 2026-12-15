
clc;
clear;
close all;

%% Load datasets
abnormal = readtable('Data_1.csv');
normal = readtable('Data_2.csv');

%% Extract X, Y, Z vibration signals
normalData = [normal.Vibx, normal.Viby, normal.Vibz];
abnormalData = [abnormal.Vibx, abnormal.Viby, abnormal.Vibz];

%% Check data
fprintf('Normal samples: %d\n', size(normalData,1));
fprintf('Abnormal samples: %d\n', size(abnormalData,1));

%% Remove invalid rows
normalData = normalData(all(isfinite(normalData),2),:);
abnormalData = abnormalData(all(isfinite(abnormalData),2),:);

%% Split normal data into training and validation
N = size(normalData,1);
splitPoint = floor(0.8*N);

trainData = normalData(1:splitPoint,:);
validationData = normalData(splitPoint+1:end,:);

%% Normalize using training statistics
mu = mean(trainData,1);
sigma = std(trainData,0,1);
sigma(sigma == 0) = 1;

trainData = (trainData-mu)./sigma;
validationData = (validationData-mu)./sigma;
abnormalData = (abnormalData-mu)./sigma;

%% Create non-overlapping windows
windowSize = 100;

numTrain = floor(size(trainData,1)/windowSize);
numVal = floor(size(validationData,1)/windowSize);
numFault = floor(size(abnormalData,1)/windowSize);

XTrain = zeros(windowSize,3,numTrain);
XVal = zeros(windowSize,3,numVal);
XFault = zeros(windowSize,3,numFault);

for i = 1:numTrain
    idx = (i-1)*windowSize+1:i*windowSize;
    XTrain(:,:,i) = trainData(idx,:);
end

for i = 1:numVal
    idx = (i-1)*windowSize+1:i*windowSize;
    XVal(:,:,i) = validationData(idx,:);
end

for i = 1:numFault
    idx = (i-1)*windowSize+1:i*windowSize;
    XFault(:,:,i) = abnormalData(idx,:);
end

fprintf('\nPreprocessing completed!\n');
fprintf('Training windows: %d\n', numTrain);
fprintf('Validation windows: %d\n', numVal);
fprintf('Fault testing windows: %d\n', numFault);

save('motor_preprocessed.mat', ...
    'XTrain','XVal','XFault','mu','sigma','windowSize');

disp('Saved motor_preprocessed.mat');
