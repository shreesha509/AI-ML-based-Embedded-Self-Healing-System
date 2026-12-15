
clc;
clear;
close all;

load('motor_features.mat');

%% 1. Split normal data
rng(42);

numNormal = size(normalFeatures,1);
indices = randperm(numNormal);

numTrain = floor(0.80 * numNormal);

XTrain = normalFeatures(indices(1:numTrain),:);
XVal = normalFeatures(indices(numTrain+1:end),:);

%% 2. Normalize features
featureMean = mean(XTrain,1);
featureStd = std(XTrain,0,1);
featureStd(featureStd == 0) = 1;

XTrain = (XTrain - featureMean) ./ featureStd;
XVal = (XVal - featureMean) ./ featureStd;

%% 3. Configure autoencoder
inputSize = 18;
hiddenSize = 9;

rng(42);

W1 = randn(inputSize,hiddenSize) * 0.1;
b1 = zeros(1,hiddenSize);

W2 = randn(hiddenSize,inputSize) * 0.1;
b2 = zeros(1,inputSize);

learningRate = 0.001;
epochs = 2000;

%% 4. Train using normal data
for epoch = 1:epochs

    % Encoder
    H = tanh(XTrain * W1 + b1);

    % Decoder
    XPred = H * W2 + b2;

    % Reconstruction error
    error = XPred - XTrain;

    % Backpropagation
    dXPred = 2 * error / numel(XTrain);

    dW2 = H' * dXPred;
    db2 = sum(dXPred,1);

    dH = (dXPred * W2') .* (1 - H.^2);

    dW1 = XTrain' * dH;
    db1 = sum(dH,1);

    % Update weights
    W2 = W2 - learningRate * dW2;
    b2 = b2 - learningRate * db2;

    W1 = W1 - learningRate * dW1;
    b1 = b1 - learningRate * db1;

    if mod(epoch,200) == 0
        fprintf('Epoch %d / %d\n',epoch,epochs);
    end
end

%% 5. Calculate validation reconstruction errors
HVal = tanh(XVal * W1 + b1);
XValPred = HVal * W2 + b2;

valErrors = mean((XValPred - XVal).^2,2);

%% 6. Determine anomaly threshold
threshold = prctile(valErrors,95);

%% 7. Save trained model
save('motor_autoencoder_model.mat', ...
    'W1','b1','W2','b2', ...
    'featureMean','featureStd','threshold');

%% 8. Display results
fprintf('\nAUTOENCODER TRAINING COMPLETED!\n');
fprintf('Training windows: %d\n',size(XTrain,1));
fprintf('Validation windows: %d\n',size(XVal,1));
fprintf('Anomaly threshold: %.6f\n',threshold);

figure;
histogram(valErrors);
hold on;
xline(threshold,'r--','Anomaly Threshold');
xlabel('Reconstruction Error');
ylabel('Number of Windows');
title('Normal Validation Reconstruction Errors');
grid on;
