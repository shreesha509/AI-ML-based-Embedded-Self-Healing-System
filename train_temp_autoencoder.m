clc;
clear;
close all;

load('temp_features.mat');

%% 1. Contiguous 80/20 split on pure NORMAL windows (prevents window overlap leakage)
numNormal = size(normalFeatures, 1);
numTrain = floor(0.80 * numNormal);

XTrain = normalFeatures(1:numTrain, :);
XVal   = normalFeatures(numTrain+1:end, :);

%% 2. Normalize using training statistics only
featureMean = mean(XTrain, 1);
featureStd  = std(XTrain, 0, 1);
featureStd(featureStd == 0) = 1;

XTrainNorm = (XTrain - featureMean) ./ featureStd;
XValNorm   = (XVal   - featureMean) ./ featureStd;

%% 3. Configure 6 -> 3 -> 6 Dense Autoencoder
inputSize  = 6;
hiddenSize = 3;

rng(42);
W1 = randn(inputSize, hiddenSize) * 0.1;
b1 = zeros(1, hiddenSize);

W2 = randn(hiddenSize, inputSize) * 0.1;
b2 = zeros(1, inputSize);

learningRate = 0.005;
epochs = 3000;

%% 4. Train using normal data only
for epoch = 1:epochs
    % Forward pass
    H = tanh(XTrainNorm * W1 + b1);
    XPred = H * W2 + b2;

    % Reconstruction error
    err = XPred - XTrainNorm;

    % Backpropagation
    dXPred = 2 * err / numel(XTrainNorm);

    dW2 = H' * dXPred;
    db2 = sum(dXPred, 1);

    dH  = (dXPred * W2') .* (1 - H.^2);
    dW1 = XTrainNorm' * dH;
    db1 = sum(dH, 1);

    % Update weights
    W2 = W2 - learningRate * dW2;
    b2 = b2 - learningRate * db2;

    W1 = W1 - learningRate * dW1;
    b1 = b1 - learningRate * db1;

    if mod(epoch, 500) == 0
        trainMSE = mean(err.^2, 'all');
        fprintf('Epoch %d / %d | Train MSE: %.6f\n', epoch, epochs, trainMSE);
    end
end

%% 5. Calculate validation reconstruction errors & set threshold (95th percentile)
HVal = tanh(XValNorm * W1 + b1);
XValPred = HVal * W2 + b2;
valErrors = mean((XValPred - XValNorm).^2, 2);

threshold = prctile(valErrors, 95);

%% 6. Save trained model
save('temp_autoencoder_model.mat', ...
    'W1', 'b1', 'W2', 'b2', ...
    'featureMean', 'featureStd', 'threshold', 'windowSize');

fprintf('\nTRAINING COMPLETED!\n');
fprintf('Training windows: %d | Validation windows: %d\n', size(XTrainNorm, 1), size(XValNorm, 1));
fprintf('Final Validation MSE (mean): %.6f\n', mean(valErrors));
fprintf('Anomaly Threshold (95th percentile): %.6f\n', threshold);

figure;
histogram(valErrors, 30);
hold on;
xline(threshold, 'r--', 'Threshold', 'LineWidth', 2);
xlabel('Reconstruction Error (MSE)');
ylabel('Window Count');
title('Normal Validation Reconstruction Errors');
grid on;