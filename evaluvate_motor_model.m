
clc;
clear;
close all;

%% Load saved model and features
load('motor_autoencoder_model.mat');
load('motor_features.mat');

%% Recreate the same normal training/validation split
rng(42);

numNormal = size(normalFeatures,1);
indices = randperm(numNormal);

numTrain = floor(0.80 * numNormal);
valIndices = indices(numTrain+1:end);

XVal = normalFeatures(valIndices,:);

%% Normalize normal validation data
XValNorm = (XVal - featureMean) ./ featureStd;

%% Calculate normal validation reconstruction errors
HVal = tanh(XValNorm * W1 + b1);
XValPred = HVal * W2 + b2;

valErrors = mean((XValPred - XValNorm).^2,2);

%% Calculate abnormal test errors
XTest = (abnormalFeatures - featureMean) ./ featureStd;

HTest = tanh(XTest * W1 + b1);
XTestPred = HTest * W2 + b2;

testErrors = mean((XTestPred - XTest).^2,2);

%% Classify normal and abnormal windows
normalPredictions = valErrors > threshold;
abnormalPredictions = testErrors > threshold;

%% Calculate confusion matrix values
TP = sum(abnormalPredictions);
FN = sum(~abnormalPredictions);

FP = sum(normalPredictions);
TN = sum(~normalPredictions);

%% Calculate performance metrics
accuracy = (TP + TN) / (TP + TN + FP + FN) * 100;

precision = TP / max(TP + FP, eps) * 100;
recall = TP / max(TP + FN, eps) * 100;

specificity = TN / max(TN + FP, eps) * 100;

F1 = 2 * precision * recall / max(precision + recall, eps);

fprintf('\n===== MODEL PERFORMANCE =====\n');

fprintf('True Positive: %d\n',TP);
fprintf('True Negative: %d\n',TN);
fprintf('False Positive: %d\n',FP);
fprintf('False Negative: %d\n',FN);

fprintf('\nAccuracy: %.2f%%\n',accuracy);
fprintf('Precision: %.2f%%\n',precision);
fprintf('Recall: %.2f%%\n',recall);
fprintf('Specificity: %.2f%%\n',specificity);
fprintf('F1 Score: %.2f%%\n',F1);

%% Display confusion matrix
figure;

confusionValues = [TN FP; FN TP];

imagesc(confusionValues);
colorbar;

xticks([1 2]);
yticks([1 2]);

xticklabels({'Normal','Abnormal'});
yticklabels({'Normal','Abnormal'});

xlabel('Predicted Class');
ylabel('Actual Class');

title('Autoencoder Confusion Matrix');

for i = 1:2
    for j = 1:2
        text(j,i,num2str(confusionValues(i,j)), ...
            'HorizontalAlignment','center', ...
            'FontSize',14,'FontWeight','bold');
    end
end
