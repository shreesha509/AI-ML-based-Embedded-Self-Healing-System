clc;
clear;
close all;

%% 1. Load saved model and features
load('temp_autoencoder_model.mat');
load('temp_features.mat');

%% 2. Recreate exact contiguous validation split (last 20% of normal windows)
numNormal = size(normalFeatures, 1);
numTrain  = floor(0.80 * numNormal);
XVal      = normalFeatures(numTrain+1:end, :);

%% 3. Normalize validation and fault windows using training statistics
XValNorm   = (XVal - featureMean) ./ featureStd;
XFaultNorm = (abnormalFeatures - featureMean) ./ featureStd;

%% 4. Forward pass on Normal Validation set
HVal      = tanh(XValNorm * W1 + b1);
XValPred  = HVal * W2 + b2;
valErrors = mean((XValPred - XValNorm).^2, 2);

%% 5. Forward pass on Fault Test set
HFault      = tanh(XFaultNorm * W1 + b1);
XFaultPred  = HFault * W2 + b2;
faultErrors = mean((XFaultPred - XFaultNorm).^2, 2);

%% 6. Classify using validated threshold
valPredAnomaly   = valErrors > threshold;
faultPredAnomaly = faultErrors > threshold;

TP = sum(faultPredAnomaly);
FN = sum(~faultPredAnomaly);
FP = sum(valPredAnomaly);
TN = sum(~valPredAnomaly);

%% 7. Compute evaluation metrics
detectionRate     = TP / max(TP + FN, eps) * 100; % Recall / Sensitivity
falsePositiveRate = FP / max(FP + TN, eps) * 100;
accuracy          = (TP + TN) / (TP + TN + FP + FN) * 100;
precision         = TP / max(TP + FP, eps) * 100;
specificity       = TN / max(TN + FP, eps) * 100;
f1Score           = 2 * precision * detectionRate / max(precision + detectionRate, eps);

fprintf('\n===== TEMPERATURE AUTOENCODER EVALUATION =====\n');
fprintf('True Positive  (Faults Detected):     %d / %d\n', TP, TP + FN);
fprintf('False Negative (Faults Missed):       %d / %d\n', FN, TP + FN);
fprintf('True Negative  (Normal Confirmed):    %d / %d\n', TN, TN + FP);
fprintf('False Positive (False Alarms):        %d / %d\n', FP, TN + FP);
fprintf('----------------------------------------------\n');
fprintf('Detection Rate (Recall): %.2f%%\n', detectionRate);
fprintf('False-Positive Rate:     %.2f%%\n', falsePositiveRate);
fprintf('Precision:               %.2f%%\n', precision);
fprintf('Specificity:             %.2f%%\n', specificity);
fprintf('Accuracy:                %.2f%%\n', accuracy);
fprintf('F1 Score:                %.2f%%\n', f1Score);
fprintf('Mean Fault MSE vs Threshold: %.4f vs %.4f\n', mean(faultErrors), threshold);

%% 8. Plot Confusion Matrix & Reconstruction Error Comparison
figure('Name', 'Temperature Autoencoder Evaluation');

subplot(1, 2, 1);
cm = [TN FP; FN TP];
imagesc(cm);
colorbar;
xticks([1 2]); yticks([1 2]);
xticklabels({'Normal', 'Fault'});
yticklabels({'Normal', 'Fault'});
xlabel('Predicted Class');
ylabel('Actual Class');
title('Confusion Matrix');
for r = 1:2
    for c = 1:2
        text(c, r, num2str(cm(r, c)), ...
            'HorizontalAlignment', 'center', ...
            'FontSize', 13, 'FontWeight', 'bold', 'Color', 'k');
    end
end

subplot(1, 2, 2);
semilogy(1:length(valErrors), valErrors, 'g.', 'DisplayName', 'Normal Val MSE');
hold on;
semilogy(length(valErrors) + (1:length(faultErrors)), faultErrors, 'r.', 'DisplayName', 'Fault MSE');
yline(threshold, 'b--', 'Threshold', 'LineWidth', 1.8, 'DisplayName', 'Threshold');
xlabel('Window Index');
ylabel('Reconstruction Error (Log Scale)');
title('Normal vs Fault Reconstruction Error');
legend('Location', 'best');
grid on;