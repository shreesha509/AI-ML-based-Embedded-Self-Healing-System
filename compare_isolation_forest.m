clc;
clear;
close all;

load('temp_features.mat');
load('temp_autoencoder_model.mat');

%% 1. Use the exact same contiguous 80/20 normal split
numNormal = size(normalFeatures, 1);
numTrain  = floor(0.80 * numNormal);

XTrain = normalFeatures(1:numTrain, :);
XVal   = normalFeatures(numTrain+1:end, :);

%% 2. Normalize using training statistics
XTrainNorm = (XTrain - featureMean) ./ featureStd;
XValNorm   = (XVal   - featureMean) ./ featureStd;
XFaultNorm = (abnormalFeatures - featureMean) ./ featureStd;

%% 3. Train Pure-MATLAB Isolation Forest (100 iTrees, Subsample = 256)
rng(42);
numTrees    = 100;
subSampleSz = min(256, size(XTrainNorm, 1));
maxDepth    = ceil(log2(subSampleSz));

forest = cell(numTrees, 1);
for t = 1:numTrees
    subIdx = randperm(size(XTrainNorm, 1), subSampleSz);
    forest{t} = buildITree(XTrainNorm(subIdx, :), 0, maxDepth);
end

%% 4. Compute Anomaly Scores & Set Threshold (95th percentile on Validation)
cNorm = avgPathLength(subSampleSz);

trainScores = scoreIForest(forest, XTrainNorm, cNorm);
tic;
valScores   = scoreIForest(forest, XValNorm, cNorm);
faultScores = scoreIForest(forest, XFaultNorm, cNorm);
iforestTotalTimeMs = toc * 1000;
iforestPerSampleUs = (iforestTotalTimeMs * 1000) / (size(XValNorm, 1) + size(XFaultNorm, 1));

ifThreshold = prctile(valScores, 95);

valPredIF   = valScores > ifThreshold;
faultPredIF = faultScores > ifThreshold;

TP = sum(faultPredIF);
FN = sum(~faultPredIF);
FP = sum(valPredIF);
TN = sum(~valPredIF);

detRate = TP / max(TP + FN, eps) * 100;
fpr     = FP / max(FP + TN, eps) * 100;
prec    = TP / max(TP + FP, eps) * 100;
acc     = (TP + TN) / (TP + TN + FP + FN) * 100;
f1      = 2 * prec * detRate / max(prec + detRate, eps);

fprintf('\n===== ISOLATION FOREST BENCHMARK (PURE MATLAB) =====\n');
fprintf('Detection Rate (Recall): %.2f%% (%d / %d)\n', detRate, TP, TP + FN);
fprintf('False-Positive Rate:     %.2f%% (%d / %d)\n', fpr, FP, TN + FP);
fprintf('Precision:               %.2f%%\n', prec);
fprintf('Accuracy:                %.2f%%\n', acc);
fprintf('F1 Score:                %.2f%%\n', f1);
fprintf('Anomaly Threshold:       %.4f\n', ifThreshold);
fprintf('PC Inference Time:       %.2f us / window (100 trees)\n', iforestPerSampleUs);

%% Local Helper Functions
function node = buildITree(X, currentDepth, maxDepth)
    n = size(X, 1);
    if currentDepth >= maxDepth || n <= 1
        node.isExternal = true;
        node.size = n;
        return;
    end
    numFeatures = size(X, 2);
    q = randi(numFeatures);
    minVal = min(X(:, q));
    maxVal = max(X(:, q));
    if minVal == maxVal
        node.isExternal = true;
        node.size = n;
        return;
    end
    p = minVal + rand() * (maxVal - minVal);
    leftMask = X(:, q) < p;

    node.isExternal = false;
    node.splitAttr  = q;
    node.splitVal   = p;
    node.left       = buildITree(X(leftMask, :), currentDepth + 1, maxDepth);
    node.right      = buildITree(X(~leftMask, :), currentDepth + 1, maxDepth);
end

function scores = scoreIForest(forest, X, cNorm)
    n = size(X, 1);
    numTrees = numel(forest);
    pathLengths = zeros(n, numTrees);
    for t = 1:numTrees
        for i = 1:n
            pathLengths(i, t) = pathLength(X(i, :), forest{t}, 0);
        end
    end
    meanPaths = mean(pathLengths, 2);
    scores = 2 .^ (-meanPaths / cNorm);
end

function len = pathLength(x, node, currentDepth)
    if node.isExternal
        len = currentDepth + avgPathLength(node.size);
        return;
    end
    if x(node.splitAttr) < node.splitVal
        len = pathLength(x, node.left, currentDepth + 1);
    else
        len = pathLength(x, node.right, currentDepth + 1);
    end
end

function c = avgPathLength(n)
    if n <= 1
        c = 0;
    elseif n == 2
        c = 1;
    else
        c = 2 * (log(n - 1) + 0.5772156649) - (2 * (n - 1) / n);
    end
end