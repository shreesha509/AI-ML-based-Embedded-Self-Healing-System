
clc;
clear;
close all;

load('motor_clean_signals.mat');

windowSize = 100;
overlap = 0;

normalFeatures = [];
abnormalFeatures = [];

% Feature extraction for each recording
for label = 1:2

    if label == 1
        signal = normalClean;
    else
        signal = abnormalClean;
    end

    numWindows = floor(size(signal,1)/windowSize);

    features = zeros(numWindows,18);

    for i = 1:numWindows

        idx = (i-1)*windowSize+1:i*windowSize;
        window = signal(idx,:);

        col = 1;

        for axis = 1:3

            x = window(:,axis);

            rmsValue = sqrt(mean(x.^2));
            stdValue = std(x);
            varianceValue = var(x);
            peakToPeak = max(x)-min(x);
            maxAbs = max(abs(x));
            crestFactor = maxAbs/(rmsValue+eps);

            features(i,col:col+5) = ...
                [rmsValue,stdValue,varianceValue,...
                peakToPeak,maxAbs,crestFactor];

            col = col+6;
        end
    end

    if label == 1
        normalFeatures = features;
    else
        abnormalFeatures = features;
    end
end

% Save features
save('motor_features.mat', ...
    'normalFeatures','abnormalFeatures');

fprintf('Normal feature windows: %d\n', ...
    size(normalFeatures,1));

fprintf('Abnormal feature windows: %d\n', ...
    size(abnormalFeatures,1));

disp('Feature extraction completed!');
