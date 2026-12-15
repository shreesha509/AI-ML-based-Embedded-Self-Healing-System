clc;
clear;
close all;

%% 1. Load temperature dataset
tbl = readtable('TEMPDATA_converted.csv');
temp = tbl.Temperature_C;
status = string(tbl.Status);

fprintf('Total rows loaded: %d\n', height(tbl));
fprintf('NORMAL rows: %d | FAULT rows: %d\n', ...
    sum(status == "NORMAL"), sum(status == "FAULT"));

%% 2. Sliding-window feature extraction (windowSize = 10, step = 1)
windowSize = 10;
numRows = height(tbl);
numWindows = numRows - windowSize + 1;

XAll = zeros(numWindows, 6);
windowLabels = strings(numWindows, 1); % "NORMAL" only if all 10 rows are NORMAL

lastKnownTemp = mean(temp, 'omitnan'); % fallback initialization

for i = 1:numWindows
    idx = i : (i + windowSize - 1);
    wTemp = temp(idx);
    wStatus = status(idx);

    isValid = ~isnan(wTemp);
    validTemps = wTemp(isValid);

    % Feature 1: Valid reading ratio (0 to 1)
    validRatio = sum(isValid) / windowSize;

    % Feature 2: Timeout / missing count (0 to 10)
    timeoutCount = sum(~isValid);

    % Feature 3: Max consecutive timeout streak
    maxStreak = 0;
    currStreak = 0;
    for k = 1:windowSize
        if ~isValid(k)
            currStreak = currStreak + 1;
            if currStreak > maxStreak
                maxStreak = currStreak;
            end
        else
            currStreak = 0;
        end
    end

    % Features 4, 5, 6: Temperature statistics on valid readings
    if ~isempty(validTemps)
        tempMean = mean(validTemps);
        lastKnownTemp = tempMean;
        if numel(validTemps) > 1
            tempStd = std(validTemps);
            maxDelta = max(abs(diff(validTemps)));
        else
            tempStd = 0;
            maxDelta = 0;
        end
    else
        tempMean = lastKnownTemp;
        tempStd = 0;
        maxDelta = 0;
    end

    XAll(i, :) = [validRatio, timeoutCount, maxStreak, tempMean, tempStd, maxDelta];

    if all(wStatus == "NORMAL")
        windowLabels(i) = "NORMAL";
    else
        windowLabels(i) = "FAULT";
    end
end

%% 3. Separate pure NORMAL windows vs FAULT windows
normalFeatures = XAll(windowLabels == "NORMAL", :);
abnormalFeatures = XAll(windowLabels == "FAULT", :);

save('temp_features.mat', 'normalFeatures', 'abnormalFeatures', 'windowSize');

fprintf('\nFeature extraction completed!\n');
fprintf('Pure NORMAL windows: %d\n', size(normalFeatures, 1));
fprintf('FAULT windows: %d\n', size(abnormalFeatures, 1));