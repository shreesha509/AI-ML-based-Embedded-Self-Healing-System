clc;
clear;
close all;

%% Load datasets
normal = readtable('Data_2.csv');
abnormal = readtable('Data_1.csv');

%% Extract vibration channels
normalData = [normal.Vibx, normal.Viby, normal.Vibz];
abnormalData = [abnormal.Vibx, abnormal.Viby, abnormal.Vibz];

%% 1. Check missing and invalid values
fprintf('\nNORMAL DATA\n');
fprintf('Missing values: %d\n', sum(ismissing(normalData), 'all'));
fprintf('NaN values: %d\n', sum(isnan(normalData), 'all'));
fprintf('Infinite values: %d\n', sum(isinf(normalData), 'all'));

fprintf('\nABNORMAL DATA\n');
fprintf('Missing values: %d\n', sum(ismissing(abnormalData), 'all'));
fprintf('NaN values: %d\n', sum(isnan(abnormalData), 'all'));
fprintf('Infinite values: %d\n', sum(isinf(abnormalData), 'all'));

%% 2. Check duplicate rows
fprintf('\nDuplicate normal rows: %d\n', ...
    sum(ismember(normalData, normalData, 'rows')) - size(normalData,1));

fprintf('Duplicate abnormal rows: %d\n', ...
    sum(ismember(abnormalData, abnormalData, 'rows')) - size(abnormalData,1));

%% 3. Check constant channels
fprintf('\nNormal standard deviations:\n');
disp(std(normalData, 0, 1));

fprintf('Abnormal standard deviations:\n');
disp(std(abnormalData, 0, 1));

%% 4. Check time intervals
normalTimeDiff = diff(normal.Time);
abnormalTimeDiff = diff(abnormal.Time);

fprintf('\nNormal time interval:\n');
disp([min(normalTimeDiff), median(normalTimeDiff), max(normalTimeDiff)]);

fprintf('Abnormal time interval:\n');
disp([min(abnormalTimeDiff), median(abnormalTimeDiff), max(abnormalTimeDiff)]);

%% 5. Check signal ranges
fprintf('\nNormal minimum values:\n');
disp(min(normalData));

fprintf('Normal maximum values:\n');
disp(max(normalData));

fprintf('Abnormal minimum values:\n');
disp(min(abnormalData));

fprintf('Abnormal maximum values:\n');
disp(max(abnormalData));

disp('DATA QUALITY CHECK COMPLETED!');
