
clc;
clear;
close all;

% Load renamed datasets
data1 = readtable('Data_1.csv');
data2 = readtable('Data_2.csv');

% Display column names
disp('Data 1 columns:');
disp(data1.Properties.VariableNames);

disp('Data 2 columns:');
disp(data2.Properties.VariableNames);

% Plot Data 1
figure('Name','Data 1 Vibration');

subplot(3,1,1);
plot(data1.Time, data1.Vibx);
title('Data 1 - X Axis');
grid on;

subplot(3,1,2);
plot(data1.Time, data1.Viby);
title('Data 1 - Y Axis');
grid on;

subplot(3,1,3);
plot(data1.Time, data1.Vibz);
title('Data 1 - Z Axis');
grid on;

% Plot Data 2
figure('Name','Data 2 Vibration');

subplot(3,1,1);
plot(data2.Time, data2.Vibx);
title('Data 2 - X Axis');
grid on;

subplot(3,1,2);
plot(data2.Time, data2.Viby);
title('Data 2 - Y Axis');
grid on;

subplot(3,1,3);
plot(data2.Time, data2.Vibz);
title('Data 2 - Z Axis');
grid on;
