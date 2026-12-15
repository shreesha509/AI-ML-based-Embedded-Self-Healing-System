clc;
clear;
close all;

% Change COM port according to your ESP32
port = "COM10";
baudRate = 115200;

s = serialport(port, baudRate);
configureTerminator(s, "LF");
flush(s);

disp("Connected to ESP32!");

figure;

h = animatedline('Color','b');
xlabel('Sample Number');
ylabel('Acceleration X (raw)');
title('Live MPU6050 Vibration Data');
grid on;

sample = 0;

while ishandle(gcf)

    line = readline(s);

    values = str2double(split(strtrim(line), ','));

    if numel(values) == 3 && all(isfinite(values))
        sample = sample + 1;

        addpoints(h, sample, values(1));
        drawnow limitrate;
    end
end

clear s;