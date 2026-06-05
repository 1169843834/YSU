clear; clc; close all;

%% ================== 参数 ==================
filename = 'data1.xlsx';       % 输入文件
outputFile = 'FFT_results.xlsx'; % 输出FFT数据
Fs = 500;                     % 采样频率（根据实验修改）

%% ================== 获取sheet ==================
[~, sheetNames] = xlsfinfo(filename);

%% ================== 主循环 ==================
for s = 1:length(sheetNames)
    
    sheet = sheetNames{s};
    
    % 读取数据
    data = readmatrix(filename, 'Sheet', sheet);
    
    % 判断是否有时间列
    if size(data,2) == 4
        t = data(:,1);
        X = data(:,2:4);
    else
        X = data(:,1:3);
        t = (0:size(X,1)-1)'/Fs;
    end
    
    % 去均值
    X = X - mean(X);
    
    N = size(X,1);
    f = (0:N-1)*(Fs/N);
    
    %% ================== FFT计算 ==================
    figure('Name', ['FFT - ', sheet], 'Color', 'w');
    
    for ch = 1:3
        
        x = X(:,ch);
        
        Y = fft(x);
        P2 = abs(Y/N);
        P1 = P2(1:N/2+1);
        P1(2:end-1) = 2*P1(2:end-1);
        
        f1 = f(1:N/2+1);
        
        %% ====== 绘图 ======
        subplot(3,1,ch)
        plot(f1, P1, 'LineWidth', 1.5)
        xlabel('Frequency (Hz)')
        ylabel('Amplitude')
        title([sheet, ' - Channel ', num2str(ch)])
        xlim([0 Fs/2])
        grid on
        
        %% ====== 保存FFT数据到Excel ======
        outputData = [f1(:), P1(:)];
        
        % 表头
        header = {'Frequency_Hz', 'Amplitude'};
        
        % sheet名称（避免非法字符）
        outSheet = [sheet, '_ch', num2str(ch)];
        
        % 写入Excel
        writecell(header, outputFile, 'Sheet', outSheet, 'Range', 'A1');
        writematrix(outputData, outputFile, 'Sheet', outSheet, 'Range', 'A2');
        
    end
    
    %% ====== 保存图片 ======
    saveas(gcf, ['FFT_', sheet, '.png'])
    
end