clear; clc; close all;

%% ================== 全局字体设置 ==================
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultTextFontName', 'Times New Roman');
set(groot, 'defaultAxesFontSize', 28);

%% ================== 参数设置 ==================
inputFile  = 'data.xlsx';
outputFile = 'STFT_results.xlsx';

winTime = 0.25;          % 窗长（秒）
overlapRatio = 0.75;     
nfftFactor = 1;

fMaxPlot = 50;           % 频率显示范围
exportMode = 'dB';       % magnitude / power / dB

%% ================== 获取sheet ==================
[~, sheetNames] = xlsfinfo(inputFile);

if exist(outputFile, 'file')
    delete(outputFile);
end

%% ================== 主循环 ==================
for s = 1:length(sheetNames)
    
    sheet = sheetNames{s};
    fprintf('Processing sheet: %s\n', sheet);
    
    %% ---------- 读取数据 ----------
    data = readmatrix(inputFile, 'Sheet', sheet);
    
    if size(data,2) < 4
        warning('Sheet "%s" 数据不足，跳过。', sheet);
        continue;
    end
    
    t = data(:,1);
    X = data(:,2:4);
    
    validIdx = all(~isnan([t X]), 2);
    t = t(validIdx);
    X = X(validIdx,:);
    
    if numel(t) < 20
        warning('Sheet "%s" 数据太少，跳过。', sheet);
        continue;
    end
    
    %% ---------- 自动计算采样频率 ----------
    dt = diff(t);
    dt = dt(dt > 0);
    Fs = 1 / median(dt);
    
    fprintf('  Fs = %.2f Hz\n', Fs);
    
    %% ---------- 去均值 ----------
    X = X - mean(X,1);
    
    %% ---------- STFT参数 ----------
    winLen = round(winTime * Fs);
    winLen = max(winLen, 32);
    
    overlap = floor(winLen * overlapRatio);
    nfft = max(256, 2^nextpow2(winLen)) * nfftFactor;
    
    %% ---------- 创建图 ----------
    fig = figure('Name', ['STFT - ', sheet], ...
                 'Color', 'w', ...
                 'Position', [100 100 850 900]);
    
    for ch = 1:3
        
        x = X(:,ch);
        
        %% ---------- STFT ----------
        [S, F, T] = spectrogram(x, hamming(winLen), overlap, nfft, Fs);
        
        switch lower(exportMode)
            case 'magnitude'
                Z = abs(S);
            case 'power'
                Z = abs(S).^2;
            case 'db'
                Z = 20*log10(abs(S)+eps);
        end
        
        %% ---------- 频率裁剪 ----------
        idxF = F <= fMaxPlot;
        F_plot = F(idxF);
        Z_plot = Z(idxF,:);
        
        %% ---------- 作图 ----------
        subplot(3,1,ch)
        imagesc(T, F_plot, Z_plot)
        axis xy
        
        xlabel('Time (s)', 'FontSize', 28)
        ylabel('Frequency (Hz)', 'FontSize', 28)
        
        title(sprintf('%s - Channel %d', sheet, ch), ...
            'FontSize', 28, 'FontWeight', 'bold')
        
        set(gca, 'FontSize', 28, 'LineWidth', 1.2)
        
        cb = colorbar;
        set(cb, 'FontSize', 26)
        
        ylim([0 fMaxPlot])
        
        %% ---------- 导出Excel ----------
        outSheet = [sheet, '_ch', num2str(ch)];
        if length(outSheet) > 31
            outSheet = outSheet(1:31);
        end
        
        exportCell = cell(length(F_plot)+1, length(T)+1);
        exportCell{1,1} = 'Freq_Time';
        
        % 时间轴
        for j = 1:length(T)
            exportCell{1, j+1} = T(j);
        end
        
        % 频率轴
        for i = 1:length(F_plot)
            exportCell{i+1, 1} = F_plot(i);
        end
        
        % STFT数据
        for i = 1:length(F_plot)
            for j = 1:length(T)
                exportCell{i+1, j+1} = Z_plot(i,j);
            end
        end
        
        writecell(exportCell, outputFile, 'Sheet', outSheet, 'Range', 'A1');
    end
    
    %% ---------- 高清保存 ----------
    exportgraphics(fig, ['STFT_', sheet, '.tif'], 'Resolution', 600);
    
    close(fig);
end

fprintf('\nSTFT分析完成（论文级图像已生成）\n');