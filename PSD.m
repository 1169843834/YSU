clear; clc; close all;
%% ================== 全局字体设置 ==================
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultTextFontName', 'Times New Roman');
set(groot, 'defaultAxesFontSize', 28);

%% ================== 参数设置 ==================
inputFile  = 'data1.xlsx';          % 输入Excel文件
outputFile = 'PSD_results.xlsx';   % 输出PSD数据Excel

% Welch参数
overlapRatio = 0.5;   % 窗口重叠比例
nfftFactor   = 1;     % NFFT = max(256, 2^nextpow2(winLen))*nfftFactor

%% ================== 获取所有sheet ==================
[~, sheetNames] = xlsfinfo(inputFile);

% 若输出文件已存在，先删除，避免旧数据残留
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
        error('Sheet "%s" 数据列不足。要求第1列为时间，第2-4列为3个通道。', sheet);
    end
    
    t = data(:,1);
    X = data(:,2:4);
    
    % 删除含NaN的行
    validIdx = all(~isnan([t X]), 2);
    t = t(validIdx);
    X = X(validIdx, :);
    
    if length(t) < 10
        warning('Sheet "%s" 有效数据点过少，已跳过。', sheet);
        continue;
    end
    
    %% ---------- 时间检查与采样频率计算 ----------
    dt = diff(t);
    
    % 去除异常或非正时间间隔
    dt = dt(dt > 0);
    
    if isempty(dt)
        warning('Sheet "%s" 时间列异常，无法计算采样频率，已跳过。', sheet);
        continue;
    end
    
    Fs = 1 / median(dt);   % 自动计算采样频率
    fprintf('  Estimated Fs = %.4f Hz\n', Fs);
    
    % 时间间隔稳定性检查
    if std(dt) > 0.01 * mean(dt)
        warning('Sheet "%s" 时间采样间隔不完全均匀，PSD结果可能受轻微影响。', sheet);
    end
    
    %% ---------- 去均值 ----------
    X = X - mean(X, 1);
    
    N = size(X,1);
    
    %% ---------- Welch参数设置 ----------
    % 窗长建议：取数据长度的1/8到1/4之间，并保证合理下限
    winLen = max(128, floor(N/8));
    if winLen > N
        winLen = N;
    end
    
    overlap = floor(winLen * overlapRatio);
    nfft = max(256, 2^nextpow2(winLen)) * nfftFactor;
    
    %% ---------- 绘图 ----------
    fig = figure('Name', ['PSD - ', sheet], 'Color', 'w', 'Position', [100 100 700 800]);
    
    for ch = 1:3
        
        x = X(:, ch);
        
        % Welch PSD
        [Pxx, f] = pwelch(x, hamming(winLen), overlap, nfft, Fs);
        
        % 如只关心低频，可裁剪频率范围，例如 <= 50 Hz
        % idx = f <= 50;
        % f_plot = f(idx);
        % Pxx_plot = Pxx(idx);
        
        f_plot = f;
        Pxx_plot = Pxx;
        
        %% ----- 作图 -----

        subplot(3,1,ch)
        plot(f_plot, Pxx_plot, 'LineWidth', 1.5)
        xlabel('Frequency (Hz)', 'FontSize', 28)
        ylabel('PSD', 'FontSize', 28)
        title(sprintf('%s - Channel %d', sheet, ch), 'FontSize', 28)
        xlim([0 max(f_plot)])
        grid on
        
        %% ----- 导出到Excel -----
        outSheet = [sheet, '_ch', num2str(ch)];
        
        % Excel sheet 名长度不能超过31字符
        if strlength(outSheet) > 31
            outSheet = extractBetween(outSheet, 1, 31);
            outSheet = outSheet{1};
        end
        Pxx_dB = 10*log10(Pxx_plot + eps);
header = {'Frequency_Hz', 'PSD', 'PSD_dB'};
outputData = [f_plot(:), Pxx_plot(:), Pxx_dB(:)];
        
        
        writecell(header, outputFile, 'Sheet', outSheet, 'Range', 'A1');
        writematrix(outputData, outputFile, 'Sheet', outSheet, 'Range', 'A2');
    end
    
    %% ---------- 保存图片 ----------
    saveas(fig, ['PSD_', sheet, '.png']);
    close(fig);
end

fprintf('\n全部PSD分析完成，结果已保存到 %s\n', outputFile);