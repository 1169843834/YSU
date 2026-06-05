clear; clc; close all;

%% ================== 参数设置 ==================
fileName = 'data.xlsx';     % 你的Excel文件
numChannels = 3;            % 三通道
targetLength = 256;         % 每个样本统一重采样长度
trainRatio = 0.7;
valRatio   = 0.15;
testRatio  = 0.15;

rng(42);                    % 固定随机种子，保证可复现

%% ===== 分段参数（可根据数据调整） =====
smoothWin = 41;             % 平滑窗口
thrScale = 0.35;            % 阈值比例
minSegLen = 120;            % 最短动作长度（采样点）
mergeGap = 80;              % 若两个动作间隔过短，则合并
padPts = 40;                % 每段前后扩展点数

%% ================== 读取所有sheet ==================
[~, sheetNames] = xlsfinfo(fileName);
numClasses = numel(sheetNames);

X = {};          % 每个样本存为 [numChannels × targetLength]
Y = categorical; % 标签

sampleInfo = [];

for s = 1:numClasses
    sheet = sheetNames{s};
    T = readtable(fileName, 'Sheet', sheet);

    if width(T) < 4
        warning('Sheet %s 列数不足，跳过。', sheet);
        continue;
    end

    time = T{:,1};
    sig  = T{:,2:4};

    % 去除 NaN
    validIdx = all(~isnan([time sig]), 2);
    time = time(validIdx);
    sig  = sig(validIdx,:);

    if size(sig,1) < 500
        warning('Sheet %s 数据太短，跳过。', sheet);
        continue;
    end

    %% ---------- 自动计算采样频率 ----------
    dt = diff(time);
    dt = dt(dt > 0);
    Fs = 1 / median(dt);

    %% ---------- 简单预处理 ----------
    % 去均值
    sig = sig - mean(sig,1);

    % 通道归一到相近量级，防止1ch/2ch/3ch量纲差异过大
    for c = 1:numChannels
        sig(:,c) = sig(:,c) / (std(sig(:,c)) + eps);
    end

    %% ---------- 构造包络并自动分段 ----------
    env = sqrt(sum(sig.^2, 2));               % 多通道合成能量
    envSmooth = movmean(env, smoothWin);

    baseLevel = median(envSmooth);
    peakLevel = max(envSmooth);
    thr = baseLevel + thrScale * (peakLevel - baseLevel);

    active = envSmooth > thr;

    % 找连续段
    d = diff([0; active; 0]);
    segStart = find(d == 1);
    segEnd   = find(d == -1) - 1;

    % 去掉太短的段
    keep = (segEnd - segStart + 1) >= minSegLen;
    segStart = segStart(keep);
    segEnd   = segEnd(keep);

    % 合并过近的段
    if ~isempty(segStart)
        newStart = segStart(1);
        newEnd   = segEnd(1);
        mergedStart = [];
        mergedEnd = [];

        for k = 2:numel(segStart)
            if segStart(k) - newEnd <= mergeGap
                newEnd = segEnd(k);
            else
                mergedStart(end+1,1) = newStart; %#ok<SAGROW>
                mergedEnd(end+1,1)   = newEnd;   %#ok<SAGROW>
                newStart = segStart(k);
                newEnd   = segEnd(k);
            end
        end
        mergedStart(end+1,1) = newStart;
        mergedEnd(end+1,1)   = newEnd;

        segStart = mergedStart;
        segEnd   = mergedEnd;
    end

    %% ---------- 提取每个动作段 ----------
    for k = 1:numel(segStart)
        st = max(1, segStart(k) - padPts);
        ed = min(size(sig,1), segEnd(k) + padPts);

        xSeg = sig(st:ed, :);   % [T × 3]
        tSeg = time(st:ed);

        if size(xSeg,1) < 20
            continue;
        end

        % 重采样到固定长度
        tNew = linspace(tSeg(1), tSeg(end), targetLength);
        xNew = zeros(targetLength, numChannels);

        for c = 1:numChannels
            xNew(:,c) = interp1(tSeg, xSeg(:,c), tNew, 'linear');
        end

        % MATLAB sequenceInputLayer 习惯 [features × time]
        X{end+1,1} = xNew'; %#ok<SAGROW>
        Y(end+1,1) = categorical(string(sheet)); %#ok<SAGROW>

        sampleInfo = [sampleInfo; {sheet, k, Fs, st, ed, tSeg(1), tSeg(end)}]; %#ok<AGROW>
    end
end

%% ================== 检查样本 ==================
fprintf('总样本数: %d\n', numel(X));
disp(countcats(Y))
disp(categories(Y))

sampleTable = cell2table(sampleInfo, ...
    'VariableNames', {'Label','Repeat','Fs','StartRow','EndRow','StartTime','EndTime'});
writetable(sampleTable, 'sample_info_cnn_lstm.xlsx');

%% ================== 分层划分训练/验证/测试 ==================
classes = categories(Y);

idxTrain = [];
idxVal   = [];
idxTest  = [];

for i = 1:numel(classes)
    c = classes{i};
    idx = find(Y == c);
    idx = idx(randperm(numel(idx)));

    n = numel(idx);
    nTrain = max(1, round(trainRatio * n));
    nVal   = max(1, round(valRatio * n));
    nTest  = n - nTrain - nVal;

    if nTest < 1
        nTest = 1;
        if nTrain > 1
            nTrain = nTrain - 1;
        else
            nVal = max(0, nVal - 1);
        end
    end

    idxTrain = [idxTrain; idx(1:nTrain)]; %#ok<AGROW>
    idxVal   = [idxVal; idx(nTrain+1:nTrain+nVal)]; %#ok<AGROW>
    idxTest  = [idxTest; idx(nTrain+nVal+1:end)]; %#ok<AGROW>
end

XTrain = X(idxTrain);
YTrain = Y(idxTrain);

XVal = X(idxVal);
YVal = Y(idxVal);

XTest = X(idxTest);
YTest = Y(idxTest);

fprintf('训练集: %d, 验证集: %d, 测试集: %d\n', numel(XTrain), numel(XVal), numel(XTest));

%% ================== 只用训练集拟合标准化参数 ==================
allTrain = cat(2, XTrain{:});    % [3 × totalTimePoints]
mu = mean(allTrain, 2);
sigma = std(allTrain, 0, 2) + eps;

for i = 1:numel(XTrain)
    XTrain{i} = (XTrain{i} - mu) ./ sigma;
end
for i = 1:numel(XVal)
    XVal{i} = (XVal{i} - mu) ./ sigma;
end
for i = 1:numel(XTest)
    XTest{i} = (XTest{i} - mu) ./ sigma;
end

%% ================== 定义 CNN-LSTM 网络 ==================
layers = [
    sequenceInputLayer(numChannels, "Name","input", "MinLength",targetLength)

    convolution1dLayer(5, 32, "Padding","same", "Name","conv1")
    batchNormalizationLayer("Name","bn1")
    reluLayer("Name","relu1")
    averagePooling1dLayer(2, "Stride",2, "Name","pool1")

    convolution1dLayer(3, 64, "Padding","same", "Name","conv2")
    batchNormalizationLayer("Name","bn2")
    reluLayer("Name","relu2")
    averagePooling1dLayer(2, "Stride",2, "Name","pool2")

    lstmLayer(80, "OutputMode","last", "Name","lstm")

    dropoutLayer(0.3, "Name","drop")

    fullyConnectedLayer(numel(classes), "Name","fc")
    softmaxLayer("Name","softmax")
    classificationLayer("Name","output")
];

%% ================== 训练参数 ==================
miniBatchSize = 32;
maxEpochs = 80;

options = trainingOptions("adam", ...
    "MaxEpochs", maxEpochs, ...
    "MiniBatchSize", miniBatchSize, ...
    "InitialLearnRate", 1e-3, ...
    "Shuffle", "every-epoch", ...
    "ValidationData", {XVal, YVal}, ...
    "ValidationFrequency", 20, ...
    "Plots", "training-progress", ...
    "Verbose", true);

%% ================== 模型训练 ==================
net = trainNetwork(XTrain, YTrain, layers, options);

%% ================== 测试集评估 ==================
YPred = classify(net, XTest, "MiniBatchSize", miniBatchSize);
acc = mean(YPred == YTest);

fprintf('\n测试集准确率 = %.2f%%\n', acc * 100);

%% ================== 混淆矩阵 ==================
figure('Color','w');
confusionchart(YTest, YPred);
title(sprintf('CNN-LSTM Confusion Matrix (Accuracy = %.2f%%)', acc*100), ...
    'FontName','Times New Roman', 'FontSize', 14);

%% ================== 保存模型与结果 ==================
save('cnn_lstm_handwriting_model.mat', 'net', 'mu', 'sigma', ...
     'XTrain', 'YTrain', 'XVal', 'YVal', 'XTest', 'YTest', 'YPred', 'acc');

%% ================== 查看每类样本数量 ==================
figure('Color','w');
cats = categories(Y);
counts = countcats(Y);
bar(counts);
set(gca, 'XTick', 1:numel(cats), 'XTickLabel', cats, ...
    'FontName','Times New Roman', 'FontSize', 12);
ylabel('Number of samples');
title('Sample count per class');
grid on;