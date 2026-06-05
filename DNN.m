clc; clear; close all;
rng(1);

%% =========================================================
% 1. 读取数据
% 第1-3列：3个传感器数据
% 第4列：分类标签
% 第5列：时间标签
%% =========================================================
fileName = 'data1.xlsx';
raw = readmatrix(fileName);
raw = raw(all(~isnan(raw(:,1:5)),2), :);

Xsig = raw(:,1:3);
Yall = raw(:,4);
Tall = raw(:,5);

Yall = Yall(:);
Tall = Tall(:);

fprintf('原始有效数据点数: %d\n', size(raw,1));

%% =========================================================
% 2. 按连续标签切分片段
%% =========================================================
changePts = [1; find(diff(Yall) ~= 0) + 1; length(Yall) + 1];
numSeg = length(changePts) - 1;

segments = struct();
for k = 1:numSeg
    st = changePts(k);
    ed = changePts(k+1) - 1;

    segments(k).X = Xsig(st:ed, :);
    segments(k).Y = Yall(st);
    segments(k).T = Tall(st:ed);
    segments(k).len = ed - st + 1;
end

fprintf('检测到连续动作片段数: %d\n', numSeg);

%% =========================================================
% 3. 滑动窗口特征提取
% 建议增大样本数：step可设为2/3/5
%% =========================================================
winLen = 30;
step   = 3;

Xfeat = [];
Yfeat = [];
featNamesAll = {};

for k = 1:numSeg
    segX = segments(k).X;
    segY = segments(k).Y;
    N = size(segX,1);

    if N < winLen
        continue;
    end

    numWin_k = floor((N - winLen) / step) + 1;
    fprintf('片段 %d | 长度 %d | 生成窗口数 %d\n', k, N, numWin_k);

    for s = 1:step:(N - winLen + 1)
        winData = segX(s:s+winLen-1, :);
        [feat, featNames] = extract_features_3ch(winData);

        Xfeat = [Xfeat; feat];
        Yfeat = [Yfeat; segY];

        if isempty(featNamesAll)
            featNamesAll = featNames;
        end
    end
end

Yfeat = categorical(Yfeat);
classNames = categories(Yfeat);
numClasses = numel(classNames);

fprintf('滑动窗口样本总数: %d\n', size(Xfeat,1));
fprintf('类别数: %d\n', numClasses);

%% =========================================================
% 4. 划分训练集 / 验证集 / 测试集
%% =========================================================
cv1 = cvpartition(Yfeat, 'HoldOut', 0.30);

idxTrain = training(cv1);
idxTemp  = test(cv1);

XTrain = Xfeat(idxTrain, :);
YTrain = Yfeat(idxTrain);

XTemp = Xfeat(idxTemp, :);
YTemp = Yfeat(idxTemp);

cv2 = cvpartition(YTemp, 'HoldOut', 0.50);

idxVal_local  = training(cv2);
idxTest_local = test(cv2);

XVal = XTemp(idxVal_local, :);
YVal = YTemp(idxVal_local);

XTest = XTemp(idxTest_local, :);
YTest = YTemp(idxTest_local);

YTrain = categorical(YTrain);
YVal   = categorical(YVal);
YTest  = categorical(YTest);

fprintf('训练集样本数: %d\n', size(XTrain,1));
fprintf('验证集样本数: %d\n', size(XVal,1));
fprintf('测试集样本数: %d\n', size(XTest,1));

%% =========================================================
% 5. 标准化（仅用训练集拟合）
%% =========================================================
mu = mean(XTrain,1);
sigma = std(XTrain,[],1);
sigma(sigma == 0) = 1;

XTrainN = (XTrain - mu) ./ sigma;
XValN   = (XVal   - mu) ./ sigma;
XTestN  = (XTest  - mu) ./ sigma;

%% =========================================================
% 6. 特征重要性分析（RF）
%% =========================================================
rfModel = fitcensemble(XTrain, YTrain, ...
    'Method', 'Bag', ...
    'NumLearningCycles', 300, ...
    'Learners', templateTree('MaxNumSplits', 50, 'MinLeafSize', 2));

imp = predictorImportance(rfModel);
imp = imp(:);
impNorm = imp / max(imp);

[impSorted, idxSort] = sort(impNorm, 'descend');
featNamesSorted = featNamesAll(idxSort)';

featureImportanceTable = table( ...
    featNamesAll(:), impNorm(:), ...
    'VariableNames', {'Feature','Importance'});

featureImportanceSortedTable = table( ...
    featNamesSorted, impSorted, ...
    'VariableNames', {'Feature','Importance'});

topN = min(20, numel(impSorted));
topFeatureTable = table( ...
    featNamesSorted(1:topN), impSorted(1:topN), ...
    'VariableNames', {'Feature','Importance'});

figure('Color','w');
barh(impSorted(1:topN));
set(gca, 'YDir', 'reverse');
yticks(1:topN);
yticklabels(featNamesSorted(1:topN));
xlabel('Normalized Importance');
ylabel('Feature');
title('Top 20 Feature Importance Ranking');
grid on;

%% =========================================================
% 7. DNN网络结构
%% =========================================================
inputSize = size(XTrainN, 2);

layers = [
    featureInputLayer(inputSize, 'Normalization', 'none', 'Name', 'input')

    fullyConnectedLayer(128, 'Name', 'fc1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    dropoutLayer(0.2, 'Name', 'drop1')

    fullyConnectedLayer(64, 'Name', 'fc2')
    batchNormalizationLayer('Name', 'bn2')
    reluLayer('Name', 'relu2')
    dropoutLayer(0.2, 'Name', 'drop2')

    fullyConnectedLayer(32, 'Name', 'fc3')
    reluLayer('Name', 'relu3')

    fullyConnectedLayer(numClasses, 'Name', 'fc_out')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'classoutput')
];

%% =========================================================
% 8. 训练集上做5折交叉验证
%% =========================================================
K = 5;
cvTrain = cvpartition(YTrain, 'KFold', K);

foldTrainAcc  = zeros(K,1);
foldValAcc    = zeros(K,1);
foldTrainLoss = zeros(K,1);
foldValLoss   = zeros(K,1);

allFoldResults = [];

for i = 1:K
    fprintf('\n========== Fold %d / %d ==========\n', i, K);

    idxTr = training(cvTrain, i);
    idxVa = test(cvTrain, i);

    Xtr = XTrainN(idxTr, :);
    Ytr = YTrain(idxTr);

    Xva = XTrainN(idxVa, :);
    Yva = YTrain(idxVa);

    optionsFold = trainingOptions('adam', ...
        'MaxEpochs', 80, ...
        'MiniBatchSize', 32, ...
        'InitialLearnRate', 1e-3, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', {Xva, Yva}, ...
        'ValidationFrequency', 10, ...
        'Verbose', false, ...
        'Plots', 'none');

    [netFold, infoFold] = trainNetwork(Xtr, Ytr, layers, optionsFold);

    YPredTr = classify(netFold, Xtr);
    YPredVa = classify(netFold, Xva);

    YPredTr = categorical(YPredTr, classNames);
    YPredVa = categorical(YPredVa, classNames);
    Ytr = categorical(Ytr, classNames);
    Yva = categorical(Yva, classNames);

    foldTrainAcc(i) = mean(YPredTr == Ytr);
    foldValAcc(i)   = mean(YPredVa == Yva);

    validTrainLoss = infoFold.TrainingLoss(~isnan(infoFold.TrainingLoss));
    if isempty(validTrainLoss)
        foldTrainLoss(i) = NaN;
    else
        foldTrainLoss(i) = validTrainLoss(end);
    end

    if isfield(infoFold, 'ValidationLoss')
        validValLoss = infoFold.ValidationLoss(~isnan(infoFold.ValidationLoss));
    else
        validValLoss = [];
    end

    if isempty(validValLoss)
        foldValLoss(i) = 1 - foldValAcc(i);
    else
        foldValLoss(i) = validValLoss(end);
    end

    allFoldResults = [allFoldResults;
        table(i, foldTrainAcc(i), foldValAcc(i), foldTrainLoss(i), foldValLoss(i), ...
        'VariableNames', {'Fold','TrainAccuracy','ValAccuracy','TrainLoss','ValLoss'})];
end

cvMeanAcc = mean(foldValAcc, 'omitnan');
cvStdAcc  = std(foldValAcc, 'omitnan');

fprintf('\n========== 5折交叉验证结果 ==========\n');
fprintf('5折验证平均准确率 = %.4f (%.2f%%)\n', cvMeanAcc, cvMeanAcc*100);
fprintf('5折验证准确率标准差 = %.4f (%.2f%%)\n', cvStdAcc, cvStdAcc*100);

%% =========================================================
% 9. 用完整训练集训练最终模型
%% =========================================================
optionsFinal = trainingOptions('adam', ...
    'MaxEpochs', 100, ...
    'MiniBatchSize', 32, ...
    'InitialLearnRate', 1e-3, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {XValN, YVal}, ...
    'ValidationFrequency', 10, ...
    'Verbose', false, ...
    'Plots', 'none');

[netFinal, infoFinal] = trainNetwork(XTrainN, YTrain, layers, optionsFinal);

%% =========================================================
% 10. 最终模型预测
%% =========================================================
YPredTrain = classify(netFinal, XTrainN);
YPredVal   = classify(netFinal, XValN);
YPredTest  = classify(netFinal, XTestN);

YTrain = categorical(YTrain, classNames);
YVal   = categorical(YVal, classNames);
YTest  = categorical(YTest, classNames);

YPredTrain = categorical(YPredTrain, classNames);
YPredVal   = categorical(YPredVal, classNames);
YPredTest  = categorical(YPredTest, classNames);

accTrain = mean(YPredTrain == YTrain);
accVal   = mean(YPredVal   == YVal);
accTest  = mean(YPredTest  == YTest);

fprintf('\n========== 最终DNN模型结果 ==========\n');
fprintf('训练集准确率 = %.4f (%.2f%%)\n', accTrain, accTrain*100);
fprintf('验证集准确率 = %.4f (%.2f%%)\n', accVal, accVal*100);
fprintf('测试集准确率 = %.4f (%.2f%%)\n', accTest, accTest*100);

%% =========================================================
% 11. 提取最终训练曲线
%% =========================================================
trainLossCurve = infoFinal.TrainingLoss(:);
trainAccCurve  = infoFinal.TrainingAccuracy(:);

if isfield(infoFinal, 'ValidationLoss')
    valLossCurve = infoFinal.ValidationLoss(:);
else
    valLossCurve = nan(size(trainLossCurve));
end

if isfield(infoFinal, 'ValidationAccuracy')
    valAccCurve = infoFinal.ValidationAccuracy(:);
else
    valAccCurve = nan(size(trainAccCurve));
end

epochIdx = (1:length(trainLossCurve))';

validTrainLoss = trainLossCurve(~isnan(trainLossCurve));
validValLoss   = valLossCurve(~isnan(valLossCurve));

if isempty(validTrainLoss)
    lossTrain = NaN;
else
    lossTrain = validTrainLoss(end);
end

if isempty(validValLoss)
    lossVal = 1 - accVal;
else
    lossVal = validValLoss(end);
end

scoresTest = predict(netFinal, XTestN);
lossTest = cross_entropy_loss(scoresTest, YTest, classNames);

fprintf('训练集损失 = %.6f\n', lossTrain);
fprintf('验证集损失 = %.6f\n', lossVal);
fprintf('测试集损失 = %.6f\n', lossTest);

finalCurveTable = table(epochIdx, trainAccCurve, valAccCurve, trainLossCurve, valLossCurve, ...
    'VariableNames', {'Epoch','TrainAccuracy_percent','ValAccuracy_percent','TrainLoss','ValLoss'});

%% =========================================================
% 12. 混淆矩阵（小数、两位）
%% =========================================================
cmTrain = confusionmat(YTrain, YPredTrain);
cmVal   = confusionmat(YVal,   YPredVal);
cmTest  = confusionmat(YTest,  YPredTest);

cmTrain = normalize_confmat(cmTrain);
cmVal   = normalize_confmat(cmVal);
cmTest  = normalize_confmat(cmTest);

figure('Color','w');
cmChart = confusionchart(YTest, YPredTest);
cmChart.Normalization = 'row-normalized';
cmChart.Title = 'DNN Confusion Matrix - Test Set';

%% =========================================================
% 13. 保存到Excel
%% =========================================================
outputFile = 'DNN_Results.xlsx';

writetable(allFoldResults, outputFile, 'Sheet', 'CV_5Fold_Results');

summaryTable = table( ...
    cvMeanAcc, cvStdAcc, ...
    accTrain, accVal, accTest, ...
    lossTrain, lossVal, lossTest, ...
    'VariableNames', { ...
    'CV_Mean_Accuracy', 'CV_Std_Accuracy', ...
    'Train_Accuracy', 'Val_Accuracy', 'Test_Accuracy', ...
    'Train_Loss', 'Val_Loss', 'Test_Loss'});
writetable(summaryTable, outputFile, 'Sheet', 'Summary');

trainResultTable = table(YTrain, YPredTrain, 'VariableNames', {'TrueLabel','PredLabel'});
valResultTable   = table(YVal,   YPredVal,   'VariableNames', {'TrueLabel','PredLabel'});
testResultTable  = table(YTest,  YPredTest,  'VariableNames', {'TrueLabel','PredLabel'});

writetable(trainResultTable, outputFile, 'Sheet', 'Train_Prediction');
writetable(valResultTable,   outputFile, 'Sheet', 'Val_Prediction');
writetable(testResultTable,  outputFile, 'Sheet', 'Test_Prediction');

write_confmat_to_excel(cmTrain, classNames, outputFile, 'CM_Train');
write_confmat_to_excel(cmVal,   classNames, outputFile, 'CM_Val');
write_confmat_to_excel(cmTest,  classNames, outputFile, 'CM_Test');

curveAccFoldTable = table((1:K)', foldTrainAcc, foldValAcc, ...
    'VariableNames', {'Fold','TrainAccuracy','ValAccuracy'});
writetable(curveAccFoldTable, outputFile, 'Sheet', 'Curve_Acc_5Fold');

curveLossFoldTable = table((1:K)', foldTrainLoss, foldValLoss, ...
    'VariableNames', {'Fold','TrainLoss','ValLoss'});
writetable(curveLossFoldTable, outputFile, 'Sheet', 'Curve_Loss_5Fold');

finalAccCurve = table( ...
    ["Train";"Validation";"Test"], ...
    [accTrain; accVal; accTest], ...
    'VariableNames', {'Dataset','Accuracy'});
writetable(finalAccCurve, outputFile, 'Sheet', 'Curve_Acc_Final');

finalLossCurve = table( ...
    ["Train";"Validation";"Test"], ...
    [lossTrain; lossVal; lossTest], ...
    'VariableNames', {'Dataset','Loss'});
writetable(finalLossCurve, outputFile, 'Sheet', 'Curve_Loss_Final');

writetable(finalCurveTable, outputFile, 'Sheet', 'Epoch_Curves');

writetable(featureImportanceTable, outputFile, 'Sheet', 'Feature_Importance_All');
writetable(featureImportanceSortedTable, outputFile, 'Sheet', 'Feature_Importance_Sorted');
writetable(topFeatureTable, outputFile, 'Sheet', 'Feature_Importance_Top20');

fprintf('\n所有结果已保存到: %s\n', outputFile);

%% =========================================================
% 14. 绘图
%% =========================================================
figure('Color','w');
plot(1:K, foldTrainAcc, '-o', 'LineWidth', 1.5); hold on;
plot(1:K, foldValAcc, '-s', 'LineWidth', 1.5);
xlabel('Fold');
ylabel('Accuracy');
title('DNN 5-Fold Accuracy Curve');
legend('Train','Validation','Location','best');
grid on;

figure('Color','w');
plot(1:K, foldTrainLoss, '-o', 'LineWidth', 1.5); hold on;
plot(1:K, foldValLoss, '-s', 'LineWidth', 1.5);
xlabel('Fold');
ylabel('Loss');
title('DNN 5-Fold Loss Curve');
legend('Train','Validation','Location','best');
grid on;

figure('Color','w');
plot(epochIdx, trainAccCurve, '-', 'LineWidth', 1.5); hold on;
plot(epochIdx, valAccCurve, '-', 'LineWidth', 1.5);
xlabel('Epoch');
ylabel('Accuracy (%)');
title('DNN Training / Validation Accuracy');
legend('Train','Validation','Location','best');
grid on;

figure('Color','w');
plot(epochIdx, trainLossCurve, '-', 'LineWidth', 1.5); hold on;
plot(epochIdx, valLossCurve, '-', 'LineWidth', 1.5);
xlabel('Epoch');
ylabel('Loss');
title('DNN Training / Validation Loss');
legend('Train','Validation','Location','best');
grid on;

%% =========================================================
% 局部函数1：增强特征提取
%% =========================================================
function [feat, featNames] = extract_features_3ch(winData)
    feat = [];
    featNames = {};

    baseNames = { ...
        'Mean','Std','Min','Max','Range','Median','RMS','Var','IQR','MAV', ...
        'MeanAbsDiff','MaxAbsDiff','FirstLastDiff','WaveformLength', ...
        'SlopeSignChanges','PeakToPeak','Skewness','Kurtosis','Energy'};

    for c = 1:3
        x = winData(:, c);
        dx = diff(x);

        ssc = sum((dx(1:end-1) .* dx(2:end)) < 0);

        f = [ ...
            mean(x), ...
            std(x), ...
            min(x), ...
            max(x), ...
            range(x), ...
            median(x), ...
            rms(x), ...
            var(x), ...
            iqr(x), ...
            mean(abs(x)), ...
            mean(abs(dx)), ...
            max(abs(dx)), ...
            x(end)-x(1), ...
            sum(abs(dx)), ...
            ssc, ...
            max(x)-min(x), ...
            skewness(x), ...
            kurtosis(x), ...
            sum(x.^2) ...
            ];

        feat = [feat, f];

        for k = 1:numel(baseNames)
            featNames{end+1} = sprintf('Ch%d_%s', c, baseNames{k});
        end
    end
end

%% =========================================================
% 局部函数2：混淆矩阵归一化并保留两位小数
%% =========================================================
function cmNorm = normalize_confmat(cm)
    rowSum = sum(cm, 2);
    cmNorm = cm ./ rowSum;
    cmNorm(isnan(cmNorm)) = 0;
    cmNorm = round(cmNorm, 2);
end

%% =========================================================
% 局部函数3：混淆矩阵写入Excel
%% =========================================================
function write_confmat_to_excel(cm, classNames, outputFile, sheetName)
    T = array2table(cm, ...
        'VariableNames', matlab.lang.makeValidName(cellstr(classNames)), ...
        'RowNames', cellstr(classNames));

    C = table2cell(T);
    C = cellfun(@(x) sprintf('%.2f', x), C, 'UniformOutput', false);

    Tout = cell2table(C, ...
        'VariableNames', matlab.lang.makeValidName(cellstr(classNames)), ...
        'RowNames', cellstr(classNames));

    writetable(Tout, outputFile, 'Sheet', sheetName, 'WriteRowNames', true);
end

%% =========================================================
% 局部函数4：测试集交叉熵损失
%% =========================================================
function lossValue = cross_entropy_loss(scores, YTrue, classNames)
    YTrue = categorical(YTrue, classNames);
    [~, labelIdx] = ismember(cellstr(YTrue), cellstr(classNames));

    epsVal = 1e-12;
    N = size(scores, 1);

    probs = max(scores, epsVal);
    probs = probs ./ sum(probs, 2);

    linearIdx = sub2ind(size(probs), (1:N)', labelIdx);
    trueProb = probs(linearIdx);

    lossValue = -mean(log(trueProb + epsVal));
end