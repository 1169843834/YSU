clc; clear; close all;
rng(1);

%% =========================================================
% 0. 选择模型
% 可选: 'SVM', 'RF', 'KNN', 'AdaBoost'
%% =========================================================
modelName = 'AdaBoost';

%% =========================================================
% 1. 读取数据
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
% 3. 滑动窗口 + 特征提取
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
% 4. 划分训练/验证/测试集：70/15/15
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
% 5. 标准化
% SVM / KNN 强烈需要
% RF / AdaBoost 可不必须，但为公平性统一做
%% =========================================================
mu = mean(XTrain,1);
sigma = std(XTrain,[],1);
sigma(sigma == 0) = 1;

XTrainN = (XTrain - mu) ./ sigma;
XValN   = (XVal   - mu) ./ sigma;
XTestN  = (XTest  - mu) ./ sigma;

%% =========================================================
% 6. 特征重要性（统一用RF评估，便于对比）
%% =========================================================
rfImpModel = fitcensemble(XTrain, YTrain, ...
    'Method', 'Bag', ...
    'NumLearningCycles', 300, ...
    'Learners', templateTree('MaxNumSplits', 50, 'MinLeafSize', 2));

imp = predictorImportance(rfImpModel);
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
title(['Top 20 Feature Importance - ', modelName]);
grid on;

%% =========================================================
% 7. 训练集上做5折交叉验证
%% =========================================================
K = 5;
cvTrain = cvpartition(YTrain, 'KFold', K);

foldTrainAcc  = zeros(K,1);
foldValAcc    = zeros(K,1);
foldTrainLoss = zeros(K,1);
foldValLoss   = zeros(K,1);

allFoldResults = [];

for i = 1:K
    fprintf('\n========== %s | Fold %d / %d ==========\n', modelName, i, K);

    idxTr = training(cvTrain, i);
    idxVa = test(cvTrain, i);

    Xtr = XTrain(idxTr, :);
    Ytr = YTrain(idxTr);

    Xva = XTrain(idxVa, :);
    Yva = YTrain(idxVa);

    XtrN = XTrainN(idxTr, :);
    XvaN = XTrainN(idxVa, :);

    % ===== 训练模型 =====
    mdlFold = build_model(modelName, Xtr, XtrN, Ytr);

    % ===== 预测 =====
    [predTr, scoreTr] = predict_model(modelName, mdlFold, Xtr, XtrN, classNames);
    [predVa, scoreVa] = predict_model(modelName, mdlFold, Xva, XvaN, classNames);

    predTr = categorical(predTr, classNames);
    predVa = categorical(predVa, classNames);
    Ytr = categorical(Ytr, classNames);
    Yva = categorical(Yva, classNames);

    % ===== 准确率 =====
    foldTrainAcc(i) = mean(predTr == Ytr);
    foldValAcc(i)   = mean(predVa == Yva);

    % ===== 损失 =====
    foldTrainLoss(i) = compute_model_loss(scoreTr, Ytr, classNames);
    foldValLoss(i)   = compute_model_loss(scoreVa, Yva, classNames);

    allFoldResults = [allFoldResults;
        table(i, foldTrainAcc(i), foldValAcc(i), foldTrainLoss(i), foldValLoss(i), ...
        'VariableNames', {'Fold','TrainAccuracy','ValAccuracy','TrainLoss','ValLoss'})];
end

cvMeanAcc = mean(foldValAcc, 'omitnan');
cvStdAcc  = std(foldValAcc, 'omitnan');

fprintf('\n========== %s 5折交叉验证结果 ==========\n', modelName);
fprintf('5折验证平均准确率 = %.4f (%.2f%%)\n', cvMeanAcc, cvMeanAcc*100);
fprintf('5折验证准确率标准差 = %.4f (%.2f%%)\n', cvStdAcc, cvStdAcc*100);

%% =========================================================
% 8. 用完整训练集训练最终模型
%% =========================================================
mdlFinal = build_model(modelName, XTrain, XTrainN, YTrain);

%% =========================================================
% 9. 最终模型预测
%% =========================================================
[YPredTrain, scoreTrain] = predict_model(modelName, mdlFinal, XTrain, XTrainN, classNames);
[YPredVal,   scoreVal]   = predict_model(modelName, mdlFinal, XVal,   XValN,   classNames);
[YPredTest,  scoreTest]  = predict_model(modelName, mdlFinal, XTest,  XTestN,  classNames);

YTrain = categorical(YTrain, classNames);
YVal   = categorical(YVal, classNames);
YTest  = categorical(YTest, classNames);

YPredTrain = categorical(YPredTrain, classNames);
YPredVal   = categorical(YPredVal, classNames);
YPredTest  = categorical(YPredTest, classNames);

accTrain = mean(YPredTrain == YTrain);
accVal   = mean(YPredVal   == YVal);
accTest  = mean(YPredTest  == YTest);

lossTrain = compute_model_loss(scoreTrain, YTrain, classNames);
lossVal   = compute_model_loss(scoreVal,   YVal,   classNames);
lossTest  = compute_model_loss(scoreTest,  YTest,  classNames);

fprintf('\n========== 最终%s模型结果 ==========\n', modelName);
fprintf('训练集准确率 = %.4f (%.2f%%)\n', accTrain, accTrain*100);
fprintf('验证集准确率 = %.4f (%.2f%%)\n', accVal, accVal*100);
fprintf('测试集准确率 = %.4f (%.2f%%)\n', accTest, accTest*100);

fprintf('训练集损失 = %.6f\n', lossTrain);
fprintf('验证集损失 = %.6f\n', lossVal);
fprintf('测试集损失 = %.6f\n', lossTest);

%% =========================================================
% 10. 混淆矩阵（小数、两位）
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
cmChart.Title = [modelName, ' Confusion Matrix - Test Set'];

%% =========================================================
% 11. 传统机器学习没有epoch曲线
% 这里保存:
% 1) 5折 Train/Val Accuracy & Loss
% 2) Final Train/Val/Test Accuracy & Loss
%% =========================================================
curveAccFoldTable = table((1:K)', foldTrainAcc, foldValAcc, ...
    'VariableNames', {'Fold','TrainAccuracy','ValAccuracy'});

curveLossFoldTable = table((1:K)', foldTrainLoss, foldValLoss, ...
    'VariableNames', {'Fold','TrainLoss','ValLoss'});

finalAccCurve = table( ...
    ["Train";"Validation";"Test"], ...
    [accTrain; accVal; accTest], ...
    'VariableNames', {'Dataset','Accuracy'});

finalLossCurve = table( ...
    ["Train";"Validation";"Test"], ...
    [lossTrain; lossVal; lossTest], ...
    'VariableNames', {'Dataset','Loss'});

%% =========================================================
% 12. 保存到Excel
%% =========================================================
outputFile = [modelName, '_Results.xlsx'];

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

writetable(curveAccFoldTable, outputFile, 'Sheet', 'Curve_Acc_5Fold');
writetable(curveLossFoldTable, outputFile, 'Sheet', 'Curve_Loss_5Fold');
writetable(finalAccCurve, outputFile, 'Sheet', 'Curve_Acc_Final');
writetable(finalLossCurve, outputFile, 'Sheet', 'Curve_Loss_Final');

writetable(featureImportanceTable, outputFile, 'Sheet', 'Feature_Importance_All');
writetable(featureImportanceSortedTable, outputFile, 'Sheet', 'Feature_Importance_Sorted');
writetable(topFeatureTable, outputFile, 'Sheet', 'Feature_Importance_Top20');

fprintf('\n所有结果已保存到: %s\n', outputFile);

%% =========================================================
% 13. 绘图
%% =========================================================
figure('Color','w');
plot(1:K, foldTrainAcc, '-o', 'LineWidth', 1.5); hold on;
plot(1:K, foldValAcc, '-s', 'LineWidth', 1.5);
xlabel('Fold');
ylabel('Accuracy');
title([modelName, ' 5-Fold Accuracy Curve']);
legend('Train','Validation','Location','best');
grid on;

figure('Color','w');
plot(1:K, foldTrainLoss, '-o', 'LineWidth', 1.5); hold on;
plot(1:K, foldValLoss, '-s', 'LineWidth', 1.5);
xlabel('Fold');
ylabel('Loss');
title([modelName, ' 5-Fold Loss Curve']);
legend('Train','Validation','Location','best');
grid on;

%% =========================================================
% 局部函数1：模型构建
%% =========================================================
function mdl = build_model(modelName, Xraw, Xnorm, Y)
    switch upper(modelName)
        case 'SVM'
            t = templateSVM( ...
                'KernelFunction', 'rbf', ...
                'KernelScale', 'auto', ...
                'BoxConstraint', 10, ...
                'Standardize', false);
            mdl = fitcecoc(Xnorm, Y, ...
                'Learners', t, ...
                'Coding', 'onevsone', ...
                'ClassNames', categories(Y));

        case 'RF'
            mdl = fitcensemble(Xraw, Y, ...
                'Method', 'Bag', ...
                'NumLearningCycles', 300, ...
                'Learners', templateTree('MaxNumSplits', 50, 'MinLeafSize', 2));

        case 'KNN'
            mdl = fitcknn(Xnorm, Y, ...
                'NumNeighbors', 5, ...
                'Distance', 'euclidean', ...
                'Standardize', false);

        case 'ADABOOST'
            mdl = fitcensemble(Xraw, Y, ...
                'Method', 'AdaBoostM2', ...
                'NumLearningCycles', 200, ...
                'Learners', templateTree('MaxNumSplits', 30, 'MinLeafSize', 2));

        otherwise
            error('不支持的模型名称: %s', modelName);
    end
end

%% =========================================================
% 局部函数2：模型预测
%% =========================================================
function [predLabel, score] = predict_model(modelName, mdl, Xraw, Xnorm, classNames)
    switch upper(modelName)
        case 'SVM'
            [predLabel, score] = predict(mdl, Xnorm);

        case 'RF'
            [predLabel, score] = predict(mdl, Xraw);

        case 'KNN'
            [predLabel, score] = predict(mdl, Xnorm);

        case 'ADABOOST'
            [predLabel, score] = predict(mdl, Xraw);

        otherwise
            error('不支持的模型名称: %s', modelName);
    end

    predLabel = categorical(predLabel, classNames);

    if isempty(score)
        n = size(Xraw,1);
        c = numel(classNames);
        score = zeros(n, c);
        [~, idx] = ismember(cellstr(predLabel), cellstr(classNames));
        linIdx = sub2ind([n,c], (1:n)', idx);
        score(linIdx) = 1;
    end
end

%% =========================================================
% 局部函数3：交叉熵损失
%% =========================================================
function lossValue = compute_model_loss(score, YTrue, classNames)
    YTrue = categorical(YTrue, classNames);
    [~, labelIdx] = ismember(cellstr(YTrue), cellstr(classNames));

    epsVal = 1e-12;
    N = size(score,1);

    score = max(score, epsVal);
    rowSum = sum(score, 2);
    rowSum(rowSum == 0) = 1;
    probs = score ./ rowSum;

    linearIdx = sub2ind(size(probs), (1:N)', labelIdx);
    trueProb = probs(linearIdx);

    lossValue = -mean(log(trueProb + epsVal));
end

%% =========================================================
% 局部函数4：特征提取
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
% 局部函数5：混淆矩阵归一化并保留两位小数
%% =========================================================
function cmNorm = normalize_confmat(cm)
    rowSum = sum(cm, 2);
    cmNorm = cm ./ rowSum;
    cmNorm(isnan(cmNorm)) = 0;
    cmNorm = round(cmNorm, 2);
end

%% =========================================================
% 局部函数6：混淆矩阵写入Excel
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