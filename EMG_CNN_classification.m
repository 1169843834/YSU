%% EMG_CNN_Only_TopJournal_SaveExcel.m  (MATLAB R2023a)
% CNN only + Train/Val/Test + export all key results to Excel.

clear; clc; close all;

%% =========================
% 0) Parameters
%% =========================
inXlsx = "data2.xlsx";
outDir = "ML_results_CNN";
if ~exist(outDir,"dir"); mkdir(outDir); end

outExcel = fullfile(outDir, "CNN_Results.xlsx");
if exist(outExcel,"file"); delete(outExcel); end

% Windowing
targetFs      = 500;
winSec        = 0.40;
overlapRatio  = 0.50;
minSamplesPerClass = 10;
minRequiredLen = 32;

% Preprocess
useBandpass   = true;
bpRangeHz     = [5 300];
useNotch50    = true;
notchHz       = 50;

% Split ratios
ratioTrain = 0.70;
ratioVal   = 0.15;
ratioTest  = 0.15;

% CNN training
maxEpochs      = 50;
miniBatchSize  = 64;
initLR         = 1e-3;

exportDPI = 300;
rng(42);

%% =========================
% 1) Load sheets -> windowed sequence dataset
%% =========================
[~, sheets] = xlsfinfo(inXlsx);
if isempty(sheets)
    error("No sheets found in %s", inXlsx);
end

validSheets = {};
for i=1:numel(sheets)
    sh = sheets{i};
    T = readtable(inXlsx,"Sheet",sh,"VariableNamingRule","preserve");
    if width(T) >= 4
        validSheets{end+1} = sh; %#ok<AGROW>
    end
end
if isempty(validSheets)
    error("No valid sheets (>=4 cols) found.");
end
fprintf("Valid sheets: %d\n", numel(validSheets));

Xseq = {};     % each sample: 3 x T
Ysheet = {};   % original label: sheet name (e.g., 'y')
SampleID = []; % numeric sample id

sid = 0;
for si = 1:numel(validSheets)
    sh = validSheets{si};
    T = readtable(inXlsx,"Sheet",sh,"VariableNamingRule","preserve");

    t = T{:,1}; t = t(:);
    x = T{:,2:4}; % Nx3
    if any(~isfinite(t)) || size(x,1) ~= numel(t)
        fprintf("Skip %s (invalid time/signal)\n", sh);
        continue;
    end

    [tU, ia] = unique(t,"stable");
    if numel(tU) < numel(t)
        t = tU; x = x(ia,:);
    end

    dt = diff(t);
    dt = dt(isfinite(dt) & dt > 0);
    if isempty(dt)
        fprintf("Skip %s (invalid dt)\n", sh);
        continue;
    end

    % resample
    tNew = (t(1):1/targetFs:t(end)).';
    xNew = zeros(numel(tNew),3);
    for ch=1:3
        sig = x(:,ch);
        sig = fillmissing(sig,"linear","EndValues","nearest");
        xNew(:,ch) = interp1(t, sig, tNew, "linear", "extrap");
    end

    % preprocess
    xNew = preprocess_emg(xNew, targetFs, useBandpass, bpRangeHz, useNotch50, notchHz);

    % windowing
    winLen = max(16, round(winSec*targetFs));
    if winLen < minRequiredLen
        error("winLen=%d too small. Increase winSec or targetFs.", winLen);
    end
    hopLen = max(1, round(winLen*(1-overlapRatio)));

    nTotal = size(xNew,1);
    idxStart = 1:hopLen:(nTotal-winLen+1);

    if numel(idxStart) < minSamplesPerClass
        fprintf("Skip %s (too few windows: %d)\n", sh, numel(idxStart));
        continue;
    end

    for k=1:numel(idxStart)
        ii = idxStart(k);
        seg = xNew(ii:ii+winLen-1, :); % winLen x 3

        sid = sid + 1;
        SampleID(sid,1) = sid; %#ok<AGROW>
        Xseq{sid,1} = seg.';   %#ok<AGROW>  % 3 x winLen
        Ysheet{sid,1} = sh;    %#ok<AGROW>
    end
end

if isempty(Xseq)
    error("No samples generated. Check your data.");
end

YsheetCat = categorical(Ysheet);
sheetNamesUsed = categories(YsheetCat);
numClasses = numel(sheetNamesUsed);
fprintf("Total samples: %d | Classes: %d\n", numel(YsheetCat), numClasses);

% numeric model labels: C1..CK
Ynum = zeros(numel(YsheetCat),1);
for k = 1:numClasses
    Ynum(YsheetCat == sheetNamesUsed{k}) = k;
end
Y = categorical(Ynum, 1:numClasses, compose("C%d",1:numClasses));

% mapping table
LabelMap = table((1:numClasses)', sheetNamesUsed, compose("C%d",1:numClasses)', ...
    'VariableNames', {'ClassID','SheetName','ModelLabel'});
writetable(LabelMap, fullfile(outDir,"LabelMap.csv"));
writetable(LabelMap, outExcel, "Sheet", "LabelMap");

%% =========================
% 2) Stratified train/val/test split
%% =========================
idxTrain = false(numel(Y),1);
idxVal   = false(numel(Y),1);
idxTest  = false(numel(Y),1);

classesModel = categories(Y);
for ci=1:numel(classesModel)
    idc = find(Y == classesModel{ci});
    idc = idc(randperm(numel(idc)));
    n = numel(idc);

    nTr = max(1, round(ratioTrain*n));
    nVa = max(1, round(ratioVal*n));
    nTe = n - nTr - nVa;

    if nTe < 1
        nTe = 1;
        if nVa > 1
            nVa = nVa - 1;
        else
            nTr = max(1, nTr - 1);
        end
    end

    idxTrain(idc(1:nTr)) = true;
    idxVal(idc(nTr+1:nTr+nVa)) = true;
    idxTest(idc(nTr+nVa+1:end)) = true;
end

XTrain = Xseq(idxTrain); YTrain = Y(idxTrain);
XVal   = Xseq(idxVal);   YVal   = Y(idxVal);
XTest  = Xseq(idxTest);  YTest  = Y(idxTest);

fprintf("Split: Train=%d, Val=%d, Test=%d\n", numel(YTrain), numel(YVal), numel(YTest));

% Save split index table
Split = repmat("Train", numel(Y), 1);
Split(idxVal)  = "Val";
Split(idxTest) = "Test";

SplitTbl = table(SampleID, string(Ysheet), string(Y), Split, ...
    'VariableNames', {'SampleID','SheetName','ModelLabel','Split'});
writetable(SplitTbl, outExcel, "Sheet", "Split_Index");

% Dataset summary per class
sumRows = [];
for ci=1:numel(classesModel)
    c = classesModel{ci};
    allN = sum(Y == c);
    trN  = sum(idxTrain & (Y==c));
    vaN  = sum(idxVal   & (Y==c));
    teN  = sum(idxTest  & (Y==c));
    sheetName = string(LabelMap.SheetName(LabelMap.ModelLabel==c));
    sumRows = [sumRows; {c, sheetName, allN, trN, vaN, teN}]; %#ok<AGROW>
end
SummaryTbl = cell2table(sumRows, 'VariableNames', ...
    {'ModelLabel','SheetName','N_All','N_Train','N_Val','N_Test'});
writetable(SummaryTbl, outExcel, "Sheet", "Dataset_Summary");

% MinLength fix
trainLengths = cellfun(@(x) size(x,2), XTrain);
minLen = min(trainLengths);
fprintf("Min training sequence length = %d\n", minLen);

%% =========================
% 3) CNN
%% =========================
layers = [
    sequenceInputLayer(3,"Name","input","MinLength",minLen)

    convolution1dLayer(7,32,"Padding","same","Name","conv1")
    batchNormalizationLayer("Name","bn1")
    reluLayer("Name","relu1")
    maxPooling1dLayer(2,"Stride",2,"Name","pool1")

    convolution1dLayer(5,64,"Padding","same","Name","conv2")
    batchNormalizationLayer("Name","bn2")
    reluLayer("Name","relu2")
    maxPooling1dLayer(2,"Stride",2,"Name","pool2")

    convolution1dLayer(3,128,"Padding","same","Name","conv3")
    batchNormalizationLayer("Name","bn3")
    reluLayer("Name","relu3")

    globalAveragePooling1dLayer("Name","gap")
    fullyConnectedLayer(numClasses,"Name","fc")
    softmaxLayer("Name","sm")
    classificationLayer("Name","cls")
];

options = trainingOptions("adam", ...
    "MaxEpochs", maxEpochs, ...
    "MiniBatchSize", miniBatchSize, ...
    "InitialLearnRate", initLR, ...
    "Shuffle","every-epoch", ...
    "ValidationData",{XVal,YVal}, ...
    "ValidationFrequency", max(1, floor(numel(YTrain)/miniBatchSize)), ...
    "Verbose", true, ...
    "Plots","none");

%% =========================
% 4) Train + export training curves (figure + excel)
%% =========================
[net, info] = trainNetwork(XTrain, YTrain, layers, options);
save(fullfile(outDir,"CNN_net.mat"),"net","info","LabelMap","targetFs","winSec","overlapRatio","bpRangeHz");

% Training curves -> Excel
nIt = numel(info.TrainingLoss);
Iter = (1:nIt).';
TrainLoss = info.TrainingLoss(:);
TrainAcc  = info.TrainingAccuracy(:);

ValLoss = nan(nIt,1); ValAcc = nan(nIt,1);
if isfield(info,'ValidationLoss') && ~isempty(info.ValidationLoss)
    v = info.ValidationLoss(:);
    ValLoss(1:numel(v)) = v;
end
if isfield(info,'ValidationAccuracy') && ~isempty(info.ValidationAccuracy)
    v = info.ValidationAccuracy(:);
    ValAcc(1:numel(v)) = v;
end

CurveTbl = table(Iter, TrainLoss, ValLoss, TrainAcc, ValAcc, ...
    'VariableNames', {'Iter','TrainLoss','ValLoss','TrainAcc_pct','ValAcc_pct'});
writetable(CurveTbl, outExcel, "Sheet", "Training_Curves");

% Training curves figure
figTr = figure("Color","w");
tiledlayout(figTr,2,1,"Padding","compact","TileSpacing","compact");

nexttile;
plot(TrainLoss,'LineWidth',1.2); hold on;
if any(isfinite(ValLoss)), plot(ValLoss,'LineWidth',1.2); legend("Train","Val","Location","best");
else, legend("Train","Location","best"); end
grid on; xlabel("Iteration"); ylabel("Loss"); title("Loss Curve");

nexttile;
plot(TrainAcc,'LineWidth',1.2); hold on;
if any(isfinite(ValAcc)), plot(ValAcc,'LineWidth',1.2); legend("Train","Val","Location","best");
else, legend("Train","Location","best"); end
grid on; xlabel("Iteration"); ylabel("Accuracy (%)"); title("Accuracy Curve");

exportgraphics(figTr, fullfile(outDir,"Training_Curves.png"), "Resolution", exportDPI);
savefig(figTr, fullfile(outDir,"Training_Curves.fig"));
close(figTr);

%% =========================
% 5) Test: confusion matrix + accuracy + save to excel
%% =========================
YPred = classify(net, XTest);
scores = predict(net, XTest); % Ntest x C

acc = mean(YPred == YTest);
fprintf("CNN Test Accuracy = %.4f (%.2f%%)\n", acc, 100*acc);

% Confusion matrix (numeric)
cm = confusionmat(YTest, YPred, "Order", categories(Y));
cmTbl = array2table(cm, "VariableNames", matlab.lang.makeValidName(string(categories(Y))));
cmTbl = addvars(cmTbl, string(categories(Y)), 'Before', 1, 'NewVariableNames', "TrueLabel");
writetable(cmTbl, outExcel, "Sheet", "ConfusionMatrix");

% Confusion matrix figure
figCM = figure("Color","w");
confusionchart(YTest, YPred);
title(sprintf("Confusion Matrix (Test) | Acc=%.2f%%", 100*acc));
exportgraphics(figCM, fullfile(outDir,"ConfusionMatrix_Test.png"), "Resolution", exportDPI);
savefig(figCM, fullfile(outDir,"ConfusionMatrix_Test.fig"));
close(figCM);

% Save test predictions + probabilities
[bestProb, bestIdx] = max(scores, [], 2);
TestID = find(idxTest);

PredTbl = table(TestID(:), string(Ysheet(TestID)), string(YTest), string(YPred), bestProb(:), ...
    'VariableNames', {'SampleID','SheetName','YTrue','YPred','Top1Prob'});
% add full probability columns
probVarNames = matlab.lang.makeValidName("Prob_" + string(categories(YTrain)));
ProbTbl = array2table(scores, "VariableNames", probVarNames);
PredTbl = [PredTbl, ProbTbl];
writetable(PredTbl, outExcel, "Sheet", "Test_Prediction");

%% =========================
% 6) t-SNE on deep features + save to excel
%% =========================
A = activations(net, XTest, "gap", "OutputAs","rows"); % Ntest x D
Ytsne = tsne(A, "Perplexity", 30, "Standardize", true);

tSNETwitterTbl = table(TestID(:), string(YTest), string(YPred), Ytsne(:,1), Ytsne(:,2), ...
    'VariableNames', {'SampleID','YTrue','YPred','tSNE1','tSNE2'});
writetable(tSNETwitterTbl, outExcel, "Sheet", "tSNE");

figTS = figure("Color","w");
gscatter(Ytsne(:,1), Ytsne(:,2), YTest);
xlabel("t-SNE 1"); ylabel("t-SNE 2");
title("t-SNE of Deep Features (Test Set)");
legend("Location","bestoutside");
grid on;
exportgraphics(figTS, fullfile(outDir,"tSNE_DeepFeatures.png"), "Resolution", exportDPI);
savefig(figTS, fullfile(outDir,"tSNE_DeepFeatures.fig"));
close(figTS);

%% =========================
% 7) ROC (OvR) + save per-class ROC curve data to excel
%% =========================
classOrder = categories(YTrain);
aucList = nan(numel(classOrder),1);

figROC = figure("Color","w"); hold on;
for ci = 1:numel(classOrder)
    thisClass = classOrder{ci};
    yTrue = (YTest == thisClass);

    try
        [FPR, TPR, THR, AUC] = perfcurve(yTrue, scores(:,ci), true);
        aucList(ci) = AUC;
        plot(FPR, TPR, "LineWidth", 1.2);

        rocTbl = table(FPR(:), TPR(:), THR(:), ...
            'VariableNames', {'FPR','TPR','Threshold'});
        rocSheet = local_make_sheet_name("ROC_" + string(thisClass));
        writetable(rocTbl, outExcel, "Sheet", rocSheet);

    catch
        aucList(ci) = NaN;
    end
end
plot([0 1],[0 1],"k--");
grid on;
xlabel("False positive rate");
ylabel("True positive rate");
macroAUC = mean(aucList, "omitnan");
title(sprintf("ROC (OvR) | Macro-AUC=%.3f", macroAUC));
legend(classOrder, "Location","bestoutside");
exportgraphics(figROC, fullfile(outDir,"ROC_OvR.png"), "Resolution", exportDPI);
savefig(figROC, fullfile(outDir,"ROC_OvR.fig"));
close(figROC);

AUCTbl = table(string(classOrder), aucList, 'VariableNames', {'Class','AUC'});
AUCTbl = [AUCTbl; {"MacroMean", macroAUC}];
writetable(AUCTbl, outExcel, "Sheet", "ROC_AUC");

%% =========================
% 8) Summary txt
%% =========================
summaryFile = fullfile(outDir,"ML_Summary.txt");
fid = fopen(summaryFile,"w");
fprintf(fid, "CNN Test Accuracy: %.4f (%.2f%%)\n", acc, 100*acc);
fprintf(fid, "CNN Macro-AUC: %.4f\n", macroAUC);
fprintf(fid, "\nClass mapping (ModelLabel -> SheetName):\n");
for k=1:height(LabelMap)
    fprintf(fid, "%s -> %s\n", string(LabelMap.ModelLabel(k)), string(LabelMap.SheetName(k)));
end
fclose(fid);

fprintf("All outputs saved.\nExcel: %s\n", outExcel);

%% =========================
% Local functions
%% =========================
function x = preprocess_emg(x, fs, useBandpass, bpRange, useNotch, notchHz)
    for ch=1:3
        x(:,ch) = detrend(x(:,ch));
    end

    if useBandpass
        lo = bpRange(1); hi = bpRange(2);
        if hi >= fs/2, hi = 0.95*(fs/2); end
        if lo <= 0, lo = 1; end
        [b,a] = butter(4, [lo hi]/(fs/2), "bandpass");
        for ch=1:3
            x(:,ch) = filtfilt(b,a,x(:,ch));
        end
    end

    if useNotch
        w0 = notchHz/(fs/2);
        bw = w0/35;
        [bn,an] = iirnotch(w0,bw);
        for ch=1:3
            x(:,ch) = filtfilt(bn,an,x(:,ch));
        end
    end

    for ch=1:3
        s = x(:,ch);
        x(:,ch) = (s - mean(s,"omitnan")) / (std(s,"omitnan") + eps);
    end
end

function s2 = local_make_sheet_name(s1)
    % Ensure valid Excel sheet name (<=31 chars, no : \ / ? * [ ])
    s = string(s1); s = s(1);
    s2 = char(s);
    if isempty(s2); s2 = 'Sheet'; end
    if ~isrow(s2); s2 = s2(1,:); end
    illegal = [':' '\' '/' '?' '*' '[' ']'];
    for k = 1:numel(illegal)
        s2(s2==illegal(k)) = '_';
    end
    while ~isempty(s2) && isspace(s2(1)); s2 = s2(2:end); end
    while ~isempty(s2) && isspace(s2(end)); s2 = s2(1:end-1); end
    if length(s2) > 31, s2 = s2(1:31); end
    if isempty(s2), s2 = 'Sheet'; end
end