% 1. En iyi parametreleri çöz
[best_x1, best_x2, best_x3, best_x4] = decodeParams(bestPos);

% 2. Eğitim ve doğrulama verilerini optimum x1 eşiğiyle filtrele
XTrainCell = toSeqCell(denoiseSignals(XTrainRaw, best_x1));
XValCell   = toSeqCell(denoiseSignals(XValRaw,   best_x1));

% 3. Optimum parametrelerle 1D-CNN + Bi-LSTM mimarisi
layersOpt = [
    sequenceInputLayer(1, MinLength=178, Name="input")
    convolution1dLayer(5, 64, Padding="same", Name="conv1d")
    reluLayer(Name="relu1")
    maxPooling1dLayer(2, Stride=2, Name="pool1")
    bilstmLayer(best_x2, OutputMode="last", Name="bilstm")
    dropoutLayer(best_x3, Name="drop1")
    fullyConnectedLayer(32, Name="fc1")
    reluLayer(Name="relu2")
    fullyConnectedLayer(2, Name="fc_out")
    softmaxLayer(Name="softmax")
    classificationLayer(Name="output")
];

iterPerEpoch = max(1, floor(numel(XTrainCell) / 64));
optionsOpt = trainingOptions("adam", ...
    "InitialLearnRate", best_x4, ...
    "MaxEpochs", 20, ...
    "MiniBatchSize", 64, ...
    "Shuffle", "every-epoch", ...
    "ValidationData", {XValCell, YVal}, ...
    "ValidationFrequency", iterPerEpoch, ...
    "ValidationPatience", 5, ...
    "OutputNetwork", "best-validation-loss", ...
    "Verbose", true);

% 4. Final model eğitimi (tek sefer çalışır, ~4-5 dk sürer)
tTrain = tic;
netOpt = trainNetwork(XTrainCell, YTrain, layersOpt, optionsOpt);
trainSecOpt = toc(tTrain);

% 5. Bağımsız TEST kümesinde değerlendirme
XTestCell = toSeqCell(denoiseSignals(XTestRaw, best_x1));
tInf = tic;
[YTestPredOpt, scoresOpt] = classify(netOpt, XTestCell);
inferSecOpt = toc(tInf);

posClass = "Nobet";
negClass = "Saglikli";

tp = sum((YTestPredOpt == posClass) & (YTest == posClass));
fn = sum((YTestPredOpt == negClass) & (YTest == posClass));
fp = sum((YTestPredOpt == posClass) & (YTest == negClass));
tn = sum((YTestPredOpt == negClass) & (YTest == negClass));

recallOpt      = tp / max(tp + fn, 1);
precisionOpt   = tp / max(tp + fp, 1);
specificityOpt = tn / max(tn + fp, 1);
accuracyOpt    = (tp + tn) / numel(YTest);
f1Opt          = 2 * (precisionOpt * recallOpt) / max(precisionOpt + recallOpt, eps);
fitnessOpt     = 0.6 * recallOpt + 0.4 * f1Opt;

netClasses = netOpt.Layers(end).Classes;
posIdx = find(netClasses == posClass);
[fprOpt, tprOpt, ~, aucOpt] = perfcurve(YTest, scoresOpt(:, posIdx), posClass);

fprintf("\n=== TEST SONUCLARI (FA-Optimize) ===\n");
fprintf("Accuracy    : %.4f\n", accuracyOpt);
fprintf("Recall      : %.4f  (TP=%d, FN=%d)\n", recallOpt, tp, fn);
fprintf("Specificity : %.4f  (TN=%d, FP=%d)\n", specificityOpt, tn, fp);
fprintf("Precision   : %.4f\n", precisionOpt);
fprintf("F1          : %.4f\n", f1Opt);
fprintf("AUC         : %.4f\n", aucOpt);
fprintf("Fitness     : %.4f\n", fitnessOpt);
fprintf("Egitim suresi: %.2f sn | Cikarim: %.3f sn (%.3f ms/ornek)\n", ...
    trainSecOpt, inferSecOpt, 1000 * inferSecOpt / numel(YTest));

% 6. Confusion Matrix ve ROC Eğrisi
figCM = figure("Name", "FA-Optimize - Test Karisiklik Matrisi");
confusionchart(YTest, YTestPredOpt, Normalization="row-normalized");
title("FA-Optimize - Test Karisiklik Matrisi");
exportgraphics(figCM, "fa_optimize_cm.png", "Resolution", 300);

figROC = figure("Name", "FA-Optimize - ROC Egrisi");
plot(fprOpt, tprOpt, LineWidth=1.5); hold on;
plot([0 1], [0 1], "--"); grid on;
xlabel("Yanlis Pozitif Orani"); ylabel("Dogru Pozitif Orani");
title(sprintf("FA-Optimize ROC (AUC = %.4f)", aucOpt));
exportgraphics(figROC, "fa_optimize_roc.png", "Resolution", 300);

resOpt = struct("acc", accuracyOpt, "recall", recallOpt, "spec", specificityOpt, ...
    "precision", precisionOpt, "f1", f1Opt, "auc", aucOpt, "fitness", fitnessOpt, ...
    "trainSec", trainSecOpt, "inferSec", inferSecOpt);
save("sonuc_fa_optimize.mat", "resOpt", "netOpt", "bestPos", "bestFitness");


% 2. Ayarlamasız (Ham Varsayılan) test değerleri
resAyarlamasiz = struct( ...
    "acc",       0.9626, ...
    "recall",    0.8674, ...
    "spec",      0.9864, ...
    "precision", 0.9410, ...
    "f1",        0.9027, ...
    "auc",       0.9908, ...
    "fitness",   0.8815);

Metrikler   = ["Accuracy"; "Recall (Sensitivity)"; "Specificity"; "Precision"; "F1-Score"; "AUC"; "Fitness"];
Ayarlamasiz = [resAyarlamasiz.acc; resAyarlamasiz.recall; resAyarlamasiz.spec; resAyarlamasiz.precision; resAyarlamasiz.f1; resAyarlamasiz.auc; resAyarlamasiz.fitness];
Baseline    = [resBaseline.acc; resBaseline.recall; resBaseline.spec; resBaseline.precision; resBaseline.f1; resBaseline.auc; resBaseline.fitness];
FA_Optimize = [resOpt.acc; resOpt.recall; resOpt.spec; resOpt.precision; resOpt.f1; resOpt.auc; resOpt.fitness];
Fark        = FA_Optimize - Baseline;

Fark_Opt_vs_Ayarlamasiz = FA_Optimize - Ayarlamasiz;
Fark_Opt_vs_Baseline    = FA_Optimize - Baseline;

% 4. Karşılaştırma tablosunu oluştur ve ekrana bas
karsilastirma = table(Metrikler, Ayarlamasiz, Baseline, FA_Optimize, ...
    Fark_Opt_vs_Ayarlamasiz, Fark_Opt_vs_Baseline);
disp(karsilastirma);

% 5. Tabloyu hem MATLAB (.mat) hem Excel (.xlsx) ve CSV (.csv) olarak kaydet
save("karsilastirma_tablosu.mat", "karsilastirma", "resAyarlamasiz", "resBaseline", "resOpt");
writetable(karsilastirma, "karsilastirma_tablosu.xlsx");
writetable(karsilastirma, "karsilastirma_tablosu.csv");