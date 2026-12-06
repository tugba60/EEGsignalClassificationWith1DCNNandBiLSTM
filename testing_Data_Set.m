% --- TEST (test kümesi yalnızca burada kullanılır) ---

% Test verisine eğitimle AYNI dönüşümler uygulanır
XTestClean = denoiseSignals(XTestRaw, x1_thresh);
XTestCell  = toSeqCell(XTestClean);
% Tahmin + süre ölçümü
tic;
[YTestPred, scores] = classify(netBaseline, XTestCell);
inferSec = toc;
% Sınıf adları ve pozitif sınıf (nöbet)
posClass = "Nobet";
negClass = "Saglikli";
% Karışıklık matrisi değerleri
tp = sum((YTestPred == posClass) & (YTest == posClass));
fn = sum((YTestPred == negClass) & (YTest == posClass));
fp = sum((YTestPred == posClass) & (YTest == negClass));
tn = sum((YTestPred == negClass) & (YTest == negClass));
% Metrikler 
recallT      = tp / max(tp + fn, 1);  
precisionT   = tp / max(tp + fp, 1);
specificityT = tn / max(tn + fp, 1);
accuracyT    = (tp + tn) / numel(YTest);
f1T          = 2 * (precisionT * recallT) / max(precisionT + recallT, eps);
fitnessT     = 0.6 * recallT + 0.4 * f1T;    
% ROC / AUC
netClasses = netBaseline.Layers(end).Classes;
posIdx = find(netClasses == posClass);
[fpr, tpr, ~, auc] = perfcurve(YTest, scores(:, posIdx), posClass);

% Raporlama
fprintf("\n=== TEST SONUCLARI (Baseline) ===\n");
fprintf("Accuracy    : %.4f\n", accuracyT);
fprintf("Recall      : %.4f  (TP=%d, FN=%d)\n", recallT, tp, fn);
fprintf("Specificity : %.4f  (TN=%d, FP=%d)\n", specificityT, tn, fp);
fprintf("Precision   : %.4f\n", precisionT);
fprintf("F1          : %.4f\n", f1T);
fprintf("AUC         : %.4f\n", auc);
fprintf("Fitness     : %.4f\n", fitnessT);
fprintf("Egitim suresi: %.2f sn | Cikarim: %.3f sn (%.3f ms/ornek)\n", ...
    elapsedSec, inferSec, 1000*inferSec/numel(YTest));

% Grafikler
figure; confusionchart(YTest, YTestPred, Normalization="row-normalized");
title("Baseline - Test Karisiklik Matrisi");

figure; plot(fpr, tpr, LineWidth=1.5); hold on; plot([0 1],[0 1],"--"); 
grid on;
xlabel("Yanlis Pozitif Orani"); ylabel("Dogru Pozitif Orani");
title(sprintf("Baseline ROC (AUC = %.4f)", auc));






% Karşılaştırma tablosu için sonuçları sakla
resBaseline = struct("acc",accuracyT,"recall",recallT,"spec",specificityT, ...
    "precision",precisionT,"f1",f1T,"auc",auc,"fitness",fitnessT, ...
    "trainSec",elapsedSec,"inferSec",inferSec);





save("sonuc_baseline.mat", "resBaseline", "netBaseline");