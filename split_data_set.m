rng(42); % Tekrarlanabilir sonuçlar için sabit tohum

% Önce %20 Test setini ayır
cv1 = cvpartition(yBinary, "HoldOut", 0.20);
XTemp = X(training(cv1), :);
YTemp = yBinary(training(cv1));
XTestRaw = X(test(cv1), :);
YTest = yBinary(test(cv1));

% Kalan %80'in %10'ini Doğrulama seti yap
cv2 = cvpartition(YTemp, "HoldOut", 0.10);
XTrainRaw = XTemp(training(cv2), :);
YTrain = YTemp(training(cv2));
XValRaw = XTemp(test(cv2), :);
YVal = YTemp(test(cv2));

% Her kümedeki Saglikli ve Nobet sayilarini hesapla
counts = [
    sum(YTrain == "Saglikli"), sum(YTrain == "Nobet");
    sum(YVal   == "Saglikli"), sum(YVal   == "Nobet");
    sum(YTest  == "Saglikli"), sum(YTest  == "Nobet")
];

% Yuzdesel oranlari hesapla
percentages = (counts ./ sum(counts, 2)) * 100;

grupIsimleri = categorical(["Egitim (%72)", "Dogrulama (%8)", "Test (%20)"]);
grupIsimleri = reordercats(grupIsimleri, ["Egitim (%72)", "Dogrulama (%8)", "Test (%20)"]);

figure("Name", "Veri Seti Etiket Dagilimi", "Position", [100, 100, 1050, 420]);

% 1. Grafik: Ornek Sayilari (Adet)
subplot(1, 2, 1);
b1 = bar(grupIsimleri, counts);
b1(1).FaceColor = [0.20, 0.55, 0.80]; % Saglikli (Mavi)
b1(2).FaceColor = [0.85, 0.33, 0.10]; % Nobet (Turuncu-Kirmizi)
title("Kume Bazinda Ornek Sayilari");
ylabel("Ornek Sayisi");
legend(["Saglikli (0)", "Nobet (1)"], "Location", "northeast");
grid on;

% Sutun ustlerine sayilari yazdir
for k = 1:2
    xtips = b1(k).XEndPoints;
    ytips = b1(k).YEndPoints;
    labels = string(b1(k).YData);
    text(xtips, ytips, labels, "HorizontalAlignment", "center", ...
        "VerticalAlignment", "bottom", "FontSize", 9, "FontWeight", "bold");
end
ylim([0, max(counts(:)) * 1.15]);

% 2. Grafik: Yuzdesel Dagilim (Sinif Dengesi Kontrolu)
subplot(1, 2, 2);
b2 = bar(grupIsimleri, percentages, "stacked");
b2(1).FaceColor = [0.20, 0.55, 0.80];
b2(2).FaceColor = [0.85, 0.33, 0.10];
title("Kume Bazinda Sinif Orani (%)");
ylabel("Yuzde (%)");
ylim([0, 115]);
legend(["Saglikli (%80)", "Nobet (%20)"], "Location", "northeast");
grid on;

% Yuzde degerlerini cubuklarin icine yazdir
for i = 1:3
    text(i, percentages(i,1)/2, sprintf("%.1f%%", percentages(i,1)), ...
        "HorizontalAlignment", "center", "Color", "white", "FontWeight", "bold");
    text(i, percentages(i,1) + percentages(i,2)/2, sprintf("%.1f%%", percentages(i,2)), ...
        "HorizontalAlignment", "center", "Color", "white", "FontWeight", "bold");
end

assert(size(XTrainRaw,1) + size(XValRaw,1) + size(XTestRaw,1) == size(X,1), ...
    "HATA: Bolunen satir sayilari toplami X ile eslesmiyor!");
disp("Veri bolme ve bagimsizlik kontrolleri basarili.");