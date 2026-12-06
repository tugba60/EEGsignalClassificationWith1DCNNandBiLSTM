% 4D ATESBOCEGI ALGORITMASI (FIREFLY ALGORITHM)
% Uygunluk Fonksiyonu: Fitness = 0.6 * Recall + 0.4 * F1-Score

% 1. Degisken Sinirlari: [x1_thresh, x2_lstmUnits, x3_dropout, x4_lr]
alt_sinir = [0.05,  16, 0.10, -4.0];
ust_sinir = [0.80, 128, 0.60, -2.3];
dim = 4; %boyut (4)

% 2. Ateşböceği Algoritmasi Parametreleri
nFireflies = 10;      % Atesbocegi sayisi
maxIter    = 5;      % Maksimum iterasyon sayisi
beta0      = 1.0;    % Temel cekicilik (beta_0)
gamma      = 1.0;    % Isik sogurma katsayisi (gamma)
alpha0     = 0.25;   % Baslangic rastgele adim katsayisi (alpha)
alphaDecay = 0.92;   % Iterasyon basina alpha azalma carpani

% 3. Populasyonu Rastgele Baslat
fireflies = zeros(nFireflies, dim);
for d = 1:dim
    fireflies(:, d) = alt_sinir(d) + (ust_sinir(d) - alt_sinir(d)) .* rand(nFireflies, 1);
end

%  Ilk Fitness Degerlerini Hesapla
fitnessVals = zeros(nFireflies, 1);
metricsLog  = zeros(nFireflies, 2);

fprintf("Ilk populasyon degerlendiriliyor...\n");
for i = 1:nFireflies
    [fitnessVals(i), sens_i, f1_i] = evaluateCandidate(fireflies(i, :), ...
        XTrainRaw, YTrain, XValRaw, YVal);
    metricsLog(i, :) = [sens_i, f1_i];
    fprintf("  [Baslangic] FB %d/%d -> Fitness: %.4f (Sens: %.4f, F1: %.4f)\n", ...
        i, nFireflies, fitnessVals(i), sens_i, f1_i);
end

% En iyi (en yuksek fitness'a sahip) atesbocegini kaydet
[bestFitness, bestIdx] = max(fitnessVals);
bestPos     = fireflies(bestIdx, :);
bestMetrics = metricsLog(bestIdx, :);

fitnessHistory = zeros(maxIter, 1);
alpha = alpha0;

% 4. Ana Ateşböceği Iterasyon Dongusu
for iter = 1:maxIter
    iterTic = tic;

    for i = 1:nFireflies
        for j = 1:nFireflies
            % j atesbocegi i'den daha parlaksa (daha yuksek fitness) i ona dogru hareket eder
            if fitnessVals(j) > fitnessVals(i)
                % Normalize oklid mesafesi (degisken olcek farklarini dengeler)
                normDiff = (fireflies(i, :) - fireflies(j, :)) ./ (ust_sinir - alt_sinir + eps);
                r = norm(normDiff);

                % Cekicilik fonksiyonu: beta(r) = beta0 * exp(-gamma * r^2)
                beta = beta0 * exp(-gamma * (r ^ 2));

                % Rastgele terim: alpha * epsilon ([-0.5, 0.5] araliginda)
                epsilon = rand(1, dim) - 0.5;
                stepVec = beta * (fireflies(j, :) - fireflies(i, :)) + ...
                          alpha * epsilon .* (ust_sinir - alt_sinir);

                % Yeni konum ve sinir kontrolu
                newPos = fireflies(i, :) + stepVec;
                newPos = min(max(newPos, alt_sinir), ust_sinir);

                % Yeni konumu degerlendir ve iyilesme varsa guncelle
                [newFit, newSens, newF1] = evaluateCandidate(newPos, ...
                    XTrainRaw, YTrain, XValRaw, YVal);

                if newFit > fitnessVals(i)
                    fireflies(i, :)  = newPos;
                    fitnessVals(i)   = newFit;
                    metricsLog(i, :) = [newSens, newF1];

                    if newFit > bestFitness
                        bestFitness = newFit;
                        bestPos     = newPos;
                        bestMetrics = [newSens, newF1];
                    end
                end
            end
        end
    end

    fitnessHistory(iter) = bestFitness;
    alpha = alpha * alphaDecay;

    [x1_b, x2_b, x3_b, x4_b] = decodeParams(bestPos);
    fprintf("Iter %d/%d (%.1f sn) | En Iyi Fitness: %.4f | x1=%.3f, x2=%d, x3=%.3f, x4=%.5f\n", ...
        iter, maxIter, toc(iterTic), bestFitness, x1_b, x2_b, x3_b, x4_b);
end

% Kesilen iterasyonun son degerini de tamamla (grafikte 0 gorunmemesi icin)
if iter >= 1 && iter <= numel(fitnessHistory) && fitnessHistory(iter) == 0
    fitnessHistory(iter) = bestFitness;
end

% 5. Yakinsama Grafigi ve En Iyi Parametre Ozeti
figure("Name", "Ateşböceği Algoritmasi Yakinsama Grafigi");
plot(1:maxIter, fitnessHistory, "-o", "LineWidth", 2, "MarkerSize", 7);
xlabel("Iterasyon");
ylabel("En Iyi Fitness (0.6*Sens + 0.4*F1)");
title("4D Ateşböceği Algoritmasi Yakinsama Egrisi");
grid on;

[best_x1, best_x2, best_x3, best_x4] = decodeParams(bestPos);
fprintf("\n OPTIMIZASYON TAMAMLANDI \n");
fprintf("En Iyi Fitness : %.4f (Sens: %.4f, F1: %.4f)\n", ...
    bestFitness, bestMetrics(1), bestMetrics(2));
fprintf("En Iyi x1 (Wavelet Esik) : %.4f\n", best_x1);
fprintf("En Iyi x2 (Bi-LSTM Birim): %d\n", best_x2);
fprintf("En Iyi x3 (Dropout)      : %.4f\n", best_x3);
fprintf("En Iyi x4 (Learning Rate): %.6f\n", best_x4);
