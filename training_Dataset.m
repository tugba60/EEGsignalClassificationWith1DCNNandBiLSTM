% Optimize Edilecek Hiperparametreler
x1_thresh   = 0.3042;   % x1: filtre eşik parametresi
lstmUnits   = 52;        % x2: Bi-LSTM nöron sayısı
dropoutRate = 0.3739;     % x3: Dropout oranı
learnRate   = 1.084e-3;   % x4: Ogrenme oranı

% Sinyal Filtreleme ve Sequence Cell Donusumu
XTrainClean = denoiseSignals(XTrainRaw, x1_thresh);
XValClean   = denoiseSignals(XValRaw,   x1_thresh);

XTrainCell = toSeqCell(XTrainClean);
XValCell   = toSeqCell(XValClean);

% 1D-CNN + Bi-LSTM Mimarisi Kurma
layers = [
    sequenceInputLayer(1, MinLength=178, Name="input")
    convolution1dLayer(5, 64, Padding="same", Name="conv1d")
    reluLayer(Name="relu1")
    maxPooling1dLayer(2, Stride=2, Name="pool1")
    bilstmLayer(lstmUnits, OutputMode="last", Name="bilstm")
    dropoutLayer(dropoutRate, Name="drop1")
    fullyConnectedLayer(32, Name="fc1")
    reluLayer(Name="relu2")
    fullyConnectedLayer(2, Name="fc_out")
    softmaxLayer(Name="softmax")
    classificationLayer(Name="output")
];

iterPerEpoch = floor(numel(XTrainCell) / 64); 
options = trainingOptions("adam", ...
    "InitialLearnRate", learnRate, ...
    "MaxEpochs", 8, ...
    "MiniBatchSize", 64, ...
    "Shuffle", "every-epoch", ...
    "ValidationData", {XValCell, YVal}, ...      % Doğrulama verisi (Zorunlu)
    "ValidationFrequency", iterPerEpoch, ...     % Kaç iterasyonda bir kontrol edileceği
    "ValidationPatience", 5, ...                 % İyileşme olmazsa kaç kontrol bekleneceği (Early Stop)
    "OutputNetwork","best-validation-loss",...   % En düşük doğrulama hatasına sahip modeli kaydet
    "Verbose", true);

% 4. Egitim, Sure Olcumu ve Uygunluk (Fitness Function) Hesabi
tic;
netBaseline = trainNetwork(XTrainCell, YTrain, layers, options);
elapsedSec = toc;

YValPred = classify(netBaseline, XValCell);

tp = sum((YValPred == "Nobet") & (YVal == "Nobet"));
fn = sum((YValPred == "Saglikli") & (YVal == "Nobet"));
fp = sum((YValPred == "Nobet") & (YVal == "Saglikli"));

recall = tp / max(tp + fn, 1);
precision   = tp / max(tp + fp, 1);
f1Score     = 2 * (precision * recall) / max(precision + recall, eps);

fitness     = 0.6 * recall + 0.4 * f1Score; %recall değerine öncelik verilir ve 0-1 arasında değer üretir

fprintf("Baseline Sure: %.2f sn\n", elapsedSec);
fprintf("Baseline -> Recall: %.4f | F1: %.4f | Fitness: %.4f\n", ...
    recall, f1Score, fitness);

