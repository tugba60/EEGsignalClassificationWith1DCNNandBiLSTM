function [fitness, sensitivity, f1Score] = evaluateCandidate(pos, ...
        XTrainRaw, YTrain, XValRaw, YVal)
    [x1_thresh, lstmUnits, dropoutRate, learnRate] = decodeParams(pos);

    % Sinyal filtreleme ve dizi formati
    XTrainClean = denoiseSignals(XTrainRaw, x1_thresh);
    XValClean   = denoiseSignals(XValRaw,   x1_thresh);
    XTrainCell = toSeqCell(XTrainClean);
    XValCell   = toSeqCell(XValClean);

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

    iterPerEpoch = floor(numel(XTrainCell) / 64); %early stopping için
    options = trainingOptions("adam", ...
        "InitialLearnRate", learnRate, ...
        "MaxEpochs", 8, ...
        "MiniBatchSize", 64, ...
        "Shuffle", "every-epoch", ...
        "ValidationData", {XValCell, YVal}, ...   % Doğrulama verisi (Zorunlu)
        "ValidationFrequency", iterPerEpoch, ...  % Kaç iterasyonda bir kontrol edileceği
        "ValidationPatience", 5, ...              % İyileşme olmazsa kaç kontrol bekleneceği (Early Stop)
        "OutputNetwork","best-validation-loss",...% En düşük doğrulama hatasına sahip modeli kaydet
        "Verbose", true);

    net = trainNetwork(XTrainCell, YTrain, layers, options);
    YValPred = classify(net, XValCell);

    tp = sum((YValPred == "Nobet") & (YVal == "Nobet"));
    fn = sum((YValPred == "Saglikli") & (YVal == "Nobet"));
    fp = sum((YValPred == "Nobet") & (YVal == "Saglikli"));

    sensitivity = tp / max(tp + fn, 1);
    precision   = tp / max(tp + fp, 1);
    f1Score     = 2 * (precision * sensitivity) / max(precision + sensitivity, eps);
    fitness     = 0.6 * sensitivity + 0.4 * f1Score;
end