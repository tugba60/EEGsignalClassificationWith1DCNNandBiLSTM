function XOut = denoiseSignals(XIn, threshRatio)
    XOut = zeros(size(XIn));
    hasWavelet = ~isempty(ver("wavelet"));
    for i = 1:size(XIn, 1)
        sig = XIn(i, :);
        if hasWavelet
            denoised = wdenoise(sig, 3, "Wavelet", "db4", ...
                "NoiseEstimate", "LevelIndependent", ...
                "ThresholdRule", "Soft");
            smoothed = smoothdata(sig, "gaussian", max(3, round(1 + 20 * threshRatio)));
            XOut(i, :) = denoised * (1 - 0.3 * threshRatio) + 0.3 * threshRatio * smoothed;
        else
            win = max(3, round(1 + 25 * threshRatio));
            XOut(i, :) = smoothdata(sig, "movmean", win);
        end
    end
end