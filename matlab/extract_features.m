function [Cs, Ae, Rt, FS, Dp] = extract_features(CurrentCodaDataMat, CurrentClickPos, Fs)
% EXTRACT_FEATURES  Compute the 5 biological features from detector output.
%
%   [Cs, Ae, Rt, FS, Dp] = extract_features(CurrentCodaDataMat, CurrentClickPos, Fs)
%
%   INPUTS:
%       CurrentCodaDataMat - [N x S] matrix, each row is a click waveform
%       CurrentClickPos    - [1 x N] vector, click times in seconds
%       Fs                 - sample rate (typically 48000)
%
%   OUTPUTS:
%       Cs  - Click Shape Coherence (cross-correlation eigenvalue)
%       Ae  - Amplitude Evenness
%       Rt  - Rhythm Timing regularity
%       FS  - Frequency Signature (energy in 2-12 kHz band)
%       Dp  - Decay Pattern (envelope energy in 1-3 ms window)
%
%   These replicate Roee's makeCs, makeAe, makeRt, makeFS, makeDp.
%
%   See also: cpo_predict, run_full_pipeline

    f1 = 2000;    % Lower frequency for FS
    f2 = 12000;   % Upper frequency for FS
    t1 = 0.001;   % Start time for Dp (seconds)
    t2 = 0.003;   % End time for Dp (seconds)

    N = size(CurrentCodaDataMat, 1);

    %% Cs - Click Shape Coherence (makeCs.m)
    % Use Roee's NormCorrVer0 (sliding-window energy normalization), NOT xcorr's
    % global 'normalized'/coeff metric, so Cs matches the values the model was trained on.
    MFMat = eye(N);
    for i = 1:N
        for j = 1:N
            if i ~= j
                ci = CurrentCodaDataMat(i,:);
                cj = CurrentCodaDataMat(j,:);
                MFMat(i,j) = max(abs(norm_corr(ci, cj)));
            end
        end
    end
    Lambda = max(real(eig(MFMat)));
    Cs = Lambda * sum(MFMat(:)) / N / (N - 1);

    %% Ae - Amplitude Evenness (makeAe.m)
    AVec = max(CurrentCodaDataMat, [], 2)';   % max of each row
    Ae = sum(AVec)^2 / N / sum(AVec.^2);

    %% Rt - Rhythm Timing (makeRt.m)
    if N >= 3
        DeltaTau = diff(CurrentClickPos);
        DeltaTau2 = diff(DeltaTau);
        Mu = mean(DeltaTau);
        if Mu > 0
            Rt = mean(exp(-abs(DeltaTau2 / Mu)));
        else
            Rt = 0;
        end
    else
        Rt = 0;
    end

    %% FS - Frequency Signature (makeFS.m)
    N_samples = size(CurrentCodaDataMat, 2);
    Faxis = linspace(-Fs/2, Fs/2, N_samples);
    [~, loc1] = min(abs(Faxis - f1));
    [~, loc2] = min(abs(Faxis - f2));

    XVec = zeros(1, N_samples);
    for i = 1:N
        XVec = XVec + abs(fftshift(fft(CurrentCodaDataMat(i,:))));
    end
    XVec = XVec / N;

    pos_start = ceil(N_samples / 2);
    FS = sum(XVec(loc1:loc2).^2) / sum(XVec(pos_start:end).^2);

    %% Dp - Decay Pattern (makeDp.m)
    % idx_t1/idx_t2 are 0-indexed sample offsets, matching Python make_dp_exact (the model was
    % trained on the Python-extracted features). round() equals Python's int(t*Fs+0.5) for positive
    % t*Fs; the +1 in the slice converts the 0-indexed window to MATLAB's 1-indexing.
    idx_t1 = round(t1 * Fs);
    idx_t2 = round(t2 * Fs);
    idx_t1 = max(0, min(idx_t1, N_samples - 1));
    idx_t2 = max(idx_t1, min(idx_t2, N_samples - 1));

    SumClick = zeros(1, N);
    for i = 1:N
        CurrentEnv = peak_envelope(CurrentCodaDataMat(i,:));   % peak-interp envelope (matches training)
        SumClick(i) = sum(CurrentEnv(idx_t1 + 1 : idx_t2 + 1)) / sum(CurrentEnv);
    end
    Dp = mean(SumClick);

end


% ---- local helpers -------------------------------------------------------

function Corr = norm_corr(Data, Ref)
% Roee's NormCorrVer0(Data, Ref, 1, 1): FFT-based, sliding-window energy-normalized
% cross-correlation. This is the metric makeCs.m used to build the training features.
    Data = Data(:).';
    Ref  = Ref(:).';
    K    = sqrt(Ref * Ref');
    RefL = numel(Ref);
    DataLen = numel(Data);
    StartIndx = RefL;
    StopIndx  = DataLen + RefL - 1;

    pad  = 2 ^ nextpow2(RefL + DataLen - 1);
    Corr = ifft(fft(Data, pad) .* fft(conj(fliplr(Ref)), pad));
    Corr = Corr(StartIndx:StopIndx);

    Dpad  = [zeros(1, RefL - 1) Data zeros(1, RefL)];   % zero-pad for the running energy window
    SumX2 = sum(abs(Dpad(StartIndx:StartIndx + RefL - 1)).^2);
    for ind = StartIndx:StopIndx
        Corr(ind - StartIndx + 1) = Corr(ind - StartIndx + 1) / sqrt(SumX2);
        SumX2 = SumX2 + abs(Dpad(ind + RefL))^2 - abs(Dpad(ind))^2;
        SumX2 = max(SumX2, 0);                          % guard tiny negative roundoff
    end
    if K > 0
        Corr = Corr / K;
    end
    Corr = real(Corr);
end


function env = peak_envelope(x)
% Replicates MATLAB envelope() 'peak' mode (= Python matlab_envelope_peak):
% cubic spline through the local maxima of |x|, with the endpoints pinned.
    ax = abs(x(:)');
    n  = numel(ax);
    pk = find(ax(2:n-1) > ax(1:n-2) & ax(2:n-1) > ax(3:n)) + 1;   % strict interior maxima
    if numel(pk) < 2
        env = ax;
        return;
    end
    xi = pk;  yv = ax(pk);
    if pk(1)   ~= 1, xi = [1 xi];  yv = [ax(1) yv];  end
    if pk(end) ~= n, xi = [xi n];  yv = [yv ax(n)];  end
    if numel(xi) >= 4
        env = spline(xi, yv, 1:n);                  % not-a-knot cubic (matches scipy CubicSpline)
    else
        env = interp1(xi, yv, 1:n, 'linear');
    end
    env = max(env, 0);
end
