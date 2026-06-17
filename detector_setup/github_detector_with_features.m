function [score, detected, num_clicks, CurrentCodaDataMat, CurrentClickPos, skipped_sizes] = github_detector_with_features(audio_input, U_T)
    % GitHub version of Guy's coda detector with click waveform extraction
    % Based on Project-CETI/Coda-detector Main_Program.m
    %
    % Input:
    %   audio_input - path to WAV file OR audio data array
    %   U_T - detection threshold (default: 0.7, HIGHER score = better detection)
    %
    % Output:
    %   score - U_max utility score (higher = more likely coda)
    %   detected - 1 if score > U_T, 0 otherwise
    %   num_clicks - number of clicks in detected cluster
    %   CurrentCodaDataMat - [num_clicks x samples] matrix of click waveforms
    %   CurrentClickPos - [1 x num_clicks] array of click timestamps (seconds)
    %   skipped_sizes - array of cluster sizes skipped due to combination limit

    if nargin < 2
        U_T = 0.7;  % GitHub default threshold
    end

    % Default outputs
    score = 0;
    detected = 0;
    num_clicks = 0;
    CurrentCodaDataMat = [];
    CurrentClickPos = [];
    skipped_sizes = [];

    % Parameters from GitHub Main_Program.m
    F_low = 2e3;
    F_high = 24e3;
    FsAnalyze = 48e3;
    SNR_thresh = 26;
    MPS_window = 5;
    rho_corr = 0.4;
    rho_IPI = 0.3;
    rho_I = 0.3;
    Tag_flag = 0;

    try
        % Handle both file path and audio array inputs
        if ischar(audio_input) || isstring(audio_input)
            [Y, Fs] = audioread(audio_input);
        else
            Y = audio_input;
            Fs = 96000;
        end

        if size(Y, 2) > 1
            Y = Y(:, 1);
        end

        % Downsample if needed
        if Fs > FsAnalyze
            S_factor = floor(Fs/FsAnalyze);
        else
            S_factor = 1;
        end

        Y_decimated = decimate(Y, S_factor);
        F_ds = Fs/S_factor;

        % Apply bandpass filter
        if F_high < F_ds/2
            Y_filtered = bandpass(Y_decimated, [F_low, F_high], F_ds);
        else
            Y_filtered = highpass(Y_decimated, F_low, F_ds);
        end

        % Apply TKEO
        [ey, ~] = energyop(Y_filtered, 0);
        if max(ey) == 0
            return;
        end
        ey_norm = ey/max(ey);

        % Find peaks
        MinPeakDist = 8e-3;
        [pks, locs] = findpeaks(ey_norm, F_ds, 'MinPeakDistance', MinPeakDist);

        if length(locs) <= 2
            num_clicks = length(locs);
            return;
        end

        % Remove clicks near edges
        T_l = length(Y_filtered) / F_ds;
        El_inds = 0.04 + 2e-3;
        valid_idx = locs >= El_inds & locs <= (T_l - El_inds);
        pks = pks(valid_idx);
        locs = locs(valid_idx);

        if length(locs) <= 2
            num_clicks = length(locs);
            return;
        end

        % Transient selection
        [Locs, Pks, Amp, SNRs] = Transient_selection(Y_filtered, ey_norm, locs, pks, F_ds, SNR_thresh, 30);

        if length(Locs) <= 2
            num_clicks = length(Locs);
            return;
        end

        % Extract IPI
        IPI = MPS_extract(0.04, F_ds, Y_filtered, Locs);

        % Extract click waveforms and peaks
        [Ya, Yp] = Extract_signal(Y_filtered, ey_norm, Locs, F_ds);

        % Calculate similarity matrix
        sim = zeros(length(Locs), length(Locs));
        for i = 1:size(Ya, 2)-1
            for j = i+1:size(Ya, 2)
                % Use xcorr instead of crosscorr (compatibility fix)
                [xc, ~] = xcorr(Ya(:,i), Ya(:,j), 150, 'coeff');
                s1 = max(abs(xc));
                beta = 1 - (abs(Yp(i) - Yp(j)) / max([Yp(i) Yp(j)]));
                gamma = 1 - (abs(IPI(i) - IPI(j)) / max([IPI(i) IPI(j)]));
                sim(i,j) = rho_corr*s1 + rho_I*beta + rho_IPI*gamma;
            end
        end
        sim = sim + sim';

        % Cluster and detect codas
        [L_hat_inds, L_hat, U_max_vec, skipped_sizes] = Cluster_codas(sim, IPI, Locs, Pks);

        % Get best detection
        if ~isempty(U_max_vec)
            [score, best_idx] = max(U_max_vec);
            detected = score > U_T;

            if ~isempty(L_hat_inds) && best_idx <= length(L_hat_inds)
                click_indices = L_hat_inds{best_idx};
                num_clicks = length(click_indices);

                if num_clicks >= 3
                    CurrentClickPos = Locs(click_indices);
                    window_samples = round(0.04 * F_ds);
                    waveform_length = 2 * window_samples + 1;
                    CurrentCodaDataMat = zeros(num_clicks, waveform_length);

                    for i = 1:num_clicks
                        center_sample = round(CurrentClickPos(i) * F_ds);
                        start_idx = max(1, center_sample - window_samples);
                        end_idx = min(length(Y_filtered), center_sample + window_samples);
                        waveform = Y_filtered(start_idx:end_idx);
                        CurrentCodaDataMat(i, 1:length(waveform)) = waveform;
                    end
                end
            end
        end

    catch ME
        fprintf('Error in github_detector_with_features: %s\n', ME.message);
        fprintf('  File: %s, Line: %d\n', ME.stack(1).file, ME.stack(1).line);
    end
end
