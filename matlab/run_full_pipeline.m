function results = run_full_pipeline(wav_file, detector_path, U_T)
% RUN_FULL_PIPELINE  Full pipeline: Guy's detector -> feature extraction -> CPO validation
%
%   results = run_full_pipeline(wav_file)
%   results = run_full_pipeline(wav_file, detector_path)
%   results = run_full_pipeline(wav_file, detector_path, U_T)
%
%   INPUTS:
%       wav_file      - path to a WAV audio file
%       detector_path - path to github_coda_detector/ (default: auto-detect)
%       U_T           - detection threshold (default: 0.7)
%
%   OUTPUT:
%       results - struct with fields:
%           .wav_file       - input file
%           .detected       - 1 if coda detected, 0 otherwise
%           .detector_score - raw detector score
%           .num_clicks     - number of clicks found
%           .features       - [Cs, Ae, Rt, FS, Dp] (if detected)
%           .is_true_coda   - CPO prediction: 1=TP, 0=FP (if detected)
%           .cpo_confidence - CPO probability of being a real coda (if detected)
%
%   EXAMPLE:
%       results = run_full_pipeline('path/to/recording.wav');
%       if results.is_true_coda
%           fprintf('Real whale coda! (%.1f%% confidence)\n', results.cpo_confidence*100);
%       end
%
%   See also: cpo_predict, cpo_load_model, extract_features

    if nargin < 3, U_T = 0.7; end
    if nargin < 2 || isempty(detector_path)
        % Try to find detector relative to this script
        this_dir = fileparts(mfilename('fullpath'));
        project_root = fileparts(fileparts(this_dir));  % up two levels from matlab/
        detector_path = fullfile(project_root, 'github_coda_detector');
        if ~exist(detector_path, 'dir')
            error('Cannot find github_coda_detector/. Please provide detector_path.');
        end
    end

    % Add detector to path
    addpath(detector_path);
    addpath(fullfile(detector_path, 'Functions'));

    % Initialize output
    results.wav_file       = wav_file;
    results.detected       = 0;
    results.detector_score = 0;
    results.num_clicks     = 0;
    results.features       = [];
    results.is_true_coda   = 0;
    results.cpo_confidence = 0;

    %% Step 1: Run Guy's detector
    fprintf('Step 1: Running coda detector on %s ...\n', wav_file);
    [score, detected, num_clicks, CurrentCodaDataMat, CurrentClickPos] = ...
        github_detector_with_features(wav_file, U_T);

    results.detector_score = score;
    results.num_clicks = num_clicks;

    if ~detected || num_clicks < 3 || isempty(CurrentCodaDataMat)
        fprintf('  No coda detected (score=%.3f, clicks=%d)\n', score, num_clicks);
        return;
    end

    results.detected = 1;
    fprintf('  Coda detected! score=%.3f, %d clicks\n', score, num_clicks);

    %% Step 2: Extract features
    fprintf('Step 2: Extracting features ...\n');
    Fs = 48000;  % Detector downsamples to this
    [Cs, Ae, Rt, FS, Dp] = extract_features(CurrentCodaDataMat, CurrentClickPos, Fs);

    results.features = [Cs, Ae, Rt, FS, Dp];
    fprintf('  Cs=%.3f  Ae=%.3f  Rt=%.3f  FS=%.3f  Dp=%.4f\n', Cs, Ae, Rt, FS, Dp);

    %% Step 3: CPO validation
    fprintf('Step 3: CPO validation ...\n');
    model = cpo_load_model();
    [prediction, probability] = cpo_predict(results.features, model);

    results.is_true_coda = prediction;
    results.cpo_confidence = probability;

    if prediction
        fprintf('  RESULT: True whale coda (confidence: %.1f%%)\n', probability * 100);
    else
        fprintf('  RESULT: False positive (confidence: %.1f%%)\n', (1 - probability) * 100);
    end

end
