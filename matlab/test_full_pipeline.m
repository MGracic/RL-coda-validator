%% Test full pipeline: detector -> features -> CPO validation
%  Uses audio files that ship with the detector repo.
%
%  BEFORE RUNNING: Set DETECTOR_PATH below to point to your local clone of
%  the Project-CETI/Coda-detector repository.

clear; clc;

%%% ---- EDIT THIS PATH ---- %%%
DETECTOR_PATH = '';   % e.g. '/home/user/Coda-detector' or 'C:\code\Coda-detector'
%%% ------------------------ %%%

if isempty(DETECTOR_PATH)
    % Fallback: try to find it relative to this repo
    this_dir = fileparts(mfilename('fullpath'));
    project_root = fileparts(fileparts(this_dir));
    DETECTOR_PATH = fullfile(project_root, 'github_coda_detector');
end

if ~exist(DETECTOR_PATH, 'dir')
    error(['Detector not found at: %s\n' ...
           'Set DETECTOR_PATH in this script to your local Coda-detector clone.'], DETECTOR_PATH);
end

detector_path = DETECTOR_PATH;

fprintf('==========================================\n');
fprintf('FULL PIPELINE TEST\n');
fprintf('==========================================\n\n');

%% Test 1: Whale coda recording (should detect and classify as TP)
whale_file = fullfile(detector_path, 'Data', 'Far-field', 'Far_field_audioclip.wav');
fprintf('--- Test 1: Whale recording ---\n');
fprintf('File: %s\n\n', whale_file);
r1 = run_full_pipeline(whale_file, detector_path);
fprintf('\n');

%% Test 2: Noise recording (should detect nothing, or classify as FP)
noise_file = fullfile(detector_path, 'Data', 'Noise', 'General_noise.wav');
fprintf('--- Test 2: Noise recording ---\n');
fprintf('File: %s\n\n', noise_file);
r2 = run_full_pipeline(noise_file, detector_path);
fprintf('\n');

%% Test 3: Echolocation noise (should detect nothing, or classify as FP)
echo_file = fullfile(detector_path, 'Data', 'Noise', 'Echolocation_noise.wav');
fprintf('--- Test 3: Echolocation noise ---\n');
fprintf('File: %s\n\n', echo_file);
r3 = run_full_pipeline(echo_file, detector_path);
fprintf('\n');

%% Summary
fprintf('==========================================\n');
fprintf('SUMMARY\n');
fprintf('==========================================\n');
fprintf('%-30s  Detected  Clicks  CPO     Confidence\n', 'File');
fprintf('%s\n', repmat('-', 1, 75));

all_results = {r1, r2, r3};
names = {'Far-field whale', 'General noise', 'Echolocation noise'};
for i = 1:3
    r = all_results{i};
    if r.detected
        if r.is_true_coda
            cpo_label = 'TP';
        else
            cpo_label = 'FP';
        end
        fprintf('%-30s  YES       %d       %s      %.1f%%\n', ...
            names{i}, r.num_clicks, cpo_label, r.cpo_confidence * 100);
    else
        fprintf('%-30s  NO        %d       -       -\n', ...
            names{i}, r.num_clicks);
    end
end
fprintf('\nPipeline test complete.\n');
