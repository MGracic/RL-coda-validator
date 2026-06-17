%% CPO Coda Validator — Cross-validation against Python reference
%  This script checks that the MATLAB implementation produces
%  the same outputs as the Python version.

%% Load model
model = cpo_load_model();

%% Reference test cases (verified against Python)
features = [
    2.5, 0.90, 0.85, 0.80, 0.020;
    1.0, 0.95, 0.95, 0.70, 0.010;
    2.8, 0.88, 0.82, 0.78, 0.025;
    1.2, 0.96, 0.93, 0.71, 0.012;
];

expected_labels = [1; 0; 1; 0];   % 1=TP, 0=FP
expected_probs  = [0.999999; 0.000000; 0.996864; 0.000213];

%% Run predictions
[predictions, probabilities] = cpo_predict(features, model);

%% Compare
label_match = all(predictions == logical(expected_labels));
prob_error  = max(abs(probabilities - expected_probs));

fprintf('\n=== MATLAB vs Python Validation ===\n');
fprintf('Label match:     %s\n', iif(label_match, 'PASS', 'FAIL'));
fprintf('Max prob error:  %.6e  (tolerance: 1e-3)\n', prob_error);

if label_match && prob_error < 1e-3
    fprintf('\nVALIDATION PASSED — MATLAB matches Python output.\n');
else
    fprintf('\nVALIDATION FAILED — check weight export.\n');
    fprintf('\nDetails:\n');
    for i = 1:size(features, 1)
        fprintf('  #%d: MATLAB=%.6f  Python=%.6f  diff=%.2e\n', ...
            i, probabilities(i), expected_probs(i), ...
            abs(probabilities(i) - expected_probs(i)));
    end
end

%% Helper
function out = iif(cond, a, b)
    if cond, out = a; else, out = b; end
end
