%% CPO Coda Validator — Demo
%  Run this script to verify the model works on your machine.

%% Load model
model = cpo_load_model();

%% Test with example detections
features = [
    2.5, 0.90, 0.85, 0.80, 0.020;   % typical True Positive (whale coda)
    1.0, 0.95, 0.95, 0.70, 0.010;   % typical False Positive (noise)
    2.8, 0.88, 0.82, 0.78, 0.025;   % strong TP
    1.2, 0.96, 0.93, 0.71, 0.012;   % clear FP
];

[predictions, probabilities] = cpo_predict(features, model);

%% Display results
fprintf('\n%-10s  %-6s  %-12s  %s\n', 'Detection', 'Label', 'Probability', 'Features [Cs, Ae, Rt, FS, Dp]');
fprintf('%s\n', repmat('-', 1, 65));
for i = 1:size(features, 1)
    if predictions(i)
        label = 'TP';
    else
        label = 'FP';
    end
    fprintf('  #%d        %-6s  %.4f        [%.2f, %.2f, %.2f, %.2f, %.3f]\n', ...
        i, label, probabilities(i), features(i,:));
end
fprintf('\nThreshold used: %.4f\n', model.threshold);
