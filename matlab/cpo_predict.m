function [predictions, probabilities] = cpo_predict(features, model)
% CPO_PREDICT  Classify coda detections as True Positive or False Positive.
%
%   [predictions, probabilities] = cpo_predict(features, model)
%
%   INPUTS:
%       features     - [N x 5] matrix, each row = [Cs, Ae, Rt, FS, Dp]
%       model        - struct from cpo_load_model()
%
%   OUTPUTS:
%       predictions   - [N x 1] logical, true = TP (whale coda), false = FP
%       probabilities - [N x 1] double, probability of being a true whale coda
%
%   EXAMPLE:
%       model = cpo_load_model();
%       features = [2.5, 0.90, 0.85, 0.80, 0.020;   % likely TP
%                   1.0, 0.95, 0.95, 0.70, 0.010];   % likely FP
%       [pred, prob] = cpo_predict(features, model);
%
%   See also: cpo_load_model

    [N, D] = size(features);
    assert(D == 5, 'Input must have 5 columns: [Cs, Ae, Rt, FS, Dp]');

    % --- Step 1: Standardize features (same as sklearn StandardScaler) ---
    X = (features - model.scaler_mean) ./ model.scaler_scale;   % [N x 5]

    % --- Step 2: Forward pass through neural network ---
    % Layer 1: Linear + ReLU
    h1 = X * model.W1' + model.b1';    % [N x 128]
    h1 = max(h1, 0);                   % ReLU

    % Layer 2: Linear + ReLU
    h2 = h1 * model.W2' + model.b2';   % [N x 128]
    h2 = max(h2, 0);                   % ReLU

    % Policy head: Linear -> logits
    logits = h2 * model.W_policy' + model.b_policy';   % [N x 2]

    % --- Step 3: Softmax to get probabilities ---
    % probabilities(:,1) = P(FP), probabilities(:,2) = P(TP)
    exp_logits = exp(logits - max(logits, [], 2));   % numerically stable
    softmax_probs = exp_logits ./ sum(exp_logits, 2);

    probabilities = softmax_probs(:, 2);   % P(TP)

    % --- Step 4: Apply threshold ---
    predictions = probabilities >= model.threshold;

end
