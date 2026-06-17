function model = cpo_load_model(weights_path)
% CPO_LOAD_MODEL  Load the pre-trained CPO coda validator model.
%
%   model = cpo_load_model()
%       Loads from 'cpo_model_weights.mat' in the same folder as this script.
%
%   model = cpo_load_model(weights_path)
%       Loads from a custom path.
%
%   Returns a struct with fields: W1, b1, W2, b2, W_policy, b_policy,
%   scaler_mean, scaler_scale, threshold.
%
%   See also: cpo_predict

    if nargin < 1
        this_dir = fileparts(mfilename('fullpath'));
        weights_path = fullfile(this_dir, 'cpo_model_weights.mat');
    end

    data = load(weights_path);

    model.W1          = data.W1;           % [128 x 5]
    model.b1          = data.b1(:);        % [128 x 1]
    model.W2          = data.W2;           % [128 x 128]
    model.b2          = data.b2(:);        % [128 x 1]
    model.W_policy    = data.W_policy;     % [2 x 128]
    model.b_policy    = data.b_policy(:);  % [2 x 1]
    model.scaler_mean  = data.scaler_mean(:)';   % [1 x 5]
    model.scaler_scale = data.scaler_scale(:)';  % [1 x 5]
    model.threshold    = data.threshold;

    fprintf('CPO model loaded (threshold = %.4f)\n', model.threshold);
end
