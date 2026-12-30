function [results, summary] = run_nks(python_executable)
% RUN_NKS  Evaluate LCR-GS on NKS with the paper settings.
% Place NKS/input/S1_T1.png, ... and NKS/gt/S1.png, ... beside this file.
% Run run_nks or run_nks('path/to/python.exe') in the extracted folder.
% MATLAB R2021b+, Image Processing Toolbox, and a compatible Python (3.9+)
% with torch, torchvision, lpips, numpy, scipy, Pillow and typing_extensions.
% LPIPS uses pretrained AlexNet weights and may download them on first use.

root = fileparts(mfilename('fullpath'));
input_dir = fullfile(root, 'NKS', 'input');
gt_dir = fullfile(root, 'NKS', 'gt');
pairs = nks_metrics('pairs', input_dir, gt_dir, 'search', '');
if nargin < 1 || isempty(python_executable)
    pe = pyenv;
    python_executable = char(pe.Executable);
end
if isempty(python_executable) || ~isfile(python_executable)
    error('Provide the full Python executable path as the argument to run_nks.');
end
nks_metrics('init', char(python_executable));
p = struct('lambda', 0.03, 'beta_ratio', 2, 'sigma_p', 0.10, ...
           'sigma_s', 0.30, 'init_tau', 2, 'max_outer', 20);
n = numel(pairs);
scores = nan(n, 5);
for i = 1:n
    [I, GT] = nks_metrics('read', pairs(i), false);
    [S, info] = lcr_gs(I, p);
    if ~ismember(string(info.status), ["max_outer", "tolerances_met"])
        error('Solver stopped on %s with status %s.', pairs(i).Image, info.status);
    end
    scores(i, :) = nks_metrics('score', S, GT);
    fprintf('%d/%d  %s\n', i, n, pairs(i).Image);
end

names = {'PSNR', 'SSIM', 'FSIM', 'LPIPS', 'MDSI'};
results = [table(string({pairs.Image}'), string({pairs.GT}'), ...
    'VariableNames', {'Image', 'GT'}), array2table(scores, 'VariableNames', names)];
[mu, sd, valid] = nks_metrics('stats', scores);
summary = table(string(names(:)), mu(:), sd(:), valid(:), ...
    'VariableNames', {'Metric', 'Mean', 'SampleSD', 'ValidCount'});
disp(summary);
writetable(results, fullfile(root, 'NKS_results.csv'));
writetable(summary, fullfile(root, 'NKS_summary.csv'));
end
