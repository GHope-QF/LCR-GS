% LCR-GS demo. Place S1_T1.png in NKS/input next to this script.
% Requires MATLAB and Image Processing Toolbox.
root = fileparts(mfilename('fullpath'));
I = imread(fullfile(root, 'NKS', 'input', 'S1_T1.png'));
p = struct('lambda', 0.03, 'beta_ratio', 2, 'sigma_p', 0.10, ...
           'sigma_s', 0.30, 'init_tau', 2, 'max_outer', 20);
S = lcr_gs(I, p);
imwrite(S, fullfile(root, 'S1_T1_LCR-GS.png'));
imshowpair(I, S, 'montage');
title('Input and LCR-GS output');
