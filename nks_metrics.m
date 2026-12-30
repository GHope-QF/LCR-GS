function varargout = nks_metrics(action,varargin)
switch lower(char(action))
    case 'init'
        varargout{1}=local_lpips_init(varargin{1});
    case 'pairs'
        varargout{1}=local_pairs(varargin{:});
    case 'read'
        [varargout{1:nargout}]=local_read_pair(varargin{:});
    case 'score'
        S=varargin{1}; GT=varargin{2};
        if ~isa(S,'uint8') || ~isa(GT,'uint8') || ~isequal(size(S),size(GT))
            error('NKS:Pixels','Score expects same-sized uint8 images.');
        end
        [p,s,f,m]=local_metrics(S,GT);
        timer=tic; l=local_lpips_score(S,GT); seconds=toc(timer);
        if any(~isfinite([p s l m])) || ~isreal([p s l m])
            error('NKS:Metric','PSNR/SSIM/LPIPS/MDSI must be finite and real.');
        end
        varargout={ [p s f l m], seconds };
    case 'stats'
        X=varargin{1}; mu=nan(1,size(X,2)); sd=mu; valid=zeros(size(mu));
        for k=1:size(X,2)
            [mu(k),sd(k),valid(k)]=local_stats(X(:,k).');
        end
        varargout={mu,sd,valid};
    otherwise
        error('NKS:Action','Unknown nks_metrics action: %s',char(action));
end
end

function pairs = local_pairs(image_dir,gt_dir,mode,expected_input_dir,pair_mode)
if nargin <5 || isempty(pair_mode)
    pair_mode = 'nks';
end
% NKS 配对规则保持原版：S10_T1.png -> S10.png；其次 S10_T1_gt.png。
if ~isfolder(image_dir) || ~isfolder(gt_dir), error('NKS:Path','Check image_dir and gt_dir.'); end
files=dir(fullfile(image_dir,'*')); files=files(~[files.isdir]);
extensions={'.png'};
if strcmp(mode,'saved'), extensions={'.png','.bmp','.tif','.tiff','.jpg','.jpeg'}; end
keep=false(size(files)); stems=cell(size(files));
for k=1:numel(files)
    [~,stems{k},ext]=fileparts(files(k).name); keep(k)=ismember(lower(ext),extensions);
end
files=files(keep); stems=stems(keep);
if isempty(files), error('NKS:Empty','No supported images in %s.',image_dir); end
if numel(unique(lower(string(stems))))~=numel(stems)
    error('NKS:Duplicates','Duplicate image stems with different extensions: keep one output per input.');
end
[~,order]=sort({files.name}); files=files(order);
pairs=repmat(struct('Image','','GT','','Input_path','','GT_path',''),numel(files),1);
for k=1:numel(files)
    [~,base,ext]=fileparts(files(k).name);
    if strcmpi(pair_mode,'nks')
        %============原有NKS数据集逻辑：分割下划线============
        parts=strsplit(base,'_');
        gt_name=[parts{1} '.png']; gt_path=fullfile(gt_dir,gt_name);
        if ~isfile(gt_path), gt_name=[base '_gt.png']; gt_path=fullfile(gt_dir,gt_name); end
    elseif strcmpi(pair_mode,'sps')
        %============SPS数据集逻辑：完全同名配对============
        gt_name = [base ext];  % 输入文件完整名字（含后缀），GT文件夹找一模一样名字
        gt_path=fullfile(gt_dir,gt_name);
    else
        error('Unknown pair_mode: %s',pair_mode);
    end
    if ~isfile(gt_path), error('NKS:MissingGT','Missing GT for input file %s, expected GT:%s',files(k).name,gt_path); end
    pairs(k)=struct('Image',files(k).name,'GT',gt_name, ...
        'Input_path',fullfile(image_dir,files(k).name),'GT_path',gt_path);
end
if strcmp(mode,'saved') && ~isempty(expected_input_dir)
    expected=local_pairs(expected_input_dir,gt_dir,'search','');
    actual_stems=cell(numel(pairs),1); expected_stems=cell(numel(expected),1);
    for k=1:numel(pairs), [~,actual_stems{k}]=fileparts(pairs(k).Image); end
    for k=1:numel(expected), [~,expected_stems{k}]=fileparts(expected(k).Image); end
    if ~isequal(sort(lower(string(actual_stems))),sort(lower(string(expected_stems))))
        error('NKS:ImageSet','Saved outputs do not match the expected input image set; check missing/extra/renamed images.');
    end
end
end

function [I,GT,resized] = local_read_pair(pair,allow_resize)
    [I,mapI]=imread(pair.Input_path); [GT,mapGT]=imread(pair.GT_path);
    if ~isempty(mapI) || ~isempty(mapGT)
        error('NKS:Indexed','Indexed images is not supported by this uint8 RGB evaluation protocol.');
    end
    if ~isa(I,'uint8') || ~isa(GT,'uint8')
        error('NKS:BitDepth','This NKS protocol requires 8-bit uint8 images, not automatic rescaling.');
    end
    if ~ismember(size(I,3),[1 3]) || ~ismember(size(GT,3),[1 3])
        error('NKS:Channels','Expected grayscale or RGB images.');
    end
    resized=size(I,1)~=size(GT,1) || size(I,2)~=size(GT,2);
    if resized
        if ~allow_resize, error('NKS:Size','GT and input have different sizes.'); end
        GT=imresize(GT,[size(I,1),size(I,2)]); % 旧脚本的默认 bicubic 口径
    end
    if size(I,3)==1 && size(GT,3)==3, I=repmat(I,[1 1 3]); end
    if size(GT,3)==1 && size(I,3)==3, GT=repmat(GT,[1 1 3]); end
    if min(size(I,1),size(I,2))<32
        error('NKS:SmallImage','Images must be at least 32x32 for this LPIPS evaluation.');
    end
end

function [avg,sd,nvalid] = local_stats(x)
    nvalid=sum(isfinite(x)); avg=NaN; sd=NaN;
    if isempty(x) || nvalid~=numel(x), return; end
    avg=mean(x);
    if numel(x)>1, sd=std(x,0); end
end

function [p,s,f,m] = local_metrics(S,GT)
    if size(S,3)==1, S=repmat(S,[1 1 3]); end
    if size(GT,3)==1, GT=repmat(GT,[1 1 3]); end
    A=double(S); B=double(GT);
    mse=mean((A(:)-B(:)).^2);
    p=10*log10(255^2/(mse+1e-10)); % 与上传脚本一致
    s=ssim(uint8(A),uint8(B));     % 与上传脚本一致，不修改 RGB 计算方式
    f=nks_FeatureSIM(B,A);         % 返回亮度 FSIM；作者原计算不改
    if ~isfinite(f), f=NaN; end   % 未定义保持 NaN，禁止填0/1或忽略该图
    m=nks_MDSI(B,A,'sum');         % 注意顺序：Reference=GT，Distorted=S
end

function meta = local_lpips_init(python_executable)
    if exist('pyrun','file')==0 && exist('pyrun','builtin')==0
        error('NKS:MATLABVersion','This LPIPS entry requires MATLAB R2021b or newer (pyrun).');
    end
    if ~isfile(python_executable)
        error('NKS:PythonPath','Set python_executable to the actual environment python.exe. Not found: %s',python_executable);
    end
    setenv('PYTHONHOME','');
    setenv('PYTHONPATH','');
    setenv('PYTHONNOUSERSITE','1');
    pe=pyenv;
    if string(pe.Status)=="Loaded"
        if ~strcmpi(char(pe.Executable),char(python_executable)) || string(pe.ExecutionMode)~="OutOfProcess"
            error('NKS:PythonLoaded','MATLAB already loaded another Python environment or InProcess mode. Restart MATLAB, then run this file.');
        end
    else
        pyenv('Version',python_executable,'ExecutionMode','OutOfProcess');
    end
    pe=pyenv;
    if ispc
        python_root=fileparts(char(python_executable));
    else
        python_root=char(pe.Home);
    end
    fprintf('Python: %s\n',python_executable);
    environment_code = {
        'import sys as _nks_sys';
        'import os as _nks_os';
        'import json as _nks_json';
        'from pathlib import Path as _nks_Path';
        'from importlib.util import find_spec as _nks_find_spec';
        '_nks_expected_root = _nks_Path(str(expected_python_root)).resolve()';
        '_nks_actual_root = _nks_Path(_nks_sys.prefix).resolve()';
        'if _nks_actual_root != _nks_expected_root:';
        '    raise RuntimeError(f"Python prefix mismatch: expected {_nks_expected_root}, got {_nks_actual_root}. Restart MATLAB and check pyenv Home/Library.")';
        'if _nks_os.name == ''nt'':';
        '    _nks_env_site = _nks_expected_root / ''Lib'' / ''site-packages''';
        'else:';
        '    _nks_env_site = _nks_expected_root / ''lib'' / f''python{_nks_sys.version_info.major}.{_nks_sys.version_info.minor}'' / ''site-packages''';
        'if not _nks_env_site.is_dir():';
        '    raise RuntimeError(f"Selected environment has no package directory: {_nks_env_site}")';
        '_nks_sys.path[:] = [str(_nks_env_site)] + [p for p in _nks_sys.path if p != str(_nks_env_site)]';
        '_nks_environment = dict(prefix=str(_nks_actual_root), site_packages=str(_nks_env_site), packages={})';
        'for _nks_name in (''PIL'', ''typing_extensions'', ''numpy'', ''scipy'', ''torch'', ''torchvision'', ''lpips''):';
        '    _nks_spec = _nks_find_spec(_nks_name)';
        '    if _nks_spec is None or not _nks_spec.origin:';
        '        raise RuntimeError(f"Missing dependency {_nks_name} in {_nks_expected_root}. Run pip install with dependencies, then pip check, using this environment.")';
        '    _nks_origin = _nks_Path(_nks_spec.origin).resolve()';
        '    if not _nks_origin.is_relative_to(_nks_expected_root):';
        '        raise RuntimeError(f"Wrong environment for {_nks_name}: {_nks_origin}. Expected packages under {_nks_expected_root}. Restart MATLAB to clear cached modules; do not reinstall the base environment.")';
        '    _nks_cached = _nks_sys.modules.get(_nks_name)';
        '    if _nks_cached is not None and getattr(_nks_cached, ''__file__'', None) and not _nks_Path(_nks_cached.__file__).resolve().is_relative_to(_nks_expected_root):';
        '        raise RuntimeError(f"Cached {_nks_name} belongs to another environment. Restart MATLAB before running this search.")';
        '    _nks_environment[''packages''][_nks_name] = str(_nks_origin)';
        'from PIL import Image as _nks_PILImage';
        '_nks_core_path = _nks_Path(_nks_PILImage.core.__file__).resolve()';
        'if not _nks_core_path.is_relative_to(_nks_expected_root):';
        '    raise RuntimeError(f"Pillow binary extension belongs to another environment: {_nks_core_path}. Restart MATLAB.")';
        '_nks_environment[''pillow_core''] = str(_nks_core_path)';
        '_nks_environment_json = _nks_json.dumps(_nks_environment)';
    };
    fprintf('Checking Python package paths before LPIPS initialization.\n');
    python_code = {
        'import sys as _nks_sys';
        'import os as _nks_os';
        'import json as _nks_json';
        'import hashlib as _nks_hashlib';
        'from pathlib import Path as _nks_Path';
        'from importlib.metadata import version as _nks_package_version';
        'import numpy as _nks_np';
        'import torch as _nks_torch';
        'import torchvision as _nks_torchvision';
        'import lpips as _nks_lpips';
        '';
        '_nks_signature = (''alex'', ''0.1'', ''cpu'', _nks_torch.__version__, _nks_torchvision.__version__, _nks_package_version(''lpips''))';
        'if globals().get(''_nks_loaded_signature'') != _nks_signature:';
        '    print(''Loading official LPIPS-AlexNet v0.1 on CPU. First run may download AlexNet weights.'', flush=True)';
        '    _nks_lpips_model = _nks_lpips.LPIPS(net=''alex'', version=''0.1'', lpips=True, pretrained=True, pnet_rand=False, pnet_tune=False, spatial=False, eval_mode=True, verbose=False)';
        '    _nks_lpips_model = _nks_lpips_model.to(''cpu'').eval()';
        '    _nks_lpips_model.requires_grad_(False)';
        '    _nks_calibration_path = _nks_Path(_nks_lpips.__file__).resolve().parent / ''weights'' / ''v0.1'' / ''alex.pth''';
        '    _nks_backbone_path = _nks_Path(_nks_torch.hub.get_dir()) / ''checkpoints'' / ''alexnet-owt-7be5be79.pth''';
        '    def _nks_file_sha256(path):';
        '        digest = _nks_hashlib.sha256()';
        '        with open(path, ''rb'') as stream:';
        '            for block in iter(lambda: stream.read(1024 * 1024), b''''):';
        '                digest.update(block)';
        '        return digest.hexdigest()';
        '    _nks_lpips_meta = dict(metric=''LPIPS'', backbone=''alex'', metric_version=''0.1'', calibrated=True, device=''cpu'', precision=''float32'', python_executable=_nks_sys.executable, python_version=_nks_sys.version, torch_version=_nks_torch.__version__, torchvision_version=_nks_torchvision.__version__, lpips_package_version=_nks_package_version(''lpips''), numpy_version=_nks_np.__version__, input_protocol=''uint8 RGB; full image; no resize/crop; NCHW float32 in [-1,1]; normalize=False'', calibration_path=str(_nks_calibration_path), calibration_sha256=_nks_file_sha256(_nks_calibration_path), backbone_path=str(_nks_backbone_path), backbone_sha256=_nks_file_sha256(_nks_backbone_path))';
        '    _nks_loaded_signature = _nks_signature';
        '';
        '# MATLAB passes A(:). Reconstruct using column-major order explicitly.';
        'def _nks_rgb_tensor(flat, height, width):';
        '    height, width = int(height), int(width)';
        '    a = _nks_np.asarray(flat, dtype=_nks_np.uint8).reshape(-1)';
        '    if a.size != height * width * 3:';
        '        raise ValueError(''MATLAB/Python image buffer size mismatch'')';
        '    if height < 32 or width < 32:';
        '        raise ValueError(''LPIPS-AlexNet requires at least 32x32 in this protocol; images are never silently resized'')';
        '    a = a.reshape((height, width, 3), order=''F'')';
        '    chw = _nks_np.ascontiguousarray(a.transpose(2, 0, 1), dtype=_nks_np.float32)';
        '    return _nks_torch.from_numpy(chw).unsqueeze(0) / 127.5 - 1.0';
        '';
        'def _nks_lpips_score(a_flat, b_flat, height, width):';
        '    a = _nks_rgb_tensor(a_flat, height, width)';
        '    b = _nks_rgb_tensor(b_flat, height, width)';
        '    with _nks_torch.inference_mode():';
        '        value = float(_nks_lpips_model(a, b, normalize=False).item())';
        '    if not _nks_np.isfinite(value):';
        '        raise ValueError(''Official LPIPS returned a nonfinite score'')';
        '    return value';
        '';
        '# The model remains in the persistent pyrun namespace, outside all image loops.';
        '_nks_meta_json = _nks_json.dumps(_nks_lpips_meta)';
    };
    try
        environment_json=pyrun(environment_code,"_nks_environment_json",expected_python_root=string(python_root));
        python_environment=jsondecode(char(environment_json));
        fprintf('Python prefix: %s\n',python_environment.prefix);
        fprintf('Pillow: %s\n',python_environment.packages.PIL);
        fprintf('Pillow core: %s\n',python_environment.pillow_core);
        fprintf('Initializing LPIPS; a first-time weight download may take several minutes.\n');
        meta_json=pyrun(python_code,"_nks_meta_json");
        meta=jsondecode(char(meta_json));
        meta.python_environment=python_environment;
        probe=reshape(uint8(mod(0:64*80*3-1,251)),64,80,3);
        distorted=probe;
        distorted(:,41:end,:)=255-distorted(:,41:end,:);
        check_code = {
        '_nks_probe_expected = (_nks_np.arange(64 * 80 * 3, dtype=_nks_np.int64) % 251).astype(_nks_np.uint8).reshape((64, 80, 3), order=''F'')';
        '_nks_expected_tensor = _nks_torch.from_numpy(_nks_np.ascontiguousarray(_nks_probe_expected.transpose(2, 0, 1), dtype=_nks_np.float32)).unsqueeze(0) / 127.5 - 1.0';
        '_nks_actual_tensor = _nks_rgb_tensor(probe_flat, 64, 80)';
        '_nks_layout_error = float((_nks_actual_tensor - _nks_expected_tensor).abs().max().item())';
        'assert _nks_layout_error == 0.0, ''MATLAB/Python channel or memory-order conversion failed''';
        '_nks_identity = _nks_lpips_score(probe_flat, probe_flat, 64, 80)';
        '_nks_distorted = _nks_lpips_score(probe_flat, distorted_flat, 64, 80)';
        '_nks_expected_distorted = _nks_probe_expected.copy()';
        '_nks_expected_distorted[:, 40:, :] = 255 - _nks_expected_distorted[:, 40:, :]';
        '_nks_expected_dist_tensor = _nks_torch.from_numpy(_nks_np.ascontiguousarray(_nks_expected_distorted.transpose(2, 0, 1), dtype=_nks_np.float32)).unsqueeze(0) / 127.5 - 1.0';
        'with _nks_torch.inference_mode():';
        '    _nks_direct = float(_nks_lpips_model(_nks_expected_tensor, _nks_expected_dist_tensor, normalize=False).item())';
        'assert abs(_nks_identity) < 1e-7, ''LPIPS identity self-check failed''';
        'assert _nks_distorted > 0.0 and _nks_np.isfinite(_nks_distorted), ''LPIPS distortion self-check failed''';
        'assert abs(_nks_distorted - _nks_direct) < 1e-7, ''LPIPS bridge differs from direct official inference''';
        '_nks_selfcheck_json = _nks_json.dumps(dict(identity=_nks_identity, distorted=_nks_distorted, direct=_nks_direct, layout_max_error=_nks_layout_error, passed=True))';
        };
        check_json=pyrun(check_code,"_nks_selfcheck_json",probe_flat=probe(:),distorted_flat=distorted(:));
        meta.bridge_selfcheck=jsondecode(char(check_json));
    catch ME
        error('NKS:LPIPSSetup',['LPIPS setup failed before smoothing. Selected environment: %s\n' ...
            'If a package path points to anaconda3/Lib instead of envs/lcgr_lpips, restart MATLAB first.\n' ...
            'For missing dependencies, use the selected python.exe to run pip install with dependencies and pip check.\n' ...
            'No random weights or substitute score were used. Original error:\n%s'],python_root,ME.message);
    end
    fprintf('LPIPS package %s | torch %s | torchvision %s\n', ...
        meta.lpips_package_version,meta.torch_version,meta.torchvision_version);
    fprintf('AlexNet checkpoint: %s\n',meta.backbone_path);
    fprintf('LPIPS calibration: %s\n',meta.calibration_path);
    fprintf('LPIPS bridge self-check passed: identity %.3g, distorted %.6g.\n', ...
        meta.bridge_selfcheck.identity,meta.bridge_selfcheck.distorted);
end
function score = local_lpips_score(S,GT)
    if size(S,3)==1, S=repmat(S,[1 1 3]); end
    if size(GT,3)==1, GT=repmat(GT,[1 1 3]); end
    if ~isa(S,'uint8') || ~isa(GT,'uint8') || ~isequal(size(S),size(GT)) || size(S,3)~=3
        error('NKS:LPIPSInput','LPIPS expects same-sized uint8 RGB images.');
    end
    value=pyrun("_nks_score_value = _nks_lpips_score(a_flat,b_flat,height,width)", ...
        "_nks_score_value",a_flat=S(:),b_flat=GT(:),height=double(size(S,1)),width=double(size(S,2)));
    score=double(value);
    if ~isscalar(score) || ~isreal(score) || ~isfinite(score)
        error('NKS:LPIPSScore','LPIPS returned an invalid score.');
    end
end
function Q = nks_MDSI(Ref,Dist,combMethod)
% MDSI，按照 Nafchi 等人的默认 sum 模式实现。
% 论文：H. Ziaei Nafchi, A. Shahkolaei, R. Hedjam, M. Cheriet,
% Mean Deviation Similarity Index: Efficient and Reliable Full-Reference
% Image Quality Evaluator, IEEE Access, 2016. DOI: 10.1109/ACCESS.2016.2604042.
% https://arxiv.org/abs/1608.07433
% https://www.mathworks.com/matlabcentral/fileexchange/59809
% 公式(1)--(5)、(7)、(9)、(13)，参数见 III-F，下采样见 III-H。
% 此处为公式实现，不是新提出的评价指标。
% 输入为 double RGB [0,255]，Ref 必须是 GT。保留零填充 conv2('same')。
% GCS 可能为负，MATLAB 的 .^0.25 使用复数主值，再通过 abs 汇聚。
% 不要加 max(GCS,0)，也不要用 nthroot/signed root/real 代替。
    if nargin<3, combMethod='sum'; end
    if ~strcmp(combMethod,'sum'), error('Only the standard MDSI sum mode is used here.'); end
    if size(Ref,3)==1, Ref=repmat(Ref,[1 1 3]); end
    if size(Dist,3)==1, Dist=repmat(Dist,[1 1 3]); end
    Ref=double(Ref); Dist=double(Dist);
    [rows,cols,~]=size(Ref);
    F=max(1,round(min(rows,cols)/256));
    aveKernel=fspecial('average',F);
    smallRef=zeros(numel(1:F:rows),numel(1:F:cols),3);
    smallDist=smallRef;
    for ch=1:3
        ar=conv2(Ref(:,:,ch),aveKernel,'same');
        ad=conv2(Dist(:,:,ch),aveKernel,'same');
        smallRef(:,:,ch)=ar(1:F:rows,1:F:cols);
        smallDist(:,:,ch)=ad(1:F:rows,1:F:cols);
    end
    R1=smallRef(:,:,1); G1=smallRef(:,:,2); B1=smallRef(:,:,3);
    R2=smallDist(:,:,1); G2=smallDist(:,:,2); B2=smallDist(:,:,3);
    L1=0.2989*R1+0.5870*G1+0.1140*B1;
    L2=0.2989*R2+0.5870*G2+0.1140*B2;
    H1=0.30*R1+0.04*G1-0.35*B1;
    H2=0.30*R2+0.04*G2-0.35*B2;
    M1=0.34*R1-0.60*G1+0.17*B1;
    M2=0.34*R2-0.60*G2+0.17*B2;
    LF=(L1+L2)/2;
    dx=[1 0 -1; 1 0 -1; 1 0 -1]/3;
    dy=dx';
    g1=sqrt(conv2(L1,dx,'same').^2+conv2(L1,dy,'same').^2);
    g2=sqrt(conv2(L2,dx,'same').^2+conv2(L2,dy,'same').^2);
    gf=sqrt(conv2(LF,dx,'same').^2+conv2(LF,dy,'same').^2);
    C1=140; C2=55; C3=550; alpha=0.6;
    GS=(2*g1.*g2+C1)./(g1.^2+g2.^2+C1);
    GS_RF=(2*g1.*gf+C2)./(g1.^2+gf.^2+C2);
    GS_DF=(2*g2.*gf+C2)./(g2.^2+gf.^2+C2);
    GS_hat=GS+GS_DF-GS_RF;
    CS=(2*(H1.*H2+M1.*M2)+C3)./(H1.^2+H2.^2+M1.^2+M2.^2+C3);
    GCS=alpha*GS_hat+(1-alpha)*CS;
    rootMap=GCS(:).^0.25;
    Q=mean(abs(rootMap-mean(rootMap)))^0.25;
end

% 下载来源：https://web.comp.polyu.edu.hk/cslzhang/IQA/FSIM/Files/FeatureSIM.m
% 返回第一项 FSIM，不把第二项 FSIMc 混作 FSIM。
function [FSIM, FSIMc] = nks_FeatureSIM(imageRef, imageDis)
% Copyright(c) 2010 Lin ZHANG, Lei Zhang, Xuanqin Mou and David Zhang
% All Rights Reserved.
%
% ----------------------------------------------------------------------
% Permission to use, copy, or modify this software and its documentation
% for educational and research purposes only and without fee is here
% granted, provided that this copyright notice and the original authors'
% names appear on all copies and supporting documentation. This program
% shall not be used, rewritten, or adapted as the basis of a commercial
% software or hardware product without first obtaining permission of the
% authors. The authors make no representations about the suitability of
% this software for any purpose. It is provided "as is" without express
% or implied warranty.
%----------------------------------------------------------------------
%
% This is an implementation of the algorithm for calculating the
% Feature SIMilarity (FSIM) index between two images.
%
% Please refer to the following paper
%
% Lin Zhang, Lei Zhang, Xuanqin Mou, and David Zhang,"FSIM: a feature similarity
% index for image qualtiy assessment", IEEE Transactions on Image Processing, vol. 20, no. 8, pp. 2378-2386, 2011.
% 
%----------------------------------------------------------------------
%
%Input : (1) imageRef: the first image being compared
%        (2) imageDis: the second image being compared
%
%Output: (1) FSIM: is the similarty score calculated using FSIM algorithm. FSIM
%	     only considers the luminance component of images. For colorful images, 
%            they will be converted to the grayscale at first.
%        (2) FSIMc: is the similarity score calculated using FSIMc algorithm. FSIMc
%            considers both the grayscale and the color information.
%Note: For grayscale images, the returned FSIM and FSIMc are the same.
%        
%-----------------------------------------------------------------------
%
%Usage:
%Given 2 test images img1 and img2. For gray-scale images, their dynamic range should be 0-255.
%For colorful images, the dynamic range of each color channel should be 0-255.
%
%[FSIM, FSIMc] = nks_FeatureSIM(img1, img2);
%-----------------------------------------------------------------------
[rows, cols] = size(imageRef(:,:,1));
I1 = ones(rows, cols);
I2 = ones(rows, cols);
Q1 = ones(rows, cols);
Q2 = ones(rows, cols);
if ndims(imageRef) == 3 %images are colorful
    Y1 = 0.299 * double(imageRef(:,:,1)) + 0.587 * double(imageRef(:,:,2)) + 0.114 * double(imageRef(:,:,3));
    Y2 = 0.299 * double(imageDis(:,:,1)) + 0.587 * double(imageDis(:,:,2)) + 0.114 * double(imageDis(:,:,3));
    I1 = 0.596 * double(imageRef(:,:,1)) - 0.274 * double(imageRef(:,:,2)) - 0.322 * double(imageRef(:,:,3));
    I2 = 0.596 * double(imageDis(:,:,1)) - 0.274 * double(imageDis(:,:,2)) - 0.322 * double(imageDis(:,:,3));
    Q1 = 0.211 * double(imageRef(:,:,1)) - 0.523 * double(imageRef(:,:,2)) + 0.312 * double(imageRef(:,:,3));
    Q2 = 0.211 * double(imageDis(:,:,1)) - 0.523 * double(imageDis(:,:,2)) + 0.312 * double(imageDis(:,:,3));
else %images are grayscale
    Y1 = imageRef;
    Y2 = imageDis;
end
Y1 = double(Y1);
Y2 = double(Y2);
minDimension = min(rows,cols);
F = max(1,round(minDimension / 256));
aveKernel = fspecial('average',F);
aveI1 = conv2(I1, aveKernel,'same');
aveI2 = conv2(I2, aveKernel,'same');
I1 = aveI1(1:F:rows,1:F:cols);
I2 = aveI2(1:F:rows,1:F:cols);
aveQ1 = conv2(Q1, aveKernel,'same');
aveQ2 = conv2(Q2, aveKernel,'same');
Q1 = aveQ1(1:F:rows,1:F:cols);
Q2 = aveQ2(1:F:rows,1:F:cols);
aveY1 = conv2(Y1, aveKernel,'same');
aveY2 = conv2(Y2, aveKernel,'same');
Y1 = aveY1(1:F:rows,1:F:cols);
Y2 = aveY2(1:F:rows,1:F:cols);
PC1 = nks_phasecong2(Y1);
PC2 = nks_phasecong2(Y2);
dx = [3 0 -3; 10 0 -10;  3  0 -3]/16;
dy = [3 10 3; 0  0   0; -3 -10 -3]/16;
IxY1 = conv2(Y1, dx, 'same');     
IyY1 = conv2(Y1, dy, 'same');    
gradientMap1 = sqrt(IxY1.^2 + IyY1.^2);
IxY2 = conv2(Y2, dx, 'same');     
IyY2 = conv2(Y2, dy, 'same');    
gradientMap2 = sqrt(IxY2.^2 + IyY2.^2);
T1 = 0.85;  %fixed
T2 = 160; %fixed
PCSimMatrix = (2 * PC1 .* PC2 + T1) ./ (PC1.^2 + PC2.^2 + T1);
gradientSimMatrix = (2*gradientMap1.*gradientMap2 + T2) ./(gradientMap1.^2 + gradientMap2.^2 + T2);
PCm = max(PC1, PC2);
SimMatrix = gradientSimMatrix .* PCSimMatrix .* PCm;
FSIM = sum(sum(SimMatrix)) / sum(sum(PCm));
T3 = 200;
T4 = 200;
ISimMatrix = (2 * I1 .* I2 + T3) ./ (I1.^2 + I2.^2 + T3);
QSimMatrix = (2 * Q1 .* Q2 + T4) ./ (Q1.^2 + Q2.^2 + T4);
lambda = 0.03;
SimMatrixC = gradientSimMatrix .* PCSimMatrix .* real((ISimMatrix .* QSimMatrix) .^ lambda) .* PCm;
FSIMc = sum(sum(SimMatrixC)) / sum(sum(PCm));
return;
end
function [ResultPC]=nks_phasecong2(im)
% Copyright (c) 1996-2009 Peter Kovesi
% School of Computer Science & Software Engineering
% The University of Western Australia
% http://www.csse.uwa.edu.au/
% 
% Permission is hereby  granted, free of charge, to any  person obtaining a copy
% of this software and associated  documentation files (the "Software"), to deal
% in the Software without restriction, subject to the following conditions:
% 
% The above copyright notice and this permission notice shall be included in all
% copies or substantial portions of the Software.
% 
% The software is provided "as is", without warranty of any kind.
% References:
%
%     Peter Kovesi, "Image Features From Phase Congruency". Videre: A
%     Journal of Computer Vision Research. MIT Press. Volume 1, Number 3,
%     Summer 1999 http://mitpress.mit.edu/e-journals/Videre/001/v13.html
nscale          = 4;     % Number of wavelet scales.    
norient         = 4;     % Number of filter orientations.
minWaveLength   = 6;     % Wavelength of smallest scale filter.    
mult            = 2;   % Scaling factor between successive filters.    
sigmaOnf        = 0.55;  % Ratio of the standard deviation of the
dThetaOnSigma   = 1.2;   % Ratio of angular interval between filter orientations    
k               = 2.0;   % No of standard deviations of the noise
epsilon         = .0001;                % Used to prevent division by zero.
thetaSigma = pi/norient/dThetaOnSigma;  % Calculate the standard deviation of the
[rows,cols] = size(im);
imagefft = fft2(im);              % Fourier transform of image
zero = zeros(rows,cols);
EO = cell(nscale, norient);       % Array of convolution results.                                 
estMeanE2n = [];
ifftFilterArray = cell(1,nscale); % Array of inverse FFTs of filters
if mod(cols,2)
    xrange = [-(cols-1)/2:(cols-1)/2]/(cols-1);
else
    xrange = [-cols/2:(cols/2-1)]/cols;	
end
if mod(rows,2)
    yrange = [-(rows-1)/2:(rows-1)/2]/(rows-1);
else
    yrange = [-rows/2:(rows/2-1)]/rows;	
end
[x,y] = meshgrid(xrange, yrange);
radius = sqrt(x.^2 + y.^2);       % Matrix values contain *normalised* radius from centre.
theta = atan2(-y,x);              % Matrix values contain polar angle.
radius = ifftshift(radius);       % Quadrant shift radius and theta so that filters
theta  = ifftshift(theta);        % are constructed with 0 frequency at the corners.
radius(1,1) = 1;                  % Get rid of the 0 radius value at the 0
sintheta = sin(theta);
costheta = cos(theta);
clear x; clear y; clear theta;    % save a little memory
lp = nks_lowpassfilter([rows,cols],.45,15);   % Radius .45, 'sharpness' 15
logGabor = cell(1,nscale);
for s = 1:nscale
    wavelength = minWaveLength*mult^(s-1);
    fo = 1.0/wavelength;                  % Centre frequency of filter.
    logGabor{s} = exp((-(log(radius/fo)).^2) / (2 * log(sigmaOnf)^2));  
    logGabor{s} = logGabor{s}.*lp;        % Apply low-pass filter
    logGabor{s}(1,1) = 0;                 % Set the value at the 0 frequency point of the filter
end
spread = cell(1,norient);
for o = 1:norient
  angl = (o-1)*pi/norient;           % Filter angle.
  ds = sintheta * cos(angl) - costheta * sin(angl);    % Difference in sine.
  dc = costheta * cos(angl) + sintheta * sin(angl);    % Difference in cosine.
  dtheta = abs(atan2(ds,dc));                          % Absolute angular distance.
  spread{o} = exp((-dtheta.^2) / (2 * thetaSigma^2));  % Calculate the
end
EnergyAll(rows,cols) = 0;
AnAll(rows,cols) = 0;
for o = 1:norient                    % For each orientation.
  sumE_ThisOrient   = zero;          % Initialize accumulator matrices.
  sumO_ThisOrient   = zero;       
  sumAn_ThisOrient  = zero;      
  Energy            = zero;      
  for s = 1:nscale,                  % For each scale.
    filter = logGabor{s} .* spread{o};   % Multiply radial and angular
    ifftFilt = real(ifft2(filter))*sqrt(rows*cols);  % Note rescaling to match power
    ifftFilterArray{s} = ifftFilt;                   % record ifft2 of filter
    EO{s,o} = ifft2(imagefft .* filter);      
    An = abs(EO{s,o});                         % Amplitude of even & odd filter response.
    sumAn_ThisOrient = sumAn_ThisOrient + An;  % Sum of amplitude responses.
    sumE_ThisOrient = sumE_ThisOrient + real(EO{s,o}); % Sum of even filter convolution results.
    sumO_ThisOrient = sumO_ThisOrient + imag(EO{s,o}); % Sum of odd filter convolution results.
    if s==1                                 % Record mean squared filter value at smallest
      EM_n = sum(sum(filter.^2));           % scale. This is used for noise estimation.
      maxAn = An;                           % Record the maximum An over all scales.
    else
      maxAn = max(maxAn, An);
    end
  end                                       % ... and process the next scale
  XEnergy = sqrt(sumE_ThisOrient.^2 + sumO_ThisOrient.^2) + epsilon;   
  MeanE = sumE_ThisOrient ./ XEnergy; 
  MeanO = sumO_ThisOrient ./ XEnergy; 
  for s = 1:nscale,       
      E = real(EO{s,o}); O = imag(EO{s,o});    % Extract even and odd
      Energy = Energy + E.*MeanE + O.*MeanO - abs(E.*MeanO - O.*MeanE);
  end
  medianE2n = median(reshape(abs(EO{1,o}).^2,1,rows*cols));
  meanE2n = -medianE2n/log(0.5);
  estMeanE2n(o) = meanE2n;
  noisePower = meanE2n/EM_n;                       % Estimate of noise power.
  EstSumAn2 = zero;
  for s = 1:nscale
    EstSumAn2 = EstSumAn2 + ifftFilterArray{s}.^2;
  end
  EstSumAiAj = zero;
  for si = 1:(nscale-1)
    for sj = (si+1):nscale
      EstSumAiAj = EstSumAiAj + ifftFilterArray{si}.*ifftFilterArray{sj};
    end
  end
  sumEstSumAn2 = sum(sum(EstSumAn2));
  sumEstSumAiAj = sum(sum(EstSumAiAj));
  EstNoiseEnergy2 = 2*noisePower*sumEstSumAn2 + 4*noisePower*sumEstSumAiAj;
  tau = sqrt(EstNoiseEnergy2/2);                     % Rayleigh parameter
  EstNoiseEnergy = tau*sqrt(pi/2);                   % Expected value of noise energy
  EstNoiseEnergySigma = sqrt( (2-pi/2)*tau^2 );
  T =  EstNoiseEnergy + k*EstNoiseEnergySigma;       % Noise threshold
  T = T/1.7;        % Empirical rescaling of the estimated noise effect to 
  Energy = max(Energy - T, zero);          % Apply noise threshold
  EnergyAll = EnergyAll + Energy;
  AnAll = AnAll + sumAn_ThisOrient;
end  % For each orientation
ResultPC = EnergyAll ./ AnAll;
return;
end
% Copyright (c) 1999 Peter Kovesi
% School of Computer Science & Software Engineering
% The University of Western Australia
% http://www.csse.uwa.edu.au/
% 
% Permission is hereby granted, free of charge, to any person obtaining a copy
% of this software and associated documentation files (the "Software"), to deal
% in the Software without restriction, subject to the following conditions:
% 
% The above copyright notice and this permission notice shall be included in 
% all copies or substantial portions of the Software.
%
% The Software is provided "as is", without warranty of any kind.
% October 1999
% August  2005 - Fixed up frequency ranges for odd and even sized filters
%                (previous code was a bit approximate)
function f = nks_lowpassfilter(sze, cutoff, n)
    if cutoff < 0 || cutoff > 0.5
	error('cutoff frequency must be between 0 and 0.5');
    end
    if rem(n,1) ~= 0 || n < 1
	error('n must be an integer >= 1');
    end
    if length(sze) == 1
	rows = sze; cols = sze;
    else
	rows = sze(1); cols = sze(2);
    end
    if mod(cols,2)
	xrange = [-(cols-1)/2:(cols-1)/2]/(cols-1);
    else
	xrange = [-cols/2:(cols/2-1)]/cols;	
    end
    if mod(rows,2)
	yrange = [-(rows-1)/2:(rows-1)/2]/(rows-1);
    else
	yrange = [-rows/2:(rows/2-1)]/rows;	
    end
    [x,y] = meshgrid(xrange, yrange);
    radius = sqrt(x.^2 + y.^2);        % A matrix with every pixel = radius relative to centre.
    f = ifftshift( 1 ./ (1.0 + (radius ./ cutoff).^(2*n)) );   % The filter
    return;
end
