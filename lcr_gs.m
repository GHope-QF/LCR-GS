function [S, info] = lcr_gs(image, param)
% LCR_GS  Structure-preserving image smoothing with LCR-GS.
%   S = lcr_gs(I) uses the parameters reported in the paper.
%   [S, info] = lcr_gs(I, struct('lambda', 0.03)) overrides a parameter.
%   I is a grayscale or RGB image (uint8, uint16, or floating point in [0,1]).
%   S has the same size and class as I. info reports the stopping status.
%   Defaults: lambda=0.03, beta_ratio=2, sigma_p=0.10, sigma_s=0.30.
%   Requires MATLAB and Image Processing Toolbox.

    %% Input and parameters
    if nargin < 2
        param = struct();
    end
    if ~isstruct(param) || ~isscalar(param)
        error('param must be a struct.');
    end
    if isempty(image)
        S = image;
        info = struct('status', 'empty', 'converged', true);
        return
    end
    if ~(isnumeric(image) || islogical(image)) || ~isreal(image) || ndims(image) > 3
        error('Expected a real grayscale/RGB numeric image.');
    end
    known = {'lambda', 'beta_ratio', 'sigma_p', 'sigma_s', 'init_tau', 'rho', 'max_outer', ...
             'admm_budget', 'admm_maxit', 'admm_minit', 'admm_tol', 'admm_abs_tol', ...
             'tol_E', 'tol_u', 'tol_m', 'stop_patience', 'a', 'window', ...
             'epsilon_p', 'contrast_eps', 'coherence_power', 'density_power', 'prior_floor'};
    extra = setdiff(fieldnames(param), known);
    if ~isempty(extra)
        error('Unsupported parameter: %s.', extra{1});
    end
    f = double(image);
    if any(~isfinite(f(:))) || any(f(:) < 0)
        error('Input must be finite and nonnegative.');
    end
    if isinteger(image)
        input_scale = double(intmax(class(image)));
    elseif max(f(:)) > 1.5
        input_scale = 255;
    else
        input_scale = 1;
    end
    f = f / input_scale;
    if any(f(:) > 1 + 1e-12)
        error('Expected [0,1] floating or standard integer/0--255 input.');
    end
    P.lambda = get_param(param, 'lambda', .03);
    ratio = get_param(param, 'beta_ratio', 2.0);
    P.beta = ratio * P.lambda;
    P.sigma_p = get_param(param, 'sigma_p', 0.10);
    P.sigma_s = get_param(param, 'sigma_s', 0.30);
    P.eta = 1;
    P.a = get_param(param, 'a', 0.5);
    P.epsilon_p = get_param(param, 'epsilon_p', 1e-4);
    P.contrast_eps = get_param(param, 'contrast_eps', 0.08);
    P.coherence_power = get_param(param, 'coherence_power', 0.85);
    P.density_power = get_param(param, 'density_power', 1.25);
    P.prior_floor = get_param(param, 'prior_floor', 0.015);
    window = get_param(param, 'window', 5);
    init_tau = get_param(param, 'init_tau', 2);
    rho = get_param(param, 'rho', 20);
    max_outer = get_param(param, 'max_outer', 20);
    budget = get_param(param, 'admm_budget', 5);
    inner_cap = get_param(param, 'admm_maxit', 120);
    inner_min = get_param(param, 'admm_minit', 2);
    reltol = get_param(param, 'admm_tol', 6e-3);
    abstol = get_param(param, 'admm_abs_tol', 1e-6);
    tol_E = get_param(param, 'tol_E', 2e-4);
    tol_u = get_param(param, 'tol_u', 8e-4);
    tol_m = get_param(param, 'tol_m', 5e-3);
    patience = get_param(param, 'stop_patience', 2);
    scalars = {P.lambda, ratio, P.sigma_p, P.sigma_s, rho, reltol, abstol, tol_E, tol_u, tol_m};
    scalar_names = {'lambda', 'beta_ratio', 'sigma_p', 'sigma_s', 'rho', 'admm_tol', 'admm_abs_tol', 'tol_E', 'tol_u', 'tol_m'};
    for j = 1:numel(scalars)
        check_scalar(scalars{j}, scalar_names{j}, 0, true);
    end
    check_scalar(init_tau, 'init_tau', 0, false);
    check_integer(max_outer, 'max_outer');
    check_integer(budget, 'admm_budget');
    check_integer(inner_cap, 'admm_maxit');
    check_integer(inner_min, 'admm_minit');
    check_integer(patience, 'stop_patience');
    if inner_min > budget || budget > inner_cap
        error('Require admm_minit <= admm_budget <= admm_maxit.');
    end
    for name = {'a', 'epsilon_p', 'contrast_eps', 'coherence_power', 'density_power'}
        check_scalar(P.(name{1}), name{1}, 0, true);
    end
    check_scalar(P.prior_floor, 'prior_floor', 0, true);
    if P.prior_floor >= 0.5
        error('prior_floor must lie strictly between 0 and 0.5.');
    end
    check_integer(window, 'window');
    if mod(window, 2) ~= 1
        error('window must be an odd positive integer.');
    end
    %% Structural prior and initialization
    transform = make_dct_plan(size(f));
    op = build_operators(size(f), window);
    [gfx, gfy] = op.grad(f);
    P.c_x = op.K(gfx);
    P.c_y = op.K(gfy);
    P.pi = build_structure_prior(f, P);
    log_pi = log(P.pi);
    log_one_minus_pi = log1p(-P.pi);
    inv_denom = 1 ./ (1 + rho * op.eig);
    u = f;
    d_x = gfx;
    d_y = gfy;
    z_x = zeros(size(f));
    z_y = z_x;
    cache = struct('gx', gfx, 'gy', gfy, 'r', op.norm(gfx, gfy), ...
                   'kx', P.c_x, 'ky', P.c_y, 'rp', zeros(size(P.pi)));
    abs_primal = sqrt(op.n_d) * abstol;
    abs_dual = sqrt(op.n_u) * abstol;
    if init_tau > 0
        start_denom = 1 + init_tau * op.eig;
        u = dct_inverse(bsxfun(@rdivide, dct_forward(f, transform), start_denom), transform);
        [d_x, d_y] = op.grad(u);
        cache.gx = d_x;
        cache.gy = d_y;
        cache.r = op.norm(d_x, d_y);
        cache.kx = op.K(d_x);
        cache.ky = op.K(d_y);
        cache.rp = op.norm(cache.kx - P.c_x, cache.ky - P.c_y);
    end
    [E_old, m] = total_energy(u, f, P, cache, log_pi, log_one_minus_pi);
    % z starts at zero. Keep rho*D'*d; do not recompute D'*(d-z) each step.
    d_adjoint = rho * op.adjoint(d_x, d_y);
    rhs_cached = f + d_adjoint;
    stable_count = 0;
    count = 0;
    converged = false;
    status = 'max_outer';
    %% Outer MM iterations and inner ADMM iterations
    for k = 1:max_outer
        u_old = u;
        m_old = m;
        gx0 = cache.gx;
        gy0 = cache.gy;
        r0 = cache.r;
        if P.a == 0.5
            % Special case for the default TL1 shape parameter.
            weight = (3 * P.lambda * P.sigma_s) * (1 - m) ./ (P.sigma_s + 2 * r0).^2;
        else
            weight = (P.lambda * P.a * (P.a + 1) * P.sigma_s) * (1 - m) ...
                ./ (P.a * P.sigma_s + r0).^2;
        end
        reg0 = sum(weight(:) .* r0(:));
        % Quadratic majorizer of the preservation term.
        kx0 = cache.kx;
        ky0 = cache.ky;
        rp = cache.rp;
        t = (rp / P.sigma_p).^2 + P.epsilon_p;
        if P.a == 0.5
            b = (3 * P.lambda * P.eta / P.sigma_p^2) * m .* t.^(-0.5) ./ (1 + 2 * sqrt(t)).^2;
        else
            b = (P.lambda * P.eta * P.a * (P.a + 1) / P.sigma_p^2) ...
                * m .* t.^(-0.5) ./ (P.a + sqrt(t)).^2;
        end
        ell = max(op.Kt(b), 0); % nonnegativity, roundoff only
        grad_x = op.Kt(bsxfun(@times, b, kx0 - P.c_x));
        grad_y = op.Kt(bsxfun(@times, b, ky0 - P.c_y));
        tx = bsxfun(@times, ell, gx0) - grad_x;
        ty = bsxfun(@times, ell, gy0) - grad_y;
        old_residual = u_old - f;
        Q0 = 0.5 * sum(old_residual(:).^2) + reg0 + 0.5 * sum(b(:) .* rp(:).^2);
        prox_denom = rho + ell;
        roundoff = 128 * eps * max(1, abs(Q0));
        accepted = false;
        inner_converged = false;
        % ADMM: DCT image update, joint shrinkage and dual update.
        for j = 1:inner_cap
            u = dct_inverse(bsxfun(@times, dct_forward(rhs_cached, transform), inv_denom), transform);
            [gx, gy] = op.grad(u);
            vx = rho * (gx + z_x) + tx;
            vy = rho * (gy + z_y) + ty;
            rv = op.norm(vx, vy);
            % Exactly the same formula for rv>0; at rv=0 the output is zero.
            zero_norm = (rv == 0);
            safe_rv = rv;
            safe_rv(zero_norm) = 1;
            scale = max(1 - weight ./ safe_rv, 0) ./ prox_denom;
            scale(zero_norm) = 0;
            d_x = bsxfun(@times, vx, scale);
            d_y = bsxfun(@times, vy, scale);
            primal_x = gx - d_x;
            primal_y = gy - d_y;
            z_x = z_x + primal_x;
            z_y = z_y + primal_y;
            d_adjoint_old = d_adjoint;
            d_adjoint = rho * op.adjoint(d_x, d_y);
            dual_field = d_adjoint - d_adjoint_old;
            rhs_cached = u + d_adjoint + dual_field;
            if j < inner_min
                continue
            end
            if j < budget
                inner_converged = ...
                    residual_test(gx, gy, d_x, d_y, primal_x, primal_y, dual_field, u, f, ...
                                  abs_primal, abs_dual, reltol);
                if ~inner_converged
                    continue
                end
            end
            du = u - u_old;
            du2 = sum(du(:).^2);
            dgx = gx - gx0;
            dgy = gy - gy0;
            rn = op.norm(gx, gy);
            reg_delta = sum(weight(:) .* (rn(:) - r0(:)));
            delta_grad2 = sum(dgx.^2 + dgy.^2, 3);
            q_delta = sum(old_residual(:) .* du(:)) + 0.5 * du2 + reg_delta ...
                + sum(grad_x(:) .* dgx(:) + grad_y(:) .* dgy(:)) ...
                + 0.5 * sum(ell(:) .* delta_grad2(:));
            % Accept only when the current surrogate decreases sufficiently.
            certificate = q_delta <= -0.25 * du2 + roundoff;
            if certificate && j >= budget
                inner_converged = ...
                    residual_test(gx, gy, d_x, d_y, primal_x, primal_y, dual_field, u, f, ...
                                  abs_primal, abs_dual, reltol);
            end
            if certificate
                accepted = true;
                break
            end
        end
        if ~accepted
            u = u_old;
            m = m_old;
            status = 'inner_certificate_failed';
            break
        end
        cache.gx = gx;
        cache.gy = gy;
        cache.r = rn;
        cache.kx = op.K(gx);
        cache.ky = op.K(gy);
        cache.rp = op.norm(cache.kx - P.c_x, cache.ky - P.c_y);
        [E_new, m] = total_energy(u, f, P, cache, log_pi, log_one_minus_pi);
        rel_E = abs(E_new - E_old) / (abs(E_old) + 1e-12);
        rel_u = norm(du(:)) / (norm(u_old(:)) + 1e-12);
        rel_m = norm(m(:) - m_old(:)) / (norm(m_old(:)) + 1e-12);
        count = count + 1;
        if rel_E < tol_E && rel_u < tol_u && rel_m < tol_m && inner_converged
            stable_count = stable_count + 1;
        else
            stable_count = 0;
        end
        E_old = E_new;
        if stable_count >= patience
            converged = true;
            status = 'tolerances_met';
            break
        end
    end
    %% Restore the input class and range
    Sout = min(max(u, 0), 1) * input_scale;
    if isinteger(image)
        S = cast(round(Sout), class(image));
    else
        S = cast(Sout, class(image));
    end
    info = struct('status', status, 'converged', converged, 'iterations', count);
end

function v = get_param(s, name, default)
    if isfield(s, name)
        v = s.(name);
    else
        v = default;
    end
end

function check_scalar(x, name, lower, strict)
    if ~isnumeric(x) || ~isreal(x) || ~isscalar(x) || ~isfinite(x) || ...
            (strict && x <= lower) || (~strict && x < lower)
        error('Invalid scalar parameter: %s.', name);
    end
end

function check_integer(x, name)
    check_scalar(x, name, 0, true);
    if x ~= round(x)
        error('%s must be an integer.', name);
    end
end

function ok = residual_test( ...
                            gx, gy, dx, dy, primal_x, primal_y, dual_field, u, f, abs_primal, abs_dual, reltol)
    primal = hypot(norm(primal_x(:)), norm(primal_y(:)));
    dual = norm(dual_field(:));
    multiplier_field = f - u - dual_field;
    eps_primal = abs_primal + reltol * max( ...
                                           hypot(norm(gx(:)), norm(gy(:))), hypot(norm(dx(:)), norm(dy(:))));
    eps_dual = abs_dual + reltol * norm(multiplier_field(:));
    ok = primal <= eps_primal && dual <= eps_dual;
end

function [E, m] = total_energy(u, f, model, cache, log_pi, log_one_minus_pi)
    ps = robust_phi(cache.r, model.sigma_s, 0, model.a);
    pp = robust_phi(cache.rp, model.sigma_p, model.epsilon_p, model.a);
    logits = log_pi - log_one_minus_pi ...
        + (model.lambda / model.beta) * (ps - model.eta * pp);
    m = stable_sigmoid(logits);

    % Stable reduced energy after minimizing the latent variable.
    A = model.lambda * ps;
    B = (model.lambda * model.eta) * pp;
    x = log_one_minus_pi - A / model.beta;
    y = log_pi - B / model.beta;
    local_energy = -model.beta * (max(x, y) + log1p(exp(-abs(x - y))));
    same_cost = (A == B);
    local_energy(same_cost) = A(same_cost);
    E = 0.5 * sum((u(:) - f(:)).^2) + sum(local_energy(:));
end

function p = robust_phi(r, sigma, epsilon, a)
    % phi_a(t)=(a+1)t/(a+t); preservation subtracts phi_a(sqrt(epsilon)).
    if a ~= 0.5
        t = sqrt((r / sigma).^2 + epsilon);
        t0 = sqrt(epsilon);
        p = (a + 1) * (t ./ (a + t) - t0 / (a + t0));
        return
    end
    if epsilon == 0
        p = 3 * r ./ (sigma + 2 * r);
    else
        t = sqrt((r / sigma).^2 + epsilon);
        t0 = sqrt(epsilon);
        p = 3 * (t ./ (1 + 2 * t) - t0 / (1 + 2 * t0));
    end
end

function m = stable_sigmoid(x)
    m = zeros(size(x));
    idx = x >= 0;
    m(idx) = 1 ./ (1 + exp(-x(idx)));
    t = exp(x(~idx));
    m(~idx) = t ./ (1 + t);
end

function prior = build_structure_prior(f, P)
    op = build_operators(size(f), 1);
    fg = mean(f, 3);
    [gx, gy] = op.grad(fg);
    average = @(x, n) conv2(x, ones(n, n) / (n * n), 'same');
    denom = sqrt(average(fg, 3).^2 + P.contrast_eps^2);
    gx = gx ./ denom;
    gy = gy ./ denom;
    r2 = gx.^2 + gy.^2;
    r = sqrt(r2 + 1e-16);
    scales = [3 5 9];
    coherence = ones(size(fg));
    for n = scales
        cc = (average(gx, n).^2 + average(gy, n).^2) ./ (average(r2, n) + 1e-10);
        coherence = min(coherence, min(max(cc, 0), 1));
    end
    coherence = coherence.^P.coherence_power;
    density = average(r, 3).^2 ./ (average(r2, 3) + 1e-10);
    density = min(max(density, 0), 1);
    q = average(P.prior_floor + (1 - 2 * P.prior_floor) * coherence ...
                .* (1 - density).^P.density_power, 3);
    q = min(max(q, P.prior_floor), 1 - P.prior_floor);
    % The prior adjustment uses the saturation value of the contrast penalty.
    if P.a == 0.5 && P.epsilon_p == 1e-4
        phi_inf = 3 * (0.5 - 0.01 / 1.02);
    else
        t0 = sqrt(P.epsilon_p);
        phi_inf = (P.a + 1) * (1 - t0 / (P.a + t0));
    end
    logits = log(q) - log1p(-q) - (P.lambda * phi_inf / P.beta) * (1 - q);
    prior = zeros(size(logits));
    idx = logits >= 0;
    prior(idx) = 1 ./ (1 + exp(-logits(idx)));
    t = exp(logits(~idx));
    prior(~idx) = t ./ (1 + t);
    if any(prior(:) <= 0) || any(prior(:) >= 1)
        error('The chosen lambda/beta makes the inherited prior numerically degenerate.');
    end
end

function op = build_operators(sz, window)
    h = sz(1);
    w = sz(2);
    if numel(sz) < 3
        c = 1;
    else
        c = sz(3);
    end
    op.grad = @grad_forward;
    op.adjoint = @grad_adjoint;
    op.norm = @joint_grad_norm;
    if window > 1
        kernel = ones(window, 1) / window;
        op.K = @(x) separable_average(x, kernel);
    else
        op.K = @(x) x;
    end
    op.Kt = op.K;
    op.eig = bsxfun(@plus, 2 - 2 * cos(pi * (0:h - 1)' / h), ...
                    2 - 2 * cos(pi * (0:w - 1) / w));
    op.n_u = h * w * c;
    op.n_d = 2 * h * w * c;
end

function [gx, gy] = grad_forward(u)
    [h, w, c] = size(u);
    gx = cat(2, diff(u, 1, 2), zeros(h, 1, c));
    gy = cat(1, diff(u, 1, 1), zeros(1, w, c));
end

function Dt = grad_adjoint(px, py)
    [h, w, c] = size(px);
    % Discard the terminal forward-difference slots, exactly as in baseline.
    dx = -diff(cat(2, zeros(h, 1, c), px(:, 1:w - 1, :), zeros(h, 1, c)), 1, 2);
    dy = -diff(cat(1, zeros(1, w, c), py(1:h - 1, :, :), zeros(1, w, c)), 1, 1);
    Dt = dx + dy;
end

function r = joint_grad_norm(gx, gy)
    r = sqrt(sum(gx.^2 + gy.^2, 3));
end

function T = make_dct_plan(sz)
    % This plan is built once per image; FFTs run over spatial axes, never RGB.
    h = sz(1);
    w = sz(2);
    T.rh = [1:2:h, 2 * floor(h / 2):-2:2];
    T.rw = [1:2:w, 2 * floor(w / 2):-2:2];
    T.ih = zeros(1, h);
    T.ih(T.rh) = 1:h;
    T.iw = zeros(1, w);
    T.iw(T.rw) = 1:w;
    T.bh = [1, h:-1:2];
    T.bw = [1, w:-1:2];
    ph = pi * (0:h - 1)' / (2 * h);
    pw = pi * (0:w - 1) / (2 * w);
    T.fh = exp(-1i * ph) * sqrt(2 / h);
    T.fh(1) = 1 / sqrt(h);
    T.fw = exp(-1i * pw) * sqrt(2 / w);
    T.fw(1) = 1 / sqrt(w);
    T.vh = exp(1i * ph) * sqrt(h / 2);
    T.vw = exp(1i * pw) * sqrt(w / 2);
end

function y = dct_forward(x, T)
    y = real(bsxfun(@times, fft(x(T.rh, :, :), [], 1), T.fh));
    y = real(bsxfun(@times, fft(y(:, T.rw, :), [], 2), T.fw));
end

function x = dct_inverse(y, T)
    v = complex(y, -y(:, T.bw, :));
    v(:, 1, :) = sqrt(2) * y(:, 1, :);
    v = real(ifft(bsxfun(@times, v, T.vw), [], 2));
    y = v(:, T.iw, :);
    v = complex(y, -y(T.bh, :, :));
    v(1, :, :) = sqrt(2) * y(1, :, :);
    v = real(ifft(bsxfun(@times, v, T.vh), [], 1));
    x = v(T.ih, :, :);
end

function y = separable_average(x, kernel)
    % Two 1-D spatial filters; kernel never extends along the RGB axis.
    % Column pass then row pass matches the original separable box operator.
    y = imfilter(x, kernel, 'symmetric', 'same', 'corr');
    y = imfilter(y, kernel.', 'symmetric', 'same', 'corr');
end
