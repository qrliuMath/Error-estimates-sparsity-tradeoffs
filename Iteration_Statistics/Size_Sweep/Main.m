clear, clc, close all
% Problem-size sweep: FPPA vs PB-FPPA, sigma=0.02, lambda=(2.37e-4,2.5e-1),
% five noise realizations per size

% ---------- Sizes and settings ----------
Nv    = [25, 50, 100, 200];      % grid sizes
seeds = 1:5;                     % noise realizations

MaxIter = 1000000;
beta    = 8.00e-4;
lambda  = [2.37e-4, 0.25];
sig     = 0.02;

% alpha_j = vartheta/(rho*||B_hat_[j]||_2^2 + beta), gamma likewise for d+1
rhoF = 2.40e-5;  vartF = 0.990;  % FPPA
rhoP = 2.50e-4;  vartP = 0.998;  % PB-FPPA

TOL = 1e-6;
W   = 10000;

nN = numel(Nv);  ns = numel(seeds);  np = nN*ns;
kF = zeros(np,1);  kP = zeros(np,1);
ef = zeros(np,1);  ep = zeros(np,1);
l1 = zeros(np,1);  l2 = zeros(np,1);
dl = zeros(np,1);  de = zeros(np,1);
nbAll = zeros(np,3);
histF = cell(np,1);  histP = cell(np,1);

% ---------- Sweep ----------
fprintf('running %d solves (size x seeds); convergence trace -> size_log.txt\n', np);
t0 = tic;
parfor p = 1:np
    i = ceil(p/ns);
    s = p - (i-1)*ns;
    N = Nv(i);

    % ---------- Grid and sine basis ----------
    x  = (1:N)' * pi/(N+1);
    nn = (1:N)';
    S  = sin(x * nn');
    Sinv = (2/(N+1)) * S;

    % ---------- Forward operator ----------
    t1 = 1/N^2;  t2 = 1;
    e1 = exp(-nn.^2*t1);  e2 = exp(-nn.^2*t2);
    L1 = diag((1-e1)./nn.^2);   L2 = diag((1-e2)./nn.^2);
    M1 = diag(e1);    M2 = diag(e2);
    A = [S*L1*Sinv, S*M1*Sinv; S*L2*Sinv, S*M2*Sinv];

    % ---------- True solution ----------
    f_true   = sum(sin(x*(1:20)).*(1:20), 2);
    varphi_true = -abs(x-1*pi/10) + 1*abs(x-2*pi/10) ...
                    - 1*abs(x-3*pi/10) + 1*abs(x-4*pi/10) ...
                    - 1*abs(x-5*pi/10) + 1*abs(x-6*pi/10) ...
                    - 1*abs(x-7*pi/10) + 1*abs(x-8*pi/10) ...
                    - 1*abs(x-9*pi/10) + 2 ;
    u_true = [f_true; varphi_true];
    y = A*u_true;

    % ---------- Group ----------
    group_info = [1;N+1;2*N-1];
    num_group  = 2;
    L = [N, N-2];

    % ---------- B_hat ----------
    B1 = [Sinv, zeros(N,N)];
    D2 = diff(eye(N),2);
    B2 = [zeros(N-2,N), D2];
    B  = [B1; B2];
    [U,Sv,V] = svd(B);
    r = rank(B);
    U_hat = blkdiag(U(:,1:r)', eye(2*N-r));
    Lambda_hat = diag([diag(Sv).^(-1); 1; 1]);
    B_hat = V*Lambda_hat*U_hat;

    % ---------- I_hat ----------
    I_hat = cell(1,num_group+1);
    for j = 1:num_group
        I_hat{j} = [zeros(L(j), sum(L(1:j-1))), eye(L(j)), ...
                    zeros(L(j), 2*N-2-sum(L(1:j))), zeros(L(j), 2*N-r)];
    end
    I_hat{num_group+1} = [zeros(2*N-r, sum(L(1:num_group))), eye(2*N-r)];

    B_hat_block = cell(1,num_group+1);
    for j = 1:num_group
        B_hat_block{j} = B_hat(:, group_info(j):group_info(j+1)-1);
    end
    B_hat_block{num_group+1} = B_hat(:, end-1:end);

    nb = [norm(B_hat_block{1},2), norm(B_hat_block{2},2), ...
          norm(B_hat_block{3},2)];
    nbAll(p,:) = nb;

    % ---------- Parameters ----------
    pF = struct('num_group', num_group, 'group_info', group_info, 'L', L, ...
                'B_hat', B_hat, 'MaxIter', MaxIter, 'beta', beta, ...
                'lambda', lambda);
    pF.I_hat       = I_hat;
    pF.B_hat_block = B_hat_block;
    pF.rho   = rhoF;
    pF.alpha = vartF/(rhoF*max(nb)^2 + beta);

    pP = pF;
    pP.rho   = rhoP;
    pP.alpha = vartP./(rhoP*nb(1:2).^2 + beta);
    pP.gamma = vartP/(rhoP*nb(3)^2 + beta);

    % ---------- Noisy data ----------
    rng(seeds(s));
    noise = sig * (2*rand(2*N,1) - 1) .* y;
    y_delta = y + noise;
    dl(p) = norm(noise);

    [w, ~, ~, conv_hist_F] = FPPA(A,y_delta,pF,N);
    [z1, z2, v, ~, ~, conv_hist_PB] = PB_FPPA(A,y_delta,pP,N);
    w_PB = [z1;z2;v];
    histF{p} = conv_hist_F;
    histP{p} = conv_hist_PB;

    % ---------- Errors and levels ----------
    u_rec_F  = pF.B_hat*w;
    u_rec_PB = pP.B_hat*w_PB;
    ef_F = norm(f_true-u_rec_F(1:N),2)/norm(f_true,2);
    ep_F = norm(varphi_true-u_rec_F(N+1:2*N),2)/norm(varphi_true,2);
    ef_PB = norm(f_true-u_rec_PB(1:N),2)/norm(f_true,2);
    ep_PB = norm(varphi_true-u_rec_PB(N+1:2*N),2)/norm(varphi_true,2);

    kF(p) = iter_to_converge(conv_hist_F, TOL, W);
    kP(p) = iter_to_converge(conv_hist_PB, TOL, W);

    ef(p) = ef_PB;
    ep(p) = ep_PB;
    l1(p) = nnz(w_PB(group_info(1):group_info(2)-1));
    l2(p) = nnz(w_PB(group_info(2):group_info(3)-1));
    de(p) = max(abs([ef_F ep_F] - [ef_PB ep_PB]));
end

kF = reshape(kF,ns,nN).';  kP = reshape(kP,ns,nN).';
ef = reshape(ef,ns,nN).';  ep = reshape(ep,ns,nN).';
l1 = reshape(l1,ns,nN).';  l2 = reshape(l2,ns,nN).';
dl = reshape(dl,ns,nN).';  de = reshape(de,ns,nN).';
nbAll = squeeze(mean(reshape(nbAll,ns,nN,3),1));

% ---------- Convergence log ----------
fid = fopen('size_log.txt', 'w');
for p = 1:np
    i = ceil(p/ns);
    s = p - (i-1)*ns;
    fprintf(fid, '=== row %d  N = %d  seed %d : FPPA ===\n', i, Nv(i), seeds(s));
    fprintf(fid, '%9d  %18.10e\n', histF{p});
    fprintf(fid, '=== row %d  N = %d  seed %d : PB-FPPA ===\n', i, Nv(i), seeds(s));
    fprintf(fid, '%9d  %18.10e\n', histP{p});
end
fclose(fid);

fprintf('\niterations to tolerance  (rows = N, cols = seed %s;  %d = not reached)\n', ...
        mat2str(seeds), MaxIter);
fprintf('FPPA\n');     disp(kF)
fprintf('PB-FPPA\n');  disp(kP)
fprintf('per-solve objective sequences written to size_log.txt\n');

% ---------- Summary ----------
pm = char(177);
fprintf('\n===== problem-size sweep : lambda = (%.2e, %.2e), sigma = %.2f =====\n', ...
        lambda(1), lambda(2), sig);
fprintf('%-4s %6s %6s %9s  %15s  %15s  %13s  %9s %9s\n', ...
        'row', 'N', 'nnz', 'delta', 'FPPA', 'PB-FPPA', 'speedup', 'ef', 'ephi');
for i = 1:nN
    fprintf('%-4d %6d %6d %9.3g  %7.0f %s%5.0f  %7.0f %s%5.0f  %6.2f %s%6.2f  %9.4e %9.4e\n', ...
            i, Nv(i), 2*Nv(i), mean(dl(i,:)), ...
            mean(kF(i,:)), pm, std(kF(i,:)), mean(kP(i,:)), pm, std(kP(i,:)), ...
            mean(kF(i,:)./kP(i,:)), pm, std(kF(i,:)./kP(i,:)), ...
            mean(ef(i,:)), mean(ep(i,:)));
end
sp = kF./kP;
fprintf('\nall rows pooled : mean speedup %.2f, std %.2f, min %.2f, max %.2f, n = %d\n', ...
        mean(sp(:)), std(sp(:)), min(sp(:)), max(sp(:)), numel(sp));
fprintf('max |e_FPPA - e_PB-FPPA| over all runs: %.1e\n', max(de(:)));
fprintf('total wall time %.1f min\n', toc(t0)/60);

% ---------- Per-row statistics ----------
kF_mean = mean(kF, 2);  kF_std = std(kF, 0, 2);
kP_mean = mean(kP, 2);  kP_std = std(kP, 0, 2);
sp_mean = mean(sp, 2);  sp_std = std(sp, 0, 2);

save('Size_Sweep.mat', 'Nv', 'seeds', 'lambda', 'sig', 'kF', 'kP', 'ef', 'ep', ...
     'l1', 'l2', 'dl', 'de', 'nbAll', 'kF_mean', 'kF_std', 'kP_mean', 'kP_std', ...
     'sp_mean', 'sp_std')


function k = iter_to_converge(conv_hist, TOL, W)
% First sampled iteration k by which |F_j - F_end|/|F_end| <= TOL
ks   = conv_hist(1,:);
Fs   = conv_hist(2,:);
gap  = abs(Fs - Fs(end)) / abs(Fs(end));
dt   = median(diff(ks));
span = ceil(W / dt) + 1;
k    = ks(end);
for j = span:numel(Fs)
    if all(gap(j-span+1:j) <= TOL)
        k = ks(j);
        return
    end
end
end
