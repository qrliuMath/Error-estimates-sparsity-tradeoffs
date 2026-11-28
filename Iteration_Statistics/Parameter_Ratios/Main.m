clear, clc, close all
% Parameter-ratio sweep: FPPA vs PB-FPPA, N=200, sigma=0.02, lambda1=2.37e-4

% ---------- Grid and sine basis ----------
N  = 200;
x  = (1:N)' * pi/(N+1);
nn = (1:N)';
S  = sin(x * nn');
Sinv = (2/(N+1)) * S;

% ---------- Spectral coefficients of the forward operator ----------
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
u_true   = [f_true; varphi_true];
y        = A*u_true;

% ---------- Group ----------
paraFPPA.num_group = 2;
group_info = [1;N+1;2*N-1];
paraFPPA.group_info = group_info;
paraFPPA.L = [N,N-2];
num_group = paraFPPA.num_group;

% ---------- B_hat ----------
B1 = [Sinv,zeros(N,N)];
D2 = diff(eye(N),2);
B2 = [zeros(N-2,N),D2];
B = [B1;B2];
[U,S,V] = svd(B);
r = rank(B);
U_hat = blkdiag(U(:,1:r)',eye(2*N-r));
Lambda_hat = diag([diag(S).^(-1);1;1]);
paraFPPA.B_hat = V*Lambda_hat*U_hat;

% ---------- I_hat ----------
L = paraFPPA.L;
paraFPPA.I_hat = cell(1,num_group+1);
for j = 1:num_group
    paraFPPA.I_hat{j} = [zeros(L(j), sum(L(1:j-1))), eye(L(j)), ...
                         zeros(L(j), 2*N-2 - sum(L(1:j))), zeros(L(j),2*N-r)];
end
paraFPPA.I_hat{num_group+1} = [zeros(2*N-r, sum(L(1:num_group))), eye(2*N-r)];

paraFPPA.B_hat_block = cell(1,num_group+1);
for j = 1:num_group
    paraFPPA.B_hat_block{j} = paraFPPA.B_hat(:,paraFPPA.group_info(j):paraFPPA.group_info(j+1)-1);
end
paraFPPA.B_hat_block{num_group+1} = paraFPPA.B_hat(:,(end-1):end);

% ---------- Settings ----------
MaxIter = 1000000;
paraFPPA.MaxIter = MaxIter;
paraFPPA.beta    = 8.00e-4;

paraFPPA.rho   = 2.40e-5;
paraFPPA.alpha = 1.29e-2;

paraPB = paraFPPA;
paraPB.rho   = 2.50e-4;
paraPB.alpha = [38.50, 1.25e-3];
paraPB.gamma = 950.48;

lam1  = 2.37e-4;
lam2v = [2.5e-4, 1.0e-3, 4.0e-3, 1.6e-2, 6.4e-2, 2.5e-1];
seeds = 1:5;
TOL   = 1e-6;
W     = 10000;

nk = length(lam2v);
ns = length(seeds);
np = nk*ns;
kF = zeros(np,1);  kP = zeros(np,1);
ef = zeros(np,1);  ep = zeros(np,1);
l1 = zeros(np,1);  l2 = zeros(np,1);
dl = zeros(np,1);  de = zeros(np,1);
histF = cell(np,1);  histP = cell(np,1);

% ---------- Sweep ----------
fprintf('running %d solves (lambda2 x seeds); convergence trace -> convergence_log.txt\n', np);
t0 = tic;
parfor p = 1:np
    i = ceil(p/ns);
    s = p - (i-1)*ns;

    pF = paraFPPA;
    pP = paraPB;
    pF.lambda = [lam1, lam2v(i)];
    pP.lambda = pF.lambda;

    rng(seeds(s));
    noise = 0.02 * (2*rand(2*N,1) - 1) .* y;
    y_delta = y + noise;
    dl(p) = norm(noise);

    [w, ~, ~, conv_hist_F] = FPPA(A,y_delta,pF,N);
    [z1, z2, v, ~, ~, conv_hist_PB] = PB_FPPA(A,y_delta,pP,N);
    w_PB = [z1;z2;v];
    histF{p} = conv_hist_F;
    histP{p} = conv_hist_PB;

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

kF = reshape(kF,ns,nk).';  kP = reshape(kP,ns,nk).';
ef = reshape(ef,ns,nk).';  ep = reshape(ep,ns,nk).';
l1 = reshape(l1,ns,nk).';  l2 = reshape(l2,ns,nk).';
dl = reshape(dl,ns,nk).';  de = reshape(de,ns,nk).';

% ---------- Convergence of each solve ----------
fid = fopen('convergence_log.txt', 'w');
for p = 1:np
    i = ceil(p/ns);
    s = p - (i-1)*ns;
    fprintf(fid, '=== row %d  lambda2 = %.3e  seed %d : FPPA ===\n', i, lam2v(i), seeds(s));
    fprintf(fid, '%9d  %18.10e\n', histF{p});
    fprintf(fid, '=== row %d  lambda2 = %.3e  seed %d : PB-FPPA ===\n', i, lam2v(i), seeds(s));
    fprintf(fid, '%9d  %18.10e\n', histP{p});
end
fclose(fid);

fprintf('\niterations to tolerance  (rows = lambda2, cols = seed %s;  %d = not reached)\n', ...
        mat2str(seeds), MaxIter);
fprintf('FPPA\n');     disp(kF)
fprintf('PB-FPPA\n');  disp(kP)
fprintf('per-solve objective sequences written to convergence_log.txt\n');

% ---------- Summary ----------
pm = char(177);
fprintf('\n===== parameter-ratio sweep : N = %d, sigma = 0.02, lambda1 = %.2e =====\n', ...
        N, lam1);
fprintf('%-4s %10s %10s %9s  %15s  %15s  %13s  %9s %9s\n', ...
        'row', 'lambda2', 'ratio', 'delta', 'FPPA', 'PB-FPPA', 'speedup', 'ef', 'ephi');
for i = 1:nk
    fprintf('%-4d %10.3e %10.3e %9.3g  %7.0f %s%5.0f  %7.0f %s%5.0f  %6.2f %s%6.2f  %9.4e %9.4e\n', ...
            i, lam2v(i), lam2v(i)/lam1, mean(dl(i,:)), ...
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

save('Parameter_Ratios.mat', 'lam1', 'lam2v', 'seeds', 'kF', 'kP', 'ef', 'ep', ...
     'l1', 'l2', 'dl', 'de', 'kF_mean', 'kF_std', 'kP_mean', 'kP_std', ...
     'sp_mean', 'sp_std')

function k = iter_to_converge(conv_hist, TOL, W)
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
