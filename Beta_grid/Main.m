clear, clc, close all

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

% ---------- Noisy data: one realization shared by every (beta1,beta2) ----------
rng(1)
y = A*u_true;
sigma = 0.02;
noise = sigma * (2*rand(2*N,1) - 1) .* y;
y_delta = y + noise;
delta = norm(noise,2);

% Group
paraFPPA.num_group = 2;
group_info = [1;N+1;2*N-1];
paraFPPA.group_info = group_info;
paraFPPA.L = [N,N-2];
num_group = paraFPPA.num_group;

% B_hat
B1 = [Sinv,zeros(N,N)];
D2 = diff(eye(N),2);
B2 = [zeros(N-2,N),D2];
B = [B1;B2];
[U,Sv,V] = svd(B);
r = rank(B);
U_hat = blkdiag(U(:,1:r)',eye(2*N-r));
Lambda_hat = diag([diag(Sv).^(-1);1;1]);
paraFPPA.B_hat = V*Lambda_hat*U_hat;

% I_hat
L = paraFPPA.L;
paraFPPA.I_hat = cell(1,num_group+1);
for j = 1:num_group
    paraFPPA.I_hat{j} = [zeros(L(j), sum(L(1:j-1))), eye(L(j)), ...
                         zeros(L(j), 2*N-2 - sum(L(1:j))), zeros(L(j),2*N-r)];
end
paraFPPA.I_hat{num_group+1} = [zeros(2*N-r, sum(L(1:num_group))), eye(2*N-r)];

paraFPPA.B_hat_block = cell(1,num_group+1);
for j = 1:num_group
    paraFPPA.B_hat_block{j} = paraFPPA.B_hat(:,group_info(j):group_info(j+1)-1);
end
paraFPPA.B_hat_block{num_group+1} = paraFPPA.B_hat(:,(end-1):end);

% ---------- PB-FPPA settings ----------
paraFPPA.MaxIter = 2e6;
paraFPPA.TolStop = 1e-9;
paraFPPA.alpha = [38.50, 1.25e-3];
paraFPPA.gamma = 950.48;
paraFPPA.rho   = 2.50e-4;
paraFPPA.beta  = 8.00e-4;

% ---------- Reference solution and constants of Theorem 1 ----------
u_dag = A\y;
BA1 = B1/A;
BA2 = B2/A;
I1 = find(abs(B1*u_dag) > 1e-6*max(abs(B1*u_dag)));
I2 = find(abs(B2*u_dag) > 1e-6*max(abs(B2*u_dag)));
c1 = 2*max_sign_norm(BA1(I1,:));
c2 = 2*max_sign_norm(BA2(I2,:));
fprintf('delta = %.6e,  c1 = %.4f,  c2 = %.4f\n', delta, c1, c2);

% ---------- Ratios of Table tab:grid: two groups ----------
Beta1_list = [1e-3; 2e-3; 5e-3;  1e-2; 1e-2; 1e-2];
Beta2_list = [1e-3; 1e-3; 1e-3;  1e-3; 5e-3; 1e-2];
GroupID    = [1;    1;    1;     2;    2;    2   ];
nRow = numel(Beta1_list);

EF  = zeros(nRow,1);  EP  = zeros(nRow,1);
SLz = zeros(nRow,2);  SLg = zeros(nRow,2);
LHS = zeros(nRow,1);  RHS = zeros(nRow,1);
KS  = zeros(nRow,1);

tic
for i = 1:nRow
    Beta = [Beta1_list(i), Beta2_list(i)];
    paraFPPA.lambda = Beta * delta;
    lam = paraFPPA.lambda;
    [z1, z2, v, a, b, conv_hist] = PB_FPPA(A, y_delta, paraFPPA, N);
    u_rec = paraFPPA.B_hat * [z1; z2; v];
    EF(i) = norm(f_true - u_rec(1:N), 2) / norm(f_true, 2);
    EP(i) = norm(varphi_true - u_rec(N+1:2*N), 2) / norm(varphi_true, 2);

    z_all = [z1; z2];
    gamma_dual = paraFPPA.B_hat' * a + b;
    for j = 1:num_group
        idx = group_info(j):group_info(j+1)-1;
        dj  = sort(abs(gamma_dual(idx)));
        SLz(i,j) = nnz(z_all(idx));
        SLg(i,j) = sum(abs(dj - lam(j)) < 1e-6);
    end
    du = u_rec - u_dag;
    LHS(i) = sum(lam .* [norm(B1*du,1), norm(B2*du,1)]);
    RHS(i) = 0.5 * delta^2 * (1 + c1*Beta(1) + c2*Beta(2))^2;
    KS(i)  = conv_hist(1,end);

    fprintf(['%d/%d  beta = (%.0e,%.0e)  lam = (%.3e,%.3e) \n l'' = (%3d,%3d)  ' ...
             'l = (%3d,%3d)  ef = %.4e  ep = %.4e  \n' ...
             'LHS = %.4e  RHS = %.4e  LHS/RHS = %.4e \n'], ...
        i, nRow, Beta(1), Beta(2), lam(1), lam(2), ...
        SLz(i,1), SLz(i,2), SLg(i,1), SLg(i,2), ...
        EF(i), EP(i), LHS(i), RHS(i), LHS(i)/RHS(i), KS(i));
end
fprintf('elapsed %.1f s\n', toc);

LHS_RHS = LHS./RHS;

save('Theorem5b_BetaGrid_Result.mat', 'Beta1_list', 'Beta2_list', 'GroupID', ...
     'sigma', 'delta', 'c1', 'c2', 'EF', 'EP', 'SLz', 'SLg', ...
     'LHS', 'RHS', 'LHS_RHS', 'KS')

fprintf('\n beta1 & beta2 & lambda1 & lambda2 & (l''1,l''2) & (l1,l2) & ef & ep & LHS & RHS\n');
for i = 1:nRow
    if i > 1 && GroupID(i) ~= GroupID(i-1)
        fprintf('\\midrule\n');
    end
    fprintf('$%.0e$ & $%.0e$ & $%.2e$ & $%.2e$ & $(%d,%d)$ & $(%d,%d)$ & $%.2e$ & $%.2e$ & $%.2e$ & $%.2e$ \\\\\n', ...
        Beta1_list(i), Beta2_list(i), Beta1_list(i)*delta, Beta2_list(i)*delta, ...
        SLz(i,1), SLz(i,2), SLg(i,1), SLg(i,2), EF(i), EP(i), LHS(i), RHS(i));
end

function m = max_sign_norm(G)
k = size(G,1);
if k == 0
    m = 0;
    return
end
signs = 2*(dec2bin(0:2^k-1) - '0') - 1;
m = max(vecnorm(signs*G, 2, 2));
end
