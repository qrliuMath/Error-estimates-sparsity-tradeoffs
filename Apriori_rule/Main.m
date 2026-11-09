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

% Group
paraFPPA.num_group = 2;
paraFPPA.group_info = [1;N+1;2*N-1];
paraFPPA.L = [N,N-2];

% B_hat
B1 = [Sinv,zeros(N,N)];
D2 = diff(eye(N),2);
B2 = [zeros(N-2,N),D2];
B = [B1;B2];
[U,S,V] = svd(B);
r = rank(B);
U_hat = blkdiag(U(:,1:r)',eye(2*N-r));
Lambda_hat = diag([diag(S).^(-1);1;1]);
paraFPPA.B_hat = V*Lambda_hat*U_hat;

% I_hat
L = paraFPPA.L;
num_group = paraFPPA.num_group;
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

% PB-FPPA algorithm
paraFPPA.MaxIter = 2000000;
paraFPPA.TolStop = 1e-9;
paraFPPA.alpha = [38.50, 1.25e-3];
paraFPPA.gamma = 950.48;
paraFPPA.rho = 2.50e-4;
paraFPPA.beta = 8.00e-4;

% convergence_condition<1
convergence_condition = norm([sqrt(paraFPPA.rho*paraFPPA.alpha(1))*paraFPPA.B_hat_block{1},...
    sqrt(paraFPPA.rho*paraFPPA.alpha(2))*paraFPPA.B_hat_block{2},...
    sqrt(paraFPPA.rho*paraFPPA.gamma)*paraFPPA.B_hat_block{3}; ...
    sqrt(paraFPPA.beta*paraFPPA.alpha(1))*paraFPPA.I_hat{1}',...
    sqrt(paraFPPA.beta*paraFPPA.alpha(2))*paraFPPA.I_hat{2}',...
    sqrt(paraFPPA.beta*paraFPPA.gamma)*paraFPPA.I_hat{3}'],2);

% ---------- Reference solution and constants of Theorem 1 ----------
y = A*u_true;
u_dag = A\y;
BA1 = B1/A;
BA2 = B2/A;
I1 = find(abs(B1*u_dag) > 1e-6*max(abs(B1*u_dag)));
I2 = find(abs(B2*u_dag) > 1e-6*max(abs(B2*u_dag)));
c1  = 2*max_sign_norm(BA1(I1,:));
c2  = 2*max_sign_norm(BA2(I2,:));

% ---------- Theorem 5 (b): lambda_j = beta_j*delta ----------
Beta  = [1e-2, 1e-1];
sigma_list = [0.0005,0.001,0.005,0.01,0.02];
ms = length(sigma_list);
DeltaSet  = zeros(ms,1);   LambdaSet = zeros(ms,2);
SLs_pri   = zeros(ms,2);   SLs_gam  = zeros(ms,2);
EF = zeros(ms,1);   EP = zeros(ms,1);
LHS = zeros(ms,1);  RHS = zeros(ms,1);
rng(1)
for k = 1:ms
    noise   = sigma_list(k) * (2*rand(2*N,1) - 1) .* y;     
    y_delta = y + noise;
    delta   = norm(noise,2);                                
    paraFPPA.lambda = Beta * delta;
    lam = paraFPPA.lambda;
    [z1, z2, v, a, b, conv_hist] = PB_FPPA(A, y_delta, paraFPPA, N);
    u_rec = paraFPPA.B_hat * [z1; z2; v];
    EF(k) = norm(f_true - u_rec(1:N), 2) / norm(f_true, 2);
    EP(k) = norm(varphi_true - u_rec(N+1:2*N), 2) / norm(varphi_true, 2);

    z_all = [z1; z2];
    gamma = paraFPPA.B_hat' * a + b;       
    for j = 1:paraFPPA.num_group
        idx = paraFPPA.group_info(j):paraFPPA.group_info(j+1)-1;
        dj  = sort(abs(gamma(idx)));
        SLs_pri(k,j) = nnz(z_all(idx));                
        SLs_gam(k,j) = sum(abs(dj - lam(j)) < 1e-6);
    end

    du = u_rec - u_dag;
    LHS(k) = sum(lam .* [norm(B1*du,1), norm(B2*du,1)]);
    RHS(k) = 0.5 * delta^2 * (1 + c1*Beta(1) + c2*Beta(2))^2;
    DeltaSet(k) = delta;   LambdaSet(k,:) = lam;
    fprintf('-------------------------------------------------------\n');
    fprintf(['delta = %.5e   l''= (%3d,%3d)   l = (%3d,%3d)\n ef = %.4e   ep = %.4e \n' ...
        ' LHS = %.4e  RHS = %.4e  LHS/RHS = %.4e   RHS/delta^2 = %.4e\n'], ...
        delta, SLs_pri(k,1), SLs_pri(k,2), SLs_gam(k,1), SLs_gam(k,2), ...
        EF(k), EP(k), LHS(k), RHS(k), LHS(k)/RHS(k), RHS(k)/delta^2);
    fprintf('-------------------------------------------------------\n');
end
LHS_RHS = LHS./RHS;
RHS_delta2 = RHS./(DeltaSet.^2);
save('Theorem5b_Result.mat', 'Beta', 'sigma_list', 'DeltaSet', 'LambdaSet', ...
     'SLs_pri', 'SLs_gam', 'EF', 'EP', 'LHS', 'RHS', 'c1', 'c2', 'LHS_RHS', 'RHS_delta2')

function m = max_sign_norm(G)
k = size(G,1);
if k == 0
    m = 0;
    return
end
signs = 2*(dec2bin(0:2^k-1) - '0') - 1;
m = max(vecnorm(signs*G, 2, 2));
end