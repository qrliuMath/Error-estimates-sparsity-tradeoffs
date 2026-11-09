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

% ---------- Noisy data ----------
rng(1)
y = A*u_true;
sigma = 0.02;
noise = sigma * (2*rand(2*N,1) - 1) .* y;
y_delta = y + noise;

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
[U,S,V] = svd(B);
r = rank(B);
U_hat = blkdiag(U(:,1:r)',eye(2*N-r));
Lambda_hat = diag([diag(S).^(-1);1;1]);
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

% Prescribed sparsity l* (target)
paraFPPA.TargetTSLs = [20,18];

% Choose initial lambda
tic;
Initial_lambda = [1.5e-2,2.6e-1];
paraFPPA.lambda = Initial_lambda;

% Iterative scheme choosing multiple regularization parameters
Sort_gamma = cell(1, num_group);
Lambda = zeros(1, num_group);
Gamma = zeros(1, num_group);
s_vec = zeros(1, num_group);  
Result.NUM = 0;
NumExp = 100;        

sink_delta = 1e-2;    
epsilon    = 0;       
move_tol   = 1e-2;    

for LastTag = 0:1:NumExp
    lambda_in = paraFPPA.lambda;
    fprintf('\n----------------------- Tag=%d ----------------------\n', LastTag)
    [z1, z2, v, a, b, conv_hist] = PB_FPPA(A,y_delta,paraFPPA,N);
    Result.SL = nnz([z1;z2]);
    Result.SLs = [nnz(z1),nnz(z2)];
    Result.Ratio = Result.SL / (2*N-2) * 100;
    Result.Ratios = Result.SLs ./ L(1:num_group) * 100;
    paraFPPA.Tag = LastTag;
    fname = sprintf('TargetTSLs%d_%d_Tag%d-.mat',paraFPPA.TargetTSLs,paraFPPA.Tag);

    % Show relative error 
    u_rec = paraFPPA.B_hat*[z1;z2;v];
    f_rec   = u_rec(1:N);
    varphi_rec = u_rec(N+1:2*N);
    Result.Ef = norm(f_true-f_rec,2)/norm(f_true,2);
    Result.Ep = norm(varphi_true-varphi_rec,2)/norm(varphi_true,2);

    disp('****** Results ******')
    fprintf('lambda_star = %.4e\n', paraFPPA.lambda)
    fprintf('l (attained) = [%d, %d]   l* (prescribed) = [%d, %d]\n', Result.SLs, paraFPPA.TargetTSLs)
    Result.NUM = Result.NUM + 1;
    save(fname,'u_rec','z1','z2','v','a','b','paraFPPA','Result')

    for j = 1:paraFPPA.num_group
        if Result.SLs(j) < paraFPPA.TargetTSLs(j) 
            RHS = paraFPPA.B_hat'*a + b;
            Sort_gamma{j} = sort(abs(RHS(group_info(j):group_info(j+1)-1)));
            Lambda(j) = Sort_gamma{j}(L(j) - paraFPPA.TargetTSLs(j) + 1);
            Gamma(j) = max(Sort_gamma{j}(Sort_gamma{j} < paraFPPA.lambda(j)));
            paraFPPA.lambda(j) = min(Lambda(j), Gamma(j));

        elseif Result.SLs(j) > paraFPPA.TargetTSLs(j) 
            s_vec(j) = 0;
            for i = 1:100
                s_vec(j) = s_vec(j) + Result.SLs(j) - paraFPPA.TargetTSLs(j);
                idx = L(j) - paraFPPA.TargetTSLs(j) + 1 + s_vec(j);
                paraFPPA.lambda(j) = min(Sort_gamma{j}(idx),Gamma(j));
                fprintf('\n-------------------- Tag=%d-%d_%d-------------------\n', LastTag,j,i)
                [z1, z2, v, a, b, conv_hist] = PB_FPPA(A,y_delta,paraFPPA,N);
                Result.SL = nnz([z1;z2]);
                Result.SLs = [nnz(z1),nnz(z2)];
                Result.Ratio = Result.SL / (2*N-2) * 100;
                Result.Ratios = Result.SLs ./ L(1:num_group) * 100;
                Result.NUM = Result.NUM + 1;
                fprintf('lambda_star = %.4e\n', paraFPPA.lambda)
                fprintf('l (attained) = [%d, %d]   l* (prescribed) = [%d, %d]\n', Result.SLs, paraFPPA.TargetTSLs)
                fname = sprintf('TargetTSLs%d_%d_Tag%d-%d_%d.mat',paraFPPA.TargetTSLs,paraFPPA.Tag,j,i);
                save(fname,'u_rec','z1','z2','v','a','b','paraFPPA','Result')
                if Result.SLs(j) <= paraFPPA.TargetTSLs(j) 
                    break;
                end
            end
        else
            RHS = paraFPPA.B_hat'*a + b;
            Sort_gamma{j} = sort(abs(RHS(group_info(j):group_info(j+1)-1)));
            Lam_lo = Sort_gamma{j}(L(j) - paraFPPA.TargetTSLs(j));
            paraFPPA.lambda(j) = min(Lam_lo*(1 + sink_delta), lambda_in(j));
            if Lam_lo*(1 + sink_delta) < lambda_in(j)
                fprintf('\n-------------------- Tag=%d-%d_0-------------------\n', LastTag,j)
                [z1, z2, v, a, b, conv_hist] = PB_FPPA(A,y_delta,paraFPPA,N);
                Result.SL = nnz([z1;z2]);
                Result.SLs = [nnz(z1),nnz(z2)];
                Result.Ratio = Result.SL / (2*N-2) * 100;
                Result.Ratios = Result.SLs ./ L(1:num_group) * 100;
                u_rec = paraFPPA.B_hat*[z1;z2;v];
                f_rec   = u_rec(1:N);
                varphi_rec = u_rec(N+1:2*N);
                Result.Ef = norm(f_true-f_rec,2)/norm(f_true,2);
                Result.Ep = norm(varphi_true-varphi_rec,2)/norm(varphi_true,2);
                fprintf('lambda_star = %.4e\n', paraFPPA.lambda)
                fprintf('l (attained) = [%d, %d]   l* (prescribed) = [%d, %d]\n', Result.SLs, paraFPPA.TargetTSLs)
                Result.NUM = Result.NUM + 1;
                fname = sprintf('TargetTSLs%d_%d_Tag%d-%d_0.mat', ...
                                paraFPPA.TargetTSLs, paraFPPA.Tag, j);
                save(fname,'u_rec','z1','z2','v','a','b','paraFPPA','Result')
            end
        end
    end
    if max(abs(log(paraFPPA.lambda) - log(lambda_in))) < move_tol && ...
            sum(abs(Result.SLs-paraFPPA.TargetTSLs))<=epsilon
        break;
    end
end

% ---------- Reference solution and constants of Theorem 1 ----------
u_dag = A\y;
delta = norm(y_delta - y);

BA1 = B1/A;                           
BA2 = B2/A;                           
I1 = find(abs(B1*u_dag) > 1e-6*max(abs(B1*u_dag)));
I2 = find(abs(B2*u_dag) > 1e-6*max(abs(B2*u_dag)));
c1  = 2*max_sign_norm(BA1(I1,:));
c2  = 2*max_sign_norm(BA2(I2,:));
fprintf('delta = %.6e,  |I_1| = %d, |I_2| = %d,  c_1 = %.4f, c_2 = %.4f\n', ...
        delta, numel(I1), numel(I2), c1, c2);

% ---------- Two sides of the Theorem 5(a) inequality ----------
u_rec = paraFPPA.B_hat*[z1;z2;v];
du = u_rec - u_dag;
Result.LHS_terms = paraFPPA.lambda .* [norm(B1*du,1), norm(B2*du,1)];
Result.LHS = sum(Result.LHS_terms);
Result.RHS = 0.5*(delta + c1*paraFPPA.lambda(1) + c2*paraFPPA.lambda(2))^2;
Result.LHS_over_RHS = Result.LHS / Result.RHS;

disp('****** Theorem 5(a) bound at the selected lambda^* ******')
fprintf('lambda_star = %.4e\n', paraFPPA.lambda)
fprintf('l (attained) = [%d, %d]   l* (prescribed) = [%d, %d]\n', Result.SLs, paraFPPA.TargetTSLs)
fprintf('LHS = %.6e  (term1 = %.6e, term2 = %.6e)\n', ...
        Result.LHS, Result.LHS_terms(1), Result.LHS_terms(2))
fprintf('RHS = %.6e\n', Result.RHS)
fprintf('LHS/RHS = %.6f  (must be <= 1)\n', Result.LHS_over_RHS)

save(sprintf('TargetTSLs%d_%d_Theorem5a.mat',paraFPPA.TargetTSLs), ...
     'u_dag','delta','I1','I2','c1','c2','Result');

function m = max_sign_norm(G)
k = size(G,1);
if k == 0
    m = 0;
    return
end
signs = 2*(dec2bin(0:2^k-1) - '0') - 1;
m = max(vecnorm(signs*G, 2, 2));
end