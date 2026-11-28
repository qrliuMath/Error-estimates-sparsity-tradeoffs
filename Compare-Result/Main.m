clear, clc, close all
% Compare FPPA with PB-FPPA on the heat-equation source / initial-state problem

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
noise = 0.02 * (2*rand(2*N,1) - 1) .* y;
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

MaxIter = 1000000;                
paraFPPA.MaxIter = MaxIter;
paraFPPA.beta    = 8.00e-4;
paraFPPA.lambda  = [2.37e-4, 0.25];


% Step sizes follow alpha_j = vartheta/(rho*||B_hat_[j]||_2^2 + beta) and
% gamma = vartheta/(rho*||B_hat_[d+1]||_2^2 + beta), with one scalar vartheta:
% 0.998 for PB-FPPA (block norms 10.02497, 1787.82309, 1) and 0.990 for FPPA
% (||B_hat||_2 = 1787.82309).  The values below are rounded from this rule.

% FPPA: a single scalar step
paraFPPA.rho   = 2.40e-5;
paraFPPA.alpha = 1.29e-2;
convergence_condition = norm([sqrt(paraFPPA.rho*paraFPPA.alpha)*paraFPPA.B_hat';
    sqrt(paraFPPA.beta*paraFPPA.alpha)*eye(2*N)],2);
fprintf('\n--- FPPA: iterations start ---\n')
[w, ~, ~, conv_hist_F] = FPPA(A,y_delta,paraFPPA,N);

% Relative error
u_rec_F = paraFPPA.B_hat*w;
f_rec_F   = u_rec_F(1:N);
varphi_rec_F = u_rec_F(N+1:2*N);
ef_F = norm(f_true-f_rec_F,2)/norm(f_true,2);
ep_F = norm(varphi_true-varphi_rec_F,2)/norm(varphi_true,2);


% PB-FPPA: one step per block
paraPB = paraFPPA;
paraPB.rho   = 2.50e-4;
paraPB.alpha = [38.50, 1.25e-3];
paraPB.gamma = 950.48;
convergence_condition_PB = norm([...
    sqrt(paraPB.rho*paraPB.alpha(1))*paraPB.B_hat_block{1},...
    sqrt(paraPB.rho*paraPB.alpha(2))*paraPB.B_hat_block{2},...
    sqrt(paraPB.rho*paraPB.gamma)*paraPB.B_hat_block{3}; ...
    sqrt(paraPB.beta*paraPB.alpha(1))*paraPB.I_hat{1}',...
    sqrt(paraPB.beta*paraPB.alpha(2))*paraPB.I_hat{2}',...
    sqrt(paraPB.beta*paraPB.gamma)*paraPB.I_hat{3}'],2);
fprintf('\n--- PB-FPPA: iterations start ---\n')
[z1, z2, v, ~, ~, conv_hist_PB] = PB_FPPA(A,y_delta,paraPB,N);
w_PB = [z1;z2;v];


% Relative error
u_rec_PB = paraPB.B_hat*w_PB;
f_rec_PB   = u_rec_PB(1:N);
varphi_rec_PB = u_rec_PB(N+1:2*N);
ef_PB = norm(f_true-f_rec_PB,2)/norm(f_true,2);
ep_PB = norm(varphi_true-varphi_rec_PB,2)/norm(varphi_true,2);

% PB-FPPA with the per-block steps collapsed to FPPA's scalar alpha
paraUniform = paraFPPA;
paraUniform.alpha = [paraFPPA.alpha, paraFPPA.alpha];
paraUniform.gamma = paraFPPA.alpha;
fprintf('\n--- PB-FPPA with FPPA steps (ablation): iterations start ---\n')
[~, ~, ~, ~, ~, conv_hist_U] = PB_FPPA(A,y_delta,paraUniform,N);

% Sparsity level
SLs_F = zeros(1,num_group);
SLs_PB = zeros(1,num_group);
for j = 1:num_group
    SLs_F(j) = nnz(w(paraFPPA.group_info(j):paraFPPA.group_info(j+1)-1));
    SLs_PB(j) = nnz(w_PB(paraFPPA.group_info(j):paraFPPA.group_info(j+1)-1));
end

% Iterations to converge: first sampled k by which the objective
TOL  = 1e-6;
W    = 10000;
kF = iter_to_converge(conv_hist_F, TOL, W);
kPB = iter_to_converge(conv_hist_PB, TOL, W);

fprintf('--- comparison --------------------------------------------\n');
fprintf('  convergence_condition   FPPA %.6f   PB-FPPA %.6f\n', ...
        convergence_condition, convergence_condition_PB);
fprintf('  rho                     FPPA %.2e   PB-FPPA %.2e\n', ...
        paraFPPA.rho, paraPB.rho);
fprintf('  final objective         FPPA %.10f   PB-FPPA %.10f\n', ...
        conv_hist_F(2,end), conv_hist_PB(2,end));
fprintf('  iterations to converge  FPPA %d   PB-FPPA %d\n', kF, kPB);
fprintf('  speedup of PB-FPPA over FPPA = %.2fx\n', kF/kPB);
[~, iF, iU] = intersect(conv_hist_F(1,:), conv_hist_U(1,:));
fprintf('  ablation max|F_uniform - F_FPPA| = %.3e  (uniform step == FPPA)\n', ...
        max(abs(conv_hist_U(2,iU) - conv_hist_F(2,iF))));
fprintf('  relative error  f       FPPA %.4e   PB-FPPA %.4e\n', ef_F, ef_PB);
fprintf('  relative error  varphi     FPPA %.4e   PB-FPPA %.4e\n', ep_F, ep_PB);
fprintf('  sparsity  group1        FPPA %d   PB-FPPA %d\n', SLs_F(1), SLs_PB(1));
fprintf('  sparsity  group2        FPPA %d   PB-FPPA %d\n', SLs_F(2), SLs_PB(2));
save('compare_result.mat')

%% ---------- Figure 1: reconstruction of f ----------
figure('Name','Reconstruction of f','Color','w','Units','inches', ...
       'Position',[1 1 6.667 5.0]);
plot(x, f_true, 'k-',  'LineWidth', 1.5);
hold on
plot(x, f_rec_F, 'b--', 'LineWidth', 1.5)
plot(x, f_rec_PB, 'r-.', 'LineWidth', 1.5)
grid on
xlabel('x'); ylabel('f(x)')
legend('True', 'FPPA', 'PB-FPPA', 'Location', 'northeast', 'FontSize', 13)
xlim([0 pi]); ylim([-100 200])
ax = gca;
ax.FontSize = 20; 
ax.XColor = 'k'; ax.YColor = 'k'; ax.LineWidth = 1;   
set(gcf, 'PaperPositionMode', 'auto')
print(gcf, 'FPPA_VS_PB-FPPA_f.pdf', '-dpdf')


%% ---------- Figure 2: reconstruction of varphi ----------
figure('Name','Reconstruction of varphi','Color','w','Units','inches', ...
       'Position',[1 1 6.667 5.0]);
plot(x, varphi_true, 'k-',  'LineWidth', 1.5);
hold on
plot(x, varphi_rec_F, 'b--', 'LineWidth', 1.5)
plot(x, varphi_rec_PB, 'r-.', 'LineWidth', 1.5)
grid on
xlabel('x'); ylabel([char(966) '(x)'], 'Interpreter', 'none')
legend('True', 'FPPA', 'PB-FPPA', 'Location', 'northeast', 'FontSize', 13)
xlim([0 pi]); ylim([0.2 1])
ax = gca;
ax.FontSize = 20; 
ax.XColor = 'k'; ax.YColor = 'k'; ax.LineWidth = 1;   
set(gcf, 'PaperPositionMode', 'auto')
print(gcf, 'FPPA_VS_PB-FPPA_varphi.pdf', '-dpdf')


%% ---------- Figure 3: convergence curve ----------
figure('Name','Convergence curve','Color','w','Units','inches', ...
       'Position',[1 1 6.667 5.0]);
hU  = semilogy(conv_hist_U(1,:),  conv_hist_U(2,:),  'k--', 'LineWidth', 2.5);
hold on
hF  = semilogy(conv_hist_F(1,:),  conv_hist_F(2,:),  'b.-', 'LineWidth', 1.5, 'MarkerSize', 8);
hPB = semilogy(conv_hist_PB(1,:), conv_hist_PB(2,:), 'r.-', 'LineWidth', 1.5, 'MarkerSize', 8);
grid on
ax.YMinorGrid = 'off';
ax.TickLength = [0 0]; 
xlabel('Iteration k'); ylabel('Objective function value')
legend([hF hPB hU], {'FPPA', 'PB-FPPA', 'PB-FPPA (=FPPA)'}, ...
       'Location', 'northeast', 'FontSize', 13)
xlim([1 MaxIter]); ylim([1e-1 1e2])
ax = gca;
ax.FontSize = 20; 
ax.XColor = 'k'; ax.YColor = 'k'; ax.LineWidth = 1;   

%% Inset: the last ZOOMWIN iterations, under the legend in the upper right
ZOOMWIN = 100000;   
segF  = conv_hist_F(:, conv_hist_F(1,:) > MaxIter - ZOOMWIN);
segPB = conv_hist_PB(:, conv_hist_PB(1,:) > MaxIter - ZOOMWIN);
segU  = conv_hist_U(:, conv_hist_U(1,:) > MaxIter - ZOOMWIN);
p  = ax.Position;
axes('Position', [p(1)+0.565*p(3), p(2)+0.30*p(4), 0.41*p(3), 0.36*p(4)]);
plot(segU(1,:), segU(2,:), 'k--', 'LineWidth', 2.5)
hold on
plot(segF(1,:), segF(2,:), 'b.-', 'LineWidth', 1, 'MarkerSize', 4)
plot(segPB(1,:), segPB(2,:), 'r.-', 'LineWidth', 1, 'MarkerSize', 4)
grid on
ax.YMinorGrid = 'off';
ax.TickLength = [0 0]; 
box on
xlim([MaxIter-ZOOMWIN MaxIter])
segy  = [segF(2,:), segPB(2,:), segU(2,:)];
spany = max(segy) - min(segy);
if spany == 0
    spany = max(abs(max(segy)),1)*1e-3; 
end
ylim([min(segy) max(segy)] + [-1 1]*0.10*spany);   
title('last 10^5 iterations', 'FontSize', 9)
set(gca, 'FontSize', 12)
set(gca, 'XColor','k', 'YColor','k', 'LineWidth', 1)   
ytickformat('%.7f')

set(gcf, 'PaperPositionMode', 'auto')
print(gcf, 'FPPA_VS_PB-FPPA.pdf', '-dpdf')


function k = iter_to_converge(conv_hist, TOL, W)
% First sampled iteration k by which |F_j - F_end|/|F_end| <= TOL 
ks   = conv_hist(1,:);
Fs   = conv_hist(2,:);
gap  = abs(Fs - Fs(end)) / abs(Fs(end));
dt   = median(diff(ks));                     % sampling step (ignore the leading k=1)
span = ceil(W / dt) + 1;                     % window covers at least W iterations
k    = ks(end);
for j = span:numel(Fs)
    if all(gap(j-span+1:j) <= TOL)
        k = ks(j);
        return
    end
end
end
